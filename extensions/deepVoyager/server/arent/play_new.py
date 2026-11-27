import copy
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from arent import backend, encode, encode_v3, encode_v4, encode_v5, encode_v6, joint as joint_mod, \
    legalize as legalize_mod, net, paths, slots as slots_mod, slots_v3, spec, spec3, spec4, spec5, spec6
from arent.net import GROUPS, GROUPS_V5, Y_KEY, groups_for
from arent.observe import observe
from arent.pathmodule import PathModule, RouteStatus
from arent.routeteacher import route_mode_for
from planner.context import BattleContext
from planner.geometry import cell_distance


def _schema_of(model) -> int:
    """Версия задачи модели (2 = клетка, 3 = move-plan); старые веса без cfg -> 2."""
    return int(getattr(getattr(model, "cfg", None), "schema", spec.SCHEMA))


def _act_v6(model: Any, payload: Dict[str, Any], ctx: BattleContext,
            obs: Dict[str, Any]) -> Dict[str, Any]:
    """Двухпроходный инференс схемы 6 (§7).

    Forward #1 (obs0): модель видит per-target path-фичи всех живых целей,
    выбирает intent_target x intent_weapon через joint argmax по legal-маске.

    Forward #2 (obs1): маршрут уже построен к intent_target; маска цели/оружия
    сужена до одной комбинации — forward #2 выбирает только cell и maneuver.

    Fallback nearest-enemy включается ТОЛЬКО если forward #1 не нашёл ни одной
    легальной комбинации (модель «не смогла выбрать»). pinned_combo=False в этом
    случае явно сигнализирует о fallback-режиме.
    """
    slots = slots_v3.build(ctx, obs)
    slots.maneuvers = list(payload.get("maneuvers", []))

    # ── Forward #1: выбор intent_target x intent_weapon из obs0 ────────────────
    intent_target_id: Optional[str] = None
    intent_weapon_id: Optional[str] = None
    legal = joint_mod.legal_mask_v5(slots, ctx, spec6.SCHEMA,
                                    action_available=encode_v6._has_action(obs))
    sample_o0 = encode_v6.make_obs0(ctx, obs, slots)
    sample_o0["legal"] = legal
    try:
        lcs, lts, lws, lms, _val = model.all_head_logp(sample_o0)
        intent_target_id, intent_weapon_id, _score = _combo_select_forward1(
            lts, lws, slots, legal)
    except Exception:
        pass   # forward #1 failed → will use fallback below

    # ── Построение маршрута ────────────────────────────────────────────────────
    if intent_target_id is not None:
        mode = route_mode_for(ctx, intent_weapon_id, intent_target_id)
        route = PathModule(ctx).route(intent_target_id, float(ctx.speed_steps), mode)
        # Если маршрут заблокирован — fallback к ближайшему
        if route is None or route.status in (RouteStatus.ROUTE_BLOCKED,
                                              RouteStatus.NO_GOAL_CELLS):
            route, mode, intent_target_id = _serve_route_nearest(ctx)
            pinned_combo = False
    else:
        route, mode, intent_target_id = _serve_route_nearest(ctx)
        pinned_combo = False

    if route is None:
        return _make_empty_result(ctx, obs, slots)

    # ── Forward #2: obs1 с pins target x weapon ────────────────────────────────
    sample_o1 = encode_v6.make_obs1(ctx, obs, slots, route)
    sample_o1["legal"] = copy.deepcopy(legal)
    if pinned_combo and intent_target_id is not None and intent_weapon_id is not None:
        _pin_legal_mask(sample_o1["legal"], slots, intent_target_id, intent_weapon_id)

    yk = net.y_key(spec6.SCHEMA)
    out = model.predict(sample_o1)                           # diagnostic baseline
    dec = joint_mod.decode_v5(model, sample_o1, slots, ctx, spec6.SCHEMA)
    label = dec["label"]
    actions = slots_v3.decode_v5(slots, label)
    return {
        "schema": spec6.SCHEMA, "actions": [a.to_dict() for a in actions], "y": label,
        "y_proposed": {yk[g]: out[yk[g]] for g in groups_for(spec6.SCHEMA) if g in yk},
        "decoder": "joint_argmax_v5",
        "joint": {"prob": dec["joint_prob"]},
        "value": dec["value"],
        "prob": _head_probs(dec["logp"], label, yk, tuple(groups_for(spec6.SCHEMA))),
        "names": {"cell": _plan(slots, label.get("plan", -1)),
                  "target": _name(slots.targets, label.get("target", -1)),
                  "weapon": _name(slots.weapons, label.get("weapon", -1)),
                  "maneuver": _name(slots.maneuvers, label.get("maneuver", -1))},
        "counts": {"cells": slots.n_plans, "targets": len(slots.targets),
                   "weapons": len(slots.weapons), "maneuvers": len(slots.maneuvers)},
        "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
        "phase": "obs1" if route is not None else "obs0",
        "route": _route_view(route, mode, intent_target_id, pinned_combo),
    }


def _combo_select_forward1(lts: List[float], lws: List[float],
                            slots: "slots_v3.SlotsV3",
                            legal: List[List[List[List[int]]]]) \
        -> Tuple[Optional[str], Optional[str], float]:
    """Joint argmax target x weapon по legal-маске A(s).

    Returns (intent_target_id|None, intent_weapon_id|None, best_score).
    If no legal pair exists — returns (None, None, -inf).
    """
    from arent import spec5
    totals = joint_mod.group_totals_v5(spec6.SCHEMA)
    t_n, w_n = totals["targets"], totals["weapons"]
    best_t_idx, best_w_idx, best_score = None, None, float("-inf")
    for t in range(t_n):
        for w in range(w_n):
            for m in range(len(legal[0][t][w]) if t < len(legal) and w < len(legal[0]) else 0):
                if not legal[0][t][w][m]:
                    continue
                score = lts[t] + lws[w]
                if score > best_score:
                    best_score, best_t_idx, best_w_idx = score, t, w
    if best_t_idx is None:
        return None, None, float("-inf")
    tid = (slots.targets[best_t_idx]["id"]
           if 0 <= best_t_idx < len(slots.targets) else None)
    wid = (slots.weapons[best_w_idx]["id"]
           if 0 <= best_w_idx < len(slots.weapons) else None)
    return tid, wid, best_score


def _pin_legal_mask(legal: List[List[List[List[int]]]],
                     slots: "slots_v3.SlotsV3",
                     target_id: str, weapon_id: str) -> None:
    """Закрепляет ОДНУ целевую комбинацию в legal-маске: все entry кроме
    (любой_plan, selected_target, selected_weapon, любой_maneuver) обнуляются."""
    t_idx = next((i for i, t in enumerate(slots.targets) if t["id"] == target_id), None)
    w_idx = next((i for i, w in enumerate(slots.weapons) if w["id"] == weapon_id), None)
    if t_idx is None or w_idx is None:
        return
    p_n = len(legal)
    t_n = len(legal[0]) if p_n > 0 else 0
    w_n = len(legal[0][0]) if p_n > 0 and t_n > 0 else 0
    m_n = len(legal[0][0][0]) if p_n > 0 and t_n > 0 and w_n > 0 else 0
    for p in range(p_n):
        for t in range(t_n):
            for w in range(w_n):
                if t != t_idx or w != w_idx:
                    for m in range(m_n):
                        legal[p][t][w][m] = 0


def _serve_route_nearest(ctx: BattleContext) -> Tuple[Any, Optional[str], Optional[str]]:
    """Fallback: маршрут к ближайшему живому врагу (когда forward #1 не выбрал combo)."""
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return None, None, None
    target = min(enemies, key=lambda t: (cell_distance(ctx.cell_of(t), ctx.src_cell), t.id))
    mode = route_mode_for(ctx, None, target.id)
    route = PathModule(ctx).route(target.id, float(ctx.speed_steps), mode)
    return route, mode, target.id


def _make_empty_result(ctx: BattleContext, obs: Dict[str, Any],
                        slots: "slots_v3.SlotsV3") -> Dict[str, Any]:
    """Возврат без маршрута (нет врагов или все мёртвы)."""
    yk = net.y_key(spec6.SCHEMA)
    return {
        "schema": spec6.SCHEMA, "actions": [], "y": {},
        "y_proposed": {}, "decoder": "none", "joint": {"prob": 0.0},
        "value": 0.0, "prob": {}, "names": {},
        "counts": {"cells": slots.n_plans, "targets": len(slots.targets),
                   "weapons": len(slots.weapons), "maneuvers": len(slots.maneuvers)},
        "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
        "phase": "obs0", "route": None,
    }


def _route_view(route, mode: Optional[str], target_id: Optional[str],
                pinned_combo: bool = True) -> Optional[Dict[str, Any]]:
    """Короткая сводка маршрута для ответа play (без клеток — они уже в grid)."""
    if route is None:
        return None
    return {"status": route.status.value, "mode": mode, "target": target_id,
            "goal": list(route.goal_cell) if route.goal_cell else None,
            "destination": list(route.destination),
            "path_steps": route.path_steps, "path_cost": route.path_cost,
            "reachable_this_turn": route.reachable_this_turn,
            "pinned_combo": pinned_combo}


def _name(entries: list, index: int) -> Optional[str]:
    return entries[index]["name"] if 0 <= index < len(entries) else None


def _cell(slots: Any, index: int) -> str:
    """Как модель объяснила свой ход: стоять или маршрут направлениями."""
    if not 0 <= index < len(slots.cells):
        return "нет клетки"
    dirs = slots.cells[index]["dirs"]
    return "стоять" if not dirs else "->".join(dirs)


def _plan(slots: Any, index: int) -> str:
    """Разбор move-plan'а (схема 3): подход к позиции удара и, если есть, отступление."""
    if not 0 <= index < getattr(slots, "n_plans", 0):
        return "нет плана"
    plan = slots.plans[index]
    inward = "->".join(plan["dirs_in"]) or "стоять"
    outward = "->".join(plan["dirs_out"])
    return inward if not outward else f"{inward} | уход {outward}"


def read_payload(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(model_path: Optional[str] = None, payload: Optional[Dict[str, Any]] = None,
        payload_path: Optional[str] = None, arena: Optional[str] = None,
        out: Optional[str] = None, kind: str = "auto",
        log: Optional[Callable] = None) -> Dict[str, Any]:
    """Сыграть моделью по снимку сцены: --model + один из (payload|файл|имя арены)."""
    say = log or (lambda *a: print(*a, flush=True))
    model_path = _checkpoint_path(model_path) or latest_checkpoint()
    if not model_path:
        raise RuntimeError("Чекпойнта нет: сначала arent train")