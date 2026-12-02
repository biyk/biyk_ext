# arent/play.py — модель -> список действий формата /plan.
#
# Тот же конвейер, что при генерации выборки: payload -> наблюдение -> слоты ->
# векторы -> три индекса -> slots.decode. Схемы 3: конечная тройка выбирается ОБЩИМ
# joint-декодером (arent/joint.py: максимум совместной вероятности по A(s)), поэтому
# действие политики всегда легально и защитный legalize — тождество; независимый argmax
# голов остаётся только диагностическим baseline (y_proposed). Схема 2 декодируется тем же
# joint-декодером (Этап 7 завершён: serving==train по множеству A(s)).
# Поэтому ответ модели устроен точно как
# ответ планировщика, и Foundry его принимает без особых доработок: цель, шаги, атака.
# Ни lookahead, ни таймеров здесь нет — один прямой проход сети.
import copy
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from arent import backend, encode, encode_v3, encode_v4, encode_v5, encode_v6, joint as joint_mod, \
    legalize as legalize_mod, net, paths, scores as scores_mod, slots as slots_mod, slots_v3, \
    spec, spec3, spec4, spec5, spec6
from arent.net import GROUPS, GROUPS_V5, Y_KEY, groups_for
from arent.observe import observe
from arent.pathmodule import PathModule, route_scope
from planner.context import BattleContext
from planner.geometry import cell_distance


def _schema_of(model) -> int:
    """Версия задачи модели (2 = клетка, 3 = move-plan); старые веса без cfg -> 2."""
    return int(getattr(getattr(model, "cfg", None), "schema", spec.SCHEMA))


def _attack_view(raw: Dict[str, int], label: Dict[str, int], reason, slots: Any) -> Dict[str, Any]:
    """Диагностика легальности хода: что предложил БАЗОВЫЙ независимый argmax, что исполнила
    политика (joint-декодер), и изменил ли защитный legalize joint-выбор (не должен).
    """
    nt, nw = len(slots.targets), len(slots.weapons)
    proposed = 0 <= raw.get("target", -1) < nt and 0 <= raw.get("weapon", -1) < nw
    executed = 0 <= label.get("target", -1) < nt and 0 <= label.get("weapon", -1) < nw
    return {"proposed": proposed, "executed": executed,
            "corrected": bool(reason), "illegal_proposal": proposed and not executed,
            "reason": reason}


def _head_probs(logps: Dict[str, List[float]], label: Dict[str, int], yk: Dict[str, str],
                groups: tuple) -> Dict[str, float]:
    """Вероятности голов для ВЫБРАННОЙ тройки (не для baseline-предложения)."""
    out = {}
    for group in groups:
        key = yk[group]
        idx = int(label.get(key, -1))
        vec = logps[group]
        out[key] = round(math.exp(vec[idx]), 4) if 0 <= idx < len(vec) else 0.0
    return out


def act(model: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Один ход модели под снимком коэффициентов: без stat на каждую клетку."""
    from planner.points import plan_scope
    with plan_scope():
        return _act(model, payload)


def _act(model: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Один ход: маршрут между stages кэшируется (one plan, one cache)."""
    from arent.pathmodule import route_scope
    with route_scope():
        return _impl(model, payload)


def _impl(model: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Реальная логика act без обёрток кэша/снимка."""
    ctx = BattleContext.from_payload(payload)
    obs = observe(ctx)
    schema = _schema_of(model)
    yk = net.y_key(schema)

    if schema == spec6.SCHEMA:                            # v6: spatial grid + PathModule route
        return _act_v6(model, payload, ctx, obs)

    if schema >= spec5.SCHEMA:                            # v5: move-plan + economy + maneuver head
        slots = slots_v3.build(ctx, obs)
        # populate maneuver slots from payload
        maneuver_items = payload.get("maneuvers", [])
        slots.maneuvers = list(maneuver_items)
        # v5 uses the flat-only encoder (schema 6 handled above with its spatial encoder)
        sample = encode_v5.observation(ctx, obs, slots)
        out = model.predict(sample)                       # diagnostic baseline (independent argmax)
        dec = joint_mod.decode_v5(model, sample, slots, ctx, schema)
        label = dec["label"]
        actions = slots_v3.decode_v5(slots, label)
        return {
            "schema": schema, "actions": [a.to_dict() for a in actions], "y": label,
            "y_proposed": {yk[g]: out[yk[g]] for g in groups_for(schema) if g in yk},
            "decoder": "joint_argmax_v5",
            "joint": {"prob": dec["joint_prob"]},
            "value": dec["value"],
            "prob": _head_probs(dec["logp"], label, yk, tuple(groups_for(schema))),
            "names": {"cell": _plan(slots, label.get("plan", -1)),
                      "target": _name(slots.targets, label.get("target", -1)),
                      "weapon": _name(slots.weapons, label.get("weapon", -1)),
                      "maneuver": _name(slots.maneuvers, label.get("maneuver", -1))},
            "counts": {"cells": slots.n_plans, "targets": len(slots.targets),
                       "weapons": len(slots.weapons), "maneuvers": len(slots.maneuvers)},
            "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
        }

    if spec3.uses_moveplan(schema):                # v3/v4: голова move-plan (атака+отступление)
        slots = slots_v3.build(ctx, obs)
        sample = (encode_v4.observation(ctx, obs, slots) if schema == spec4.SCHEMA
                  else encode_v3.observation(ctx, obs, slots))
        out = model.predict(sample)                # диагностический baseline: независимый argmax
        raw = {yk[group]: out[yk[group]] for group in GROUPS}
        dec = joint_mod.decode(model, sample, slots, ctx, schema)
        # защитный legalize: для joint-выбора обязан быть тождеством; расхождение — нарушение
        # контракта (диагностическая ошибка), а не штатная починка действия
        label, reason = legalize_mod.legalize(dec["label"], schema, slots, ctx)
        violation = bool(reason) or dict(label) != dict(dec["label"])
        actions = slots_v3.decode(slots, label)
        return {
            "schema": schema, "actions": [a.to_dict() for a in actions], "y": label,
            "y_proposed": raw, "decoder": "joint_argmax", "legalize": _attack_view(raw, label, reason, slots),
            "joint": {"prob": dec["joint_prob"], "violation": violation},
            "value": dec["value"],
            "prob": _head_probs(dec["logp"], label, yk, GROUPS),
            "names": {"cell": _plan(slots, label["plan"]),
                      "target": _name(slots.targets, label["target"]),
                      "weapon": _name(slots.weapons, label["weapon"])},
            "counts": {"cells": slots.n_plans, "targets": len(slots.targets),
                       "weapons": len(slots.weapons)},
            "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
        }
    slots = slots_mod.build(ctx, obs)
    sample = encode.observation(ctx, obs, slots)
    out = model.predict(sample)                # диагностический baseline: независимый argmax
    raw = {Y_KEY[group]: out[Y_KEY[group]] for group in GROUPS}
    # схема 2 переведена на тот же joint-декодер, что и обучение (BC joint NLL / PPO берут
    # logπ по A(s)): выбор политики уже совместен, protective legalize — тождество.
    dec = joint_mod.decode(model, sample, slots, ctx, schema)
    label, reason = legalize_mod.legalize(dec["label"], schema, slots, ctx)
    violation = bool(reason) or dict(label) != dict(dec["label"])
    actions = slots_mod.decode(slots, label)
    return {
        "schema": schema, "actions": [a.to_dict() for a in actions], "y": label, "value": out["value"],
        "y_proposed": raw, "decoder": "joint_argmax", "legalize": _attack_view(raw, label, reason, slots),
        "joint": {"prob": dec["joint_prob"], "violation": violation},
        "prob": _head_probs(dec["logp"], label, Y_KEY, GROUPS),
        "names": {"cell": _cell(slots, label["cell"]), "target": _name(slots.targets, label["target"]),
                  "weapon": _name(slots.weapons, label["weapon"])},
        "counts": {"cells": len(slots.cells), "targets": len(slots.targets),
                   "weapons": len(slots.weapons)},
        "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
    }


EXECUTION_VERSION = 2  # Stage 6 combo rank 3 (target × action × mode)


def _act_v6(model: Any, payload: Dict[str, Any], ctx: BattleContext,
            obs: Dict[str, Any]) -> Dict[str, Any]:
    """Двухпроходный инференс схемы 6 (§7, Stage 6 combo rank 3).

    Forward #1 (obs0): модель видит per-target path-фичи, выбирает ТРОЙКУ
    intent = (target, action, mode) через 3D joint argmax по combo-маске [T][A][M].
    Отдельной mode-головы нет: режим задаётся осью M.

    Forward #2 (obs1): маршрут — ЗАРАНЕЕ посчитанный Candidate3D.route для выбранной
    тройки (без повторного PathModule.route / route_mode_for). Маска A(s) сужается до
    M_action = M_legal_v5 ∩ M_compatible с выбранным режимом; target/action пинятся
    только если в M_action есть хоть одна допустимая четвёрка (иначе NO_BUDGET/noop).

    Fallback nearest-enemy включается ТОЛЬКО если forward #1 не нашёл легальной
    стратегической тройки.
    """
    obs = dict(obs)
    obs["action_space"] = "actions"  # schema 6: unified action catalog
    slots = slots_v3.build(ctx, obs, action_space="actions")
    slots.maneuvers = list(payload.get("maneuvers", []))

    intent_target_id: Optional[str] = None
    intent_action_id: Optional[str] = None
    intent_mode: str = spec6.MODES[0]
    pinned_combo: bool = False
    fallback = False

    legal = joint_mod.legal_mask_v5(slots, ctx, spec6.SCHEMA,
                                    action_available=encode_v6._has_action(obs))
    combo = encode_v6.combo_entries(ctx, slots)
    combo_mask = combo["mask"]
    _validate_combo_mask3d(combo_mask)
    candidates = combo.get("candidates") or []

    # CRF для forward #1 берём из УЖЕ посчитанных кандидатур — тот же порядок T/A/M,
    # что у генератора датасета (encode_v6.encode → _encode_candidate_features).
    # Никакого повторного PathModule: маршруты уже лежат в Candidate3D.route.
    candidate_feat = (encode_v6._encode_candidate_features(
        candidates,
        [str(t.get("id")) for t in slots.targets],
        [str(a.get("id")) for a in slots.weapons]) if candidates else None)

    _pt_routes = encode_v6.per_target_routes(ctx, obs)
    sample_o0 = encode_v6.observation6(ctx, obs, slots, route_result=None,
                                       per_target=_pt_routes)
    sample_o0["legal"] = legal
    sample_o0["candidate_route_feat"] = candidate_feat
    try:
        _lcs, lts, lws, _lms, _val = model.all_head_logp(sample_o0)
        intent_target_id, intent_action_id, intent_mode, _score = _combo_argmax3d(
            lts, lws, combo_mask, slots,
            candidate_feat=candidate_feat,
            lm_weight=(getattr(model, "params", None) or {}).get("combo_lm_w"))
    except Exception:
        pass

    if intent_target_id is not None:
        route = _route_for_intent(candidates, intent_target_id, intent_mode)
        if route is None:
            route = PathModule(ctx).route(intent_target_id, float(ctx.speed_steps), intent_mode)
        pinned_combo = True
    else:
        route, intent_mode, intent_target_id, intent_action_id = _serve_route_nearest_3d(
            ctx, candidates)
        pinned_combo = False
        fallback = True

    if route is None:
        result = _make_empty_result(ctx, obs, slots)
        result.update(_intent_view(intent_target_id, intent_action_id, intent_mode,
                                   pinned_combo, fallback))
        return result

    sample_o1 = encode_v6.observation6(ctx, obs, slots, route_result=route,
                                       per_target=_pt_routes)
    sample_o1["legal"] = copy.deepcopy(legal)
    _mode_compatible_mask(sample_o1["legal"], slots, ctx, intent_mode)
    if pinned_combo and intent_target_id is not None and intent_action_id is not None:
        if _pair_in_legal(sample_o1["legal"], slots, intent_target_id, intent_action_id):
            _pin_legal_mask(sample_o1["legal"], slots, intent_target_id, intent_action_id)
        else:
            pinned_combo = False

    yk = net.y_key(spec6.SCHEMA)
    out = model.predict(sample_o1)                           # diagnostic baseline
    dec = joint_mod.decode_v5(model, sample_o1, slots, ctx, spec6.SCHEMA)
    label = dec["label"]
    actions = _decode_with_mode(slots, label, intent_mode)
    result = {
        "schema": spec6.SCHEMA,
        "execution_version": EXECUTION_VERSION,
        "combo_rank": spec6.COMBO_RANK,
        "actions": _action_dicts(actions, intent_mode), "y": label,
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
        "route": _route_view(route, intent_mode, intent_target_id, pinned_combo),
    }
    result.update(_intent_view(intent_target_id, intent_action_id, intent_mode,
                               pinned_combo, fallback))
    return result


def _validate_combo_mask3d(mask: Any) -> None:
    if not isinstance(mask, list) or not mask or not isinstance(mask[0], list):
        raise ValueError("schema 6: combo_mask должен быть 3D [T][A][M]")
    first = mask[0]
    if not first or not isinstance(first[0], list):
        raise ValueError("schema 6: combo_mask должен быть 3D [T][A][M], получен rank 2")
    if len(first[0]) != len(spec6.MODES):
        raise ValueError(
            f"schema 6: combo_mask ось M={len(first[0])}, ожидалось {len(spec6.MODES)} (combo rank 3)")


def _combo_argmax3d(lts: List[float], lws: List[float],
                    mask: List[List[List[int]]],
                    slots: "slots_v3.SlotsV3",
                    candidate_feat=None, lm_weight=None) \
        -> Tuple[Optional[str], Optional[str], Optional[str], float]:
    """Joint argmax target × action × mode по 3D стратегической маске §4.4.

    Отдельной mode-головы нет: режим выбирается осью M фиксированной маски.
    u(t,a,m) = lts[t] + lws[a] + W_m·CRF[t,a,m] — тот же закон, что в обучении
    (torch_net._combo_batch / pure_net._accumulate_v6_pair) и в scores._combo_bits.
    Возвращает (target_id, action_id, mode, score).
    """
    lm = scores_mod.combo_lm_table(candidate_feat, lm_weight,
                                   len(mask), len(mask[0]) if mask else 0,
                                   len(spec6.MODES))
    best_t = best_a = best_m = None
    best_score = float("-inf")
    for t, row in enumerate(mask):
        lt = lts[t] if t < len(lts) else float("-inf")
        for a, modes in enumerate(row):
            la = lws[a] if a < len(lws) else float("-inf")
            base = lt + la
            for m, ok in enumerate(modes):
                if not ok:
                    continue
                score = base + (lm[t][a][m] if lm else 0.0)
                if score > best_score:
                    best_score, best_t, best_a, best_m = score, t, a, m
    if best_t is None or best_m is None:
        return None, None, None, float("-inf")
    tid = (slots.targets[best_t]["id"]
           if 0 <= best_t < len(slots.targets) else None)
    aid = (slots.weapons[best_a]["id"]
           if 0 <= best_a < len(slots.weapons) else None)
    mode = spec6.MODES[best_m] if 0 <= best_m < len(spec6.MODES) else None
    return tid, aid, mode, best_score


def _combo_argmax(lts: List[float], lws: List[float],
                  mask: List[List[int]],
                  slots: "slots_v3.SlotsV3") \
        -> Tuple[Optional[str], Optional[str], float]:
    """Совместимость со старым 2D-вызовом: сводит к 3D по фиксированной оси M."""
    if mask and mask[0] and isinstance(mask[0][0], list):
        tid, aid, _mode, score = _combo_argmax3d(lts, lws, mask, slots)
        return tid, aid, score
    best_t, best_w, best_score = None, None, float("-inf")
    for t, row in enumerate(mask):
        for w, ok in enumerate(row):
            if not ok:
                continue
            score = lts[t] + lws[w]
            if score > best_score:
                best_score, best_t, best_w = score, t, w
    if best_t is None:
        return None, None, float("-inf")
    tid = (slots.targets[best_t]["id"]
           if 0 <= best_t < len(slots.targets) else None)
    wid = (slots.weapons[best_w]["id"]
           if 0 <= best_w < len(slots.weapons) else None)
    return tid, wid, best_score


def _route_for_intent(candidates: List[Any], target_id: str, mode: str):
    """Переиспользовать заранее посчитанный RouteResult из Candidate3D[ T,A,M,R]."""
    for cand in candidates:
        if cand.target_id == target_id and cand.mode == mode and cand.route is not None:
            return cand.route
    return None


def _mode_compatible_mask(legal: List[List[List[List[int]]]],
                          slots: "slots_v3.SlotsV3",
                          ctx: BattleContext, mode: str) -> None:
    """M_action = M_legal_v5 ∩ M_compatible для выбранного режима intent."""
    for entry_idx, entry in enumerate(slots.weapons):
        action = ctx.action(entry.get("id"))
        compatible = action.supports_mode(mode) if action is not None else False
        if compatible:
            continue
        for row_p in legal:
            for row_t in row_p:
                if entry_idx >= len(row_t):
                    continue
                row_w = row_t[entry_idx]
                for m in range(len(row_w)):
                    row_w[m] = 0


def _decode_with_mode(slots: "slots_v3.SlotsV3", label: Dict[str, Any],
                      mode: str) -> List[Any]:
    actions = slots_v3.decode_v5(slots, label)
    for action in actions:
        try:
            action.conf["mode"] = mode
        except Exception:
            pass
    return actions


def _action_dicts(actions: List[Any], mode: str) -> List[Dict[str, Any]]:
    out = []
    for action in actions:
        d = action.to_dict()
        d.setdefault("mode", d.get("conf", {}).get("mode", mode))
        out.append(d)
    return out


def _intent_view(target_id: Optional[str], action_id: Optional[str], mode: str,
                 pinned_combo: bool, fallback: bool) -> Dict[str, Any]:
    return {
        "intent": {"target": target_id, "action": action_id, "mode": mode,
                   "pinned": pinned_combo, "fallback": fallback},
        "mode": mode,
    }


def _pair_in_legal(legal: List[List[List[List[int]]]],
                   slots: "slots_v3.SlotsV3",
                   target_id: str, weapon_id: str) -> bool:
    """Есть ли в A(s) хоть одна четвёрка (plan, target, weapon, maneuver) с этой парой."""
    t_idx = next((i for i, t in enumerate(slots.targets) if t["id"] == target_id), None)
    w_idx = next((i for i, w in enumerate(slots.weapons) if w["id"] == weapon_id), None)
    if t_idx is None or w_idx is None:
        return False
    for row_p in legal:
        if t_idx >= len(row_p):
            continue
        row_t = row_p[t_idx]
        if w_idx >= len(row_t):
            continue
        if any(row_t[w_idx]):
            return True
    return False


def _pin_legal_mask(legal: List[List[List[List[int]]]],
                     slots: "slots_v3.SlotsV3",
                     target_id: str, weapon_id: str) -> None:
    """Закрепляет ОДНУ целевую комбинацию (target, action) в legal-маске."""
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


def _serve_route_nearest_3d(ctx: BattleContext, candidates: List[Any]) \
        -> Tuple[Any, Optional[str], Optional[str], Optional[str]]:
    """Fallback: ближайший враг, режим/действие берём из лучшей стратегической кандидатуры."""
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return None, spec6.MODES[0], None, None
    target = min(enemies, key=lambda t: (cell_distance(ctx.cell_of(t), ctx.src_cell), t.id))
    ok = [c for c in candidates
          if c.target_id == str(target.id) and c.strategic and c.route is not None]
    if ok:
        c = min(ok, key=lambda x: (x.path_cost, x.order))
        return c.route, c.mode, c.target_id, c.action_id
    # Последний fallback: режим melee по умолчанию, без повторного route_mode_for.
    route = PathModule(ctx).route(target.id, float(ctx.speed_steps), spec6.MODES[0])
    return route, spec6.MODES[0], str(target.id), None


def _serve_route_nearest(ctx: BattleContext) -> Tuple[Any, Optional[str], Optional[str]]:
    route, mode, target_id, _action_id = _serve_route_nearest_3d(ctx, [])
    return route, mode, target_id


def _make_empty_result(ctx: BattleContext, obs: Dict[str, Any],
                        slots: "slots_v3.SlotsV3") -> Dict[str, Any]:
    """Возврат без маршрута (нет врагов или все мёртвы)."""
    return {
        "schema": spec6.SCHEMA,
        "execution_version": EXECUTION_VERSION,
        "combo_rank": spec6.COMBO_RANK,
        "actions": [], "y": {},
        "y_proposed": {}, "decoder": "none", "joint": {"prob": 0.0},
        "value": 0.0, "prob": {}, "names": {},
        "counts": {"cells": slots.n_plans, "targets": len(slots.targets),
                   "weapons": len(slots.weapons), "maneuvers": len(slots.maneuvers)},
        "me": obs["me"]["name"], "src": ctx.src_id, "grid": obs["grid"],
        "phase": "obs0", "route": None,
        "intent": {"target": None, "action": None, "mode": spec6.MODES[0],
                   "pinned": False, "fallback": True},
        "mode": spec6.MODES[0],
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
    data = payload
    if data is None and payload_path:
        data = read_payload(payload_path)
    if data is None and arena:
        from playground import arena as arena_module
        data = arena_module.load_arena(arena)
    if data is None:
        raise RuntimeError("Нужен снимок сцены: --payload или --arena")
    result = act(backend.load_policy(model_path, kind=kind), data)
    say(json.dumps({"ход": result["me"], "действия": result["actions"],
                    "выбор": result["names"], "ценность": result["value"],
                    "вероятности": result["prob"]}, ensure_ascii=False, indent=1))
    if out:
        parent = os.path.dirname(os.path.abspath(out))
        os.makedirs(parent, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def _checkpoint_path(model_path: Optional[str]) -> Optional[str]:
    """--model принимает и путь к model.json, и имя прогона (runs/<имя>/model.json)."""
    if not model_path:
        return None
    if os.path.exists(model_path):
        return model_path
    return latest_checkpoint(model_path)


def latest_checkpoint(name: Optional[str] = None) -> Optional[str]:
    """runs/<имя>/model.json: по имени прогона или самый свежий из лежащих в runs/."""
    if name:
        return paths.checkpoint(name)
    root = paths.runs_dir()
    if not os.path.isdir(root):
        return None
    if name:
        direct = paths.file_in(paths.file_in(root, name), "model.json")
        return direct if os.path.exists(direct) else None
    found = [os.path.join(root, run_name, "model.json") for run_name in os.listdir(root)
             if os.path.exists(os.path.join(root, run_name, "model.json"))]
    return max(found, key=os.path.getmtime) if found else None
