"""Replace _act_v6 / _serve_route / _route_view in play.py with two-pass §7 implementation."""
import sys
sys.path.insert(0, '.')

with open('arent/play.py', 'r', encoding='utf-8') as f:
    orig = f.read()

# The old block to replace: from "_act_v6" through "_route_view" return line
old_start = 'def _act_v6(model: Any, payload: Dict[str, Any], ctx: BattleContext,'
old_end_marker = '"pinned_combo": False}'

idx_start = orig.index(old_start)
# Find the end: look for the closing of _route_view function
idx_end_search = orig.index(old_end_marker, idx_start)
# Continue to end of that return statement + blank lines before next def
idx_end = orig.index('\n\ndef ', idx_end_search)
# Back up to include the blank line before it
while idx_end > idx_end_search and orig[idx_end-1] == '\n':
    idx_end -= 1
idx_end += 1  # skip the \n after

old_block = orig[idx_start:idx_end]
print(f'Replacing {len(old_block)} chars (lines ~{idx_start//80+1} to ~{idx_end//80+1})')

new_block = r'''def _act_v6(model: Any, payload: Dict[str, Any], ctx: BattleContext,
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
        pass   # forward #1 failed -> will use fallback below

    # ── Построение маршрута ────────────────────────────────────────────────────
    if intent_target_id is not None:
        mode = route_mode_for(ctx, intent_weapon_id, intent_target_id)
        route = PathModule(ctx).route(intent_target_id, float(ctx.speed_steps), mode)
        # Если маршрут заблокирован -> fallback к ближайшему
        from arent.pathmodule import RouteStatus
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
    If no legal pair exists -> returns (None, None, -inf).
    """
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
'''

if old_block not in orig:
    print("ERROR: old block not found!")
    sys.exit(1)

new_content = orig[:idx_start] + new_block + orig[idx_end:]

with open('arent/play.py', 'w', encoding='utf-8') as f:
    f.write(new_content)

print(f'Replaced OK. New file has {len(new_content.splitlines())} lines.')
