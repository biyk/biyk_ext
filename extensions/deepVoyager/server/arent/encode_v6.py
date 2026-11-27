# arent/encode_v6.py — наблюдение схемы 6: 33×33×9 spatial encoder + стратегические path-фичи.
#
# State layout v6:
#   flat_part (≈410)  = me_ext(30) + target_slot_ext(K*25) + ally(K*13)
#                       + weapon((K+1)*11) + maneuver((K_m+1)*5)
#   grid_flat (9801)  = 33×33×9 channels
#   state = flat_part + grid_flat  (= ≈10211)
#
# Obs0 vs Obs1 различаются только:
#   - grid.route канал: obs0=0 повсюду, obs1=1 на клетках маршрута
#   - me_extra: obs0 агрегированные path-признаки, obs1 — по закреплённому маршруту
#   - target slot extra: obs0=[0,0,0], obs1 — path фичи к закреплённой цели
#
# Головы cells/targets/weapons/maneuvers = v5 (Siamese, векторы те же, ширина target=25).
import math
from typing import Any, Dict, List, Optional, Tuple

from planner.context import BattleContext
from arent import encode as enc
from arent import encode_v4 as enc4
from arent import encode_v5 as ev5
from arent import joint, spec, spec4, spec5, spec6, slots_v3
from arent.pathmodule import PathModule
from arent.routeteacher import route_mode_for, threat_cells as _threat_cells_fn
from arent.teacher_combo import STRATEGIC_STATUSES, TeacherCombo

_R = enc._r
Cell = Tuple[int, int]


def _grid_channels(ctx: BattleContext, me_cell: Cell,
                   route_cells: Optional[List[Cell]] = None,
                   target_id: Optional[str] = None) -> List[float]:
    """33×33×9 каналов (channel-major order)."""
    rows, cols = ctx.scene.rows, ctx.scene.cols
    r = spec6.GRID_R       # 16
    size = spec6.GRID_SIZE  # 33

    # Предварительно собираем множества клеток
    enemy_set = set()
    ally_set = set()
    other_set = set()
    target_set = set()
    threat_set = _threat_cells_fn(ctx)
    route_set = set(route_cells or [])

    # Один pathfinder на всю сетку: конструктор держит стены сцены, а прежний вызов
    # внутри цикла создавал его заново 33×33 раза (реальный capture: секунды вместо мс).
    # Семантика _cell_valid та же: ctx.raw со всеми npcs, как было.
    from libs.quin import SimplePathfinder
    pf = SimplePathfinder(ctx.raw)

    for tok in ctx.tokens:
        if tok.id == ctx.src_id or not tok.is_alive:
            continue
        cell = ctx.cell_of(tok)
        if ctx.is_hostile(tok):
            enemy_set.add(cell)
        elif tok.disposition == ctx.src.disposition:
            ally_set.add(cell)
        else:
            other_set.add(cell)

    if target_id is not None:
        t_tok = ctx.token(target_id)
        if t_tok is not None:
            target_set.add(ctx.cell_of(t_tok))

    # Build per-cell channel arrays
    ch_data = [[0.0] * (size * size) for _ in range(spec6.GRID_CHANNELS)]

    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            cell = (me_cell[0] + dr, me_cell[1] + dc)
            idx = (dr + r) * size + (dc + r)
            in_bounds = 0 <= cell[0] < rows and 0 <= cell[1] < cols

            # wall (ch 0)
            if not in_bounds:
                ch_data[0][idx] = 1.0
                continue
            if not pf._cell_valid(cell[0], cell[1]):
                ch_data[0][idx] = 1.0
                continue

            if cell in enemy_set:
                ch_data[1][idx] = 1.0
            if cell in ally_set:
                ch_data[2][idx] = 1.0
            if cell in other_set:
                ch_data[3][idx] = 1.0
            if cell in target_set:
                ch_data[4][idx] = 1.0
            if cell in route_set:
                ch_data[5][idx] = 1.0
            if cell in threat_set:
                ch_data[6][idx] = 1.0
            # terrain_cost = 0.5, cover = 0.0 (константы пока нет данных)
            ch_data[7][idx] = 0.5
            ch_data[8][idx] = 0.0

    # Flatten channel-major
    return [val for ch in ch_data for val in ch]


def per_target_routes(ctx: BattleContext, obs: Dict[str, Any],
                      limit: Optional[int] = None) -> Dict[str, Any]:
    """Маршрут PathModule к КАЖДОЙ живой цели (≤ K_TARGETS BFS) — per-target path-фичи.

    §6.1/§7: forward #1 выбирает combo, зная `pathExists/pathCost/reachableThisTurn` по
    каждой цели, а не только агрегат «до ближайшего». Один PathModule на наблюдение
    (конструктор печёт стены), режим берётся из `routeteacher.route_mode_for`.

    Возвращает {target_id: RouteResult}; мёртвые цели и цели без токена пропускаются —
    для них фичи остаются нулями (в слоте всё равно alive=0).
    """
    alive = [e for e in obs.get("enemies", [])
             if e.get("alive", True) and e.get("id")][:limit or spec.K_TARGETS]
    if not alive:
        return {}
    pm = PathModule(ctx)
    budget = float(ctx.speed_steps)
    out: Dict[str, Any] = {}
    for e in alive:
        target_id = str(e["id"])
        if ctx.token(target_id) is None:
            continue
        out[target_id] = pm.route(target_id, budget, route_mode_for(ctx, None, target_id))
    return out


def combo_entries(ctx: BattleContext, slots: slots_v3.SlotsV3) -> Dict[str, Any]:
    """Стратегическая combo-метка и 3D-маска target × action × mode для obs0 (§4.4/§8).

    Перебор идёт по ЕДИНОМУ каталогу действий (слот `weapons` schem'ы 6 — это unified
    action axis). Ось M фиксирована spec6.MODES. Маршрут кандидатуры считается один раз
    и переиспользуется: `route` в возврате — тот же RouteResult, что у выбранной метки,
    obs1 берёт его напрямую, без повторного PathModule.route / route_mode_for.

    Возвращает {"label": dict|None, "mask": [T][A][M], "candidates": [...], "route": ...}.
    `label` содержит и индекс режима (`mode_index`), и имя (`mode`) — маска трёхмерная.
    """
    from arent import net
    targets = []
    for entry in slots.targets:
        tok = ctx.token(str(entry.get("id"))) if entry.get("id") is not None else None
        if tok is not None and tok.is_alive:
            targets.append(tok)
    actions = []
    for entry in slots.weapons:                  # unified action axis схемы 6
        action = ctx.action(str(entry.get("id"))) if entry.get("id") is not None else None
        if action is not None:
            actions.append(action)

    teacher = TeacherCombo()
    candidates = teacher.candidates(ctx, targets, actions)
    target_ids = [str(t.get("id")) for t in slots.targets]
    action_ids = [str(a.get("id")) for a in slots.weapons]
    small = teacher.strategic_mask(candidates, target_ids, action_ids)

    total_t = net.group_total("targets", spec6.SCHEMA)
    total_a = net.group_total("weapons", spec6.SCHEMA)
    n_modes = len(spec6.MODES)
    mask = [[[0] * n_modes for _ in range(total_a)] for _ in range(total_t)]
    for ti, row in enumerate(small[:total_t]):
        for ai, modes in enumerate(row[:total_a]):
            for mi, ok in enumerate(modes[:n_modes]):
                if ok:
                    mask[ti][ai][mi] = 1

    label = teacher.label(ctx, targets, actions, candidates=candidates)
    combo_label = None
    selected_route = None
    if label is not None and label.route_status in STRATEGIC_STATUSES:
        ti = next((i for i, t in enumerate(slots.targets)
                   if str(t.get("id")) == label.target_id), None)
        ai = next((i for i, a in enumerate(slots.weapons)
                   if str(a.get("id")) == label.action_id), None)
        mi = spec6.MODE_INDEX.get(label.mode)
        if ti is not None and ai is not None and mi is not None and mask[ti][ai][mi]:
            combo_label = {
                "target": ti, "weapon": ai, "mode": label.mode, "mode_index": mi,
                "target_id": label.target_id, "weapon_id": label.action_id,
                "action_id": label.action_id,
                "route_status": label.route_status.value,
                "reachable": bool(label.reachable),
            }
            selected_route = label.route
    return {"label": combo_label, "mask": mask,
            "candidates": candidates, "route": selected_route}


def _me_path_features(obs: Dict[str, Any],
                      route_result=None) -> List[float]:
    """+5 path-признаков me (индекс 25..29 в ME_FEATURES6)."""
    me = obs.get("me", {})
    enemies = obs.get("enemies", [])
    alive = [e for e in enemies if e.get("alive", True)]
    speed = max(1.0, float(me.get("speedCells", 8.0)))
    src_cell = tuple(me.get("cell", [0, 0]))

    if route_result is not None:
        status_val = route_result.status.value
        exists = 1.0 if status_val not in ("route_blocked", "no_goal_cells") else 0.0
        cost = _R(float(route_result.path_cost) / speed)
        reachable = 1.0 if route_result.reachable_this_turn else 0.0
        progress = 0.0  # delta не измеряется при генерации
        goal = route_result.goal_cell or src_cell
        dist = _R((abs(goal[0] - src_cell[0]) + abs(goal[1] - src_cell[1])) / spec.D_SCALE)
    else:
        # obs0: агрегаты по живым врагам
        if not alive:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        n = min(3, len(alive))
        avg_dist = sum(e["dist"] for e in alive[:n]) / n
        reach_count = sum(1 for e in alive[:n] if e["dist"] <= speed)
        exists = 1.0
        cost = _R(min(1.0, avg_dist / speed))
        reachable = _R(reach_count / n)
        dist = _R(avg_dist / spec.D_SCALE)
        progress = 0.0
    return [exists, cost, progress, reachable, dist]


def _target_slot_extended(e: Dict[str, Any], i: int, total: int,
                          target_id_obs, melee: float,
                          route=None, speed: float = 8.0) -> List[float]:
    """Target slot v6: старые 22 признака spec.ENEMY_FEATURES + 3 path-фичи ЭТОЙ цели.

    `route` — PathModule-маршрут именно до этой цели (None в obs0 => нули, §7: obs0
    не получает маршрутных признаков). Нормировка pathCost — на скорость актёра
    (`speedCells`), а не на «примерную дистанцию из слота».
    """
    base = enc.entity_slot(e, i, total, target_id_obs, melee)
    # Урезаем до old_len чтобы потом приклеить новые
    old_len = len(spec.ENEMY_FEATURES)
    base_old = base[:old_len]
    # Новые 3 фичи
    if route is not None:
        path_ex = 1.0 if route.status.value not in ("route_blocked", "no_goal_cells") else 0.0
        path_cost = _R(float(route.path_cost) / max(1.0, float(speed)))
        path_reach = 1.0 if route.reachable_this_turn else 0.0
    else:
        path_ex = 0.0
        path_cost = 0.0
        path_reach = 0.0
    return base_old + [path_ex, path_cost, path_reach]


def _build_flat(obs: Dict[str, Any], route_result=None,
                per_target: Optional[Dict[str, Any]] = None) -> List[float]:
    """Собрать flat_part state v6: me_ext + targets_ext + allies + weapons + maneuvers."""
    me = obs["me"]
    melee = me["reachCells"]
    target_id_obs = obs.get("target")
    enemies_raw = obs["enemies"]
    speed = float(me.get("speedCells", 8.0))
    per_target = per_target or {}

    # me_extended: первые 25 признаков = spec.ME_FEATURES, последние 5 — path-фичи
    me_all = enc.me_features(obs)
    me_extra = _me_path_features(obs, route_result=route_result)
    me_vec = me_all[:len(spec.ME_FEATURES)] + me_extra
    assert len(me_vec) == len(spec6.ME_FEATURES6)

    # targets_extended: K_TARGETS слотов по 25 признаков, path-фичи ПО КАЖДОЙ цели
    target_vecs = []
    for i, e in enumerate(enemies_raw[:spec.K_TARGETS]):
        target_vecs.append(_target_slot_extended(
            e, i, spec.K_TARGETS, target_id_obs, melee,
            route=per_target.get(str(e.get("id"))) if e.get("alive", True) else None,
            speed=speed))
    # Pad
    while len(target_vecs) < spec.K_TARGETS:
        empty = [0.0] * len(spec6.ENEMY_FEATURES6)
        empty[1] = _R((len(target_vecs) + 1) / spec.K_TARGETS)
        target_vecs.append(empty)
    target_flat = [v for s in target_vecs for v in s]

    # allies — как v5 (spec.ALLY_FEATURES = 13)
    ally_vecs = [enc.ally_slot(a, i, spec.K_ALLIES) for i, a in enumerate(obs["allies"][:spec.K_ALLIES])]
    while len(ally_vecs) < spec.K_ALLIES:
        ally_vecs.append(enc._empty(len(spec.ALLY_FEATURES), len(ally_vecs), spec.K_ALLIES))
    ally_flat = [v for s in ally_vecs for v in s]

    # weapons/actions — v5 shape (spec.WEAPON_FEATURES = 11). Schema 6 uses unified actions.
    action_list = obs.get("actions") or obs.get("weapons") or []
    if obs.get("action_space") != "actions":
        action_list = obs.get("weapons") or []
    weap_vecs = [enc.weapon_slot(w, i, spec.K_WEAPONS + 1) for i, w in enumerate(action_list[:spec.K_WEAPONS])]
    while len(weap_vecs) < spec.K_WEAPONS + 1:
        weap_vecs.append(enc._empty(len(spec.WEAPON_FEATURES), len(weap_vecs), spec.K_WEAPONS + 1))
    weap_flat = [v for s in weap_vecs for v in s]

    # maneuvers — как v5
    maneuvers_list = obs.get("maneuvers") or []
    man_vecs = ev5.maneuver_vectors(obs, _make_slots_with_man(maneuvers_list))
    while len(man_vecs) < spec5.K_MANEUVERS + 1:
        man_vecs.append(enc._empty(len(spec5.MANEUVER_FEATURES), len(man_vecs), spec5.K_MANEUVERS + 1))
    mane_flat = [v for s in man_vecs[:spec5.K_MANEUVERS + 1] for v in s]

    flat = me_vec + target_flat + ally_flat + weap_flat + mane_flat
    want = spec6.dims6()["flat_state"]
    assert len(flat) == want, f"flat mismatch: {len(flat)} != {want}"
    return flat


def _make_slots_with_man(maneuvers_list: List[Dict]) -> object:
    class _SlotsDummy:
        maneuvers = maneuvers_list
    return _SlotsDummy()


def observation6(ctx: BattleContext, obs: Dict[str, Any], slots: slots_v3.SlotsV3,
                 route_result=None, per_target: Optional[Dict[str, Any]] = None
                 ) -> Dict[str, Any]:
    """Полный observation v6: state(flat+grid) + головы v5 + маски v5.

    `per_target` — маршруты PathModule по каждой цели (None: посчитать при наличии
    route_result, то есть в obs1; {} — явно без маршрутов, obs0). Одни и те же 3 path-фичи
    попадают и в state, и в target-вектор головы — иначе голова цели видит нули там, где
    state видит достижимость.
    """
    me_cell = tuple(obs["me"].get("cell", [0, 0]))
    route_cells = list(route_result.cells) if route_result is not None else []
    target_id = obs.get("target")
    if per_target is None:
        per_target = (per_target_routes(ctx, obs) if route_result is not None else {})
    speed = float(obs["me"].get("speedCells", 8.0))

    grid_vec = _grid_channels(ctx, me_cell, route_cells=route_cells, target_id=target_id)
    assert len(grid_vec) == spec6.GRID_FLAT

    flat = _build_flat(obs, route_result=route_result, per_target=per_target)
    state = flat + grid_vec
    assert len(state) == spec6.dims6()["state"]

    # heads не меняются относительно v5 — только state (flat+grid) расширяется.
    # Пересчитаем widths для heads через net.slot_size.
    from arent import net
    target_width = net.slot_size("targets", 6)  # = len(ENEMY_FEATURES6) = 25
    cell_width = net.slot_size("cells", 6)        # = len(CELL6_FEATURES) = как v5
    weapon_width = net.slot_size("weapons", 6)    # = len(WEAPON_FEATURES6) = как v5
    maneuver_width = net.slot_size("maneuvers", 6)  # = len(MANEUVER_FEATURES) = 5

    # Rebuild target vectors with extended width (те же path-фичи, что в state)
    me = obs["me"]
    melee = me["reachCells"]
    target_id_obs = obs.get("target")
    target_vecs_ext = []
    for i, e in enumerate(obs["enemies"][:spec.K_TARGETS]):
        vec = _target_slot_extended(
            e, i, spec.K_TARGETS, target_id_obs, melee,
            route=per_target.get(str(e.get("id"))) if e.get("alive", True) else None,
            speed=speed)
        assert len(vec) == target_width, f"target slot {len(vec)} != {target_width}"
        target_vecs_ext.append(vec)
    total_targets = spec.K_TARGETS + 1
    while len(target_vecs_ext) < total_targets:
        empty = [0.0] * target_width
        empty[1] = _R((len(target_vecs_ext) + 1) / total_targets)
        target_vecs_ext.append(empty)

    # cells/weapons/maneuvers — как v5 (те же ширины)
    # Pad до K_CELLS+1 = group_total("cells", schema): один padding-слот для "не атаковать"
    total_cells = spec.K_CELLS + 1
    cells_ext = [v for v in enc4.cell_vectors_v4(ctx, obs, slots)]
    while len(cells_ext) < total_cells:
        cells_ext.append(enc._empty(cell_width, len(cells_ext), total_cells))

    weapons_ext = [v for v in enc4.weapon_vectors(obs, slots)[:spec.K_WEAPONS]]
    while len(weapons_ext) < spec.K_WEAPONS + 1:
        weapons_ext.append(enc._empty(weapon_width, len(weapons_ext), spec.K_WEAPONS + 1))

    maneuvers_ext = ev5.maneuver_vectors(obs, slots)
    while len(maneuvers_ext) < spec5.K_MANEUVERS + 1:
        maneuvers_ext.append(enc._empty(maneuver_width, len(maneuvers_ext), spec5.K_MANEUVERS + 1))

    masks = {
        "cells": enc._mask(min(len(slots.plans), total_cells), total_cells, False),
        "targets": enc._mask(len(slots.targets), spec.K_TARGETS + 1, True),
        "weapons": enc._mask(len(slots.weapons), spec.K_WEAPONS + 1, True),
        "maneuvers": enc._mask(
            min(len(slots.maneuvers), spec5.K_MANEUVERS) + 1,
            spec5.K_MANEUVERS + 1, True),
    }

    return {
        "schema": spec6.SCHEMA,
        "state": state,
        "cells": cells_ext,
        "targets": target_vecs_ext,
        "weapons": weapons_ext,
        "maneuvers": maneuvers_ext,
        "mask": masks,
    }


def encode(ctx: BattleContext, obs: Dict[str, Any], slots: slots_v3.SlotsV3,
           label: Dict[str, int], value: float = 0.0,
           meta: Dict[str, Any] = None,
           route_result=None,
           phase="obs1",
           per_target: Optional[Dict[str, Any]] = None,
           combo_label: Optional[Dict[str, Any]] = None,
           combo_mask: Optional[List[List[int]]] = None,
           candidates: Optional[Any] = None,
           target_ids: Optional[list] = None,
           action_ids: Optional[list] = None) -> Dict[str, Any]:
    """Один пример выборки схемы 6: v5-struktur + extended state/grid + v5 legal.

    `combo_label`/`combo_mask` — стратегическое намерение (§8): target × weapon × mode
    и допустимые пары. Хранятся ОТДЕЛЬНО от `y` (действие текущего хода) в обеих фазах,
    чтобы combo_NLL(obs0) не смешивался с joint_NLL(obs1).
    """
    sample = observation6(ctx, obs, slots, route_result=route_result,
                          per_target=per_target)
    sample["feat_version"] = spec6.FEATURES_VERSION
    sample["legal"] = joint.legal_mask_v5(slots, ctx, spec6.SCHEMA,
                                          action_available=_has_action(obs))
    sample["y"] = {"plan": label["plan"], "target": label["target"],
                   "weapon": label["weapon"],
                   "maneuver": label.get("maneuver", spec5.MANEUVER_NONE)}
    if combo_label is not None:
        sample["combo_label"] = dict(combo_label)
    if combo_mask is not None:
        sample["combo_mask"] = [list(row) for row in combo_mask]
    # Candidate route features [T][A][M][R]: per-triple (t,a,m) candidate data.
    # R=5: path_exists, path_cost_norm, reachable_this_turn, status_onehot[3], strategic.
    if candidates is not None and phase == "obs0":
        sample["candidate_route_feat"] = _encode_candidate_features(candidates, target_ids or [], action_ids or [])
    sample["value"] = _R(max(-3.0, min(3.0, value / spec.VALUE_SCALE)))
    sample["meta"] = dict(meta or {}, schema=spec6.SCHEMA, phase=phase,
                          src=ctx.src_id, cell=list(ctx.src_cell))
    return sample


def make_obs0(ctx: BattleContext, obs: Dict[str, Any],
              slots: slots_v3.SlotsV3) -> Dict[str, Any]:
    """Obs0: без маршрута (route-канал обнулён, path-фичи целей = 0, me — агрегаты)."""
    return observation6(ctx, obs, slots, route_result=None, per_target={})


def _encode_candidate_features(candidates, target_ids, action_ids) -> List[List[List[List[float]]]]:
    """Кодировать Candidate3D list в [T][A][M][R] features для conditional scorer.

    R=5 признаков на тройку (t,a,m): path_exists, path_cost_norm, reachable_this_turn,
    is_strategic (1 если стратегически значима), has_route (есть ли маршрут).

    ВАЖНО про размерности и индексы: массив ИМЕЕТ ПОЛНУЮ форму голов, такую же, как
    `combo_mask` — [group_total("targets", 6)][group_total("weapons", 6)][M][5].
    Реальные слоты из `slots.targets` / `slots.weapons` занимают ПЕРВЫЕ
    `len(target_ids)` / `len(action_ids)` позиций по осям T и A ровно в том порядке,
    в котором переданы id; остальныепозиции — padding нулями. Поэтому индекс (t,a,m)
    в `candidate_route_feat` — это тот же индекс, что и в `combo_mask[t][a][m]` и в
    голове `targets`/`weapons`: conditional scorer читает признаки именно той тройки,
    которую оценивает. Раньше массив имел форму [len(target_ids)][len(action_ids)][M][5]
    (только реальные кандидаты), из-за чего при broadcast в Torch признаки
    одного кандидата размазывались по всем 9×9 слотам маски.
    """
    from arent import net, spec6

    total_t = net.group_total("targets", spec6.SCHEMA)
    total_a = net.group_total("weapons", spec6.SCHEMA)
    n_modes = len(spec6.MODES)

    # [T][A][M][R=5]: per-triple candidate features, ПОЛНАЯ форма как у combo_mask.
    feat = [[[[0.0] * 5 for _ in range(n_modes)] for _ in range(total_a)] for _ in range(total_t)]

    # Build index maps: target_id -> ti, action_id -> ai (реальные слоты = первые позиции).
    tid_to_ti = {tid: i for i, tid in enumerate(target_ids)}
    aid_to_ai = {aid: i for i, aid in enumerate(action_ids)}

    for c in candidates:
        if str(c.target_id) not in tid_to_ti or str(c.action_id) not in aid_to_ai:
            continue
        ti_idx = tid_to_ti[str(c.target_id)]
        ai_idx = aid_to_ai[str(c.action_id)]
        if ti_idx >= total_t or ai_idx >= total_a:
            continue

        mi_idx = spec6.MODE_INDEX.get(c.mode, -1)
        if mi_idx < 0 or mi_idx >= n_modes:
            continue

        # Candidate features (R=5): path_exists, cost_norm, reachable, strategic, has_route
        f = [0.0] * 5
        if c.route is not None:
            status_val = getattr(c.route.status, "value", "")
            f[0] = 1.0 if status_val not in ("route_blocked", "no_goal_cells") else 0.0  # exists
            speed = max(1.0, float(getattr(c, "speed", 8)))
            cost = float(getattr(c, "path_cost", 0.0))
            f[1] = min(1.0, cost / speed) if math.isfinite(cost) else 0.0  # cost_norm
            f[2] = 1.0 if c.reachable else 0.0     # reachable
        f[3] = 1.0 if c.strategic else 0.0       # strategic
        f[4] = 1.0 if c.route is not None else 0.0  # has_route

        feat[ti_idx][ai_idx][mi_idx] = f

    return feat


def make_obs1(ctx: BattleContext, obs: Dict[str, Any],
              slots: slots_v3.SlotsV3,
              route_result,
              per_target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Obs1: с маршрутом (route-канал заполнен, path-фичи по каждой цели)."""
    return observation6(ctx, obs, slots, route_result=route_result,
                        per_target=per_target)


def _has_action(obs: Dict[str, Any]) -> bool:
    me = obs.get("me", {})
    return float(me.get("actionRemaining", 1.0)) >= 1.0


class _SlotsDummy:
    """Заглушка для вызова maneuver_vectors когда slots неполный."""
    maneuvers = []
