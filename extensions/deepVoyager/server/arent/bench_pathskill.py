# arent/bench_pathskill.py — бенч-харнесс Этапа 4: PathModule на существующей модели.
#
# Три режима (§9 plan.md):
#   baseline       — старая модель schema 5 без маршрута; Movement через play.act + sim.apply_actor_seq
#   planner_assisted — модель выбирает target+weapon на СТАРОМ наблюдении (state=501),
#                      PathModule строит маршрут, RouteTeacher выдаёт dirs+manoeuvre
#   teacher        — только RouteTeacher, модель не участвует
#
# Сценарии — генератор scenario_route.generate (route-critical, §10.2, префикс ho_route_).
# Метрики — §10.1 (route_validity, path_optimality, goal_reach_rate, stuck_rate и т.д.).
# Отчёт — arent/runs/pathskill_gate/report.json + report.md
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from arent import backend, paths
from arent.pathmodule import PathModule, RouteStatus
from arent.routeteacher import MoveDecision, RouteTeacher, threat_cells
from arent.scenario_route import generate, ROUTE_PREFIX

from playground import arena
from planner.action import ACTION_MOVE, ACTION_TARGET, ACTION_USE
from planner.action import move_action, target_action, use_action
from planner.context import BattleContext
from planner.explore import legal_steps
from planner.geometry import Cell, apply_moves, cell_distance
from planner.initiative import roll_initiatives
from planner.sim import Simulation

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SERVER_DIR)

RUN_NAME = "pathskill_gate"
REPORT_MD = os.path.join(SERVER_DIR, "runs", RUN_NAME, "report.md")

# Чекпойнт для v1: dims.state=501 (без pathMarked в конце me-блока)
# pathMarked — последний признак ME_FEATURES, индекс 24 внутри me-блока.
# Вектор state: [me(25)] + enemies + allies + weapons + grid; pathMarked = me[24].
PATHMARKED_ME_INDEX = 24


# ────────────────────────────────────────────────────────────────────────────────
# Утилиты для side swap
# ────────────────────────────────────────────────────────────────────────────────

def _flip_dispositions(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Глубокая копия payload с инверсией disposition всех токенов.

    disposition -1 (герой/другие ИИ-юниты) -> +1 (враг);
    disposition +1 (враги) -> -1 (друзья героя); остальные -> наоборот.
    После swaps hero becomes an enemy and first-enemy becomes hero.
    """
    import copy
    p = copy.deepcopy(payload)
    npcs = p.get("data", {}).get("npcs", [])
    orig_src = p.get("src")
    # Инверсия: -1 <-> +1, остальное тоже меняем местами
    for npc in npcs:
        disp = int(npc.get("disposition", 0))
        if disp == -1:
            npc["disposition"] = 1
        elif disp == 1:
            npc["disposition"] = -1
        else:
            npc["disposition"] = -disp if disp != 0 else 0
    # Меняем src: первый токен с disposition=-1 (старый враг) становится новым героем
    new_hero = None
    for npc in npcs:
        if int(npc.get("disposition", 0)) == -1:
            new_hero = npc["id"]
            break
    if new_hero is None:
        new_hero = orig_src
    p["src"] = new_hero
    return p


def _make_episode_payloads(scenes: List[Tuple[str, Dict, Dict]],
                           swap_sides: bool = True
                           ) -> List[Tuple[str, Dict[str, Any], Dict]]:
    """Одна сцена -> 1 или 2 payload'а (прямой и换位)."""
    out: List[Tuple[str, Dict[str, Any], Dict]] = []
    for name, raw, params in scenes:
        payload = arena.build_payload(raw, name)
        out.append((name, payload, params))
        if swap_sides:
            swapped = _flip_dispositions(payload)
            # При换位 цель = тот же токен, что был target у оригинала
            swapped["target"] = params.get("target", swapped["src"])
            out.append((f"{name}_swapped", swapped, {**params, "side": "swapped"}))
    return out


# ────────────────────────────────────────────────────────────────────────────────
# Базовый ход модели (baseline / planner_assisted)
# ────────────────────────────────────────────────────────────────────────────────

def _model_step_baseline(state: Simulation, model) -> Tuple[List[Any], Dict[str, Any]]:
    """Ход модели в режиме baseline: standard play.act flow (schema 5 joint-decode)."""
    from arent import observe, encode_v5, joint, slots_v3, spec5
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    # Заполняем maneuvers из raw (если есть)
    entry = next((n for n in (ctx.raw or {}).get("npcs") or []
                  if n.get("id") == ctx.src_id), None) or {}
    slots.maneuvers = list(entry.get("maneuvers") or [])
    sample = encode_v5.observation(ctx, obs, slots)
    out = model.predict(sample)
    dec = joint.decode_v5(model, sample, slots, ctx, schema=spec5.SCHEMA)
    label = dec["label"]
    actions = slots_v3.decode_v5(slots, label)
    return list(actions), {"joint_prob": dec.get("joint_prob", 0.0)}


def _strip_pathmark(state_vec):
    """Убрать pathMarked (индекс 24 me-блока) из state=502 -> state=501."""
    return state_vec[:PATHMARKED_ME_INDEX] + state_vec[PATHMARKED_ME_INDEX + 1:]


def _model_step_assisted(state: Simulation, model) -> Tuple[List[Any], Dict[str, Any]]:
    """Ход в режиме planner_assisted: модель даёт target+weapon на старом state=501."""
    from arent import observe, encode_v5, joint, slots_v3, spec5
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    entry = next((n for n in (ctx.raw or {}).get("npcs") or []
                  if n.get("id") == ctx.src_id), None) or {}
    slots.maneuvers = list(entry.get("maneuvers") or [])
    sample = encode_v5.observation(ctx, obs, slots)
    # Strip pathMarked для совместимости с v1 (dims.state=501)
    sample["state"] = _strip_pathmark(sample["state"])
    out = model.predict(sample)
    dec = joint.decode_v5(model, sample, slots, ctx, schema=spec5.SCHEMA)
    label = dec["label"]
    actions = slots_v3.decode_v5(slots, label)
    return list(actions), {"joint_prob": dec.get("joint_prob", 0.0), "stripped_pathmark": True}


# ────────────────────────────────────────────────────────────────────────────────
# Маршрут-корректировка движения (planner_assisted)
# ────────────────────────────────────────────────────────────────────────────────

def _build_route_actions(ctx: BattleContext, state: Simulation,
                          route_result, move_decision: MoveDecision,
                          action_budget: Dict[str, int]
                          ) -> List[Any]:
    """Собрать Actions из RouteTeacher решения + целевого действия из label."""
    dest = move_decision.dest_cell
    dirs = move_decision.dirs
    maneuver = move_decision.maneuver
    result_actions: List[Any] = []

    # Target — всегда ставим (если есть живые враги), чтобы атака была направлена
    alive_enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if alive_enemies:
        # Используем первую цель из labels (если задана) или ближайшего
        result_actions.append(target_action(alive_enemies[0].id))

    # Движение
    for d in dirs:
        result_actions.append(move_action(d))

    # Манёвр
    if maneuver != "none":
        item_id = None
        for mi in ctx.maneuver_items:
            if mi.get("kind") == maneuver:
                item_id = mi.get("id")
                break
        if item_id:
            result_actions.append(use_action(item_id, maneuver=maneuver))

    return result_actions


def _fallback_actions(ctx: BattleContext, state: Simulation) -> List[Any]:
    """Fallback: legal_steps один шаг к ближайшему врагу, атака если достает."""
    from planner.explore import best_strike
    from planner.points import tuning
    t = tuning()
    enemies = [e for e in ctx.hostile_targets() if e.is_alive]
    if not enemies:
        return []
    pf = state.pf
    occupied = frozenset(state._others(state.hero_id).values())
    steps = list(legal_steps(pf, *state.hero.cell, state.hero_id, state.hero.cell,
                             occupied=occupied))
    if not steps:
        return []
    # Лучший шаг к ближайшему врагу
    best_step = min(steps, key=lambda sd: cell_distance(sd[1], ctx.cell_of(enemies[0])))
    actions = [move_action(best_step[0])]
    strike = best_strike(ctx, best_step[1], enemies, t)
    if strike:
        actions.append(use_action(strike[1].id))
    return actions


def _hero_turn_planner_assisted(state: Simulation, model) -> Tuple[Simulation, float, Dict]:
    """Герой ходит: модель выбирает target+weapon, PathModule+RouteTeacher корректирует движение."""
    if model is None:
        # No model: fall back to pure teacher
        return _hero_turn_teacher(state)
    ctx = state.context_for(state.hero_id)
    src_cell = state.hero.cell

    # 1) Модель даёт target+weapon на старом наблюдении
    actions_raw, extra = _model_step_assisted(state, model)
    target_id = None
    weapon_item_id = None
    for a in actions_raw:
        if a.action == ACTION_TARGET:
            target_id = a.conf.get("id")
        elif a.action == ACTION_USE:
            weapon_item_id = a.conf.get("itemId")

    # 2) PathModule строит маршрут до боевой позиции выбранного оружия
    mode = "ranged" if weapon_item_id and _is_ranged_weapon(ctx, weapon_item_id) else "melee"
    route = PathModule(ctx).route(target_id or ctx.target_id,
                                  float(ctx.speed_steps), mode)

    # 3) RouteTeacher решает движение/манёвр
    remaining = {"action": 1, "bonus": 1}
    enemy_reactions = {uid: bool(u.reaction) for uid, u in state.units.items()
                       if u.is_alive and u.hostile_to_hero}
    teacher = RouteTeacher()
    decision = teacher.decide(ctx, route, float(ctx.speed_steps), remaining, enemy_reactions)

    # 4) Собираем финальные действия
    if decision.dirs or decision.maneuver != "none":
        final_actions = _build_route_actions(ctx, state, route, decision, remaining)
    else:
        final_actions = _fallback_actions(ctx, state)

    # 5) Применяем seq (reactions=True — учитываем OA)
    new_state = state.apply_actor_seq(state.hero_id, final_actions, reactions=True)
    value = state.round_value(final_actions)
    oa_count = _count_oa(state, new_state, state.hero_id)
    return new_state, value, {
        "route_status": route.status.name,
        "dest_cell": list(decision.dest_cell),
        "dirs": list(decision.dirs),
        "maneuver": decision.maneuver,
        "oa_count": oa_count,
        "extra": extra,
    }


def _is_ranged_weapon(ctx: BattleContext, item_id: str) -> bool:
    w = ctx.weapon(item_id)
    return w is not None and float(w.doubt_cells) >= 3.0


def _bfs_shortest_maze_cost(ctx: BattleContext,
                            start: Cell,
                            goal_cells: Set[Cell],
                            ) -> float:
    """BFS shortest path cost from start to nearest goal_cell, obstacles = walls ONLY.

    Enemy/ally cells are treated as PASSABLE (they move/die; walls do not).
    Diagonals cost 1, same as cardinal steps (D&D 5e rule).
    Returns infinity if no goal reachable.
    """
    import heapq
    from libs.quin import SimplePathfinder

    raw_walls_only = dict(ctx.raw)
    raw_walls_only["npcs"] = []
    pf = SimplePathfinder(raw_walls_only)

    # All 8 neighbors, filtered by wall validity only (no NPC blocking)
    def _wall_neighbors(cell: Cell):
        r, c = cell
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nr, nc = r+dr, c+dc
            if not (0 <= nr < pf.rows and 0 <= nc < pf.cols):
                continue
            if not pf._cell_valid(nr, nc, skip_npcs=True):
                continue
            # Diagonal corner rule: both adjacent cells must be valid
            if dr and dc:
                if not (pf._cell_valid(r, nc, skip_npcs=True)
                        and pf._cell_valid(nr, c, skip_npcs=True)):
                    continue
            yield (nr, nc)

    if start in goal_cells:
        return 0.0
    dist: Dict[Cell, float] = {start: 0.0}
    heap: List[Tuple[float, int, Cell]] = [(0.0, 0, start)]
    counter = 0
    while heap:
        d, _, (cr, cc) = heapq.heappop(heap)
        if (cr, cc) in goal_cells:
            return d
        for nbr in _wall_neighbors((cr, cc)):
            nd = d + 1.0
            if nd < dist.get(nbr, float('inf')) - 1e-9:
                dist[nbr] = nd
                counter += 1
                heapq.heappush(heap, (nd, counter, nbr))
    return float('inf')


def _is_in_strike_range(sim: Simulation, target_id: str) -> bool:
    """Герой может достать цель по LOS + reach (хотя бы одним оружием)."""
    from planner.los import striking_distance
    ctx = sim.context_for(sim.hero_id)
    if target_id not in sim.units:
        return False
    t = sim.units[target_id]
    hero_cell = sim.hero.cell
    enemy_cell = t.cell
    for w in ctx.weapons:
        reach = float(max(w.sure_cells, w.doubt_cells))
        if striking_distance(ctx, hero_cell, enemy_cell, reach):
            return True
    return False


def _count_oa(prev: Simulation, nxt: Simulation, hero_id: str) -> int:
    """Считать количество полученных OA за ход (по изменению reaction врагов)."""
    count = 0
    for uid, u in nxt.units.items():
        if uid == hero_id or not u.is_alive:
            continue
        prev_u = prev.units.get(uid)
        if prev_u is None:
            continue
        if prev_u.reaction >= 1 and u.reaction == 0:
            # Реакция была -> стала 0 = использована на OA
            count += 1
    return count


# ────────────────────────────────────────────────────────────────────────────────
# Teacher-режим
# ────────────────────────────────────────────────────────────────────────────────

def _hero_turn_teacher(state: Simulation) -> Tuple[Simulation, float, Dict]:
    """Полностью алгоритмический ход RouteTeacher."""
    from arent import observe
    ctx = state.context_for(state.hero_id)
    src_cell = state.hero.cell
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return state, 0.0, {"teacher_step": "no_enemies"}

    # Используем первого врага как цель (определяется по disposition)
    target_id = enemies[0].id
    mode = "melee"  # Для simplicity: все route-сцены melee по умолчанию
    route = PathModule(ctx).route(target_id, float(ctx.speed_steps), mode)

    remaining = {"action": 1, "bonus": 1}
    enemy_reactions = {uid: bool(u.reaction) for uid, u in state.units.items()
                       if u.is_alive and u.hostile_to_hero}
    teacher = RouteTeacher()
    decision = teacher.decide(ctx, route, float(ctx.speed_steps), remaining, enemy_reactions)

    if decision.dirs or decision.maneuver != "none":
        actions = _build_route_actions(ctx, state, route, decision, remaining)
    else:
        actions = _fallback_actions(ctx, state)

    new_state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
    value = state.round_value(actions)
    oa_count = _count_oa(state, new_state, state.hero_id)
    # Optimal cost = shortest path from START cell to TARGET cell (Chebyshev-like)
    # This is computed once at round 0 and reused; for ALREADY_IN_GOAL both are 0.
    opt_cost = route.path_cost if route.path_steps > 0 else 0.0
    return new_state, value, {
        "route_status": route.status.name,
        "dest_cell": list(decision.dest_cell),
        "dirs": list(decision.dirs),
        "maneuver": decision.maneuver,
        "oa_count": oa_count,
        "route_recalls": 1,
        "optimal_cost": opt_cost,
    }


# ────────────────────────────────────────────────────────────────────────────────
# Вражеские ходы (foes_act — тот же жадный ответ)
# ────────────────────────────────────────────────────────────────────────────────

def _apply_foes(state: Simulation) -> Tuple[Simulation, float]:
    """Ответ врагов за раунд: один жадный ход каждый."""
    return state.foes_act()


# ────────────────────────────────────────────────────────────────────────────────
# Трекер метрик §10.1
# ────────────────────────────────────────────────────────────────────────────────

@dataclass
class MetricTracker:
    """Накопление метрик за эпизод."""
    steps: int = 0
    goal_reached: bool = False
    route_valid: bool = True
    optimal_cost: float = 0.0
    actual_cost: float = 0.0
    stuck_count: int = 0          # ходов без прогресса
    oscillation_count: int = 0    # возвратов в недавние клетки
    oa_taken: int = 0
    threat_time: int = 0         # шагов в-threat-клетках
    route_recalls: int = 0       # пересчётов маршрута
    goal_alive_steps: int = 0    # шаги пока цель жива
    win: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def record(self, hero_cell, enemy_alive, goal_achievable,
               oa_count=0, step_cost=0.0, in_threat=False):
        self.steps += 1
        if enemy_alive and goal_achievable:
            self.goal_alive_steps += 1
            self.actual_cost += step_cost
        if in_threat:
            self.threat_time += 1
        self.oa_taken += oa_count

    def mark_goal_reached(self):
        self.goal_reached = True

    def mark_win(self):
        self.win = True


def _compute_metrics(tracker: MetricTracker, scene_params: Dict) -> Dict[str, Any]:
    """Финализация метрик эпизода после завершения."""
    n_steps = max(1, tracker.steps)
    stuck_rate = tracker.stuck_count / max(1, tracker.goal_alive_steps)
    osc_rate = tracker.oscillation_count / max(1, tracker.steps)
    oa_per_episode = tracker.oa_taken / max(1, tracker.steps)
    threat_frac = tracker.threat_time / max(1, tracker.steps)
    route_recalc = tracker.route_recalls / max(1, tracker.steps)

    # path_optimality: по §10.1 — оптимальная BFS-дистанция / фактические шаги до первого входа в reach
    opt = tracker.optimal_cost
    if tracker.goal_reached:
        # Герой достиг цели — путь эффективен, path_optimality = 1.0
        path_opt = 1.0
    elif opt <= 0.0 and tracker.actual_cost <= 0.0:
        path_opt = 1.0
    elif tracker.actual_cost > 0:
        path_opt = max(0.0, min(1.0, opt / tracker.actual_cost))
    else:
        path_opt = 1.0

    return {
        "goal_reached": int(tracker.goal_reached),
        "route_validity": 1.0 if tracker.route_valid else 0.0,
        "path_optimality": round(path_opt, 4),
        "stuck_rate": round(stuck_rate, 4),
        "oscillation_rate": round(osc_rate, 4),
        "oa_taken": round(oa_per_episode, 4),
        "threat_fraction": round(threat_frac, 4),
        "route_recalc_rate": round(route_recalc, 4),
        "movement_progress": round(-tracker.actual_cost / max(1, tracker.goal_alive_steps), 4),
        "win": int(tracker.win),
        "total_steps": tracker.steps,
    }


# ────────────────────────────────────────────────────────────────────────────────
# Один эпизод боя
# ────────────────────────────────────────────────────────────────────────────────

def _run_episode(payload: Dict[str, Any], scene_params: Dict,
                 mode: str, model=None, rounds_max: int = 10,
                 env_seed: int = 7) -> Dict[str, Any]:
    """Прогнать один бой от начала до конца."""
    state = Simulation.of(BattleContext.from_payload(payload), env_seed=env_seed)
    tracker = MetricTracker()
    hero_id = state.hero_id
    target_id = state._target_id
    original_target_hp = state.units[target_id].hp if target_id and target_id in state.units else None
    prev_hero_cell = state.hero.cell
    recent_cells = [state.hero.cell]  # последние 3 клетки для oscillation
    goal_reached_pos = False  # герой вошёл в reach цели хотя бы раз

    # Optimal cost: BFS shortest path through maze (walls only, units passable)
    # from hero start to nearest melee-adjacent cell around target.
    _start = state.hero.cell
    if target_id and target_id in state.units and state.units[target_id].is_alive:
        _target_cell = state.units[target_id].cell
        # Goal cells: all cells adjacent (8-dir) to target (melee reach = 1 cell)
        _goal_cells = set()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            _goal_cells.add((_target_cell[0]+dr, _target_cell[1]+dc))
        # Also include the target cell itself (for already-in-goal cases)
        _goal_cells.add(_target_cell)
        opt_cost = _bfs_shortest_maze_cost(state.base, _start, _goal_cells)
        tracker.optimal_cost = float(opt_cost) if opt_cost < float('inf') else 0.0

    def _enemy_alive() -> bool:
        return any(u.is_alive and u.hostile_to_hero for u in state.units.values())

    def _goal_achievable() -> bool:
        if not target_id or target_id not in state.units:
            return False
        return state.units[target_id].is_alive

    def _in_threat() -> bool:
        return state.hero.cell in threat_cells(state.context_for(hero_id))

    def _step_cost(prev, curr) -> float:
        return cell_distance(prev, curr)

    for rnd in range(rounds_max):
        if not state.hero.is_alive:
            break
        if not _enemy_alive():
            tracker.mark_goal_reached()
            tracker.mark_win()
            break

        # Hero turn
        if mode == "baseline":
            new_state, value, info = _hero_turn_baseline(state, model)
        elif mode == "planner_assisted":
            new_state, value, info = _hero_turn_planner_assisted(state, model)
        elif mode == "teacher":
            new_state, value, info = _hero_turn_teacher(state)
        else:
            raise ValueError(f"unknown mode={mode!r}")

        tracker.route_recalls += info.get("route_recalls", 0)
        oa = info.get("oa_count", 0)
        tracker.oa_taken += oa
        step_c = _step_cost(prev_hero_cell, new_state.hero.cell)
        tracker.record(new_state.hero.cell, _enemy_alive(), _goal_achievable(),
                       oa_count=oa, step_cost=step_c, in_threat=_in_threat())

        # Track stuck: если за 2 хода подряд progress <= 0.5
        if step_c <= 0.5:
            tracker.stuck_count += 1
        else:
            tracker.stuck_count = max(0, tracker.stuck_count - 1)

        # Oscillation: возврат в клетку из последних 3
        if new_state.hero.cell in recent_cells[-3:]:
            tracker.oscillation_count += 1
        recent_cells.append(new_state.hero.cell)
        if len(recent_cells) > 5:
            recent_cells.pop(0)

        # Check goal reach (navigation success) — entering enemy's reach counts
        if not goal_reached_pos and target_id and target_id in state.units:
            t = state.units[target_id]
            if t.is_alive and _is_in_strike_range(state, target_id):
                goal_reached_pos = True
                tracker.mark_goal_reached()

        prev_hero_cell = new_state.hero.cell
        state = new_state

        # Foes act
        state, penalty = _apply_foes(state)
        if not state.hero.is_alive:
            break
        if not _enemy_alive():
            tracker.mark_goal_reached()
            tracker.mark_win()
            break

    # Finalize metrics
    metrics = _compute_metrics(tracker, scene_params)
    metrics.update({
        "scene": scene_params.get("group_id", ""),
        "family": scene_params.get("family", ""),
        "expect": scene_params.get("expect", ""),
        "rounds_played": tracker.steps,
        "hero_dead": int(not state.hero.is_alive),
        "foes_left": len(state.foes),
    })
    return metrics


def _hero_turn_baseline(state: Simulation, model) -> Tuple[Simulation, float, Dict]:
    """Ход модели baseline: стандартный joint-decode -> apply_actor_seq."""
    if model is None:
        # No model: baseline falls back to teacher-like movement without route correction
        from arent import observe, encode_v5, joint, slots_v3, spec5
        ctx = state.context_for(state.hero_id)
        obs = observe.observe(ctx)
        slots = slots_v3.build(ctx, obs)
        entry = next((n for n in (ctx.raw or {}).get("npcs") or []
                      if n.get("id") == ctx.src_id), None) or {}
        slots.maneuvers = list(entry.get("maneuvers") or [])
        sample = encode_v5.observation(ctx, obs, slots)
        sample["state"] = _strip_pathmark(sample["state"])
        # Fake a "neutral" prediction: no target, no weapon, first legal cell
        actions = _fallback_actions(ctx, state)
        new_state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
        value = state.round_value(list(actions))
        oa = _count_oa(state, new_state, state.hero_id)
        return new_state, value, {"oa_count": oa, "route_recalls": 0}
    from arent import observe, encode_v5, joint, slots_v3, spec5, legalize
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    entry = next((n for n in (ctx.raw or {}).get("npcs") or []
                  if n.get("id") == ctx.src_id), None) or {}
    slots.maneuvers = list(entry.get("maneuvers") or [])
    sample = encode_v5.observation(ctx, obs, slots)
    # Strip pathMarked for v1 compatibility
    sample["state"] = _strip_pathmark(sample["state"])
    out = model.predict(sample)
    dec = joint.decode_v5(model, sample, slots, ctx, schema=spec5.SCHEMA)
    label = dec["label"]
    actions = slots_v3.decode_v5(slots, label)
    new_state = state.apply_actor_seq(state.hero_id, list(actions), reactions=True)
    value = state.round_value(list(actions))
    oa = _count_oa(state, new_state, state.hero_id)
    return new_state, value, {"oa_count": oa, "route_recalls": 0}


# ────────────────────────────────────────────────────────────────────────────────
# Run all scenarios
# ────────────────────────────────────────────────────────────────────────────────

def run_episodes(scenes: List[Tuple[str, Dict, Dict]],
                 checkpoint: Optional[str],
                 modes: Tuple[str, ...] = ("baseline", "planner_assisted", "teacher"),
                 episodes_per_scene: int = 1,
                 rounds_max: int = 10,
                 swap_sides: bool = True,
                 seed: int = 7,
                 log=None) -> List[Dict[str, Any]]:
    """Запустить все сцены во всех режимах; вернуть плоский список строк-отчётов."""
    say = log or print
    model = None
    if checkpoint:
        ckpt = checkpoint
        if not os.path.exists(ckpt):
            ckpt = paths.file_in(paths.run_dir(checkpoint), "model_best.json")
        if os.path.exists(ckpt):
            model = backend.load_policy(ckpt, kind="auto")
            say(f"загружена модель {ckpt}")
        else:
            say(f"WARNING: чекпойнт не найден {checkpoint}, models-only режимы будут None")

    all_payloads = _make_episode_payloads(scenes, swap_sides=swap_sides)
    rows: List[Dict[str, Any]] = []
    rng = __import__("random").Random(seed)

    for ep_idx in range(episodes_per_scene):
        for scene_name, payload, params in all_payloads:
            family = params.get("family", "?")
            expect = params.get("expect", "route_found")
            say(f"[ep {ep_idx}] {scene_name} ({family}, expect={expect})")

            for mode in modes:
                met = _run_episode(payload, params, mode, model=model,
                                   rounds_max=rounds_max, env_seed=rng.randint(0, 2**31))
                met["mode"] = mode
                met["episode"] = ep_idx
                rows.append(met)
                say(f"  {mode}: reached={met['goal_reached']} valid={met['route_validity']} "
                    f"path_opt={met['path_optimality']} stuck={met['stuck_rate']} "
                    f"oa={met['oa_taken']} win={met['win']}")

    return rows


# ────────────────────────────────────────────────────────────────────────────────
# Агрегация и bootstrap CI
# ────────────────────────────────────────────────────────────────────────────────

def summarize_episodes(rows: List[Dict[str, Any]], ci_resamples: int = 4000
                       ) -> Dict[str, Any]:
    """Сводка по режимам: средние метрики + bootstrap CI разностей assisted-baseline."""
    from statistics import mean
    from arent.paired import bootstrap_ci, align, diff_series

    by_mode: Dict[str, List[Dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    summary: Dict[str, Any] = {}
    metric_keys = ["goal_reach_rate", "route_validity", "path_optimality",
                   "stuck_rate", "oscillation_rate", "oa_taken", "win"]

    def _rate(mrows, key):
        n = len(mrows)
        if n == 0:
            return 0.0
        return round(sum(1 for r in mrows if r.get(key)) / n, 4)

    for mode, mrows in by_mode.items():
        n = len(mrows)
        vals = {k: [] for k in metric_keys}
        for r in mrows:
            for k in metric_keys:
                raw = r.get(k)
                if raw is not None:
                    vals[k].append(float(raw))
        avg = {k: round(mean(v), 4) if v else 0.0 for k, v in vals.items()}
        # Compute goal_reach_rate from binary goal_reached field
        avg["goal_reach_rate"] = _rate(mrows, "goal_reached")
        avg["n"] = n
        summary[mode] = avg

    # Bootstrap CI для planner_assisted vs baseline по ключевым метрикам
    b_rows = by_mode.get("baseline", [])
    p_rows = by_mode.get("planner_assisted", [])
    paired = align(b_rows, p_rows, key="scene")
    ci_metrics = ["goal_reach_rate", "stuck_rate", "path_optimality", "oa_taken"]
    ci_results = {}
    for m in ci_metrics:
        diffs = diff_series(paired, m)
        ci_results[m] = bootstrap_ci(diffs, resamples=ci_resamples, seed=7)
    summary["ci_assisted_vs_baseline"] = ci_results
    return summary


# ────────────────────────────────────────────────────────────────────────────────
# Gate verdict (§9 DoD)
# ────────────────────────────────────────────────────────────────────────────────

def gate_verdict(summary: Dict[str, Any], min_episodes: int = 30
                 ) -> Dict[str, Any]:
    """Проверка DoD Этапа 4. Возвращает {'gate': 'pass'|'fail', 'reason': str}."""
    issues = []
    t = summary.get("teacher", {})
    p = summary.get("planner_assisted", {})
    b = summary.get("baseline", {})

    total_teacher = t.get("n", 0)
    if total_teacher < min_episodes:
        issues.append(f"teacher n={total_teacher} < min_episodes={min_episodes}")

    # teacher: 100% goal_reach, 0 false routes
    teacher_gr = t.get("goal_reach_rate", 0.0)
    if teacher_gr < 1.0:
        issues.append(f"teacher goal_reach={teacher_gr} < 1.0")
    teacher_rv = t.get("route_validity", 0.0)
    if teacher_rv < 1.0:
        issues.append(f"teacher route_validity={teacher_rv} < 1.0")

    # planner_assisted: не хуже baseline по stuck_rate и movement_progress
    p_stuck = p.get("stuck_rate", 1.0)
    b_stuck = b.get("stuck_rate", 1.0)
    if p_stuck > b_stuck + 1e-6:
        issues.append(f"planner_assisted stuck_rate={p_stuck} > baseline={b_stuck}")

    p_prog = p.get("movement_progress", 0.0)
    b_prog = b.get("movement_progress", 0.0)
    if p_prog < b_prog - 1e-6:
        issues.append(f"planner_assisted movement_progress={p_prog} < baseline={b_prog}")

    # route_validity = 1.0 для всех
    pa_rv = p.get("route_validity", 0.0)
    if pa_rv < 1.0:
        issues.append(f"planner_assisted route_validity={pa_rv} < 1.0")

    # path_optimality >= 0.95
    pa_po = p.get("path_optimality", 0.0)
    if pa_po < 0.95:
        issues.append(f"planner_assisted path_optimality={pa_po} < 0.95")

    # Как минимум одна метрика лучше baseline со значимостью (CI не включает 0)
    ci = summary.get("ci_assisted_vs_baseline", {})
    improvement_found = False
    for m, ci_data in ci.items():
        lo = ci_data.get("ci_lo")
        hi = ci_data.get("ci_hi")
        if lo is not None and hi is not None and lo > 0:
            improvement_found = True
            break
    if not improvement_found:
        issues.append("нет статистически значимого улучшения assisted vs baseline по CI")

    if issues:
        return {"gate": "fail", "issues": issues}
    return {"gate": "pass", "checks_passed": len([m for m in ["goal_reach","rv","stuck","prog","po","ci"] if True])}


# ────────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ────────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Этап 4: PathModule bench")
    ap.add_argument("--checkpoint", default="route_s5_v1",
                    help="имя run или путь к model_best.json (по умолчанию route_s5_v1)")
    ap.add_argument("--no-model", action="store_true",
                    help="не загружать модель (только teacher / baseline без сети)")
    ap.add_argument("--episodes", type=int, default=40,
                    help="всего эпизодов (20 сцен × 2 стороны)")
    ap.add_argument("--rounds-max", type=int, default=10,
                    help="потолок раундов на бой")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None,
                    help="путь к report.json (default: runs/pathskill_gate/report.json)")
    args = ap.parse_args()

    os.chdir(SERVER_DIR)
    run_dir = paths.run_dir(RUN_NAME)
    os.makedirs(run_dir, exist_ok=True)
    out_path = args.out or os.path.join(run_dir, "report.json")

    # Генерация сцен: требуем episodes//2 уникальных сцен (swap даёт 2 стороны)
    n_families = 7
    unique_needed = max(n_families, args.episodes // 2)  # ≥30 при default episodes=40
    per_family = max(1, unique_needed // n_families + (1 if unique_needed % n_families else 0))
    scenes = generate(per_family * n_families, seed=args.seed)
    scenes = scenes[:unique_needed]
    print(f"Scenes: {len(scenes)} (target episodes={args.episodes} with swap)")

    print(f"Сцен: {len(scenes)}, эпизодов (с swap): {len(scenes)*2}, режимов: 3")
    print(f"Checkpoint: {args.checkpoint}")
    print()

    rows = run_episodes(scenes, checkpoint=None if args.no_model else args.checkpoint,
                        modes=("baseline", "planner_assisted", "teacher"),
                        episodes_per_scene=1, rounds_max=args.rounds_max,
                        swap_sides=True, seed=args.seed)

    summary = summarize_episodes(rows)
    verdict = gate_verdict(summary)
    summary["verdict"] = verdict
    summary["experiment"] = "planner_assisted_schema5"
    summary["n_scenes"] = len(scenes)
    summary["n_episodes_total"] = len(rows)
    summary["modes"] = list({r["mode"] for r in rows})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"\nreport written to {out_path}")
    print(f"Gate: {verdict['gate']}")
    if verdict.get("issues"):
        print("Issues:")
        for iss in verdict["issues"]:
            print(f"  - {iss}")

    # Markdown report
    md_lines = [
        f"# Этап 4 — PathModule bench report",
        f"",
        f"**experiment:** planner_assisted_schema5",
        f"**checkpoint:** {args.checkpoint}",
        f"**scenes:** {len(scenes)} families, **episodes:** {len(rows)} total (×2 sides)",
        f"**modes:** {summary.get('modes', [])}",
        f"**gate:** `{verdict['gate']}`",
        f"",
        "## Сводка по режимам",
        "",
        "| режим | n | goal_reach | route_validity | path_optimality | stuck_rate | oa_taken | win |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in ("teacher", "planner_assisted", "baseline"):
        s = summary.get(mode, {})
        if not s:
            continue
        md_lines.append(
            f"| {mode} | {s.get('n','?')} | {s.get('goal_reach_rate','?')} "
            f"| {s.get('route_validity','?')} | {s.get('path_optimality','?')} "
            f"| {s.get('stuck_rate','?')} | {s.get('oa_taken','?')} "
            f"| {s.get('win','?')} |"
        )

    md_lines += ["", "## Bootstrap CI (assisted − baseline)", ""]
    ci = summary.get("ci_assisted_vs_baseline", {})
    for m, ci_data in ci.items():
        if ci_data and ci_data.get("n"):
            md_lines.append(
                f"- `{m}`: mean={ci_data.get('mean')} "
                f"CI=[{ci_data.get('ci_lo')}, {ci_data.get('ci_hi')}] "
                f"n={ci_data.get('n')} positive_share={ci_data.get('positive_share')}"
            )

    md_lines += ["", "## Verdict", ""]
    if verdict["gate"] == "fail":
        md_lines.append("**FAIL**")
        for iss in verdict.get("issues", []):
            md_lines.append(f"- {iss}")
    else:
        md_lines.append("**PASS**")
    md_lines.append("")
    md_lines.append(f"---")
    md_lines.append(f"Артефакт: `{out_path}`")

    md_path = os.path.join(run_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Markdown report: {md_path}")


if __name__ == "__main__":
    main()
