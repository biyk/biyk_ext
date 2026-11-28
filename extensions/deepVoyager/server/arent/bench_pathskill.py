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
from arent.routeteacher import (MoveDecision, RouteTeacher, actions_for_route,
                                route_mode_for, striking_weapon, threat_cells)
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


def _checkpoint_state_dim(path: str) -> Optional[int]:
    """`dims.state` чекпойнта: 501 у старых (без pathMarked), 502 у актуальных."""
    try:
        with open(path, encoding="utf-8") as f:
            dims = (json.load(f).get("dims") or {})
        return int(dims.get("state")) if dims.get("state") else None
    except (OSError, ValueError):
        return None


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
    """Одна сцена -> 1 или 2 payload'а (прямой и обратный по сторонам).

    При смене сторон героем становится бывший ВРАГ, поэтому целью обязан стать
    БЫВШИЙ ГЕРОЙ. Раньше здесь писалось `params["target"]` — после флипа это id
    нового героя, т.е. ровно `src`; эпизод вырождался (optimal_cost=0, goal_reach
    на старте) и половина выборки ничего не мерила.
    """
    out: List[Tuple[str, Dict[str, Any], Dict]] = []
    for name, raw, params in scenes:
        payload = arena.build_payload(raw, name)
        out.append((name, payload, params))
        if swap_sides:
            swapped = _flip_dispositions(payload)
            new_target = payload.get("src")          # бывший герой = враг нового героя
            # BattleContext.from_payload() читает `token`, а не `target`: без этой
            # строки симулятор видел целью самого нового героя (старый E1).
            swapped["token"] = new_target
            swapped["target"] = new_target
            out.append((f"{name}_swapped", swapped,
                        {**params, "side": "swapped", "target": new_target}))
    return out



# ────────────────────────────────────────────────────────────────────────────────
# Базовый ход модели (baseline / planner_assisted)
# ────────────────────────────────────────────────────────────────────────────────

def _strip_pathmark(state_vec):
    """Убрать pathMarked (индекс 24 me-блока) из state=502 -> state=501."""
    return state_vec[:PATHMARKED_ME_INDEX] + state_vec[PATHMARKED_ME_INDEX + 1:]


def _adapt_state_dim(sample: Dict[str, Any], model) -> bool:
    """Привести `sample["state"]` к размеру, который ждёт конкретный чекпойнт.

    encode_v5 всегда даёт 502 (с pathMarked), но старые чекпойнты (`route_s5_v1`)
    обучены на 501. Размер берётся из `dims.state` самого чекпойнта (`model.state_dim`),
    а не угадывается: раньше pathMarked вырезался безусловно и ломал v4 (state=502).
    """
    want = getattr(model, "state_dim", None)
    if not want:
        return False
    got = len(sample["state"])
    if got == int(want):
        return False
    if got == int(want) + 1:
        sample["state"] = _strip_pathmark(sample["state"])
        return True
    raise ValueError(f"чекпойнт ждёт state={want}, наблюдение даёт {got}")


def _model_label(state: Simulation, model) -> Tuple[Dict[str, Any], Any, BattleContext,
                                                    Dict[str, Any]]:
    """Один шаг модели по фактическому контракту `joint.decode_v5`.

    Возвращает sample, slots, ctx и результат декодера. Никаких ручных argmax'ов:
    `decode_v5` сам применяет маску A(s) и возвращает `label` (plan/target/weapon/maneuver).
    """
    from arent import observe, encode_v5, joint, slots_v3, spec5
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    entry = next((n for n in (ctx.raw or {}).get("npcs") or []
                  if n.get("id") == ctx.src_id), None) or {}
    slots.maneuvers = list(entry.get("maneuvers") or [])
    sample = encode_v5.observation(ctx, obs, slots)
    stripped = _adapt_state_dim(sample, model)
    dec = joint.decode_v5(model, sample, slots, ctx, schema=spec5.SCHEMA)
    if not dec or "label" not in dec:
        raise RuntimeError("decode_v5 вернул пустой label: маска A(s) не содержит плана")
    dec["_stripped_pathmark"] = stripped
    return sample, slots, ctx, dec


def _model_step_baseline(state: Simulation, model) -> Tuple[List[Any], Dict[str, Any]]:
    """Ход модели в режиме baseline: joint-decode, без PathModule/RouteTeacher."""
    if model is None:
        ctx = state.context_for(state.hero_id)
        return _fallback_actions(ctx, state), {"joint_prob": 0.0, "model": 0}
    from arent import slots_v3
    _sample, slots, _ctx, dec = _model_label(state, model)
    actions = slots_v3.decode_v5(slots, dec["label"])
    return list(actions), {"joint_prob": dec.get("joint_prob", 0.0), "model": 1,
                           "stripped_pathmark": dec.get("_stripped_pathmark", False)}


# ────────────────────────────────────────────────────────────────────────────────
# Маршрут-корректировка движения (planner_assisted)
# ────────────────────────────────────────────────────────────────────────────────

def _maneuver_item_id(ctx: BattleContext, kind: str) -> Optional[str]:
    for mi in ctx.maneuver_items:
        if mi.get("kind") == kind:
            return mi.get("id")
    return None


def _pick_weapon(ctx: BattleContext, target_id: str,
                 from_cell: Cell) -> Optional[Any]:
    """Совместимость Этапа 4: реализация переехала в `routeteacher.striking_weapon`."""
    return striking_weapon(ctx, target_id, from_cell)


def _build_route_actions(ctx: BattleContext, state: Simulation,
                          route_result, move_decision: MoveDecision,
                          action_budget: Dict[str, int],
                          target_id: Optional[str] = None,
                          weapon_item_id: Optional[str] = None,
                          ) -> List[Any]:
    """Совместимость Этапа 4: реализация переехала в `routeteacher.actions_for_route`.

    `state`, `route_result` и `action_budget` остаются в подписи ради существующих тестов:
    решение RouteTeacher уже несёт dirs/maneuver/can_attack_main, а `ctx` — оружие и цели.
    """
    return actions_for_route(ctx, move_decision, target_id=target_id,
                             weapon_item_id=weapon_item_id)


def _fallback_actions(ctx: BattleContext, state: Simulation,
                      target_id: Optional[str] = None,
                      mode: Optional[str] = None) -> List[Any]:
    """Fallback: один легальный шаг к цели + атака, если из новой клетки достаётся.

    Явная `target_id` — это уже выбранная стратегическая цель, а не «подсказка»:
    при её отсутствии среди живых врагов fallback НЕ подменяет её ближайшим.
    `mode` (schema 6) только помечает действия: выбор оружия остаётся прежним.
    """
    from planner.explore import best_strike
    from planner.points import tuning
    t = tuning()

    def _mark_mode(acts: List[Any]) -> List[Any]:
        if mode:
            for action in acts:
                action.conf["mode"] = mode
        return acts

    enemies = [e for e in ctx.hostile_targets() if e.is_alive]
    if not enemies:
        return []
    if target_id:
        declared = [e for e in enemies if str(e.id) == str(target_id)]
        if not declared:
            return []
        enemies = declared

    pf = state.pf
    occupied = frozenset(state._others(state.hero_id).values())
    steps = list(legal_steps(pf, *state.hero.cell, state.hero_id, state.hero.cell,
                             occupied=occupied))
    if not steps:
        # Двигаться некуда — пробуем ударить с текущей клетки.
        strike = best_strike(ctx, state.hero.cell, enemies, t)
        return _mark_mode([target_action(strike[0].id), use_action(strike[1].id)]) \
            if strike else []
    # Шаг к единственной цели: явной стратегической или (если её нет) ближайшему врагу.
    best_step = min(steps, key=lambda sd: cell_distance(sd[1], ctx.cell_of(enemies[0])))
    actions: List[Any] = [move_action(best_step[0])]
    strike = best_strike(ctx, best_step[1], enemies, t)
    if strike:
        actions = [target_action(strike[0].id), move_action(best_step[0]),
                   use_action(strike[1].id)]
    return _mark_mode(actions)


def _default_target(state: Simulation, ctx: BattleContext) -> Optional[str]:
    """Живая враждебная цель: явная цель эпизода, иначе ближайший враг."""
    explicit = state._target_id
    if explicit and explicit in state.units and state.units[explicit].is_alive:
        return explicit
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return None
    return min(enemies, key=lambda e: cell_distance(ctx.cell_of(e), ctx.src_cell)).id


def _route_mode_for(ctx: BattleContext, weapon_item_id: Optional[str],
                    target_id: Optional[str]) -> str:
    """Совместимость Этапа 4: реализация переехала в `routeteacher.route_mode_for`."""
    return route_mode_for(ctx, weapon_item_id, target_id)


def _run_route_turn(state: Simulation, ctx: BattleContext, target_id: str,
                    weapon_item_id: Optional[str]) -> Tuple[Simulation, float, Dict]:
    """Общий ход «PathModule -> RouteTeacher -> действия» (assisted и teacher)."""
    mode = _route_mode_for(ctx, weapon_item_id, target_id)
    route = PathModule(ctx).route(target_id, float(ctx.speed_steps), mode)
    remaining = {"action": 1, "bonus": 1}
    enemy_reactions = {uid: bool(u.reaction) for uid, u in state.units.items()
                       if u.is_alive and u.hostile_to_hero}
    decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps), remaining,
                                    enemy_reactions)
    if decision.dirs or decision.maneuver != "none":
        actions = _build_route_actions(ctx, state, route, decision, remaining,
                                       target_id=target_id,
                                       weapon_item_id=weapon_item_id)
    else:
        actions = _fallback_actions(ctx, state, target_id=target_id)
    new_state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
    value = state.round_value(actions)
    return new_state, value, {
        "actions": list(actions),
        "route_status": route.status.name,
        "route_mode": mode,
        "dest_cell": list(decision.dest_cell),
        "dirs": list(decision.dirs),
        "maneuver": decision.maneuver,
        "used_pathmodule": 1,
        "used_routeteacher": 1,
        "oa_count": _count_oa(state, new_state, state.hero_id),
    }


def _hero_turn_planner_assisted(state: Simulation, model) -> Tuple[Simulation, float, Dict]:
    """Герой ходит: модель выбирает target+weapon, PathModule+RouteTeacher ведут движение."""
    if model is None:
        return _hero_turn_teacher(state)
    ctx = state.context_for(state.hero_id)
    actions_raw, extra = _model_step_baseline(state, model)

    target_id = next((a.conf.get("id") for a in actions_raw if a.action == ACTION_TARGET), None)
    weapon_item_id = next((a.conf.get("itemId") for a in actions_raw
                           if a.action == ACTION_USE), None)
    hostiles = {t.id for t in ctx.hostile_targets() if t.is_alive}
    if target_id not in hostiles:
        target_id = _default_target(state, ctx)
    if target_id is None:
        # Врагов нет — модели/маршруту делать нечего, ход пустой.
        return state, 0.0, {"actions": [], "route_status": "NO_ENEMIES",
                            "used_pathmodule": 0, "used_routeteacher": 0,
                            "oa_count": 0, "extra": extra}
    if weapon_item_id and ctx.action(weapon_item_id) is None:
        weapon_item_id = None

    new_state, value, info = _run_route_turn(state, ctx, target_id, weapon_item_id)
    info["extra"] = extra
    info["target_id"] = target_id
    info["model_weapon"] = weapon_item_id
    return new_state, value, info


def maze_cost(pf, start: Cell, goal_cells: Set[Cell]) -> float:
    """Кратчайшая стоимость маршрута по сетке ДЛЯ СТЕН (NPC не препятствия).

    Контракт совпадает с `planner.explore.legal_steps` (симулятор):
      * границы сетки и клетки, занятые стенами, непроходимы;
      * диагональ требует проходимости обеих ортогональных клеток (правило углов 5e);
      * ЛЮБОЙ шаг (в т.ч. ортогональный) требует, чтобы отрезок центров не пересёк
        move-стену — иначе стена ровно по границе клеток не блокировала бы проход
        (она не попадает внутрь прямоугольника ни одной из них).
    Каждый шаг стоит 1 (база 5e). `pf` обязан быть построен без NPC (`npcs=[]`),
    иначе занятые клетки начнут влиять на «статичную» связность поля.
    """
    import heapq

    if start in goal_cells:
        return 0.0
    dist: Dict[Cell, float] = {start: 0.0}
    heap: List[Tuple[float, int, Cell]] = [(0.0, 0, start)]
    counter = 0
    while heap:
        d, _, (cr, cc) = heapq.heappop(heap)
        if (cr, cc) in goal_cells:
            return d
        for dr, dc in pf.dirs:
            nr, nc = cr + dr, cc + dc
            if not pf._cell_valid(nr, nc, skip_npcs=True):
                continue
            if dr and dc and not (pf._cell_valid(cr, nc, skip_npcs=True)
                                  and pf._cell_valid(nr, cc, skip_npcs=True)):
                continue
            if not pf._edge_clear(cr, cc, nr, nc):
                continue
            nd = d + 1.0
            if nd < dist.get((nr, nc), float('inf')) - 1e-9:
                dist[(nr, nc)] = nd
                counter += 1
                heapq.heappush(heap, (nd, counter, (nr, nc)))
    return float('inf')


def walls_only_finder(ctx: BattleContext):
    """SimplePathfinder по стенам сцены без NPC: статичная связность поля."""
    from libs.quin import SimplePathfinder
    raw = dict(ctx.raw)
    raw["npcs"] = []
    return SimplePathfinder(raw)


def _bfs_shortest_maze_cost(ctx: BattleContext,
                            start: Cell,
                            goal_cells: Set[Cell],
                            ) -> float:
    """BFS-стоимость кратчайшего маршрута до ближайшей goal-клетки (только стены)."""
    return maze_cost(walls_only_finder(ctx), start, goal_cells)


def illegal_move_steps(state: Simulation, actions: List[Any]) -> List[Dict[str, Any]]:
    """Шаги MOVE, которые симулятор исполнил бы сквозь стену/занятую клетку.

    Проверка идёт по правилам `planner.explore.legal_steps` (границы, стены, правило
    углов, пересечение ребра) от ТЕКУЩЕЙ клетки на каждом шаге. Собственный
    прямоугольник героя игнорируется: `state.pf` собран на начало хода, и после
    первого шага он уже устарел — иначе собственный «след» блокировал бы движение.
    Пустой список = маршрут легален.
    """
    from planner.geometry import DIR_VECTORS
    from planner.geometry import apply_moves

    hero_id = state.hero_id
    pf = state.pf
    cell = state.hero.cell
    occupied = frozenset(state._others(hero_id).values())
    bad: List[Dict[str, Any]] = []
    for idx, a in enumerate(actions):
        if a.action != ACTION_MOVE:
            continue
        d = a.conf.get("direction")
        if d not in DIR_VECTORS:
            continue
        dr, dc = DIR_VECTORS[d]
        nr, nc = cell[0] + dr, cell[1] + dc
        legal = True
        if not (0 <= nr < pf.rows and 0 <= nc < pf.cols) or (nr, nc) in occupied:
            legal = False
        elif dr and dc and not (pf._cell_valid(cell[0], nc, skip_npcs=True)
                               and pf._cell_valid(nr, cell[1], skip_npcs=True)):
            legal = False
        elif not pf._cell_valid(nr, nc, ignore_npc_id=hero_id):
            legal = False
        elif not pf._edge_valid(cell[0], cell[1], nr, nc, (hero_id,)):
            legal = False
        if not legal:
            bad.append({"step": idx, "from": list(cell), "direction": d,
                        "to": [nr, nc]})
        cell = apply_moves(cell, [d])
    return bad



def strike_cells(ctx: BattleContext, target_id: str) -> Set[Cell]:
    """Все клетки, из которых герой достаёт цель ХОТЯ БЫ одним оружием (LOS + reach).

    Это ЕДИНОЕ определение «допустимой позиции атаки»: его используют и метрика
    `goal_reach`, и `first_reach_efficiency` (как множество целей maze_cost), и
    проверка «можно ли бить из dest_cell». Раньше здесь была только 8-соседняя
    близость, из-за чего дальней стрельбой «достижением» считался только шаг вплотную
    к цели, а удар сквозь стену — нет.
    """
    from planner.los import sight_segments, striking_distance
    token = ctx.token(target_id)
    if token is None or not token.is_alive:
        return set()
    target_cell = ctx.cell_of(token)
    segments = sight_segments(ctx)
    reach = [float(max(w.sure_cells, w.doubt_cells)) for w in ctx.weapons]
    if not reach:
        return set()
    out: Set[Cell] = set()
    for r in range(ctx.scene.rows):
        for c in range(ctx.scene.cols):
            for rc in reach:
                if striking_distance(ctx, (r, c), target_cell, rc, segments):
                    out.add((r, c))
                    break
    return out


def _is_in_strike_range(sim: Simulation, target_id: str) -> bool:
    """Герой может достать цель из своей текущей клетки (LOS + reach любого оружия)."""
    if target_id not in sim.units or not sim.units[target_id].is_alive:
        return False
    return sim.hero.cell in strike_cells(sim.context_for(sim.hero_id), target_id)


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
    """Полностью алгоритмический ход: цель -> PathModule -> RouteTeacher -> удар."""
    ctx = state.context_for(state.hero_id)
    target_id = _default_target(state, ctx)
    if target_id is None:
        return state, 0.0, {"actions": [], "route_status": "NO_ENEMIES",
                            "used_pathmodule": 0, "used_routeteacher": 0, "oa_count": 0}
    weapon = _pick_weapon(ctx, target_id, ctx.src_cell)
    new_state, value, info = _run_route_turn(state, ctx, target_id,
                                             weapon.id if weapon else None)
    info["target_id"] = target_id
    return new_state, value, info


# ────────────────────────────────────────────────────────────────────────────────
# Вражеские ходы (foes_act — тот же жадный ответ)
# ────────────────────────────────────────────────────────────────────────────────

def _apply_foes(state: Simulation) -> Tuple[Simulation, float]:
    """Ответ врагов за раунд: один жадный ход каждый."""
    return state.foes_act()


def is_oscillation(prev_cell: Cell, new_cell: Cell, history: List[Cell],
                   moved: float) -> bool:
    """Настоящий возврат A→B→A, а не стояние A→A→A (§10.1).

    `history` — клетки концов предыдущих ходов, включая `prev_cell` как последнюю.
    Возврат считается только при фактическом смещении и в другую previous cell.
    """
    if moved <= 0.5 or prev_cell == new_cell:
        return False
    return (len(history) >= 2 and new_cell == history[-2]
            and prev_cell != history[-2])


def chosen_route_context(state: Simulation, ctx: BattleContext,
                         actions: List[Any], sim_target: Optional[str],
                         from_cell: Optional[Cell] = None) -> Dict[str, Any]:
    """Цель/оружие/режим и допустимые клетки, по которым считается эталон маршрута.

    Эталон и фактический путь обязаны измеряться для ОДНОЙ и той же тройки:
    target из `target`-действия, weapon из `use`-действия, mode из
    `route_mode_for()`. goal_cells берутся из того же `PathModule.goal_cells()`,
    который строил фактический маршрут; PathModule при этом не меняется.
    `from_cell` позволяет считать эталон от старта эпизода, а не от начала текущего хода.
    """
    aimed = sim_target
    for a in reversed(actions or []):
        if a.action == ACTION_TARGET:
            aimed = a.conf.get("id") or aimed
            break
    weapon_id = None
    for a in reversed(actions or []):
        if a.action != ACTION_USE:
            continue
        iid = a.conf.get("itemId")
        if iid and not (hasattr(ctx, "is_maneuver") and ctx.is_maneuver(iid)):
            weapon_id = iid
            break
    if not aimed or aimed not in state.units or not state.units[aimed].is_alive:
        aimed = sim_target
    mode = _route_mode_for(ctx, weapon_id, aimed)
    goal_cells: List[Cell] = []
    if aimed:
        goal_cells = list(PathModule(ctx).goal_cells(aimed, mode))
    origin = ctx.src_cell if from_cell is None else from_cell
    if goal_cells:
        cost = maze_cost(walls_only_finder(ctx), origin, set(goal_cells))
        reachable = bool(math.isfinite(cost))
        cost = float(cost) if reachable else 0.0
    else:
        cost, reachable = 0.0, False
    return {
        "target": aimed,
        "weapon": weapon_id,
        "mode": mode,
        "goal_cells": goal_cells,
        "optimal_cost": cost,
        "optimal_reachable": reachable,
    }


# ────────────────────────────────────────────────────────────────────────────────
# Трекер метрик §10.1
# ────────────────────────────────────────────────────────────────────────────────

@dataclass
class MetricTracker:
    """Накопление метрик за эпизод. Формулы и знаменатели — в `_compute_metrics`."""
    steps: int = 0                  # ходов героя (не раундов)
    move_steps: int = 0             # исполненных MOVE-шагов
    illegal_moves: int = 0          # из них нарушивших правила движения
    zero_move_turns: int = 0        # ходов без смещения (≤0.5 клетки) — standing
    standing_in_strike_turns: int = 0  #из них: стоял в позиции удара и атаковал
    stuck_turns: int = 0            # §10.1: 2-й и последующие подряд no-progress
    _consecutive_no_progress: int = 0  # состояние цепочки, не метрика отчёта
    oscillation_turns: int = 0      # ходов с возвратом A→B→A (не путать со standing)
    mismatch_turns: int = 0         # ходов, где агент выбрал не sim_target
    sim_target: Optional[str] = None
    path_target: Optional[str] = None
    oa_taken: int = 0               # полученных атак по возможности
    threat_turns: int = 0           # ходов, начатых в клетке угрозы
    goal_reached: bool = False      # побывал в допустимой позиции атаки
    target_defeated: bool = False   # цель уничтожена
    win: bool = False               # уничтожены все враги
    travel_distance: float = 0.0    # суммарный путь героя
    distance_to_first_reach: float = 0.0   # путь до ПЕРВОГО достижения позиции
    first_reach_step: Optional[int] = None
    optimal_cost: float = 0.0       # maze_cost до ближайшей позиции атаки
    optimal_reachable: bool = True
    used_pathmodule: int = 0
    used_routeteacher: int = 0
    route_statuses: List[str] = field(default_factory=list)

    def record_turn(self, moved: float, *, in_threat: bool = False, oa: int = 0,
                    illegal: int = 0, move_steps: int = 0, oscillated: bool = False,
                    in_strike: bool = False, attacked: bool = False,
                    damage_dealt: float = 0.0) -> None:
        """Один исполненный ход героя; все три метрики делятся на `steps`.

        `in_strike` — старт хода в позиции удара по выбранной цели;
        `attacked` — исполнено действие USE (не манёвр);
        `damage_dealt` — суммарное снятие HP врагов за ход героя.
        """
        self.steps += 1
        self.move_steps += move_steps
        self.illegal_moves += illegal
        no_progress = moved <= 0.5
        if no_progress:
            self.zero_move_turns += 1
            if in_strike and attacked:
                self.standing_in_strike_turns += 1
        # §10.1: stuck — второй и последующий подряд ход без прогресса (≤0.5 клетки).
        # ALREADY_IN_GOAL с успешной атакой (урон > 0) не считается застреванием
        # и разрывает цепочку: герой делает полезное дело, оставаясь на месте.
        if no_progress and not (in_strike and damage_dealt > 0.0):
            self._consecutive_no_progress += 1
            if self._consecutive_no_progress >= 2:
                self.stuck_turns += 1
        else:
            self._consecutive_no_progress = 0
        if oscillated:
            self.oscillation_turns += 1
        if in_threat:
            self.threat_turns += 1
        self.oa_taken += oa
        self.travel_distance += moved
        if self.first_reach_step is None:
            self.distance_to_first_reach += moved

    def mark_goal_reached(self, step: int) -> None:
        if self.goal_reached:
            return
        self.goal_reached = True
        self.first_reach_step = step


def _compute_metrics(tracker: MetricTracker, scene_params: Dict) -> Dict[str, Any]:
    """Метрики эпизода. У каждой — формула, знаменатель и направление улучшения.

    goal_reach             : 1, если герой хотя бы раз оказался в клетке, откуда
                             достаёт выбранную политикой цель ЛЮБЫМ оружием (LOS+reach); до первого хода — sim_target. ↑ лучше.
    target_defeated        : 1, если hp цели ≤ 0 к концу эпизода. ↑ лучше.
    route_validity         : 1 − illegal_moves / move_steps; знаменатель — исполненные
                             MOVE-шаги, при 0 шагах = 1.0 (нарушать нечего). ↑ лучше.
    first_reach_efficiency : optimal_cost / distance_to_first_reach (зажато [0,1]);
                             optimal_cost — maze_cost (стены, без NPC) от старта до
                             ближайшей клетки удара, distance — фактический путь героя
                             до первого достижения. Если цель не достигнута — 0.0.
                             Знаменатель > 0 по построению при достижении. ↑ лучше.
    total_travel_distance  : Σ клеточных дистанций между концами ходов героя. ↓ лучше
                             (при прочих равных).
    standing_rate          : zero_move_turns / steps; «стояние» = ход, сдвинувший
                              героя не более чем на 0.5 клетки. ↓ лучше.
    standing_in_strike_rate: standing_in_strike_turns / steps; стоял в позиции удара
                              (LOS + reach) и исполнил USE. ↓ лучше (диагностика).
    stuck_rate             : stuck_turns / steps; stuck_turns — 2-й и последующие
                              подряд ходы без прогресса (≤0.5 клетки), строго §10.1.
                              ALREADY_IN_GOAL + успешный урон цепочку разрывает и в
                              числитель не входит, но остаётся в знаменателе (steps).
                             Знаменатель всех трёх — ВСЕ исполненные ходы героя. ↓ лучше.
    oscillation_rate       : oscillation_turns / steps; «осцилляция» = ход с реальным
                              смещением, вернувший
                             героя в клетку двухходовой давности (A→B→A).
                             Знаменатель — все ходы героя. ↓ лучше.
    oscillation_episodes   : 1, если в эпизоде был хотя бы один такой ход. ↓ лучше.
    target_mismatch        : доля ходов, где выбранная политикой цель отличалась от
                              sim_target. Диагностика согласования цели, не вина
                              PathModule. ↑/↓ нейтрально.
    oa_taken               : полученные OA / steps (в среднем за ход героя). ↓ лучше.
    used_pathmodule_rate   : доля ходов, где реально вызывался PathModule. Диагностика
                             «измеряем ли заявленный режим» (у baseline обязана быть 0).
    used_routeteacher_rate : то же для RouteTeacher.
    """
    steps = max(0, tracker.steps)
    denom = max(1, steps)
    if tracker.move_steps > 0:
        route_validity = 1.0 - tracker.illegal_moves / tracker.move_steps
    else:
        route_validity = 1.0
    route_validity = max(0.0, min(1.0, route_validity))

    if not tracker.goal_reached:
        first_reach_eff = 0.0
    elif not tracker.optimal_reachable:
        # maze_cost не нашёл маршрута — эталон неизвестен, эффективность = 0
        first_reach_eff = 0.0
    elif tracker.distance_to_first_reach <= 1e-9:
        first_reach_eff = 1.0          # старт уже в позиции удара
    else:
        first_reach_eff = tracker.optimal_cost / tracker.distance_to_first_reach
        first_reach_eff = max(0.0, min(1.0, first_reach_eff))

    return {
        "goal_reach": int(tracker.goal_reached),
        "target_defeated": int(tracker.target_defeated),
        "route_validity": round(route_validity, 4),
        "first_reach_efficiency": round(first_reach_eff, 4),
        "total_travel_distance": round(tracker.travel_distance, 4),
        # Три независимых показателя с ОДНИМ знаменателем — все ходы героя.
        "stuck_rate": round(tracker.stuck_turns / denom, 4),
        "standing_rate": round(tracker.zero_move_turns / denom, 4),
        "standing_in_strike_rate": round(tracker.standing_in_strike_turns / denom, 4),
        "stuck_turns": tracker.stuck_turns,
        "standing_turns": tracker.zero_move_turns,
        "standing_in_strike_turns": tracker.standing_in_strike_turns,
        "oscillation_rate": round(tracker.oscillation_turns / denom, 4),
        "oscillation_episodes": int(tracker.oscillation_turns > 0),
        "target_mismatch": round(tracker.mismatch_turns / denom, 4),
        "target_mismatch_turns": tracker.mismatch_turns,
        "oa_taken": round(tracker.oa_taken / denom, 4),
        "threat_fraction": round(tracker.threat_turns / denom, 4),
        "used_pathmodule_rate": round(tracker.used_pathmodule / denom, 4),
        "used_routeteacher_rate": round(tracker.used_routeteacher / denom, 4),
        "illegal_moves": tracker.illegal_moves,
        "move_steps": tracker.move_steps,
        "win": int(tracker.win),
        "total_steps": steps,
        "optimal_cost": round(tracker.optimal_cost, 4),
        "optimal_reachable": int(tracker.optimal_reachable),
        "route_status": (tracker.route_statuses[-1] if tracker.route_statuses else ""),
    }


# ────────────────────────────────────────────────────────────────────────────────
# Один эпизод боя — единственный цикл для всех режимов
# ────────────────────────────────────────────────────────────────────────────────

def _run_episode_custom(payload: Dict[str, Any], scene_params: Dict,
                        hero_turn, mode: str = "custom",
                        rounds_max: int = 10, env_seed: int = 7) -> Dict[str, Any]:
    """Прогнать бой, вызывая `hero_turn(state) -> (new_state, value, info)`.

    Проверка достижения цели, учёт легальности, застреваний, осцилляций и OA живёт
    ТОЛЬКО здесь: и baseline, и assisted, и teacher идут через этот цикл, поэтому
    «одинаковая проверка цели в двух оценщиках» больше не может разъехаться.
    `info["actions"]` — фактически исполненные действия (нужны для route_validity).
    """
    state = Simulation.of(BattleContext.from_payload(payload), env_seed=env_seed)
    tracker = MetricTracker()
    hero_id = state.hero_id
    base_ctx = state.context_for(hero_id)
    target_id = state._target_id
    if target_id not in state.units or not state.units[target_id].is_alive:
        target_id = _default_target(state, base_ctx)
    tracker.sim_target = target_id
    tracker.path_target = target_id

    # Эталон до первого хода: тот же контракт, что и у маршрута (goal_cells PathModule).
    # Все длины считаются от старта эпизода, чтобы actual и reference не разъезжались.
    start_cell: Cell = state.hero.cell
    initial = chosen_route_context(state, base_ctx, [], target_id, from_cell=start_cell)
    tracker.optimal_cost = float(initial["optimal_cost"])
    tracker.optimal_reachable = bool(initial["optimal_reachable"])
    reference: Dict[str, Any] = initial

    def _enemies_alive() -> bool:
        return any(u.is_alive and u.hostile_to_hero for u in state.units.values())

    def _target_alive() -> bool:
        return bool(target_id) and target_id in state.units and state.units[target_id].is_alive

    def _set_reference(chosen: Dict[str, Any]) -> None:
        """Эталон считается по цели/оружию/режиму/клеткам выбранного маршрута."""
        nonlocal reference
        reference = chosen
        tracker.optimal_cost = float(chosen["optimal_cost"])
        tracker.optimal_reachable = bool(chosen["optimal_reachable"])
        tracker.path_target = chosen["target"]

    cell_history: List[Cell] = [state.hero.cell]

    for _rnd in range(rounds_max):
        if not state.hero.is_alive:
            break
        if not _enemies_alive():
            tracker.win = True
            tracker.target_defeated = not _target_alive() or tracker.target_defeated
            break

        # Граница нового хода актёра: action/bonus/reaction возвращаются к 1, как в evaluate.py.
        # Не делаем reset на каждом шаге: внутри хода действие остаётся потраченным.
        state = state.reset_actor_turn(hero_id)
        prev_cell = state.hero.cell
        turn_ctx = state.context_for(hero_id)
        new_state, _value, info = hero_turn(state)
        actions = list(info.get("actions") or [])

        chosen = chosen_route_context(state, turn_ctx, actions, target_id,
                                      from_cell=start_cell)
        if chosen["target"] and target_id and chosen["target"] != target_id:
            tracker.mismatch_turns += 1
        tracker.path_target = chosen["target"] or target_id
        if tracker.steps == 0:
            _set_reference(chosen)
            # Старт уже в позиции удара по выбранной цели: путь к цели = 0.
            if chosen["target"] and _is_in_strike_range(state, chosen["target"]):
                tracker.mark_goal_reached(0)
        elif chosen["target"] != reference.get("target"):
            _set_reference(chosen)

        illegal = illegal_move_steps(state, actions)
        move_steps = sum(1 for a in actions if a.action == ACTION_MOVE)
        moved = float(cell_distance(prev_cell, new_state.hero.cell))
        oscillated = is_oscillation(prev_cell, new_state.hero.cell, cell_history, moved)

        # Контекст трёх метрик standing/stuck берётся из Начала хода: «остаётся в
        # позиции атаки» = уже стоял там до своих действий (ALREADY_IN_GOAL).
        strike_target = chosen["target"] or target_id
        in_strike = bool(strike_target and _is_in_strike_range(state, strike_target))
        attacked = any(
            a.action == ACTION_USE
            and not (hasattr(turn_ctx, "is_maneuver")
                     and turn_ctx.is_maneuver(a.conf.get("itemId", "")))
            for a in actions)
        # Урон по врагам до ответной реакции: снятие HP за сам ход героя.
        damage_dealt = sum(
            max(0.0, u.hp - new_state.units[uid].hp)
            for uid, u in state.units.items()
            if uid != hero_id and uid in new_state.units)

        tracker.record_turn(moved, in_threat=prev_cell in threat_cells(turn_ctx),
                            oa=int(info.get("oa_count", 0)), illegal=len(illegal),
                            move_steps=move_steps, oscillated=oscillated,
                            in_strike=in_strike, attacked=attacked,
                            damage_dealt=damage_dealt)
        tracker.used_pathmodule += int(info.get("used_pathmodule", 0))
        tracker.used_routeteacher += int(info.get("used_routeteacher", 0))
        if info.get("route_status"):
            tracker.route_statuses.append(str(info["route_status"]))

        cell_history.append(new_state.hero.cell)
        state = new_state

        # Цель достижения — та же, по которой считается эталон (выбранная политикой).
        # Расхождение с sim_target отдельно логируется в `target_mismatch`.
        reached_target = chosen["target"] or target_id
        reached_this_turn = bool(reached_target and not tracker.goal_reached
                                 and _is_in_strike_range(state, reached_target))
        if reached_this_turn:
            tracker.mark_goal_reached(tracker.steps)
        if not _target_alive():
            tracker.target_defeated = True

        state, _penalty = _apply_foes(state)
        if not _target_alive():
            tracker.target_defeated = True
        if not state.hero.is_alive:
            break
        if not _enemies_alive():
            tracker.win = True
            break

    metrics = _compute_metrics(tracker, scene_params)
    metrics.update({
        "scene": scene_params.get("group_id", ""),
        "family": scene_params.get("family", ""),
        "expect": scene_params.get("expect", ""),
        "rounds_played": tracker.steps,
        "hero_dead": int(not state.hero.is_alive),
        "foes_left": len(state.foes),
        "target_id": target_id or "",
        "sim_target": tracker.sim_target or "",
        "path_target": tracker.path_target or "",
        "reference_target": reference.get("target") or "",
        "reference_weapon": reference.get("weapon") or "",
        "reference_mode": reference.get("mode") or "",
        "reference_goal_cells": len(reference.get("goal_cells") or []),
        "mode": mode,
    })
    return metrics


def _turn_for(mode: str, model):
    """Режим -> функция хода героя (единственное место выбора стратегии)."""
    if mode == "baseline":
        return lambda s: _hero_turn_baseline(s, model)
    if mode == "planner_assisted":
        return lambda s: _hero_turn_planner_assisted(s, model)
    if mode == "teacher":
        return lambda s: _hero_turn_teacher(s)
    raise ValueError(f"unknown mode={mode!r}")


def _run_episode(payload: Dict[str, Any], scene_params: Dict,
                 mode: str, model=None, rounds_max: int = 10,
                 env_seed: int = 7) -> Dict[str, Any]:
    """Прогнать один бой в заданном режиме (тонкая обёртка над _run_episode_custom)."""
    return _run_episode_custom(payload, scene_params, _turn_for(mode, model), mode=mode,
                               rounds_max=rounds_max, env_seed=env_seed)


def _hero_turn_baseline(state: Simulation, model) -> Tuple[Simulation, float, Dict]:
    """Ход baseline: joint-decode модели, без PathModule и RouteTeacher."""
    actions, extra = _model_step_baseline(state, model)
    new_state = state.apply_actor_seq(state.hero_id, list(actions), reactions=True)
    value = state.round_value(list(actions))
    return new_state, value, {
        "actions": list(actions),
        "oa_count": _count_oa(state, new_state, state.hero_id),
        "used_pathmodule": 0,
        "used_routeteacher": 0,
        "model": extra.get("model", 0),
    }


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
            model.state_dim = _checkpoint_state_dim(ckpt)
            say(f"загружена модель {ckpt} (state={model.state_dim})")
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
                say(f"  {mode}: reach={met['goal_reach']} eff={met['first_reach_efficiency']} "
                    f"valid={met['route_validity']} stuck={met['stuck_rate']} "
                    f"osc={met['oscillation_rate']} oa={met['oa_taken']} "
                    f"win={met['win']} pm={met['used_pathmodule_rate']}")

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
        mode = r.get("mode") or "?"
        by_mode.setdefault(mode, []).append(r)

    summary: Dict[str, Any] = {}
    # Новые контрактные метрики §10.1 с формулами в _compute_metrics.
    contract_keys = ["goal_reach", "target_defeated", "route_validity",
                     "first_reach_efficiency", "stuck_rate", "oscillation_rate",
                     "oa_taken", "win", "used_pathmodule_rate", "used_routeteacher_rate"]
    rate_keys = {"goal_reach", "target_defeated", "win"}

    def _rate(mrows, key):
        n = len(mrows)
        if n == 0:
            return 0.0
        return round(sum(1 for r in mrows if r.get(key)) / n, 4)

    for mode, mrows in by_mode.items():
        n = len(mrows)
        avg: Dict[str, float] = {}
        for k in contract_keys:
            vs = [float(r[k]) for r in mrows if r.get(k) is not None]
            avg[k] = round(mean(vs), 4) if vs else 0.0
        for rk in rate_keys:
            avg[f"{rk}_rate"] = _rate(mrows, rk)
        # Цикличность эпизодов — отдельная доля; считаем как долю с ≥1 oscillation_turn
        avg["oscillation_episodes_rate"] = _rate(mrows, "oscillation_episodes")
        # diagnostic rates default to 0 when absent (e.g. synthetic rows in tests)
        for dk in ("used_pathmodule_rate", "used_routeteacher_rate"):
            avg.setdefault(dk, 0.0)
        avg["n"] = n
        summary[mode] = avg

    # Bootstrap CI для planner_assisted vs baseline по ключевым метрикам.
    b_rows = by_mode.get("baseline", [])
    p_rows = by_mode.get("planner_assisted", [])
    paired = align(p_rows, b_rows, key="scene")   # assisted first, baseline second
    ci_metrics = ["goal_reach", "first_reach_efficiency",
                  "stuck_rate", "oa_taken", "oscillation_rate"]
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
    """Проверка DoD Этапа 4 по новым метрикам контракта §10.1."""
    issues: List[str] = []
    t = summary.get("teacher", {})
    p = summary.get("planner_assisted", {})
    b = summary.get("baseline", {})

    total_teacher = t.get("n", 0)
    if total_teacher < min_episodes:
        issues.append(f"teacher n={total_teacher} < min_episodes={min_episodes}")

    # teacher: 100% goal_reach и 100% validity маршрута
    teacher_gr = t.get("goal_reach_rate", 0.0)
    if teacher_gr < 1.0:
        issues.append(f"teacher goal_reach={teacher_gr} < 1.0")
    teacher_rv = t.get("route_validity", 0.0)
    if teacher_rv < 1.0:
        issues.append(f"teacher route_validity={teacher_rv} < 1.0")

    # planner_assisted не хуже baseline по stuck (ниже или равно)
    p_stuck = p.get("stuck_rate", 1.0)
    b_stuck = b.get("stuck_rate", 1.0)
    if p_stuck > b_stuck + 1e-6:
        issues.append(f"assisted stuck_rate={p_stuck} > baseline={b_stuck}")

    # planner_assisted не хуже baseline по goal_reach
    pa_gr = p.get("goal_reach_rate", 0.0)
    ba_gr = b.get("goal_reach_rate", 0.0)
    if pa_gr < ba_gr - 1e-6:
        issues.append(f"assisted goal_reach={pa_gr} < baseline={ba_gr}")

    # route_validity = 1.0 для assisted
    pa_rv = p.get("route_validity", 0.0)
    if pa_rv < 1.0:
        issues.append(f"planner_assisted route_validity={pa_rv} < 1.0")

    # first_reach_efficiency >= 0.95 (маршрут не длиннее ~5x эталона)
    pa_fe = p.get("first_reach_efficiency", 0.0)
    if pa_fe < 0.95:
        issues.append(f"assisted first_reach_efficiency={pa_fe} < 0.95")

    # Использование RouteTeacher/PathModule в assisted должно быть > 0, в baseline == 0.
    pm_pa = p.get("used_pathmodule_rate", 0.0)
    rt_pa = p.get("used_routeteacher_rate", 0.0)
    pm_ba = b.get("used_pathmodule_rate", 0.0)
    rt_ba = b.get("used_routeteacher_rate", 0.0)
    if pm_pa <= 1e-6:
        issues.append("assisted не использует PathModule (rate=0)")
    if rt_pa <= 1e-6:
        issues.append("assisted не использует RouteTeacher (rate=0)")
    if pm_ba > 1e-6 or rt_ba > 1e-6:
        issues.append("baseline ложно включает PathModule/RouteTeacher")

    # Как минимум одна метрика улучшается значимо по bootstrap CI (assisted − baseline).
    ci = summary.get("ci_assisted_vs_baseline", {})
    improvement_found = False
    for m, ci_data in ci.items():
        lo = ci_data.get("ci_lo")
        hi = ci_data.get("ci_hi")
        if lo is None or hi is None:
            continue
        if m in ("goal_reach", "first_reach_efficiency") and lo > 0:
            improvement_found = True
            break
        if m in ("stuck_rate", "oa_taken", "oscillation_rate") and hi < 0:
            improvement_found = True
            break
    if not improvement_found:
        issues.append("нет значимого улучшения assisted vs baseline по CI")

    if issues:
        return {"gate": "fail", "issues": issues}
    checks = ["goal_reach", "rv", "stuck", "eff", "pmrt", "ci"]
    return {"gate": "pass", "checks_passed": len(checks)}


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
        f"# Этап 4 — PathModule bench report (Stage B: contract metrics)",
        f"",
        f"**experiment:** planner_assisted_schema5",
        f"**checkpoint:** {args.checkpoint}",
        f"**scenes:** {len(scenes)} families, **episodes:** {len(rows)} total (×2 sides)",
        f"**modes:** {summary.get('modes', [])}",
        f"**gate:** `{verdict['gate']}`",
        f"",
        "## Метрики контракта §10.1",
        f"Формулы и знаменатели в `_compute_metrics`.",
        "",
        "| режим | n | goal_reach | route_validity | first_reach_eff | stuck_rate | osc_rate | osc_ep | oa_taken | win | pm_rate | rt_rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in ("teacher", "planner_assisted", "baseline"):
        s = summary.get(mode, {})
        if not s:
            continue
        md_lines.append(
            f"| {mode} | {s.get('n','?')} | {s.get('goal_reach_rate','?')} "
            f"| {s.get('route_validity','?')} | {s.get('first_reach_efficiency','?')} "
            f"| {s.get('stuck_rate','?')} | {s.get('oscillation_rate','?')} "
            f"| {s.get('oscillation_episodes_rate','?')} "
            f"| {s.get('oa_taken','?')} | {s.get('win','?')} "
            f"| {s.get('used_pathmodule_rate','?')} | {s.get('used_routeteacher_rate','?')} |"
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
