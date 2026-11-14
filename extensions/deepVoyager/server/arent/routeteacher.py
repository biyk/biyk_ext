# arent/routeteacher.py — детерминированный учитель движения (план v1.2, §4.5).
#
# Вход: маршрут PathModule + остаток ресурсов актёра + реакции противников.
# Выход: клетка назначения, манёвр (none/dash/disengage/dodge) и остаток action economy.
# Здесь НЕТ обращений к сети и random: одна и та же сцена всегда даёт одно решение.
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

from planner.context import BattleContext
from planner.geometry import Cell, apply_moves, cell_distance, within_reach
from planner.los import striking_distance
from planner.points import tuning
from arent.pathmodule import RouteResult, RouteStatus

# Порог «OA опасно»: ожидаемый урон OA не меньше 30% текущего HP (не 50% «на глаз»).
OA_DANGER_THRESHOLD = 0.3

_DIR_NAMES = {
    (-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right",
    (-1, -1): "upleft", (-1, 1): "upright", (1, -1): "downleft", (1, 1): "downright",
}


@dataclass(frozen=True)
class MoveDecision:
    """Решение о движении на текущий ход."""
    dest_cell: Cell
    dirs: Tuple[str, ...]
    maneuver: str            # "none" | "dash" | "disengage" | "dodge"
    action_source: str       # "none" | "action" | "bonus"
    oa_risk: float           # ожидаемый урон от OA на выбранном участке маршрута
    can_attack_main: bool    # остаётся ли основное действие для атаки
    can_attack_bonus: bool   # остаётся ли бонусное действие для атаки
    reason: str


def _step_dirs(from_cell: Cell, to_cell: Cell) -> Optional[str]:
    """Имя направления перехода между соседними клетками."""
    delta = (to_cell[0] - from_cell[0], to_cell[1] - from_cell[1])
    return _DIR_NAMES.get(delta)


def _path_cells(ctx: BattleContext, route: RouteResult) -> Tuple[Cell, ...]:
    """Клетки маршрута без стартовой (RouteResult.cells уже без старта, но чиним и старый формат)."""
    cells = tuple(route.cells)
    if cells and cells[0] == ctx.src_cell:
        cells = cells[1:]
    return cells


def _dirs_for(ctx: BattleContext, cells: Tuple[Cell, ...]) -> Tuple[str, ...]:
    """Направления по последовательности клеток (начиная со стартовой клетки контекста)."""
    previous, out = ctx.src_cell, []
    for cell in cells:
        name = _step_dirs(previous, cell)
        if name is None:
            return tuple(out)
        out.append(name)
        previous = cell
    return tuple(out)


def _clip(dirs: Tuple[str, ...], budget: float) -> Tuple[str, ...]:
    """Префикс маршрута, укладывающийся в бюджет (стоимость шага = 1)."""
    return dirs[:max(0, int(budget + 1e-9))]


def _destination(ctx: BattleContext, dirs: Tuple[str, ...]) -> Cell:
    return apply_moves(ctx.src_cell, dirs) if dirs else ctx.src_cell


def threat_cells(ctx: BattleContext) -> Set[Cell]:
    """Клетки, в которых живой враг может достать героя ближним боем.

    Это отдельный канал `threat` карты; OA в него не входит (OA считается по переходам).
    """
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return set()
    out: Set[Cell] = set()
    for row in range(ctx.scene.rows):
        for col in range(ctx.scene.cols):
            cell = (row, col)
            for enemy in enemies:
                if cell == ctx.cell_of(enemy):
                    continue
                if within_reach(cell, ctx.cell_of(enemy), enemy.sim_reach_cells):
                    out.add(cell)
                    break
    return out


def _oa_along(ctx: BattleContext, dirs: Tuple[str, ...],
              enemy_reactions: Dict[str, bool]) -> float:
    """Ожидаемый урон OA при движении по dirs из текущей клетки.

    OA провоцирует каждый ЖИВОЙ враг с доступной реакцией, из чьей melee-зоны герой
    выходит. Один враг даёт не больше одного OA за ход (реакция тратится).
    """
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return 0.0
    total, spent = 0.0, set()
    cell = ctx.src_cell
    for d in dirs:
        nxt = apply_moves(cell, [d])
        for enemy in enemies:
            eid = enemy.id
            if eid in spent or not enemy_reactions.get(eid, False):
                continue
            ecell = ctx.cell_of(enemy)
            was_in = striking_distance(ctx, ecell, cell, enemy.sim_reach_cells)
            now_out = not striking_distance(ctx, ecell, nxt, enemy.sim_reach_cells)
            if was_in and now_out:
                total += enemy.sim_damage_avg * enemy.sim_hit_chance
                spent.add(eid)
        cell = nxt
    return round(total, 6)


def _maneuver_id(ctx: BattleContext, kind: str) -> Optional[str]:
    """itemId манёвра нужного вида, если он есть у актёра."""
    for item in ctx.maneuver_items:
        if item.get("kind") == kind:
            return item.get("id")
    return None


def _source(remaining: Dict[str, int], kind: str) -> Optional[str]:
    """Чем оплатить манёвр: основным действием или бонусным (если основного нет)."""
    if remaining.get("action", 0) >= 1:
        return "action"
    if remaining.get("bonus", 0) >= 1 and kind in ("dash", "disengage"):
        return "bonus"       # бонусные Dash/Disengage — только при наличии способности
    return None


class RouteTeacher:
    """Маршрут + бюджет + угрозы + action economy -> MoveDecision."""

    def __init__(self, dash_grant: Optional[float] = None) -> None:
        # Dash добавляет скорость персонажа, а не удваивает остаток бюджета (§4.5).
        self._dash_grant = dash_grant
        self._t = tuning()

    def decide(self, ctx: BattleContext, route: RouteResult, movement_budget: float,
               remaining_actions: Dict[str, int],
               enemy_reactions: Dict[str, bool]) -> MoveDecision:
        """Детерминированное правило таблицы §4.5."""
        remaining = {"action": 1, "bonus": 1, "movement": movement_budget}
        remaining.update(remaining_actions or {})
        can_main = remaining["action"] >= 1
        can_bonus = remaining["bonus"] >= 1
        src = ctx.src_cell
        hp = max(1.0, ctx.src.hp_current)
        danger = hp * OA_DANGER_THRESHOLD

        def none_move(reason: str, main: bool = can_main, bonus: bool = can_bonus,
                      dest: Optional[Cell] = None) -> MoveDecision:
            return MoveDecision(dest if dest is not None else src, (), "none", "none",
                                0.0, main, bonus, reason)

        disengage_id = _maneuver_id(ctx, "disengage")
        dodge_id = _maneuver_id(ctx, "dodge")
        dash_id = _maneuver_id(ctx, "dash")

        # 1. Маршрута нет: двигаться не пытаемся.
        if route.status in (RouteStatus.ROUTE_BLOCKED, RouteStatus.NO_GOAL_CELLS):
            if src in threat_cells(ctx) and dodge_id and can_main:
                return MoveDecision(src, (), "dodge", "action", 0.0, False, can_bonus,
                                    "no_route_dodge")
            return none_move("route_blocked" if route.status == RouteStatus.ROUTE_BLOCKED
                             else "no_goal_cells")

        # 2. Уже в боевой позиции.
        if route.status == RouteStatus.ALREADY_IN_GOAL:
            return none_move("already_in_goal")

        cells = _path_cells(ctx, route)
        dirs_all = _dirs_for(ctx, cells)

        # 3. Цель достижима за этот ход.
        if route.status == RouteStatus.ROUTE_FOUND:
            risk = _oa_along(ctx, dirs_all, enemy_reactions)
            if risk <= 0.0:
                return MoveDecision(_destination(ctx, dirs_all), dirs_all, "none", "none",
                                    0.0, can_main, can_bonus, "route_found")
            source = _source(remaining, "disengage") if disengage_id else None
            if source:
                return MoveDecision(_destination(ctx, dirs_all), dirs_all, "disengage",
                                    source, risk, False, can_bonus,
                                    "oa_avoided_by_disengage")
            if risk >= danger and dodge_id and can_main:
                return MoveDecision(src, (), "dodge", "action", risk, False, can_bonus,
                                    "oa_danger_dodge")
            # Опасность есть, но ресурсов на защиту нет: идём кратчайшим безопасным участием.
            return MoveDecision(_destination(ctx, dirs_all), dirs_all, "none", "none",
                                risk, can_main, can_bonus, "oa_accepted")

        # 4. NO_BUDGET: цель существует, но за этот ход не достигается.
        assert route.status == RouteStatus.NO_BUDGET
        base_dirs = _clip(dirs_all, movement_budget)
        base_risk = _oa_along(ctx, base_dirs, enemy_reactions)

        source = _source(remaining, "disengage") if disengage_id else None
        if base_risk > 0.0 and source:
            return MoveDecision(_destination(ctx, base_dirs), base_dirs, "disengage",
                                source, base_risk, False, can_bonus,
                                "oa_avoided_by_disengage")

        grant = self._dash_grant
        if grant is None:
            grant = float(ctx.speed_steps)        # Dash добавляет скорость персонажа
        dash_dirs = _clip(dirs_all, movement_budget + max(0.0, grant))
        dash_risk = _oa_along(ctx, dash_dirs, enemy_reactions)
        dash_source = _source(remaining, "dash") if dash_id else None

        # Dash оправдан, если он не создаёт качественно нового риска.
        dash_ok = (dash_source is not None
                   and len(dash_dirs) > len(base_dirs)
                   and (dash_risk < danger or dash_risk <= base_risk + 1e-9))
        if dash_ok:
            return MoveDecision(_destination(ctx, dash_dirs), dash_dirs, "dash",
                                dash_source, dash_risk, False, can_bonus, "no_budget_dash")

        if base_risk >= danger and dodge_id and can_main:
            return MoveDecision(src, (), "dodge", "action", base_risk, False, can_bonus,
                                "oa_danger_dodge")

        return MoveDecision(_destination(ctx, base_dirs), base_dirs, "none", "none",
                            base_risk, False, can_bonus, "no_budget")
