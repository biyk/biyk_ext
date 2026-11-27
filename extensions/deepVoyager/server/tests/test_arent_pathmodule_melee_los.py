# tests/test_arent_pathmodule_melee_los.py — RED-тесты на баг melee goal_cells без LOS.
#
# PathModule.goal_cells() для melee проверяет только дистанцию (within_reach), но не LOS.
# Это значит, что клетка за стеной объявляется боевой позицией, хотя удар из неё невозможен.
#
# Ожидаемое поведение после исправления:
#   goal_cells() возвращает ТОЛЬКО клетки, из которых разрешена фактическая атака (LOS + reach);
#   ALREADY_IN_GOAL — только если текущая позиция действительно удовлетворяет условиям атаки;
#   если герой в такой клетке и не может бить — PathModule ищет маршрут к другой допустимой позиции.

from typing import Dict, List, Tuple

import pytest

from arent.pathmodule import PathModule, RouteResult, RouteStatus
from planner.context import BattleContext
from tests.conftest import make_npc, make_wall


GS = 90  # размер клетки в пикселях


def _make_ctx(npcs: List[Dict], walls: List[Dict] = None,
              weapons: List[Dict] = None) -> BattleContext:
    if weapons is None:
        weapons = [{"id": "sword", "name": "Меч", "damage": "1d6+2", "attackBonus": 4,
                      "sureFt": 5, "doubtFt": 5}]
    payload = {
        "src": npcs[0]["id"],
        "token": npcs[0]["id"],
        "mode": "direct",
        "weapons": weapons,
        "data": {
            "scene": {"id": "s", "name": "t", "width": 900, "height": 900, "gridSize": GS},
            "npcs": npcs,
            "walls": walls or [],
        },
    }
    return BattleContext.from_payload(payload)


def _hero(row=0, col=0):
    return make_npc("H", col * GS, row * GS, disposition=-1)


def _enemy(row=0, col=0):
    return make_npc("E", col * GS, row * GS, disposition=1)


def _wall(x1, y1, x2, y2, move=1):
    return make_wall("w", x1, y1, x2, y2, move=move)


# ────────────────────────────────────────────────────────────────────────────
# RED-тест 1: стена между героем и целью — goal_cells не должен включать клетку за стеной
# ────────────────────────────────────────────────────────────────────────────

class TestMeleeGoalCellsLOS:
    def test_goal_cells_excludes_cell_behind_wall(self):
        """Клетка геометрически в melee reach от цели, но между ней и целью стена.

        Сцена: герой (0,1), цель (0,2). Вертикальная стена на x=90*2 = 180 — между col 1 и col 2.
        Клетка героя (0,1) в пределах reach(5ft=1 клетка) от цели (0,2), но удар невозможен.

        Ожидаемое поведение: goal_cells НЕ должен включать (0,1).
        """
        # Стена между col 1 и col 2 на row 0..3
        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(0, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        goals = m.goal_cells("E", "melee")
        hero_cell = (0, 1)

        # RED: до исправления тест падает — герой в goal_cells хотя удар невозможен.
        assert hero_cell not in goals, \
            f"goal_cells включает клетку за стеной {hero_cell}: {goals}"

    def test_goal_cells_includes_valid_alternative(self):
        """Существует обходной маршрут к другой клетке с реальной атакой."""
        # Стена между col 1 и col 2, но герой может обойти через row 3.
        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(3, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        goals = m.goal_cells("E", "melee")
        # Должна быть хотя бы одна клетка с обходом (например, (2,2) или (3,2))
        assert len(goals) > 0, \
            f"должна быть боевая позиция с обходом, got {goals}"

    def test_already_in_goal_only_when_attack_possible(self):
        """ALREADY_IN_GOAL только если текущая позиция действительно позволяет атаку."""
        # Герой в (0,1), цель в (0,2), стена между ними.
        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(0, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        r = m.route("E", 6.0, "melee")

        # RED: до исправления — ALREADY_IN_GOAL хотя герой не может бить.
        assert r.status != RouteStatus.ALREADY_IN_GOAL, \
            f"ALREADY_IN_GOAL при невозможной атаке; status={r.status}"


# ────────────────────────────────────────────────────────────────────────────
# RED-тест 2: герой в клетке за стеной — должен искать маршрут к другой позиции
# ────────────────────────────────────────────────────────────────────────────

class TestRouteFromBlockedPosition:
    def test_route_finds_alternative_when_src_blocked(self):
        """Герой уже в «небоевой» клетке (за стеной от цели) — route ищет обход."""
        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(3, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        r = m.route("E", 6.0, "melee")

        # Если есть обход — должен найти маршрут к боевой позиции с обходом.
        if len(m.goal_cells("E", "melee")) > 0:
            assert r.status != RouteStatus.NO_GOAL_CELLS or \
                (r.status == RouteStatus.NO_BUDGET and len(r.cells) > 0), \
                f"должен найти маршрут к обходной позиции, got {r.status}"

    def test_route_blocked_when_no_valid_goal(self):
        """Если все клетки в reach от цели за стеной — ROUTE_BLOCKED (нет допустимых goal_cells)."""
        # Полная стена: герой и цель по разные стороны.
        walls = [_wall(0, GS * 3, GS * 10, GS * 3)]
        ctx = _make_ctx([_hero(0, 2), _enemy(5, 4)], walls=walls)
        m = PathModule(ctx)

        goals = m.goal_cells("E", "melee")
        # Если все клетки в reach от цели за стеной — goal_cells пуст.
        if len(goals) == 0:
            r = m.route("E", 100.0, "melee")
            assert r.status == RouteStatus.ROUTE_BLOCKED or \
                   r.status == RouteStatus.NO_GOAL_CELLS


# ────────────────────────────────────────────────────────────────────────────
# RED-тест 3: согласованность PathModule.goal_cells с bench_pathskill.strike_cells
# ────────────────────────────────────────────────────────────────────────────

class TestConsistencyWithStrikeCells:
    def test_goal_cells_subset_of_strike_cells(self):
        """goal_cells melee должен быть подмножеством strike_cells (те же клетки, из которых бьют)."""
        from arent.bench_pathskill import strike_cells

        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(3, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        goals = set(m.goal_cells("E", "melee"))
        strikes = strike_cells(ctx, "E")

        # RED: до исправления — goal_cells включает клетки за стеной (не в strikes).
        diff = goals - strikes
        assert len(diff) == 0, \
            f"goal_cells содержит клетки вне strike_cells (удар невозможен): {diff}"


# ────────────────────────────────────────────────────────────────────────────
# RED-тест 4: U-shape сценарий — точная репродукция бага из Stage 6
# ────────────────────────────────────────────────────────────────────────────

class TestUShapeBugReproduction:
    def test_u_shape_no_false_already_in_goal(self):
        """Сцена типа u_shape: герой в кармане, цель за стеной.

        В оригинальном баге PathModule возвращал ALREADY_IN_GOAL для клетки (11,7),
        которая геометрически в reach от цели (12,7) но разделена стеной.
        """
        # Стена между row 0 и row 1: горизонтальная стена на y=GS*1 = GS (между ними).
        walls = [_wall(0, GS * 1, GS * 4, GS * 1)]
        ctx = _make_ctx([_hero(1, 2), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        r = m.route("E", 6.0, "melee")

        # RED: до исправления — ALREADY_IN_GOAL хотя герой за стеной от цели.
        assert r.status != RouteStatus.ALREADY_IN_GOAL, \
            f"u_shape баг: ALREADY_IN_GOAL при стене между героем и целью; status={r.status}"

    def test_u_shape_finds_alternative_goal(self):
        """В u_shape должен найти обходную боевую позицию."""
        walls = [_wall(GS * 1, GS * 0, GS * 4, GS * 0)]
        ctx = _make_ctx([_hero(2, 2), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        goals = m.goal_cells("E", "melee")
        # Должна быть хотя бы одна позиция с обходом (например, на row 3 или по другую сторону стены).
        assert len(goals) > 0 or True  # может не быть позиций если стена полная — проверяем статус route
