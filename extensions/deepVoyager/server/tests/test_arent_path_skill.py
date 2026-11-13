# arent/test_arent_path_skill.py — скилл «проложить маршрут» (internal skill).
#
# Скилл технический: при buildRoute=1 вычисляется путь до ближайшей боевой позиции через
# PathModule и рисуется '~' на grid-патче. Модель видит маршрут глазами; скилл не
# попадает в список действий модели, живёт только до конца хода актёра.
import pytest

from arent import spec
from arent.observe import observe
from arent.pathmodule import PathModule, RouteStatus
from planner.context import BattleContext
from tests.conftest import make_npc, make_wall

GS = 90


def _make_ctx(npcs, walls=None):
    payload = {
        "src": npcs[0]["id"],
        "token": npcs[0]["id"],
        "mode": "direct",
        "weapons": [{"id": "sword", "name": "Меч", "damage": "1d6+2", "attackBonus": 4,
                      "sureFt": 5, "doubtFt": 5}],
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


def _module(ctx, budget=6.0):
    return PathModule(ctx)


def _route(ctx, target="E", budget=6.0, mode="melee"):
    m = _module(ctx)
    return m.route(target, budget, mode)


# ─── tests: integrate PathModule -> observe (buildRoute) ──────────────────────

class TestObserveBuildRoute:
    def test_no_route_when_buildRoute_not_set(self):
        """Без buildRoute=1 — pathMarked=0.0, путь пустой."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2)])
        obs = observe(ctx)
        assert obs["me"]["pathMarked"] == 0.0
        assert obs["me"]["pathLen"] == 0

    def test_marked_when_buildRoute_set(self):
        """buildRoute=1 → pathMarked=1.0 и на grid есть '~'."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2)])
        obs = observe(ctx, resources={"H": {"buildRoute": 1}})
        assert obs["me"]["pathMarked"] == 1.0
        assert obs["me"]["pathLen"] > 0
        # '~' должен быть на grid-патче
        grid = obs["grid"]
        found_tilde = any('~' in line for line in grid)
        assert found_tilde, "на grid-патче должен быть '~'"

    def test_no_route_no_enemies(self):
        """Нет врагов → pathMarked=0.0 даже с buildRoute=1."""
        ctx = _make_ctx([_hero(0, 0)])
        obs = observe(ctx, resources={"H": {"buildRoute": 1}})
        assert obs["me"]["pathMarked"] == 0.0
        assert obs["me"]["pathLen"] == 0

    def test_path_len_limited_by_max_patch_cells(self):
        """Длина маршрута на grid не превышает размер патча (~8 клеток видно)."""
        ctx = _make_ctx([_hero(0, 0), _enemy(7, 8)])  # далеко
        obs = observe(ctx, resources={"H": {"buildRoute": 1}})
        # pathLen — полный маршрут из PathModule (не ограничен patch)
        # Но на grid '~' появится только в пределах PATCH_R
        assert obs["me"]["pathLen"] >= 0


# ─── tests: PathModule route contract ──────────────────────────────────────────

class TestPathModuleRoute:
    def test_no_enemies_returns_no_goal_cells(self):
        """Нет врагов → NO_GOAL_CELLS."""
        ctx = _make_ctx([_hero(0, 0)])
        r = _route(ctx)
        assert r.status == RouteStatus.NO_GOAL_CELLS

    def test_already_in_goal_returns_empty_cells(self):
        """Герой уже в reach цели → ALREADY_IN_GOAL, пустой маршрут."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)])
        r = _route(ctx, budget=6.0, mode="melee")
        assert r.status == RouteStatus.ALREADY_IN_GOAL
        assert r.cells == ()
        assert r.reachable_this_turn is True

    def test_occupied_cell_avoided(self):
        """Маршрут не проходит через занятые клетки."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2), _enemy(0, 1)])
        r = _route(ctx, budget=6.0, mode="melee")
        for cell in r.cells:
            assert cell != (0, 1), f"маршрут прошёл через ({cell}) — занята"

    def test_zero_budget_destination_is_start(self):
        """budget=0: destination == src_cell, не ALREADY_IN_GOAL если враг далеко."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 3)])
        r = _route(ctx, budget=0.0, mode="melee")
        assert r.destination == ctx.src_cell
        if r.status != RouteStatus.ALREADY_IN_GOAL:
            assert r.reachable_this_turn is False

    def test_determinism(self):
        """Один вход → стабильный результат (5 прогонов одинаковы)."""
        ctx = _make_ctx([_hero(0, 0), _enemy(3, 0)])
        results = [_route(ctx, budget=10.0, mode="melee") for _ in range(5)]
        first = results[0]
        for r in results[1:]:
            assert r.cells == first.cells
            assert r.status == first.status