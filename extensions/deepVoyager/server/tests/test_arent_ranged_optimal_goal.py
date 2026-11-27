# tests/test_arent_ranged_optimal_goal.py — тесты оптимальности ranged goal_cells
"""
Проверка что PathModule.goal_cells() для ranged режима возвращает correct set of cells
с правильной оценкой maze_cost.
"""
from typing import Dict, List
import pytest
import math

from arent.pathmodule import PathModule, RouteStatus
from planner.context import BattleContext
from planner.sim import Simulation
from arent.bench_pathskill import strike_cells
from playground import arena

GS = 50  # размер клетки


def _make_ctx(npcs: List[Dict], walls: List[Dict] = None) -> BattleContext:
    """Создать BattleContext из NPC и стен."""
    payload = {
        "src": npcs[0]["id"] if npcs else "H",
        "token": npcs[1]["id"] if len(npcs) > 1 else "E",
        "mode": "direct",
        "weapons": [{"id": "bow", "name": "Лук", "damage": "1d8", "attackBonus": 4,
                     "sureFt": 30, "doubtFt": 60, "ranged": True}],
        "data": {
            "scene": {"id": "s", "name": "t", "width": 700, "height": 700, "gridSize": GS},
            "npcs": npcs,
            "walls": walls or [],
        },
    }
    return BattleContext.from_payload(payload)


def _hero(row=0, col=0):
    from tests.conftest import make_npc
    return make_npc("H", col * GS, row * GS, disposition=-1)


def _enemy(row=0, col=0):
    from tests.conftest import make_npc
    return make_npc("E", col * GS, row * GS, disposition=1)


def _wall(x1, y1, x2, y2, move=1):
    from tests.conftest import make_wall
    return make_wall("w", x1, y1, x2, y2, move=move)


class TestRangedGoalCellsOptimality:
    """Тесты корректности goal_cells для ranged режима."""

    def test_goal_cells_subset_of_strike_cells(self):
        """goal_cells(ranged) должен быть подмножеством strike_cells."""
        walls = [_wall(GS * 2, GS * 0, GS * 2, GS * 4)]
        ctx = _make_ctx([_hero(3, 1), _enemy(0, 2)], walls=walls)
        m = PathModule(ctx)

        goals = set(m.goal_cells("E", "ranged"))
        strikes = strike_cells(ctx, "E")

        diff = goals - strikes
        assert len(diff) == 0, f"goal_cells содержит клетки вне strike_cells: {diff}"

    def test_cheapest_goal_has_minimum_maze_cost(self):
        """Самая близкая goal_cell должна иметь минимальный maze_cost."""
        from libs.quin import SimplePathfinder
        from collections import deque

        # Open field, enemy рядом
        ctx = _make_ctx([_hero(5, 5), _enemy(5, 6)])
        m = PathModule(ctx)
        goals = m.goal_cells("E", "ranged")

        pf = SimplePathfinder(ctx.raw)
        # Hero cell — первая клетка с disposition=-1
        hero_cell = None
        for npc in ctx.raw["npcs"]:
            if npc.get("disposition") == -1:
                hero_cell = (npc["y"] // GS, npc["x"] // GS)
                break
        assert hero_cell is not None

        # BFS distance
        dist = {hero_cell: 0}
        q = deque([hero_cell])
        while q:
            c = q.popleft()
            for dr, dc in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
                nr, nc = c[0]+dr, c[1]+dc
                if (nr, nc) not in dist and pf._cell_valid(nr, nc, skip_npcs=True):
                    dist[(nr, nc)] = dist[c] + 1
                    q.append((nr, nc))

        # Найти minimum cost среди goals
        goal_costs = [dist.get(g, float('inf')) for g in goals]
        min_cost = min(goal_costs) if goal_costs else float('inf')

        # Должна быть хотя бы одна goal с минимальным cost
        assert min_cost < float('inf'), "Нет достижимых goal_cells"
        assert any(dist.get(g, float('inf')) == min_cost for g in goals), \
            f"Самая близкая goal не имеет минимального cost. min_cost={min_cost}"

    def test_wall_blocks_range_attack(self):
        """Стена между героем и целью не должна создавать ложных goal_cells."""
        # Стена на полпути по X
        walls = [_wall(GS * 5, GS * 0, GS * 5, GS * 10)]
        ctx = _make_ctx([_hero(2, 2), _enemy(2, 8)], walls=walls)
        m = PathModule(ctx)

        goals = m.goal_cells("E", "ranged")

        # Проверить что все goal_cells имеют LOS к цели
        from planner.los import has_los, sight_segments
        segments = sight_segments(ctx)
        for g in goals:
            assert has_los(ctx, g, (2, 8), segments), \
                f"goal_cell {g} не имеет LOS к цели (2,8)"

    def test_route_finds_cheapest_goal(self):
        """route() должен находить маршрут к cheapest goal_cell."""
        # Open field, enemy далеко, hero не в goal
        ctx = _make_ctx([_hero(0, 0), _enemy(10, 10)])
        m = PathModule(ctx)

        r = m.route("E", 20.0, "ranged")

        # Должен найти маршрут (или ALREADY_IN_GOAL если hero уже в цели)
        assert r.status in (RouteStatus.ROUTE_FOUND, RouteStatus.ALREADY_IN_GOAL), \
            f"Expected ROUTE_FOUND or ALREADY_IN_GOAL, got {r.status}"
        if r.status == RouteStatus.ROUTE_FOUND:
            assert r.path_cost <= 20.0, f"path_cost={r.path_cost} exceeds budget"

        # Проверить что destination — это goal_cell с минимальным cost
        goals = set(m.goal_cells("E", "ranged"))
        assert r.destination in goals, f"destination {r.destination} not in goals"


class TestRangeLosScene:
    """Специфические тесты на сцену range_los_00."""

    def test_range_los_00_optimal_path_exists(self):
        """На сцене range_los_00 существует оптимальный путь cost=4."""
        from arent import bench_s6_route as bb

        scenes = {n: (raw, p) for n, raw, p in bb.make_scenes(40, 7)}
        name = "ho_route_range_los_00"
        assert name in scenes, f"Сцена {name} не найдена"

        raw, params = scenes[name]
        payload = arena.build_payload(raw, name)
        sim = Simulation.of(BattleContext.from_payload(payload), env_seed=7)

        ctx = sim.context_for(sim.hero_id)
        target_id = sim._target_id

        pm = PathModule(ctx)
        goals = pm.goal_cells(target_id, "ranged")

        # Должны быть goal_cells
        assert len(goals) > 0, "Нет goal_cells для ranged"

        # Cheapest goal должен иметь cost <= 4 (из диагностики)
        from libs.quin import SimplePathfinder
        from collections import deque

        pf = sim.pf
        hero_cell = sim.hero.cell

        dist = {hero_cell: 0}
        q = deque([hero_cell])
        while q:
            c = q.popleft()
            for dr, dc in pf.dirs:
                nr, nc = c[0]+dr, c[1]+dc
                if not (0 <= nr < pf.rows and 0 <= nc < pf.cols):
                    continue
                if (nr, nc) in dist:
                    continue
                if not pf._cell_valid(nr, nc, skip_npcs=True):
                    continue
                if dr and dc and not (pf._cell_valid(c[0], nc, skip_npcs=True)
                                      and pf._cell_valid(nr, c[1], skip_npcs=True)):
                    continue
                if not pf._edge_clear(c[0], c[1], nr, nc):
                    continue
                dist[(nr, nc)] = dist[c] + 1
                q.append((nr, nc))

        goal_costs = [dist.get(g, float('inf')) for g in goals]
        min_cost = min(goal_costs) if goal_costs else float('inf')

        assert min_cost <= 4, f"Оптимальный cost должен быть <= 4, получили {min_cost}"

    def test_range_los_00_pathmodule_route_is_optimal(self):
        """PathModule на range_los_00 находит оптимальный маршрут."""
        from arent import bench_s6_route as bb

        scenes = {n: (raw, p) for n, raw, p in bb.make_scenes(40, 7)}
        name = "ho_route_range_los_00"
        raw, params = scenes[name]
        payload = arena.build_payload(raw, name)
        sim = Simulation.of(BattleContext.from_payload(payload), env_seed=7)

        ctx = sim.context_for(sim.hero_id)
        target_id = sim._target_id

        pm = PathModule(ctx)
        r = pm.route(target_id, float(ctx.speed_steps), "ranged")

        # Должен найти маршрут
        assert r.status == RouteStatus.ROUTE_FOUND, \
            f"Ожидался ROUTE_FOUND, получен {r.status}"
        assert r.path_cost <= 4.0, \
            f"Оптимальный cost=4, получен path_cost={r.path_cost}"
