# tests/test_sim_legality_parity.py — контракт легальности перемещений.
#
# Проверяем ОДНО правило движения в трёх местах: симулятор (planner.explore.legal_steps),
# reference BFS (arent.bench_pathskill.maze_cost) и фактический ход героя
# (bench_pathskill.illegal_move_steps). PathModule намеренно строже (дополнительные
# corner-рёбра), поэтому для него проверяем только «не короче истинного» и блокировку.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arent import bench_pathskill as bp
from arent.pathmodule import PathModule
from arent.scenario_route import build, families
from libs.quin import SimplePathfinder
from planner.action import move_action, target_action
from planner.context import BattleContext
from planner.explore import legal_steps
from planner.pathfinding import PathfindingService

GRID = 50

_MELEE = [{"id": "sword", "name": "Меч", "damage": "1d8", "attackBonus": 4,
           "sureFt": 5, "doubtFt": 5}]


def _wall(wid, ax, ay, bx, by):
    return {"id": wid, "points": {"A": {"x": ax, "y": ay}, "B": {"x": bx, "y": by}},
            "move": 1, "sight": 1}


def _inner_v(col, row):
    """Стена ВНУТРИ клетки (row, col) по вертикали -> клетка непроходима."""
    x = (col + 0.5) * GRID
    return _wall(f"iv{row}_{col}", x, row * GRID, x, (row + 1) * GRID)


def _inner_h(row, col):
    """Стена ВНУТРИ клетки (row, col) по горизонтали -> клетка непроходима."""
    y = (row + 0.5) * GRID
    return _wall(f"ih{row}_{col}", col * GRID, y, (col + 1) * GRID, y)


def _hline(row, c0, c1):
    return [_wall(f"h{row}_{c}", c * GRID, row * GRID, (c + 1) * GRID, row * GRID)
            for c in range(c0, c1)]


def _token(tid, disp, cell, hp=20):
    return {"id": tid, "name": tid, "disposition": disp, "cell": list(cell), "hp": hp,
            "speed": 30, "damage": "1d8", "reachFt": 5, "hitChance": 0.5,
            "weapons": [dict(w) for w in _MELEE]}


def _raw(rows, cols, walls, hero, enemy):
    return {
        "scene": {"width": cols * GRID, "height": rows * GRID, "gridSize": GRID},
        "target": "E1", "walls": walls,
        "tokens": [_token("H", -1, hero, 40), _token("E1", 1, enemy)],
        "hero": {"id": "H", "speed": 30, "weapons": [dict(w) for w in _MELEE]},
    }


def _ctx(raw):
    from playground import arena
    return BattleContext.from_payload(arena.build_payload(raw, "parity"))


def _clean_pf(raw):
    """pf без NPC: движимость зависит только от стен (сравнение с reference BFS)."""
    from playground import arena
    payload = arena.build_payload(raw, "parity")
    walls_only = {"scene": payload["data"]["scene"], "walls": payload["data"]["walls"],
                  "npcs": []}
    return SimplePathfinder(walls_only)


def _pf(raw):
    return PathfindingService(_ctx(raw))._finder


def _dirs(rows_cols):
    return {(nr - r, nc - c) for (r, c), (nr, nc) in rows_cols}


class TestDiagonalCornerBlocked:
    def test_diagonal_between_two_blocked_orthogonals_is_blocked(self):
        """(1,1)->(0,0): обе ортогональные клетки (0,1) и (1,0) непроходимы."""
        raw = _raw(3, 3, [_inner_v(0, 1), _inner_h(0, 1)], hero=(1, 1), enemy=(2, 2))
        pf = _pf(raw)
        steps = dict(legal_steps(pf, 1, 1, "H", (1, 1), occupied=frozenset()))
        assert "upleft" not in steps, "диагональ прошла между двумя заблокированными клетками"
        assert (0, 1) not in steps.values() and (1, 0) not in steps.values()

    def test_reference_bfs_agrees_on_blocked_diagonal(self):
        raw = _raw(3, 3, [_inner_v(0, 1), _inner_h(0, 1)], hero=(1, 1), enemy=(2, 2))
        pf = _clean_pf(raw)
        assert bp.maze_cost(pf, (1, 1), {(0, 0)}) == float("inf")

    def test_diagonal_allowed_when_orthogonals_free(self):
        raw = _raw(3, 3, [], hero=(1, 1), enemy=(2, 2))
        pf = _pf(raw)
        steps = dict(legal_steps(pf, 1, 1, "H", (1, 1), occupied=frozenset()))
        assert steps.get("upleft") == (0, 0)


class TestWallBoundaryMovement:
    def test_move_along_wall_is_legal_and_crossing_is_not(self):
        """Стена по границе рядов 1/2: идти вдоль можно, пересекать — нельзя."""
        walls = _hline(2, 0, 3)          # перекрывает колонки 0..2
        raw = _raw(4, 5, walls, hero=(2, 1), enemy=(0, 1))
        pf = _pf(raw)
        steps = dict(legal_steps(pf, 2, 1, "H", (2, 1), occupied=frozenset()))
        assert steps.get("right") == (2, 2)
        assert "up" not in steps

    def test_crossing_wall_forces_detour(self):
        walls = _hline(2, 0, 3)
        raw = _raw(4, 5, walls, hero=(2, 1), enemy=(0, 1))
        pf = _clean_pf(raw)
        cost = bp.maze_cost(pf, (2, 1), {(1, 1)})
        assert cost == float("inf") or cost >= 3.0

    def test_edge_crossing_wall_is_the_reason(self):
        """Даже когда обе клетки проходимы, ребро через стену запрещено."""
        walls = _hline(2, 1, 2)          # только под колонкой 1
        raw = _raw(4, 3, walls, hero=(2, 1), enemy=(0, 1))
        pf = _pf(raw)
        assert (1, 1) not in [c for _d, c in legal_steps(pf, 2, 1, "H", (2, 1),
                                                         occupied=frozenset())]


class TestBorderWalls:
    def test_full_width_border_wall_disconnects(self):
        """Стена от x=0 до x=cols*G по границе рядов 0/1 + границы сетки = тупик."""
        walls = _hline(1, 0, 4)
        raw = _raw(2, 4, walls, hero=(0, 0), enemy=(1, 3))
        pf = _clean_pf(raw)
        assert bp.maze_cost(pf, (0, 0), {(1, 3)}) == float("inf")

    def test_border_wall_does_not_invalidate_cells_inside(self):
        walls = _hline(1, 0, 4)
        raw = _raw(2, 4, walls, hero=(0, 0), enemy=(1, 3))
        pf = _pf(raw)
        steps = dict(legal_steps(pf, 0, 0, "H", (0, 0), occupied=frozenset()))
        assert steps.get("right") == (0, 1)
        assert "down" not in steps


class TestUnreachableGoal:
    def test_sealed_goal_returns_infinity(self):
        walls = [_wall("full", 2 * GRID, 0, 2 * GRID, 5 * GRID)]
        raw = _raw(5, 5, walls, hero=(2, 1), enemy=(2, 3))
        pf = _clean_pf(raw)
        assert bp.maze_cost(pf, (2, 1), {(2, 3)}) == float("inf")

    def test_scenario_unreachable_family_is_blocked(self):
        _name, raw, _params = build("unreachable", 0)
        ctx = _ctx(raw)
        route = PathModule(ctx).route("E1", 30.0, "melee")
        assert route.status.name in ("ROUTE_BLOCKED", "NO_GOAL_CELLS")
        pf = _clean_pf(raw)
        assert bp.maze_cost(pf, ctx.src_cell, {(5, 9)}) == float("inf")


class TestBfsParityWithLegalSteps:
    """maze_cost обязан считать те же рёбра, что legal_steps (симулятор)."""

    def _bfs(self, pf, start, goals, budget=400):
        """Reference: BFS по legal_steps, все шаги стоят 1."""
        seen = {start: 0}
        frontier = [start]
        while frontier:
            nxt = []
            for cell in frontier:
                d = seen[cell]
                if d >= budget:
                    continue
                for _name, nb in legal_steps(pf, *cell, "H", start, occupied=frozenset()):
                    if nb not in seen:
                        seen[nb] = d + 1
                        nxt.append(nb)
            frontier = nxt
        return min((seen[g] for g in goals if g in seen), default=float("inf"))

    def test_parity_across_families(self):
        for fam in families():
            for variant in (0, 1):
                _name, raw, _params = build(fam, variant)
                pf = _clean_pf(raw)
                hero = tuple(_params["hero_cell"])
                targets = [(r, c) for r in range(pf.rows) for c in range(pf.cols)]
                goals = {t for t in targets if t != hero}
                # сравниваем на всей сетке: стоимость до каждой клетки
                for goal in list(goals)[::7]:
                    ref = self._bfs(pf, hero, {goal})
                    got = bp.maze_cost(pf, hero, {goal})
                    assert (got == ref or abs(got - ref) < 1e-9), (
                        f"{fam} v{variant} {hero}->{goal}: maze_cost={got}, legal={ref}")

    def test_pathmodule_never_shorter_than_reference(self):
        for fam in families():
            _name, raw, _params = build(fam, 0)
            ctx = _ctx(raw)
            pf = _clean_pf(raw)
            goals = PathModule(ctx).goal_cells("E1", "melee")
            if not goals:
                continue
            ref = bp.maze_cost(pf, ctx.src_cell, set(goals))
            route = PathModule(ctx).route("E1", 30.0, "melee")
            if route.status.name == "ROUTE_FOUND":
                assert route.path_cost >= ref - 1e-9, f"{fam}: PathModule короче истинного"


class TestIllegalMoveDetection:
    def test_illegal_step_is_detected(self):
        _name, raw, _params = build("corridor_long", 0)
        from planner.sim import Simulation
        state = Simulation.of(_ctx(raw), env_seed=1)
        bad = [target_action("E1"), move_action("down")]     # down = в стену
        report = bp.illegal_move_steps(state, bad)
        assert len(report) == 1
        assert report[0]["direction"] == "down"

    def test_legal_step_is_not_reported(self):
        _name, raw, _params = build("corridor_long", 0)
        from planner.sim import Simulation
        state = Simulation.of(_ctx(raw), env_seed=1)
        ok = [target_action("E1"), move_action("up")]
        assert bp.illegal_move_steps(state, ok) == []

    def test_multi_step_sequence_checks_each_step(self):
        _name, raw, _params = build("corridor_long", 0)
        from planner.sim import Simulation
        state = Simulation.of(_ctx(raw), env_seed=1)
        seq = [move_action("up"), move_action("up")]          # 2-й шаг уже сквозь стену
        report = bp.illegal_move_steps(state, seq)
        assert len(report) == 1
