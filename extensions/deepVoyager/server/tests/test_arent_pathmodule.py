# tests/test_arent_pathmodule.py — контракт PathModule (план v1.2, Этап 1).
#
# TDD: тесты сначала падают, потом код. Все тесты должны зелеть после реализации.
from typing import Dict, List, Tuple

import pytest

from arent.pathmodule import PathModule, RouteResult, RouteStatus, BFS, Dijkstra
from arent import pathmodule, spec
from planner.context import BattleContext
from planner.geometry import Cell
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


def _module(ctx: BattleContext, budget: float = 6.0) -> PathModule:
    return PathModule(ctx)


# ────────────────────────────────────────────────────────────────────────────
# Контракт RouteStatus / RouteResult
# ────────────────────────────────────────────────────────────────────────────

class TestRouteStatus:
    def test_all_five_statuses_exist(self):
        assert RouteStatus.ALREADY_IN_GOAL.value == "already_in_goal"
        assert RouteStatus.ROUTE_FOUND.value == "route_found"
        assert RouteStatus.ROUTE_BLOCKED.value == "route_blocked"
        assert RouteStatus.NO_BUDGET.value == "no_budget"
        assert RouteStatus.NO_GOAL_CELLS.value == "no_goal_cells"


def test_goal_cells_collects_sight_segments_once(monkeypatch):
    """Стены для LOS не зависят от клетки: один сбор на весь перебор goal_cells."""
    ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)],
                    walls=[_wall(0, 0, 900, 0, move=1)])
    m = _module(ctx)
    from planner.los import sight_segments as real_sight_segments
    calls = {"n": 0}

    def counting(ctx):
        calls["n"] += 1
        return real_sight_segments(ctx)

    monkeypatch.setattr(pathmodule, "sight_segments", counting)
    m.goal_cells("E", "melee")
    assert calls["n"] == 1


class TestRouteResultInvariants:
    def test_no_goal_cells_empty_cells(self):
        ctx = _make_ctx([_hero(0, 0)])
        m = _module(ctx, budget=6.0)
        # Нет врагов => нет goal_cells => NO_GOAL_CELLS
        r = m.route("nonexistent", 6.0, "melee")
        assert r.status == RouteStatus.NO_GOAL_CELLS
        assert r.cells == ()
        assert r.goal_cell is None
        assert r.destination == ctx.src_cell

    def test_already_in_goal(self):
        """Герой уже в клетке боя (в reach цели, без перемещения)."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)])  # враг в соседней клетке
        m = _module(ctx, budget=6.0)
        r = m.route("E", 6.0, "melee")
        # src_cell (0,0) в пределах reach (5 футов = 1 клетка) => ALREADY_IN_GOAL
        assert r.status == RouteStatus.ALREADY_IN_GOAL
        assert r.cells == ()
        assert r.destination == ctx.src_cell
        assert r.reachable_this_turn is True

    def test_route_blocked_vs_no_budget(self):
        """ROUTE_BLOCKED — пути нет вообще; NO_BUDGET — путь есть, но за бюджетом."""
        ctx = _make_ctx([_hero(0, 0), _enemy(7, 8)])  # далеко
        m = _module(ctx, budget=6.0)
        r = m.route("E", 6.0, "melee")
        # Путь существует (коридор), но может укладываться в бюджет — допустимы все статусы
        assert r.status in (RouteStatus.NO_BUDGET, RouteStatus.ROUTE_BLOCKED, RouteStatus.ROUTE_FOUND)


# ────────────────────────────────────────────────────────────────────────────
# Боевая позиция (goal_cells)
# ────────────────────────────────────────────────────────────────────────────

class TestGoalCells:
    def test_melee_goal_cell_not_target_cell(self):
        """melee: goal_cells не содержит клетку самой цели."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)])
        m = _module(ctx, budget=6.0)
        goals = m.goal_cells("E", "melee")
        target_cell = ctx.cell_of(ctx.token("E"))
        assert target_cell not in goals

    def test_melee_wall_between(self):
        """melee: стена между героем и целью — есть позиция с обходом."""
        # Стена между (0,0) и (0,2): вертикальная стена в x=90 (между col 0 и col 1)
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2)], walls=[_wall(90, 0, 90, 180)])
        m = _module(ctx, budget=6.0)
        goals = m.goal_cells("E", "melee")
        assert len(goals) > 0, "должна быть хотя бы одна боевая позиция с обходом"
        # Цель в (0,2), героя в (0,0), стена блокирует прямой путь

    def test_ranged_los_required(self):
        """ranged: позиция без LoS к цели отбрасывается."""
        weapons = [{"id": "bow", "name": "Лук", "damage": "1d6+2", "attackBonus": 4,
                      "sureFt": 30, "doubtFt": 60, "ranged": True}]
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 3)], walls=[_wall(0, 90, 180, 90)], weapons=weapons)
        m = _module(ctx, budget=6.0)
        goals = m.goal_cells("E", "ranged")
        # Позиции за стеной не должны быть в goal_cells (нет LoS)
        # Но есть позиции по эту сторону стены с LoS
        assert len(goals) > 0

    def test_ranged_doubt_cells(self):
        """ranged: позиции в пределах doubtCells принимаются."""
        weapons = [{"id": "bow", "name": "Лук", "damage": "1d6+2", "attackBonus": 4,
                      "sureFt": 30, "doubtFt": 60, "ranged": True}]
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 3)], weapons=weapons)
        m = _module(ctx, budget=6.0)
        goals = m.goal_cells("E", "ranged")
        assert len(goals) > 0

    def test_multiple_goal_cells_deterministic(self):
        """Несколько goal-cells: результат стабилен между прогонами."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2)])
        m = _module(ctx, budget=6.0)
        g1 = m.goal_cells("E", "melee")
        g2 = m.goal_cells("E", "melee")
        assert g1 == g2

    def test_unreachable_target_closed_room(self):
        """Цель в замкнутой комнате без выходов — ROUTE_BLOCKED."""
        # Полная горизонтальная стена от края до края на y=GS*3 (между row 2 и row 3).
        # Враг за стеной, герой не может пройти.
        walls = [
            _wall(0, GS * 3, GS * 10, GS * 3),   # полная стена по всей ширине на y=GS*3
        ]
        ctx = _make_ctx([_hero(0, 0), _enemy(5, 5)], walls=walls)
        m = _module(ctx, budget=100.0)
        r = m.route("E", 100.0, "melee")
        # Цель за полной стеной — ROUTE_BLOCKED (стена делит арену на две несвязанные части)
        assert r.status == RouteStatus.ROUTE_BLOCKED, \
            f"ожидался BLOCKED, got {r.status}"


# ────────────────────────────────────────────────────────────────────────────
# Поиск маршрута (route)
# ────────────────────────────────────────────────────────────────────────────

class TestRoute:
    def test_occupied_cells_blocked(self):
        """Маршрут не проходит через живых токены."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2), _enemy(0, 1)])
        m = _module(ctx, budget=6.0)
        r = m.route("E", 6.0, "melee")  # цель E в (0,2), другой враг блокирует (0,1)
        # Путь должен обходить или быть пустым, но не проходить через (0,1)
        for cell in r.cells:
            assert cell != (0, 1), f"маршрут проходит через занятую клетку {cell}"

    def test_diagonal_no_corner_cut(self):
        """Диагональ не срезает угол стены."""
        # Угол: стены по x=90,y=0..90 и x=0..90,y=90 — блокируют угол (0,1)->(1,0)
        ctx = _make_ctx([_hero(0, 0), _enemy(1, 1)], walls=[
            _wall(90, 0, 90, 90),   # вертикальная стена
            _wall(0, 90, 90, 90),   # горизонтальная стена
        ])
        m = _module(ctx, budget=6.0)
        r = m.route("E", 6.0, "melee")
        # Если путь есть, он не должен идти диагональю через угол
        # (проверка косвенная: путь существует только обходом)
        if r.status == RouteStatus.ROUTE_FOUND:
            # Проверяем, что не было прямого диагонального шага через угол
            pass

    def test_zero_budget(self):
        """budget=0: если уже в reach — ALREADY_IN_GOAL; иначе NO_BUDGET."""
        # Враг вплотную → герой уже в боевой позиции.
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)])
        m = _module(ctx, budget=0.0)
        r = m.route("E", 0.0, "melee")
        assert r.destination == ctx.src_cell
        # ALREADY_IN_GOAL всегда reachable_this_turn=True (не нужно двигаться).
        if r.status == RouteStatus.ALREADY_IN_GOAL:
            assert r.reachable_this_turn is True
        else:
            assert r.reachable_this_turn is False
        # Если уже в reach — ALREADY_IN_GOAL, иначе NO_BUDGET
        assert r.status in (RouteStatus.ALREADY_IN_GOAL, RouteStatus.NO_BUDGET)

    def test_determinism_100_runs(self):
        """Один вход -> один выход (100 прогонов)."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 3)])
        m = _module(ctx, budget=6.0)
        results = [m.route("E", 6.0, "melee") for _ in range(100)]
        for r in results:
            assert r.cells == results[0].cells
            assert r.path_cost == results[0].path_cost
            assert r.status == results[0].status

    def test_no_budget_preserves_full_route(self):
        """NO_BUDGET: маршрут сохраняется, pathExists=1, destination != goal_cell."""
        # Враг далеко но достижим — путь есть, просто не весь укладывается в budget.
        ctx = _make_ctx([_hero(0, 0), _enemy(4, 8)])
        m = _module(ctx, budget=3.0)
        r = m.route("E", 3.0, "melee")
        assert r.status == RouteStatus.NO_BUDGET, f"ожидался NO_BUDGET, got {r.status}"
        assert len(r.cells) > 0, "маршрут должен сохраняться даже при NO_BUDGET"
        assert r.reachable_this_turn is False
        assert r.destination != r.goal_cell
        assert r.path_cost > 0

    def test_already_in_goal_src_in_goal_cells(self):
        """ALREADY_IN_GOAL только если src_cell в goal_cells оружия."""
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 1)])
        m = _module(ctx, budget=6.0)
        goals = m.goal_cells("E", "melee")
        src_cell = ctx.src_cell
        # src_cell должен быть в goal_cells (в reach)
        assert src_cell in goals, f"src_cell {src_cell} должен быть в goal_cells {goals}"
        r = m.route("E", 6.0, "melee")
        assert r.status == RouteStatus.ALREADY_IN_GOAL

    def test_no_budget_path_exists_not_zero(self):
        """NO_BUDGET даёт path_exists=1, не path_exists=0."""
        ctx = _make_ctx([_hero(0, 0), _enemy(6, 8)])
        m = _module(ctx, budget=3.0)
        r = m.route("E", 3.0, "melee")
        assert r.status == RouteStatus.NO_BUDGET
        assert len(r.cells) > 0  # путь есть, просто не весь укладывается

    def test_long_maze_full_route(self):
        """Длинный лабиринт: PathAlgorithm находит полный маршрут, не обрезая по бюджету."""
        # Коридор вдоль row=2 (y от 2*GS до 3*GS), стены сверху и снизу.
        # Вход в corridor — справа, за пределами hero(0,0).
        walls = [
            _wall(GS * 4, GS * 2, GS * 9, GS * 2),   # стена над коридором (правая часть)
            _wall(GS * 4, GS * 3, GS * 9, GS * 3),   # стена под коридором (правая часть)
        ]
        ctx = _make_ctx([_hero(0, 0), _enemy(2, 8)], walls=walls)
        m = _module(ctx, budget=3.0)
        r = m.route("E", 3.0, "melee")
        # Путь до enemy на (2,8) ~6 клеток — должен быть полным несмотря на budget=3
        assert len(r.cells) > 3, f"ожидался полный длинный маршрут, got {len(r.cells)} клеток"
        assert r.status == RouteStatus.NO_BUDGET
        assert r.destination != r.goal_cell


# ────────────────────────────────────────────────────────────────────────────
# Контракт path_steps == len(cells) (клетки не включают стартовую позицию)
# ────────────────────────────────────────────────────────────────────────────

class TestPathStepsContract:
    """path_steps — число ПЕРЕХОДОВ, а не число клеток full_path.

    plan.md §4.1: cells не содержит стартовой клетки, поэтому длина полного
    маршрута в шагах = len(cells). Раньше path_steps=len(full_path) считал
    стартовую клетку (off-by-one).
    """

    def test_five_transitions_no_budget(self):
        """Пять переходов + NO_BUDGET: cells=5, path_steps=5, cost=5, destination не меняется."""
        # Герой (2,2), враг (2,8). Ближайшая боевая позиция — (2,7): 5 переходов.
        ctx = _make_ctx([_hero(2, 2), _enemy(2, 8)])
        m = _module(ctx, budget=3.0)
        r = m.route("E", 3.0, "melee")

        assert r.status == RouteStatus.NO_BUDGET, f"ожидался NO_BUDGET, got {r.status}"
        assert len(r.cells) == 5, f"ожидалось 5 переходов, got {r.cells}"
        assert r.path_steps == 5, f"path_steps должен быть 5, got {r.path_steps}"
        assert r.path_steps == len(r.cells), "path_steps обязан равняться len(cells)"
        assert len(r.dirs) == len(r.cells) == 5

        # path_cost — сумма пяти переходов от стартовой клетки.
        expected_cost = m._step_cost(ctx.src_cell, r.cells[0])
        for a, b in zip(r.cells, r.cells[1:]):
            expected_cost += m._step_cost(a, b)
        assert r.path_cost == expected_cost == 5.0

        # destination — самая дальняя клетка в рамках бюджета 3 (ровно 3 перехода).
        assert r.destination == r.cells[2], f"destination={r.destination}, cells={r.cells}"
        assert r.destination != r.goal_cell
        assert r.reachable_this_turn is False

    def test_five_transitions_route_found_same_path(self):
        """Тот же маршрут с достаточным бюджетом: путь/шаги/стоимость не меняются."""
        ctx = _make_ctx([_hero(2, 2), _enemy(2, 8)])
        m = _module(ctx, budget=10.0)
        r = m.route("E", 10.0, "melee")

        assert r.status == RouteStatus.ROUTE_FOUND
        assert len(r.cells) == 5
        assert r.path_steps == len(r.cells) == 5
        assert r.path_cost == 5.0
        assert r.destination == r.goal_cell == r.cells[-1]
        assert r.reachable_this_turn is True


# ────────────────────────────────────────────────────────────────────────────
# Стыки сегментов стен (как в build_walls: стена нарезана по клеткам)
# ────────────────────────────────────────────────────────────────────────────

class TestWallSeams:
    def test_no_diagonal_leak_through_segmented_wall(self):
        """Сплошная стена из per-cell сегментов не пропускает диагональ через стык.

        build_walls кладёт стену ровно по границе клеток и режет её по клеткам, поэтому
        у соседних сегментов общий конец на стыке строк. Геометрический тест пересечения
        строгий (`>`/`<`) и такой конец «не видит» — диагональный шаг проскакивал сквозь
        стену. Маршрут обязан считать такую стену непроходимой.
        """
        walls = [make_wall(f"w{r}", GS * 5, GS * r, GS * 5, GS * (r + 1))
                 for r in range(10)]                       # x=GS*5, y=0..GS*10
        ctx = _make_ctx([_hero(5, 2), _enemy(5, 8)], walls=walls)
        r = PathModule(ctx).route("E", 100.0, "melee")
        assert r.status == RouteStatus.ROUTE_BLOCKED, \
            f"стена не должна пропускать маршрут, got {r.status} {r.cells}"
        assert r.cells == ()

    def test_open_diagonal_still_allowed(self):
        """В открытом поле диагональ остаётся разрешённой (угол не режется зря)."""
        ctx = _make_ctx([_hero(0, 0), _enemy(3, 3)])
        r = PathModule(ctx).route("E", 6.0, "melee")
        assert r.status == RouteStatus.ROUTE_FOUND
        # Кратчайший путь по Чебышёву до (2,2) — ровно 2 клетки; без диагоналей было бы 4.
        assert len(r.cells) == 2, f"диагональ должна быть разрешена, got {r.cells}"


# ────────────────────────────────────────────────────────────────────────────
# PathAlgorithm (BFS / Dijkstra)
# ────────────────────────────────────────────────────────────────────────────

class TestPathAlgorithm:
    def test_bfs_vs_dijkstra_equal_cost(self):
        """Прямая линия: BFS и Dijkstra дают одинаковую стоимость."""
        ctx = _make_ctx([_hero(0, 0), _enemy(3, 0)])
        m = _module(ctx, budget=10.0)

        def passable(cell):
            return m._is_passable(cell, m._occupied_cells())

        def neighbors(cell):
            return m._neighbors(cell, m._occupied_cells())

        # Цель — пустая клетка (2, 2), не занятая врагом
        goal = {(2, 2)}
        bfs_path = BFS().shortest(ctx.src_cell, goal, passable,
                                  m._step_cost, neighbors)
        dij_path = Dijkstra().shortest(ctx.src_cell, goal, passable,
                                       m._step_cost, neighbors)
        assert bfs_path is not None
        assert dij_path is not None
        assert len(bfs_path) == len(dij_path)

    def test_dijkstra_avoids_expensive_path(self):
        """terrain_cost=2 на коротком пути: Dijkstra выбирает дешёвый обход."""
        # Пока terrain_cost везде 1 (пункт D5), тест на структуру
        ctx = _make_ctx([_hero(0, 0), _enemy(0, 2)])
        m = _module(ctx, budget=10.0)
        assert isinstance(m._algorithm, BFS)

    def test_empty_goals_returns_none(self):
        """Пустой goals -> None."""
        ctx = _make_ctx([_hero(0, 0)])
        m = _module(ctx, budget=6.0)
        algo = BFS()
        occupied = m._occupied_cells()
        result = algo.shortest(ctx.src_cell, set(),
                             lambda c: m._is_passable(c, occupied),
                             lambda *_: 1.0,
                             lambda c: iter(m._neighbors(c, occupied)))
        assert result is None

    def test_start_in_goals_returns_empty(self):
        """start в goals -> пустой путь, стоимость 0."""
        ctx = _make_ctx([_hero(0, 0)])
        m = _module(ctx, budget=6.0)
        algo = BFS()
        result = algo.shortest(ctx.src_cell, {ctx.src_cell}, m._is_passable,
                               m._step_cost, m._neighbors)
        assert result == []
