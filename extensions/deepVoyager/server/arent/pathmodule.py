# arent/pathmodule.py — детерминированный поиск маршрута до боевой позиции.
#
# Часть навыка «поиск пути» (план v1.2, §4.1–4.3). Путь ищет алгоритм, не сеть.
# PathModule не импортирует torch/arent.net — только planner/ и libs/.
#
# Алгоритм и интерфейс разделены:
#   PathAlgorithm (BFS / Dijkstra) — знает только граф клеток и стоимости.
#   PathModule — знает сцену, цель, бюджет, правила боевой позиции.
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from math import floor
import contextvars
from typing import AbstractSet, Callable, Dict, Iterable, List, Optional, Set, Tuple

from libs.quin import SimplePathfinder
from planner.armament import SURE, DOUBT
from planner.context import BattleContext
from planner.geometry import Cell, cell_distance, DIR_VECTORS
from planner.los import sight_segments, los_clear
from planner.points import tuning

# Порядок обхода соседей — фиксированный, для детерминизма.
# (dr, dc, имя направления): вверх, вниз, влево, вправо, затем диагонали.
_NEIGHBOR_ORDER: List[Tuple[int, int, str]] = [
    (-1, 0, "up"), (1, 0, "down"), (0, -1, "left"), (0, 1, "right"),
    (-1, -1, "upleft"), (-1, 1, "upright"), (1, -1, "downleft"), (1, 1, "downright"),
]


class RouteStatus(Enum):
    ALREADY_IN_GOAL = "already_in_goal"   # src_cell уже в goal_cells выбранного оружия/заклинания
    ROUTE_FOUND = "route_found"           # путь найден, цель достижима за movement_budget
    ROUTE_BLOCKED = "route_blocked"       # цель недостижима: маршрута нет (стены/занятость/дистанция)
    NO_BUDGET = "no_budget"               # путь существует, но цель не укладывается в movement_budget этого хода
    NO_GOAL_CELLS = "no_goal_cells"       # нет допустимых боевых позиций


# Кэш маршрутов на один план: per-target фичи, combo-перебор и слоты спрашивают
# одни и те же (цель, режим, бюджет). ContextVar изолирует параллельные запросы.
_ROUTE_CACHE: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar(
    "route_cache", default=None)


@contextmanager
def route_scope():
    """Разделить кэш маршрутов между этапами одного плана (вложенный — переиспользует)."""
    current = _ROUTE_CACHE.get()
    if current is not None:
        yield current
        return
    cache: Dict[Tuple[int, str, float, str], "RouteResult"] = {}
    token = _ROUTE_CACHE.set(cache)
    try:
        yield cache
    finally:
        _ROUTE_CACHE.reset(token)


@dataclass(frozen=True)
class RouteResult:
    status: RouteStatus
    cells: Tuple[Cell, ...]        # Полный маршрут БЕЗ стартовой клетки (даже при NO_BUDGET)
    dirs: Tuple[str, ...]          # len(dirs) == len(cells)
    path_steps: int                # Число переходов = len(cells) (стартовая клетка не входит)
    path_cost: float               # Суммарная стоимость real_terrain_cost по полному маршруту
    movement_budget: float         # Бюджет перемещения в единицах стоимости
    goal_cell: Optional[Cell]      # Выбранная боевая позиция; None при NO_GOAL_CELLS
    destination: Cell              # Клетка, достижимая за movement_budget (может != goal_cell)
    reachable_this_turn: bool      # destination == goal_cell
    reason: Optional[str]          # Деталь только при non-success


# ---------------------------------------------------------------------------
# PathAlgorithm — алгоритм отделен от интерфейса
# ---------------------------------------------------------------------------

class PathAlgorithm:
    """Базовый класс: кратчайший путь start -> любая клетка из goals."""

    name: str = "base"

    def shortest(
        self,
        start: Cell,
        goals: AbstractSet[Cell],
        passable: Callable[[Cell], bool],
        step_cost: Callable[[Cell, Cell], float],
        neighbors: Callable[[Cell], Iterable[Cell]],
        max_cost: Optional[float] = None,
    ) -> Optional[List[Cell]]:
        """Кратчайший путь start -> любая goal; None, если недостижимо.

        max_cost — опциональное отсечение поиска (не movement_budget!).
        PathModule вызывает shortest без max_cost, а обрезку по бюджету
        делает самостоятельно после поиска.
        """
        raise NotImplementedError


class BFS(PathAlgorithm):
    """BFS: все шаги стоят 1. Подходит, когда terrain_cost всюду 1."""

    name = "bfs"

    def shortest(
        self,
        start: Cell,
        goals: AbstractSet[Cell],
        passable: Callable[[Cell], bool],
        step_cost: Callable[[Cell, Cell], float],
        neighbors: Callable[[Cell], Iterable[Cell]],
        max_cost: Optional[float] = None,
    ) -> Optional[List[Cell]]:
        if start in goals:
            return []
        if not passable(start):
            return None

        visited: Set[Cell] = {start}
        # parent: клетка -> (предок, направление)
        parent: Dict[Cell, Tuple[Optional[Cell], Optional[str]]] = {start: (None, None)}
        frontier: List[Cell] = [start]

        while frontier:
            nxt: List[Cell] = []
            for cr, cc in frontier:
                for cell in neighbors((cr, cc)):
                    if cell in visited or not passable(cell):
                        continue
                    visited.add(cell)
                    parent[cell] = ((cr, cc), None)
                    if cell in goals:
                        return self._reconstruct(parent, cell)
                    nxt.append(cell)
            frontier = nxt
        return None

    @staticmethod
    def _reconstruct(parent: Dict[Cell, Tuple[Optional[Cell], Optional[str]]],
                     goal: Cell) -> List[Cell]:
        """Восстанавливает путь от start до goal включительно."""
        if goal not in parent:
            return [goal]
        path: List[Cell] = []
        cur: Optional[Cell] = goal
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur, (None, None))[0]
        path.reverse()
        return path


class Dijkstra(PathAlgorithm):
    """Dijkstra: произвольные неотрицательные step_cost. Нужен при diversa terrain_cost."""

    name = "dijkstra"

    def shortest(
        self,
        start: Cell,
        goals: AbstractSet[Cell],
        passable: Callable[[Cell], bool],
        step_cost: Callable[[Cell, Cell], float],
        neighbors: Callable[[Cell], Iterable[Cell]],
        max_cost: Optional[float] = None,
    ) -> Optional[List[Cell]]:
        if start in goals:
            return []
        if not passable(start):
            return None

        import heapq
        # best_cost: клетка -> стоимость от start
        best_cost: Dict[Cell, float] = {start: 0.0}
        # parent: клетка -> (предок, направление)
        parent: Dict[Cell, Tuple[Optional[Cell], Optional[str]]] = {start: (None, None)}
        # heap: (стоимость, порядок вставки, клетка) — порядок для детерминизма при равных ценах
        counter = 0
        heap: List[Tuple[float, int, Cell]] = [(0.0, counter, start)]

        while heap:
            cost, _, (cr, cc) = heapq.heappop(heap)
            if cost > best_cost.get((cr, cc), float("inf")):
                continue
            for cell in neighbors((cr, cc)):
                if not passable(cell):
                    continue
                new_cost = cost + step_cost((cr, cc), cell)
                if max_cost is not None and new_cost > max_cost:
                    continue
                if new_cost < best_cost.get(cell, float("inf")) - 1e-9:
                    best_cost[cell] = new_cost
                    counter += 1
                    parent[cell] = ((cr, cc), None)
                    heapq.heappush(heap, (new_cost, counter, cell))
                    if cell in goals:
                        return self._reconstruct(parent, cell)
        return None

    @staticmethod
    def _reconstruct(parent: Dict[Cell, Tuple[Optional[Cell], Optional[str]]],
                     goal: Cell) -> List[Cell]:
        """Восстанавливает путь от start до goal включительно."""
        if goal not in parent:
            return [goal]
        path: List[Cell] = []
        cur: Optional[Cell] = goal
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur, (None, None))[0]
        path.reverse()
        return path


# ---------------------------------------------------------------------------
# PathModule — интерфейс над алгоритмом
# ---------------------------------------------------------------------------

class PathModule:
    """Поиск маршрута до боевой позиции.

    Боевая позиция — клетка, из которой цель атакуема по правилам оружия/заклинания:
    - melee: клетка в пределах reach (не клетка самой цели)
    - ranged: клетка в пределах doubtCells с LoS к цели
    - spell (v1): простые одноцелевые заклинания с дальностью + LoS
    """

    def __init__(self, ctx: BattleContext, algorithm: Optional[PathAlgorithm] = None) -> None:
        self._ctx = ctx
        # Создаём pathfinder только со стенами (без npc_rects), чтобы BFS не блокировался
        # соседними токенами. Для _cell_valid нужны только стены и границы.
        raw_walls_only = dict(ctx.raw)
        raw_walls_only["npcs"] = []  # убираем NPC — занятость проверяет PathModule отдельно
        self._pf = SimplePathfinder(raw_walls_only)
        self._t = tuning()
        self._algorithm = algorithm or self._default_algorithm()

    def _default_algorithm(self) -> PathAlgorithm:
        """BFS если все стоимости равны 1, иначе Dijkstra."""
        # Пока terrain_cost везде 1 (пункт D5: источник ещё не определён) — BFS.
        return BFS()

    # ------------------------------------------------------------------
    # Вспомогательные
    # ------------------------------------------------------------------
    def _occupied_cells(self) -> Set[Cell]:
        """Клетки, занятые живыми токенами (кроме src)."""
        occupied: Set[Cell] = set()
        src_id = self._ctx.src_id
        for tok in self._ctx.tokens:
            if tok.id == src_id or not tok.is_alive:
                continue
            occupied.add(self._ctx.cell_of(tok))
        return occupied

    def _is_passable(self, cell: Cell, occupied: Set[Cell]) -> bool:
        """Можно ли зайти в клетку: в границы, не стена, не занята, не срез угла."""
        r, c = cell
        if not (0 <= r < self._pf.rows and 0 <= c < self._pf.cols):
            return False
        if cell in occupied:
            return False
        return self._pf._cell_valid(r, c)

    def _neighbors(self, cell: Cell, occupied: Set[Cell]) -> Iterable[Cell]:
        """Соседние клетки в фиксированном порядке (детерминизм)."""
        cr, cc = cell
        for dr, dc, _name in _NEIGHBOR_ORDER:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < self._pf.rows and 0 <= nc < self._pf.cols):
                continue
            if (nr, nc) in occupied:
                continue
            # Правило углов D&D 5e: диагональ не проходит сквозь стену.
            # Простой _cell_valid недостаточен: стена build_walls лежит РОВНО по границе
            # клеток, а строгий тест пересечения не видит такой отрезок (и общий конец
            # соседних per-cell сегментов). Поэтому дополнительно требуем, чтобы все
            # четыре ребра вокруг угла (src→A, A→dst, src→B, B→dst) не пересекали стену.
            if dr and dc:
                if not (self._pf._cell_valid(cr, nc, skip_npcs=True)
                        and self._pf._cell_valid(nr, cc, skip_npcs=True)):
                    continue
                corner_edges = (
                    ((cr, cc), (cr, nc)), ((cr, nc), (nr, nc)),
                    ((cr, cc), (nr, cc)), ((nr, cc), (nr, nc)),
                )
                if not all(self._pf._edge_valid(a[0], a[1], b[0], b[1])
                           for a, b in corner_edges):
                    continue
            if not self._pf._cell_valid(nr, nc):
                continue
            ignores = (self._ctx.src_id,) if cell == self._ctx.src_cell else ()
            if not self._pf._edge_valid(cr, cc, nr, nc, ignores):
                continue
            yield (nr, nc)

    def _step_cost(self, from_cell: Cell, to_cell: Cell) -> float:
        """Стоимость перехода между соседними клетками (real_terrain_cost)."""
        # Пункт D5: источник terrain_cost пока не определён — везде 1.
        # Интерфейс готов к подставке реальных стоимостей.
        return 1.0

    # ------------------------------------------------------------------
    # Боевая позиция (goal cells)
    # ------------------------------------------------------------------
    def goal_cells(self, target_id: str, weapon_mode: str) -> List[Cell]:
        """Все допустимые боевые позиции против target_id для режима melee|ranged|spell."""
        t = self._t
        target_tok = self._ctx.token(target_id)
        if target_tok is None or not target_tok.is_alive:
            return []
        target_cell = self._ctx.cell_of(target_tok)
        occupied = self._occupied_cells()
        src_cell = self._ctx.src_cell

        # Stage 6: единый каталог действий (оружия + spell-атаки). В старых payload-ах
        # без поля actions ctx.actions == ctx.weapons, поэтому поведение бит-в-бит то же.
        catalog = tuple(getattr(self._ctx, "actions", ()) or ()) or tuple(self._ctx.weapons)
        weapons = [w for w in catalog if w.supports_mode(weapon_mode)]
        if weapon_mode == "spell" and not weapons:
            # legacy-совместимость: раньше заклинания считались дальнобойным оружием
            weapons = [w for w in catalog if w.supports_mode("ranged")]
        if not weapons:
            return []

        goal_cells: List[Cell] = []
        seen: Set[Cell] = set()
        # Стены для LOS не меняются внутри одного плана: собираем их ОДИН раз,
        # иначе на каждую клетку уходит новый список сегментов.
        segments = sight_segments(self._ctx)
        reach_cells = max((w.sure_cells for w in weapons),
                          default=t.default_melee_ft / t.feet_per_cell)
        max_range = max((w.doubt_cells for w in weapons), default=1.0)
        if weapon_mode == "melee":
            radius = reach_cells + t.reach_tolerance
        elif weapon_mode in ("ranged", "spell"):
            radius = max_range + t.reach_tolerance
        else:
            return []

        # Боевые позиции лежат только в квадрате radius вокруг цели: сканировать
        # всю карту (33×33) на каждый маршрут не нужно.
        span = int(floor(radius))
        row0, row1 = max(0, target_cell[0] - span), min(self._pf.rows, target_cell[0] + span + 1)
        col0, col1 = max(0, target_cell[1] - span), min(self._pf.cols, target_cell[1] + span + 1)

        for r in range(row0, row1):
            for cc in range(col0, col1):
                cell = (r, cc)
                # Клетка цели сама по себе не боевая позиция (для melee)
                if cell == target_cell:
                    continue

                dist = cell_distance(cell, target_cell)
                if dist > radius:
                    continue

                # src_cell разрешается как боевая позиция даже если «занят» героем.
                is_src = (cell == src_cell)
                if cell in occupied and not is_src:
                    continue
                if not is_src and not self._is_passable(cell, occupied):
                    continue

                # Удар/выстрел сквозь стену невозможен (dnd5e).
                if not los_clear(self._ctx, cell, target_cell, segments):
                    continue

                if cell not in seen:
                    seen.add(cell)
                    goal_cells.append(cell)

        # Детерминированная сортировка: по (расстоянию до цели, row, col)
        goal_cells.sort(key=lambda c: (cell_distance(c, target_cell), c[0], c[1]))
        return goal_cells

    # ------------------------------------------------------------------
    # Поиск маршрута
    # ------------------------------------------------------------------
    def route(self, target_id: str, movement_budget: float,
              weapon_mode: str) -> RouteResult:
        """Маршрут с кэшем на текущий план (см. route_scope)."""
        cache = _ROUTE_CACHE.get()
        if cache is not None:
            key = (id(self._ctx), str(target_id), float(movement_budget), str(weapon_mode))
            cached = cache.get(key)
            if cached is not None:
                return cached
            result = self._route(target_id, movement_budget, weapon_mode)
            cache[key] = result
            return result
        return self._route(target_id, movement_budget, weapon_mode)

    def _route(self, target_id: str, movement_budget: float,
               weapon_mode: str) -> RouteResult:
        """Маршрут до ближайшей по стоимости боевой позиции.

        Если 목표 уже в текущей клетке (ALREADY_IN_GOAL) — пустой маршрут.
        Если путь существует, но не укладывается в бюджет — NO_BUDGET
        (маршрут сохраняется, двигаться можно по достижимому участку).
        Если путь невозможен — ROUTE_BLOCKED / NO_GOAL_CELLS.
        """
        goals = self.goal_cells(target_id, weapon_mode)
        if not goals:
            return RouteResult(
                status=RouteStatus.NO_GOAL_CELLS, cells=(), dirs=(),
                path_steps=0, path_cost=0.0, movement_budget=movement_budget,
                goal_cell=None, destination=self._ctx.src_cell,
                reachable_this_turn=False, reason="no_goal_cells",
            )

        src_cell = self._ctx.src_cell
        # ALREADY_IN_GOAL: src_cell входит в goal_cells
        if src_cell in goals:
            return RouteResult(
                status=RouteStatus.ALREADY_IN_GOAL, cells=(), dirs=(),
                path_steps=0, path_cost=0.0, movement_budget=movement_budget,
                goal_cell=src_cell, destination=src_cell,
                reachable_this_turn=True, reason=None,
            )

        occupied = self._occupied_cells()

        def passable(cell: Cell) -> bool:
            return self._is_passable(cell, occupied)

        def neighbors(cell: Cell) -> Iterable[Cell]:
            return self._neighbors(cell, occupied)

        # PathAlgorithm ищет ПОЛНЫЙ маршрут без ограничения movement_budget.
        # Обрезка по бюджету — ниже, после поиска.
        algo = self._algorithm
        full_path = algo.shortest(
            start=src_cell,
            goals=set(goals),
            passable=passable,
            step_cost=self._step_cost,
            neighbors=neighbors,
            max_cost=None,  # не ограничиваем бюджетом на этапе поиска
        )

        if full_path is None:
            return RouteResult(
                status=RouteStatus.ROUTE_BLOCKED, cells=(), dirs=(),
                path_steps=0, path_cost=0.0, movement_budget=movement_budget,
                goal_cell=goals[0], destination=src_cell,
                reachable_this_turn=False, reason="route_blocked",
            )

        # Вычисляем стоимость полного маршрута
        path_cost = 0.0
        for i in range(1, len(full_path)):
            path_cost += self._step_cost(full_path[i - 1], full_path[i])

        # Обрезка по movement_budget: destination — самая дальняя клетка,
        # достижимая в рамках бюджета.
        destination = src_cell
        cost_so_far = 0.0
        reachable_cells: List[Cell] = [src_cell]
        for i in range(1, len(full_path)):
            step_c = self._step_cost(full_path[i - 1], full_path[i])
            if cost_so_far + step_c > movement_budget + 1e-9:
                break
            cost_so_far += step_c
            destination = full_path[i]
            reachable_cells.append(destination)

        reachable_this_turn = (destination == full_path[-1])

        if reachable_this_turn:
            status = RouteStatus.ROUTE_FOUND
            reason = None
        else:
            status = RouteStatus.NO_BUDGET
            reason = "no_budget"

        # Допустимые конечные клетки: только те, что в рамках бюджета
        goal_cell = full_path[-1] if reachable_this_turn else goals[0]

        # cells/dirs — БЕЗ стартовой клетки (контракт RouteResult): старт не является шагом.
        cells_tuple = tuple(full_path[1:])
        dirs_tuple: Tuple[str, ...] = ()
        # Восстановить направления (для совместимости с slots)
        dirs_list: List[str] = []
        cur = src_cell
        for cell in full_path[1:]:
            found = False
            for dr, dc, name in _NEIGHBOR_ORDER:
                if (cur[0] + dr, cur[1] + dc) == cell:
                    dirs_list.append(name)
                    cur = cell
                    found = True
                    break
            if not found:
                break
        dirs_tuple = tuple(dirs_list)

        return RouteResult(
            status=status, cells=cells_tuple, dirs=dirs_tuple,
            path_steps=len(cells_tuple), path_cost=path_cost,
            movement_budget=movement_budget,
            goal_cell=goal_cell, destination=destination,
            reachable_this_turn=reachable_this_turn, reason=reason,
        )
