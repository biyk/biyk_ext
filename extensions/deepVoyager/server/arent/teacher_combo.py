# arent/teacher_combo.py — учитель СТРАТЕГИЧЕСКОЙ комбинации target × action × mode.
#
# План v1.2, §4.6 + Stage 6 (3D combo). Отвечает на вопрос «кого, ЧЕМ и КАКИМ РЕЖИМОМ
# я планирую атаковать после сближения», а не «что я делаю прямо сейчас». Поэтому метка
# выдаётся и тогда, когда цель за этот ход не достижима (NO_BUDGET): действие остаётся
# стратегическим, а не превращается в NONE.
#
# Каноническая кандидатура — фиксированная четвёрка [T, A, M, R]:
#   T — индекс/id живой цели, A — индекс/id действия из ЕДИНОГО каталога (оружия +
#   поддерживаемые заклинательные атаки), M — режим (melee/ranged/spell, 3 штуки),
#   R — ЗАРАНЕЕ посчитанный PathModule-маршрут для пары (цель, режим).
# Маршрут строится ОДИН раз на (target, mode) и переиспользуется и в combo-маске, и в
# obs1 (никакого повторного route_mode_for / перестройки после forward #1).
#
# Детерминизм: один вход -> одна метка. Перебор идёт в фиксированном порядке
# (цели как переданы, режимы melee -> ranged -> spell, действия в порядке ctx.actions),
# а выбор — по (класс статуса, path_cost, порядковый номер). Никаких random/сети.
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from arent.pathmodule import PathModule, RouteStatus
from planner.armament import DOUBT, SURE, Weapon
from planner.context import BattleContext
from planner.geometry import cell_distance
from planner.points import tuning

# Порядок перебора режимов фиксирован: при равных очках раньше побеждает melee.
# Единственный источник правды о наборе режимов — planner.armament._MODES.
from planner.armament import _MODES as MODES
_MODES: Tuple[str, ...] = MODES

# Причины, по которым кандидатура не попала в combo-маску (диагностика, а не тишина).
REASON_OK = "ok"
REASON_UNSUPPORTED = "unsupported_mode"     # действие не поддерживает режим (static)
REASON_UNAVAILABLE = "unavailable"           # поддерживает, но недоступно сейчас
REASON_NO_ROUTE = "no_route"                 # маршрут есть, но нестратегический статус
# «Достижимо в этот ход» — цель можно атаковать сразу из конечной клетки.
_REACHABLE = (RouteStatus.ROUTE_FOUND, RouteStatus.ALREADY_IN_GOAL)
# §4.4: комбинация допустима для combo_NLL, если путь существует (в т.ч. NO_BUDGET).
# ROUTE_BLOCKED / NO_GOAL_CELLS в combo-маску не входят.
STRATEGIC_STATUSES = (RouteStatus.ROUTE_FOUND, RouteStatus.ALREADY_IN_GOAL,
                      RouteStatus.NO_BUDGET)

# Класс статуса для приоритета §4.6: достижимо > NO_BUDGET > нет боевых клеток > заблокировано.
# ROUTE_BLOCKED — последний резерв: цель есть, но пути к ней нет.
_STATUS_CLASS = {
    RouteStatus.ROUTE_FOUND: 0,
    RouteStatus.ALREADY_IN_GOAL: 0,
    RouteStatus.NO_BUDGET: 1,
    RouteStatus.NO_GOAL_CELLS: 2,
    RouteStatus.ROUTE_BLOCKED: 3,
}


@dataclass(frozen=True)
class Candidate3D:
    """Каноническая четвёрка [T, A, M, R] одного стратегического намерения.

    T — цель, A — действие из ЕДИНОГО каталога (оружия + spell-атаки), M — режим,
    R — ЗАРАНЕЕ посчитанный RouteResult. Маршрут не перестраивается при выборе метки
    и переиспользуется в obs1 (forward #2). `reason` — диагностика исключения из маски:
    unsupported/unavailable/no_route/ok. Поля `weapon_id`/`weapon_mode` сохранены как
    алиасы: схема 6 тракствует «оружие» как единый каталог действий.
    """
    target_id: str
    action_id: str
    mode: str
    route: Any                                   # RouteResult или None (нет маршрута)
    status: Optional[RouteStatus]
    path_cost: float
    order: int
    reason: str = REASON_OK

    @property
    def tuple4(self) -> Tuple[str, str, str, Any]:
        """Фиксированная форма [T, A, M, R] — то, что кодируется в пример/диагностику."""
        return (self.target_id, self.action_id, self.mode, self.route)

    @property
    def reachable(self) -> bool:
        return self.status in _REACHABLE

    @property
    def strategic(self) -> bool:
        return self.reason == REASON_OK and self.status in STRATEGIC_STATUSES

    # обратная совместимость с call-site'ами, читавшими weapon-поля
    @property
    def weapon_id(self) -> str:
        return self.action_id

    @property
    def weapon_mode(self) -> str:
        return self.mode


# Старое имя оставлено алиасом: внешние тесты/утилиты продолжают работать.
ComboCandidate = Candidate3D


@dataclass(frozen=True)
class ComboLabel:
    """Выбранное стратегическое намерение target × action × mode.

    `route` — тот же RouteResult, что у выбранной Candidate3D; obs1 берёт его напрямую,
    без повторного PathModule.route. Поля weapon_id/weapon_mode — алиасы unified-полей.
    """
    target_id: str
    weapon_id: str               # = action_id (единый каталог)
    weapon_mode: str             # = mode
    reachable: bool
    route_status: RouteStatus
    route: Any = None

    @property
    def action_id(self) -> str:
        return self.weapon_id

    @property
    def mode(self) -> str:
        return self.weapon_mode


def _best_action(actions: Sequence[Weapon], dist_cells: float, mode: str) -> Weapon:
    """Лучшее действие режима на дистанции: максимум зоны попадания, затем бонус атаки.

    `mode_at(dist, mode)` fail-closed по capabilities. Даже если ничего не достаёт,
    возвращаем детерминированного кандидата — намерение не подменяется NONE.
    """
    t = tuning()
    best: Optional[Tuple[Tuple[float, int], Weapon]] = None
    for action in actions:
        hit = action.mode_at(dist_cells, mode)
        points = t.attack_sure if hit == SURE else (t.attack_doubt if hit == DOUBT else -1.0)
        key = (points, action.attack_bonus)
        if best is None or key > best[0]:
            best = (key, action)
    assert best is not None
    return best[1]


_MODE_INDEX = {m: i for i, m in enumerate(_MODES)}


class TeacherCombo:
    """Детерминированный стратегический выбор цели, действия и режима (§4.6, 3D)."""

    def __init__(self, movement_budget: Optional[float] = None) -> None:
        # Бюджет по умолчанию — полная скорость актёра (стратегический горизонт хода).
        self._budget = movement_budget

    def _budget_of(self, ctx: BattleContext) -> float:
        return float(self._budget if self._budget is not None else ctx.speed_steps)

    def candidates(self, ctx: BattleContext, enemies_alive: Iterable,
                   actions: Iterable[Weapon]) -> List[Candidate3D]:
        """Все четвёрки [T, A, M, R] в фиксированном порядке перебора.

        Перебор идёт по ЕДИНОМУ каталогу `ctx.actions` (оружия + spell-атаки). Для каждой
        пары (цель, режим) маршрут PathModule строится РОВНО ОДИН раз и кэшируется; он же
        попадает в каждую Candidate3D и потом переиспользуется в obs1. Никакого неявного
        route_mode_for: режим задаётся явно осью M.

        capability (`supports_mode`) и доступность (`mode_available`) проверяются ДО
        построения маршрута; неуспех кодируется причиной, а не тихим пропуском.
        Детерминизм: цели как переданы, режимы melee→ranged→spell, действия в порядке
        каталога; порядковый номер фиксирует tie-break.
        """
        actions = tuple(actions or ())
        enemies = [t for t in (enemies_alive or ()) if t is not None and t.is_alive]
        if not actions or not enemies:
            return []
        budget = self._budget_of(ctx)
        module = PathModule(ctx)
        routes: Dict[Tuple[str, str], Any] = {}
        out: List[Candidate3D] = []
        order = 0
        for enemy in enemies:
            for mode in _MODES:
                for action in actions:
                    if not action.supports_mode(mode):
                        out.append(Candidate3D(
                            target_id=enemy.id, action_id=action.id, mode=mode, route=None,
                            status=None, path_cost=float("inf"), order=order,
                            reason=REASON_UNSUPPORTED))
                        order += 1
                        continue
                    if not action.mode_available(mode, ctx):
                        out.append(Candidate3D(
                            target_id=enemy.id, action_id=action.id, mode=mode, route=None,
                            status=None, path_cost=float("inf"), order=order,
                            reason=REASON_UNAVAILABLE))
                        order += 1
                        continue
                    key = (str(enemy.id), mode)
                    route = routes.get(key)
                    if route is None:
                        route = module.route(enemy.id, budget, mode)
                        routes[key] = route
                    reason = REASON_OK if route.status in STRATEGIC_STATUSES else REASON_NO_ROUTE
                    out.append(Candidate3D(
                        target_id=enemy.id, action_id=action.id, mode=mode, route=route,
                        status=route.status, path_cost=route.path_cost, order=order,
                        reason=reason))
                    order += 1
        return out

    @staticmethod
    def strategic_mask(candidates: Sequence[Candidate3D],
                       target_ids: Sequence[str],
                       action_ids: Sequence[str]) -> List[List[List[int]]]:
        """3D-маска target × action × mode: 1 только для стратегических четвёрок §4.4.

        Индексы — позиции в переданных `target_ids` / `action_ids` (слоты головы) и в
        фиксированной оси `_MODES`. Кандидаты вне слотов игнорируются: их нельзя выразить
        индексом головы. Ось M всегда полной ширины, даже если ни одна комбинация не
        допустима — это фиксированная форма combo-головы.
        """
        t_index = {str(t): i for i, t in enumerate(target_ids)}
        a_index = {str(a): i for i, a in enumerate(action_ids)}
        mask = [[[0] * len(_MODES) for _ in action_ids] for _ in target_ids]
        for cand in candidates:
            if not cand.strategic:
                continue
            ti = t_index.get(str(cand.target_id))
            ai = a_index.get(str(cand.action_id))
            mi = _MODE_INDEX.get(cand.mode)
            if ti is None or ai is None or mi is None:
                continue
            mask[ti][ai][mi] = 1
        return mask

    def label(self, ctx: BattleContext, enemies_alive: Iterable,
              actions: Iterable[Weapon],
              candidates: Optional[Sequence[Candidate3D]] = None) -> Optional[ComboLabel]:
        """Лучшее намерение среди УЖЕ посчитанных кандидатов (без перестройки маршрута).

        Ранг: (класс статуса, path_cost, качество попадания, порядок). Качество считается
        из `mode_at(dist, mode)` на той же целевой клетке — поэтому внутри группы
        (цель, режим) выбирается сильнейшее действие, а не первое попавшееся.
        """
        cands = candidates if candidates is not None else self.candidates(ctx, enemies_alive, actions)
        strategic = [c for c in cands if c.strategic]
        if not strategic:
            # Диагностический фолбэк: все маршруты заблокированы. Метка всё равно выдаётся
            # (чтобы показать статус), но в combo-маску она НЕ попадёт — там только REASON_OK.
            strategic = [c for c in cands if c.reason == REASON_NO_ROUTE]
        if not strategic:
            return None
        t = tuning()

        def rank(c: Candidate3D):
            action = ctx.action(c.action_id)
            token = ctx.token(c.target_id)
            ref_cell = (c.route.goal_cell if c.route is not None and c.route.goal_cell is not None
                        else (c.route.destination if c.route is not None else ctx.src_cell))
            dist = cell_distance(ref_cell, ctx.cell_of(token)) if token is not None else 0.0
            hit = action.mode_at(dist, c.mode) if action is not None else None
            points = t.attack_sure if hit == SURE else (t.attack_doubt if hit == DOUBT else -1.0)
            return (_STATUS_CLASS[c.status], c.path_cost, -points,
                    -(action.attack_bonus if action is not None else 0), c.order)

        best = min(strategic, key=rank)
        return ComboLabel(
            target_id=best.target_id, weapon_id=best.action_id, weapon_mode=best.mode,
            reachable=best.reachable, route_status=best.status, route=best.route,
        )
