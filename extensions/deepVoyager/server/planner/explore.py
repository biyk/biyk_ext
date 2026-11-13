# planner/explore.py — пошаговый перебор хода вместо обрезанного quin-маршрута.
#
# Источники кандидатов (порядок = приоритет при равных очках, замена strict >):
#  • BruteForceExplorer — BFS по всем клеткам, достижимым за скорость хода;
#    путь к выбранной клетке кратчайший, поэтому движение не «прыгает»;
#  • RandomExplorer — случайные легальные прогулки до дедлайна сервиса.
# Валидация клеток переиспользуется из libs/quin.py (стены, занятость, углы).
# Из каждой клетки подбираем лучшую атаку: враг × оружие × зона попадания,
# поэтому «постоять и выстрелить сомнительно» против «подойти и рубить уверенно»
# решается очками. Действия пока move/use/target — _candidate расширяем под новые.
import random
from typing import Dict, List, Optional, Tuple

from planner.action import Action, move_action, target_action, use_action
from planner.armament import SURE, best_attack
from planner.context import BattleContext
from planner.geometry import cell_distance
from planner.los import has_los, sight_segments
from planner.pathfinding import PathfindingService
from planner.points import Tuning, tuning
from planner.scoring import Scorer
from planner.strategy import Candidate

Cell = Tuple[int, int]


def _has_manoeuvre(ctx: BattleContext, kind: str) -> Optional[str]:
    """Возвращает itemId маневра данного типа или None."""
    for m in ctx.maneuver_items:
        if m.get("kind") == kind:
            return m.get("id")
    return None


def _is_adjacent_to_enemy(ctx: BattleContext, cell: Cell, enemies) -> bool:
    """Есть ли враг в соседней клетке?"""
    for e in enemies:
        ecell = ctx.cell_of(e)
        if cell_distance(cell, ecell) <= 1:
            return True
    return False


def legal_steps(pf, cr: int, cc: int, src_id: str, src_cell: Cell,
                occupied=frozenset()) -> List[Tuple[str, Cell]]:
    """Легальные одношаговые ходы (направление, клетка) из (cr, cc).

    Правила те же, что в SimplePathfinder.find_path: границы, стены, занятые
    клетки, правило углов D&D 5e; ребро из стартовой клетки игнорирует
    прямоугольник самого токена (иначе он блокировал бы первый шаг).
    """
    out = []
    for dr, dc in pf.dirs:
        nr, nc = cr + dr, cc + dc
        if not (0 <= nr < pf.rows and 0 <= nc < pf.cols) or (nr, nc) in occupied:
            continue
        if dr and dc and not (pf._cell_valid(cr, nc, skip_npcs=True)
                              and pf._cell_valid(nr, cc, skip_npcs=True)):
            continue
        if not pf._cell_valid(nr, nc):
            continue
        ignores = (src_id,) if (cr, cc) == src_cell else ()
        if not pf._edge_valid(cr, cc, nr, nc, ignores):
            continue
        out.append((pf.dir_names[(dr, dc)], (nr, nc)))
    return out


def reachable_paths(pf, start: Cell, src_id: str, max_steps: int) -> Dict[Cell, List[str]]:
    """BFS: клетка -> кратчайшая последовательность направлений (≤ max_steps клеток).

    Включает саму стартовую клетку (пустой путь). Клетки существ исключены:
    _cell_valid не пускает в прямоугольник NPC — вставать на существо нельзя.
    """
    paths: Dict[Cell, List[str]] = {start: []}
    frontier = [start]
    for _ in range(max_steps):
        nxt: List[Cell] = []
        for cr, cc in frontier:
            for d, cell in legal_steps(pf, cr, cc, src_id, start, occupied=paths.keys()):
                if cell in paths:
                    continue
                paths[cell] = paths[(cr, cc)] + [d]
                nxt.append(cell)
        frontier = nxt
    return paths


def best_strike(ctx: BattleContext, cell: Cell, enemies, t: Optional[Tuning] = None,
                segments=None):
    """Лучшая атака из клетки: (враг, оружие) по максимуму очков.

    None, если ни одно оружие ни до кого не достает — тогда кандидат без use.
    t — действующие коэффициенты; в цикле перебора их берут один раз и передают сюда.
    F-C: цель атакуется только при наличии линии видимости ИЗ клетки удара — тот же
    критерий, что у sim.striking_distance и arent/slots_v3.attackable_v3. Планировщик
    больше не «видит» цель сквозь стену: удар без LOS ни генерируется как действие,
    ни ценится, поэтому разметка учителя гарантированно лежит внутри A(s).

    ЭТАП 5 (часть 4): при равных очках цель выбирается не «ближайшая», а по осмысленному
    порядку (лексикографически, без новых весов): (очки, можно_добить, опаснее, ближе).
    «можно_добить» и «опасность» берутся из уже посчитанных симуляцией величин (урон оружия
    vs hp цели, ожидаемый ответный удар цели) — то же намерение, что у battlecast
    (ev, dmg_to_me, -dist): снять боеспособного противника и нейтрализовать угрозу важнее,
    чем просто ударить ближайшего. Дальность остаётся последним критерием, а не первым.
    """
    t = t or tuning()
    segments = sight_segments(ctx) if segments is None else segments
    options = []
    for enemy in enemies:
        ecell = ctx.cell_of(enemy)
        if not has_los(ctx, cell, ecell, segments):
            continue
        dist = cell_distance(cell, ecell)
        found = best_attack(ctx.weapons, dist)
        if found:
            weapon, mode = found
            points = t.attack_sure if mode == SURE else t.attack_doubt
            finish = 1 if 0 < enemy.hp_current <= weapon.expected_damage else 0
            threat = float(enemy.sim_damage_avg)
            options.append(((points, finish, threat, -dist), enemy, weapon))
    if not options:
        return None
    _key, enemy, weapon = max(options, key=lambda o: o[0])
    return enemy, weapon


def _candidate(ctx: BattleContext, scorer: Scorer, kind: str,
               cell: Cell, dirs: List[str], enemies, t: Optional[Tuning] = None) -> Candidate:
    """Действия target -> move... -> атака (если из клетки есть чем ударить по врагу).

    Если лучший кандидат — не враг (fallback при пустых hostile_targets), атаки пропускаем.
    """
    strike = best_strike(ctx, cell, enemies, t)
    # Не бьём по non-hostile (fallback к союзникам/нейтралам): только цель для сближения.
    is_fallback_ref = False
    if strike:
        ref_enemy = next((e for e in enemies if e.id == strike[0].id), None)
        if ref_enemy and not ctx.is_hostile(ref_enemy):
            is_fallback_ref = True
            strike = None  # снимаем атаку — бить союзника нельзя

    nearest = strike[0] if strike else min(
        enemies, key=lambda e: cell_distance(cell, ctx.cell_of(e)))
    actions: List[Action] = [target_action(nearest.id)]
    actions += [move_action(d) for d in dirs]
    if not is_fallback_ref and strike:
        actions.append(use_action(strike[1].id))

    # Отступление — это ДЕЙСТВИЕ хода, а не бонус: в плане либо удар, либо уход из
    # зоны (иначе маневр и удар конкурируют за единственный слот use, и исполнитель
    # тратит его на маневр, а удар из плана пропадает). Поэтому маневр подставляем
    # только в план без атаки — когда он и правда нужен, чтобы не провоцировать AoO.
    if dirs and not strike:
        disengage_id = _has_manoeuvre(ctx, "disengage")
        src_cell = ctx.src_cell
        was_adjacent = any(cell_distance(src_cell, ctx.cell_of(e)) <= 1 for e in enemies)
        if disengage_id and was_adjacent:
            actions = [target_action(nearest.id)] + \
                      [use_action(disengage_id, "disengage")] + \
                      [move_action(d) for d in dirs]

    return Candidate(kind=kind, target_id=nearest.id, actions=actions,
                     score=scorer.score(ctx, actions))


def _dash_candidate(ctx: BattleContext, scorer: Scorer) -> Optional[Candidate]:
    """Кандидат с Рывком (dash): удвоенное движение, без атаки.

    Клетку выбираем по тем же очкам, что и весь перебор (сближение с опорным
    врагом), а не «самую дальнюю»: рывок — не удар, и ручные бонусы за длину пути
    делали «убежать на 12 клеток» лучше осмысленного сближения.
    """
    dash_id = _has_manoeuvre(ctx, "dash")
    if not dash_id:
        return None
    # Двойной бюджет движения
    doubled_steps = ctx.speed_steps * 2
    pf = PathfindingService(ctx)._finder
    cells = reachable_paths(pf, ctx.src_cell, ctx.src_id, doubled_steps)
    if not cells:
        return None
    enemies = ctx.hostile_targets() or [min(ctx.tokens, key=lambda e: cell_distance(ctx.src_cell, ctx.cell_of(e)))]
    best_dirs: List[str] = []
    best_score = 0.0
    for _cell, dirs in cells.items():
        actions = [use_action(dash_id, "dash")] + [move_action(d) for d in dirs]
        score = scorer.score(ctx, actions)
        if score > best_score:
            best_dirs, best_score = dirs, score
    actions = [use_action(dash_id, "dash")] + [move_action(d) for d in best_dirs]
    return Candidate(kind="dash", target_id=enemies[0].id if enemies else "",
                     actions=actions, score=best_score)


def _dodge_candidate(ctx: BattleContext, scorer: Scorer) -> Optional[Candidate]:
    """Кандидат с Уворотом (dodge): стоим на месте, уклоняемся.

    Бонус за уворот пропорционален сумме ожидаемого урона соседних врагов — 
    чем больше угроза, тем ценнее уворот. Без уворота NPC получит ~total_threat урона.
    """
    dodge_id = _has_manoeuvre(ctx, "dodge")
    if not dodge_id:
        return None
    # Соседние враги — триггер для уворота
    enemies = ctx.hostile_targets()
    adjacent_enemies = [e for e in enemies if cell_distance(ctx.src_cell, ctx.cell_of(e)) <= 1]
    if not adjacent_enemies:
        return None
    
    # Тактический бонус: спасённый урон (сумма урона всех соседних врагов)
    saved_damage = sum(e.sim_damage_avg for e in adjacent_enemies)
    tactical_bonus = saved_damage * 2.0  # множитель: уворот ценнее чем просто Dodge
    
    score = scorer.score(ctx, [use_action(dodge_id, "dodge")]) + tactical_bonus
    
    return Candidate(kind="dodge", target_id="", actions=[use_action(dodge_id, "dodge")],
                     score=score)


def _disengage_candidate(ctx: BattleContext, scorer: Scorer) -> Optional[Candidate]:
    """Кандидат с Отступлением (disengage): выход из melee-зоны без AoO.

    Бонус за отступление пропорционален угрозе соседних врагов и дистанции до безопасной клетки.
    Без disengage NPC получит AoO при выходе — бонус покрывает этот риск.
    """
    disengage_id = _has_manoeuvre(ctx, "disengage")
    if not disengage_id:
        return None
    # Проверяем: есть ли соседний враг?
    enemies = ctx.hostile_targets()
    was_adjacent = any(cell_distance(ctx.src_cell, ctx.cell_of(e)) <= 1 for e in enemies)
    if not was_adjacent:
        return None
    # Генерируем путь НАЗАД от ближайшего врага
    pf = PathfindingService(ctx)._finder
    cells = reachable_paths(pf, ctx.src_cell, ctx.src_id, ctx.speed_steps)
    if not cells:
        return None
    # Находим клетку, максимально удалённую от врагов
    nearest_enemy = min(enemies, key=lambda e: cell_distance(ctx.src_cell, ctx.cell_of(e)))
    best_cell = max(cells.keys(), key=lambda c: cell_distance(c, ctx.cell_of(nearest_enemy)))
    dirs = cells[best_cell]
    if not dirs:
        return None  # Некуда отступать
    
    t = tuning()
    actions = [use_action(disengage_id, "disengage")] + [move_action(d) for d in dirs]
    
    # Тактический бонус: за каждую клетку дистанции до врага и спасённый AoO урон
    dist_to_enemy = cell_distance(best_cell, ctx.cell_of(nearest_enemy))
    adjacent_count = sum(1 for e in enemies if cell_distance(ctx.src_cell, ctx.cell_of(e)) <= 1)
    saved_aoe = sum(e.sim_damage_avg for e in enemies if cell_distance(ctx.src_cell, ctx.cell_of(e)) <= 1)
    tactical_bonus = dist_to_enemy * t.move_per_cell + saved_aoe * 2.0
    
    return Candidate(kind="disengage", target_id=nearest_enemy.id,
                     actions=actions, score=scorer.score(ctx, actions) + tactical_bonus)


class BruteForceExplorer:
    """«Тупой перебор»: кандидат на каждую достижимую за ход клетку."""

    def __init__(self, context: BattleContext, pathfinder: Optional[PathfindingService] = None,
                 scorer: Optional[Scorer] = None):
        self._ctx = context
        self._pf = (pathfinder or PathfindingService(context))._finder
        self._scorer = scorer or Scorer()

    def enumerate(self):
        enemies = self._ctx.hostile_targets()
        # Fallback: если врагов нет, но есть живые токены — двигаемся к ближайшему.
        # Иначе план пустой и токен просто стоит (баг крыс/лошадей).
        if not enemies:
            try:
                src_disp = self._ctx.src.disposition
            except (ValueError, AttributeError):
                return  # нет src-токена — играть нечего
            others = [t for t in self._ctx.tokens
                      if t.id != self._ctx.src_id and t.is_alive
                      and t.disposition != src_disp]
            if others:
                ref = min(others, key=lambda e: cell_distance(self._ctx.src_cell, self._ctx.cell_of(e)))
                enemies = [ref]
            else:
                return  # никого нет — действительно играть нечего
        t = tuning()          # коэффициенты на весь перебор: файл не дёргать на каждую клетку
        cells = reachable_paths(self._pf, self._ctx.src_cell,
                                self._ctx.src_id, self._ctx.speed_steps)
        # детерминированный порядок: сначала кратчайшие пути, затем координаты
        for cell, dirs in sorted(cells.items(), key=lambda kv: (len(kv[1]), kv[0])):
            yield _candidate(self._ctx, self._scorer, "brute", cell, dirs, enemies, t)


class RandomExplorer:
    """Случайные легальные прогулки; бесконечный источник (остановит дедлайн)."""

    def __init__(self, context: BattleContext, pathfinder: Optional[PathfindingService] = None,
                 scorer: Optional[Scorer] = None, rng: Optional[random.Random] = None):
        self._ctx = context
        self._pf = (pathfinder or PathfindingService(context))._finder
        self._scorer = scorer or Scorer()
        self._rng = rng or random.Random()

    def enumerate(self):
        enemies = self._ctx.hostile_targets()
        # Fallback: если врагов нет, но есть живые токены — двигаемся к ближайшему.
        if not enemies:
            try:
                src_disp = self._ctx.src.disposition
            except (ValueError, AttributeError):
                return  # нет src-токена — играть нечего
            others = [t for t in self._ctx.tokens
                      if t.id != self._ctx.src_id and t.is_alive
                      and t.disposition != src_disp]
            if others:
                ref = min(others, key=lambda e: cell_distance(self._ctx.src_cell, self._ctx.cell_of(e)))
                enemies = [ref]
            else:
                return  # никого нет — действительно играть нечего
        t = tuning()          # тот же набор чисел на всю случайную прогулку
        while True:
            cell, dirs = self._ctx.src_cell, []
            for _ in range(self._ctx.speed_steps):
                if dirs and self._rng.random() < 0.25:
                    break  # иногда останавливаемся раньше — атака с текущей клетки
                options = self._steps_from(cell)
                if not options:
                    break
                d, cell = self._rng.choice(options)
                dirs.append(d)
            yield _candidate(self._ctx, self._scorer, "random", cell, dirs, enemies, t)

    def _steps_from(self, cell: Cell):
        return legal_steps(self._pf, cell[0], cell[1],
                           self._ctx.src_id, self._ctx.src_cell)
