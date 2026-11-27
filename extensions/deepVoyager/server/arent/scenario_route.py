# arent/scenario_route.py — генератор route-critical геометрий (план v1.2, §10.2, Этапы 4-5).
#
# Семь семейств, каждое проверяет КОНКРЕТНЫЙ риск навигации, а не «ещё один seed похожей
# карты»: длинный коридор, тупик, U-обход, равные обходы, физически недостижимая цель,
# узкий проход под OA и дальний бой с укрытием. Геометрия задана явно в клетках, поэтому
# инвариант семейства не зависит от rng: (family, variant, seed) -> та же сцена.
#
# Имена начинаются с ho_route_* — зарезервированный независимый набор (§10.2): обучение
# (gen/rl) просит dataset.sources(exclude_independent=True) и эти сцены туда не попадают.
# Формат — как у scenarios.build: (name, arena-raw, params), поэтому сцена сразу собирается
# через playground.arena.build_payload и BattleContext.
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from arent import scenario_layout as sl
from playground import arena
from planner.context import BattleContext
from arent.pathmodule import PathModule

ROUTE_PREFIX = "ho_route_"
GRID = sl.GRID

_MELEE: Tuple[Dict[str, Any], ...] = (
    {"id": "sword", "name": "Меч", "damage": "1d8", "attackBonus": 4,
     "sureFt": 5, "doubtFt": 5},
)
_BOW: Tuple[Dict[str, Any], ...] = (
    {"id": "bow", "name": "Лук", "damage": "1d8", "attackBonus": 4,
     "sureFt": 60, "doubtFt": 120, "ranged": True},
)
# Манёвры только у арен, где действие-защита осмысленно (chokepoint_oa).
_MANEUVERS: Tuple[Dict[str, Any], ...] = (
    {"id": "dash", "kind": "dash", "name": "Рывок"},
    {"id": "disengage", "kind": "disengage", "name": "Отступление"},
    {"id": "dodge", "kind": "dodge", "name": "Уклонение"},
)


# ────────────────────────────────────────────────────────────────────────────
# Геометрия: стены нарезаны по клеткам (как scenario_layout.build_walls)
# ────────────────────────────────────────────────────────────────────────────

def _wall(wid: str, ax: int, ay: int, bx: int, by: int) -> Dict[str, Any]:
    return {"id": wid, "points": {"A": {"x": ax, "y": ay}, "B": {"x": bx, "y": by}},
            "move": 1, "sight": 1}


def _vline(col_boundary: int, row_from: int, row_to: int,
           skip: Sequence[int] = ()) -> List[Dict[str, Any]]:
    """Вертикальная стена x=col_boundary*GRID, нарезанная по клеткам rows row_from..row_to-1."""
    return [_wall(f"wv{col_boundary}_{r}", col_boundary * GRID, r * GRID,
                  col_boundary * GRID, (r + 1) * GRID)
            for r in range(row_from, row_to) if r not in skip]


def _hline(row_boundary: int, col_from: int, col_to: int) -> List[Dict[str, Any]]:
    """Горизонтальная стена y=row_boundary*GRID, нарезанная по клеткам cols col_from..col_to-1."""
    return [_wall(f"wh{row_boundary}_{c}", c * GRID, row_boundary * GRID,
                  (c + 1) * GRID, row_boundary * GRID)
            for c in range(col_from, col_to)]


def _low_wall(wid: str, ax: int, ay: int, bx: int, by: int) -> Dict[str, Any]:
    """Низкий парапет/поручень: движение блокирует, обзор — нет.

    `move=1, sight=0` — это реальная механика Foundry (низкая стена): страж с
    досягаемостью 2 (reachFt=10) угрожает коридору OA через парапет, но герой не может
    встать вплотную к нему за этот ход. Это единственная асимметрия, при которой метка
    «движение под OA к другой цели» достижима, не меняя TeacherCombo.
    """
    return {"id": wid, "points": {"A": {"x": ax, "y": ay}, "B": {"x": bx, "y": by}},
            "move": 1, "sight": 0}



# ────────────────────────────────────────────────────────────────────────────
# Семейства: явная геометрия + ожидание (expect) для отчёта
# ────────────────────────────────────────────────────────────────────────────

def _corridor_long(v: int) -> Dict[str, Any]:
    # Две продольные стены, обе стороны внутри 2-клеточного коридора.
    return {"rows": 7, "cols": 20, "walls": _hline(2, 1, 19) + _hline(4, 1, 19),
            "hero": (3, 1 + v % 3), "enemies": [("E1", (3, 18 - v % 3))],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _dead_end(v: int) -> Dict[str, Any]:
    # Комната rows 7..9 / cols 1..3, открыта только влево (col 0): нужно выйти и обойти.
    walls = _vline(4, 7, 10) + _hline(7, 1, 4) + _hline(10, 1, 4)
    return {"rows": 12, "cols": 12, "walls": walls, "hero": (8, 2),
            "enemies": [("E1", (8, 8 + v % 2))],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _u_shape(v: int) -> Dict[str, Any]:
    # U открыт вверх (стены rows 2..11 + дно y=12G): цель снаружи снизу.
    walls = _vline(5, 2, 12) + _vline(9, 2, 12) + _hline(12, 5, 9)
    return {"rows": 14, "cols": 14, "walls": walls, "hero": (7 + v % 2, 7),
            "enemies": [("E1", (13, 7))],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _multi_path(v: int) -> Dict[str, Any]:
    # Перегородка x=6G rows 4..8: верхний обход (row 3) и нижний (row 9) РАВНЫ по cost.
    return {"rows": 12, "cols": 12, "walls": _vline(6, 4, 9), "hero": (6, 1),
            "enemies": [("E1", (6, 10))],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _unreachable(v: int) -> Dict[str, Any]:
    # Сплошная стена x=5G по всей высоте: маршрута нет, ложный путь запрещён.
    return {"rows": 10, "cols": 10, "walls": _vline(5, 0, 10), "hero": (5, 1 + v % 2),
            "enemies": [("E1", (5, 8))],
            "weapons": _MELEE, "mode": "melee", "expect": "route_blocked"}


def _chokepoint_oa(v: int) -> Dict[str, Any]:
    # v0/v1 — holdout-раскладки (бит-в-бит прежние): страж стоит вплотную к герою,
    # поэтому TeacherCombo честно выбирает его (ALREADY_IN_GOAL) и бьёт на месте.
    # v>=2 — тренировочные раскладки (D8): к engaged-старту добавлено движение через
    # узкий проход под OA к ДРУГОЙ стратегической цели.
    v = int(v)
    if v >= 2:
        door = 5
        kind = (v - 2) % 4          # 0 engaged | 1 disengage | 2 dash | 3 normal
        shift = (v - 2) // 4        # повторы семейства не обязаны быть дублями
        main = _vline(5, 0, 12, skip=(door,))
        base = {"rows": 12, "cols": 14, "weapons": _MELEE, "maneuvers": _MANEUVERS,
                "mode": "melee", "weapon_mode": "melee", "expect": "route_found"}
        if kind == 0:
            # Страж в дверном проёме: герой начинает в боевой позиции (engaged).
            return {**base, "walls": main, "hero": (door, 3),
                    "enemies": [("E1", (door + 1, 9 + shift % 2)), ("E2", (door, 4))]}
        if kind == 1:
            # Страж reach=2 за парапетом: за ход до него не добраться (ROUTE_BLOCKED),
            # но его зона накрывает коридор -> путь к E1 требует Disengage.
            walls = main + [_low_wall("bal", 0, 5 * GRID, 9 * GRID, 5 * GRID)]
            return {**base, "walls": walls, "hero": (door, 1),
                    "enemies": [("E1", (door, 8)), ("E2", (3, 4))],
                    "enemy_reach": {"E2": 10}}
        if kind == 2:
            # E1 за пределами хода: RouteTeacher обязан выбрать Dash, OA пока нет.
            walls = main + [_low_wall("bal", 0, 5 * GRID, 13 * GRID, 5 * GRID)]
            return {**base, "walls": walls, "hero": (door, 1),
                    "enemies": [("E1", (door, 11)), ("E2", (3, 10))],
                    "enemy_reach": {"E2": 10}}
        # kind == 3: E1 достижим, зона стража начинается на последней клетке пути —
        # обычное движение без OA в этом ходу (нормальная ветка RouteTeacher).
        walls = main + [_low_wall("bal", 0, 5 * GRID, 12 * GRID, 5 * GRID)]
        return {**base, "walls": walls, "hero": (door, 1),
                "enemies": [("E1", (door, 8)), ("E2", (3, 9))],
                "enemy_reach": {"E2": 10}}
    # ── holdout v0/v1: не менять ─────────────────────────────────────────────
    door = 5 + v % 2
    walls = _vline(5, 0, 12, skip=(door,))
    return {"rows": 12, "cols": 12, "walls": walls, "hero": (door, 3),
            "enemies": [("E1", (door, 7)), ("E2", (door - 1, 3))],
            "weapons": _MELEE, "maneuvers": _MANEUVERS, "mode": "melee",
            "weapon_mode": "melee", "expect": "route_found"}


def _range_los(v: int) -> Dict[str, Any]:
    # Стена между стрелком и целью: старт без LoS, надо сместиться к краю стены.
    if v % 2 == 0:
        walls, hero, enemy = _hline(8, 8, 14), (11, 11), (2, 11)
    else:
        walls, hero, enemy = _hline(8, 0, 6), (11, 2), (2, 2)
    return {"rows": 14, "cols": 14, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _BOW, "mode": "ranged", "expect": "route_found"}


def _fork(v: int) -> Dict[str, Any]:
    """T-развилка: герой в центре коридора, три рукава — цель в одном по variant."""
    # Горизонтальный коридор row=5 cols=1..18
    walls = (_hline(5, 1, 19) + _hline(6, 1, 19)
             + _vline(1, 4, 7) + _vline(19, 4, 7))
    # Три рукава по разным колонкам
    up_wall = _vline(3, 1, 5)       # рукав вверх от row 1 до row 4, col 3
    mid_wall = _vline(9, 5, 10)     # перегородка внутри коридора (col 9, rows 5-9)
    down_wall = _vline(15, 6, 10)   # рукав вниз от row 6 до row 9, col 15
    all_walls = walls + up_wall + mid_wall + down_wall
    hero = (5, 10)
    if v % 3 == 0:
        enemy = (2, 3)      # верхний рукав
    elif v % 3 == 1:
        enemy = (5, 17)     # правый конец коридора
    else:
        enemy = (8, 15)     # нижний рукав
    return {"rows": 12, "cols": 20, "walls": all_walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _loop(v: int) -> Dict[str, Any]:
    """Замкнутый контур: обход по периметру обязателен."""
    outer = (_hline(1, 1, 8) + _hline(8, 1, 8)
             + _vline(1, 1, 8) + _vline(8, 1, 8))
    # Inner obstacle forcing detour
    inner = _vline(4, 2, 7) + _hline(4, 2, 7)
    walls = outer + inner
    hero = (4, 2)
    enemy = (4, 7) if v % 2 == 0 else (7, 4)
    return {"rows": 10, "cols": 10, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _multi_room(v: int) -> Dict[str, Any]:
    """Две комнаты, соединённые одиночным проходом."""
    # Room A: rows 1..4, cols 1..4 — exit on top (row 1 boundary open at col 2)
    room_a = (_hline(4, 1, 5)        # bottom
              + _vline(1, 1, 5)      # left full
              + _vline(4, 1, 5))     # right full
    # No top wall — hero exits upward freely
    # Room B: rows 7..10, cols 7..10 — entrance from top via corridor
    room_b = (_hline(10, 7, 11)      # bottom
              + _vline(7, 7, 11)     # left full (rows 7..10)
              + _vline(10, 7, 11))   # right full
    # Corridor: vertical at col 6, rows 4..7 (door at row 5+variant)
    # Note: col 6 is BETWEEN room A (ends col 4) and room B (starts col 7)
    door = 5 + v % 2
    corridor = _vline(6, 4, 8, skip=(door,))
    walls = room_a + room_b + corridor
    hero = (2, 2)                    # inside room A
    enemy = (8, 8)                   # inside room B
    return {"rows": 12, "cols": 12, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _wide_corridor(v: int) -> Dict[str, Any]:
    """Широкий 3-клеточный коридор с препятствием посередине."""
    top = _hline(0, 0, 14)
    bot = _hline(4, 0, 14)
    left = _vline(0, 0, 5)
    right = _vline(14, 0, 5)
    # Препятствие в центре — одна клетка окружена стеной с одной стороны
    obs_c = 6 + v % 3
    obs_r = 2
    obs_walls = _vline(obs_c, obs_r, obs_r + 2) + _hline(obs_r, obs_c, obs_c + 2)
    walls = top + bot + left + right + obs_walls
    hero = (2, 1)
    enemy = (2, 13)
    return {"rows": 6, "cols": 15, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _narrow_passage(v: int) -> Dict[str, Any]:
    """Одноклеточный проход через стену: variant меняет позицию двери."""
    wall_col = 6 + v % 3
    door_row = 3 + v % 5
    walls = _vline(wall_col, 0, 10, skip=(door_row,))
    hero = (door_row, wall_col - 2)
    enemy = (door_row, wall_col + 2)
    return {"rows": 10, "cols": 12, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "maneuvers": _MANEUVERS, "mode": "melee",
            "weapon_mode": "melee", "expect": "route_found"}


# ────────────────────────────────────────────────────────────────────────────
# Новые семейства (Stage D): spiral_corridor, fork_bridge, open_field_scattered,
# labyrinth_choke, dual_room_with_gap, crossroads
# ────────────────────────────────────────────────────────────────────────────

def _spiral_corridor(v: int) -> Dict[str, Any]:
    """Спиральный коридор: герой снаружи, цель в центре. Путь закручивается по спирали."""
    # Прямоугольная спираль: внешняя рамка + внутренние перегородки
    # Размер зависит от variant: v=0 → 10x10, v=1 → 12x12, v=2 → 14x14
    n = 10 + 2 * (v % 3)
    walls: List[Dict[str, Any]] = []
    # Внешняя рамка с входом слева внизу
    top = _hline(0, 1, n)       # верх
    bot = _hline(n - 1, 1, n)   # низ, пропуск на col 0 для входа
    left = _vline(0, 1, n - 1)  # лево, пропуск на row n-1 (вход)
    right = _vline(n - 1, 0, n)  # право
    walls = top + bot + left + right
    # Спиральные перегородки: zигзаг от края к центру
    for layer in range(1, n // 2):
        r = layer
        c_inner = n - 1 - layer
        # Горизонтальная перегородка сверху спирали
        if layer < n // 2:
            walls += _hline(r, layer + 1, c_inner)
        # Вертикальная справа
        if layer < n // 2 - 1:
            walls += _vline(c_inner, r + 1, n - 1 - layer)
        # Горизонтальная снизу
        if layer < n // 2:
            walls += _hline(n - 1 - layer, layer + 1, c_inner)
        # Вертикальная слева
        if layer < n // 2 - 1:
            walls += _vline(layer, r + 1, n - 1 - layer)
    # Герой — левый нижний угол снаружи спирали, вход в колонку 0
    hero = (n - 2, 0)
    # Цель — близко к центру спирали
    enemy = (n // 2, n // 2)
    return {"rows": n, "cols": n, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _fork_bridge(v: int) -> Dict[str, Any]:
    """Вилка с мостом: река делит поле, два пути — короткий через узкий мост или длинный."""
    rows, cols = 12, 14
    river_row = 6  # Река идёт горизонтально через row=6
    # Берега реки — сплошные стены кроме мостов
    bridge_cols = [3 + v % 3, 9 + (v % 2) * 2]  # Два моста: variant влияет на позиции
    river_walls = []
    for c in range(cols):
        if c not in bridge_cols:
            river_walls.append(_wall(f"river_{c}", c * GRID, river_row * GRID,
                                     (c + 1) * GRID, river_row * GRID))
    # Поперечные стены берегов (ограничение по Y)
    top_bank = _hline(river_row, 0, cols)
    bot_bank = _hline(river_row + 1, 0, cols)
    # Боковые стенки
    left_wall = _vline(0, 0, river_row)
    right_wall = _vline(cols - 1, river_row + 1, rows)
    walls = top_bank + bot_bank + left_wall + right_wall + river_walls
    hero = (1, 1)          # Северный-western угол
    enemy = (rows - 2, cols - 2)  # Южный-eastern угол
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _open_field_scattered(v: int) -> Dict[str, Any]:
    """Открытое поле со scattered препятствиями: камни/стены мешают прямому пути."""
    rows, cols = 14, 14
    walls: List[Dict[str, Any]] = []
    # Периметр
    walls += _hline(0, 0, cols) + _hline(rows - 1, 0, cols)
    walls += _vline(0, 0, rows) + _vline(cols - 1, 0, rows)
    # Scattered препятствия — маленькие блоки 1×2 или 2×1
    rng_base = 7 + v * 3
    obstacle_positions = [
        (3, 3, 3, 4),    # vertical at col 3, rows 3..4
        (5, 7, 6, 7),    # horizontal at row 7, cols 5..6
        (9, 2, 9, 5),    # vertical at col 9, rows 2..5
        (10, 9, 11, 9),  # horizontal at row 9, cols 10..11
        (7, 11, 7, 12),  # vertical at col 7, rows 11..12
        (2, 8, 4, 8),    # horizontal at row 8, cols 2..4
        (11, 5, 12, 5),  # horizontal at row 5, cols 11..12
        (8, 1, 8, 3),    # vertical at col 1, rows 8..10
    ]
    for i, (r1, c1, r2, c2) in enumerate(obstacle_positions):
        # Variant смещает некоторые препятствия
        if v > 0 and i % 3 == v % 3:
            continue  # Пропускаем одно препятствие на variante
        rid = f"obs_{i}_{v}"
        if r1 == r2:  # Horizontal
            walls += _hline(r1, min(c1, c2), max(c1, c2) + 1)
        elif c1 == c2:  # Vertical
            walls += _vline(c1, min(r1, r2), max(r1, r2) + 1)
    hero = (1, 1)
    enemy = (rows - 2, cols - 2)
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _labyrinth_choke(v: int) -> Dict[str, Any]:
    """Лабиринт с chokepoint: комнаты соединены узкими проходами, один проход заблокирован врагом."""
    rows, cols = 14, 14
    walls: List[Dict[str, Any]] = []
    # Комната A: rows 1..4, cols 1..5
    room_a = (_hline(4, 1, 6) + _vline(1, 1, 5) + _vline(5, 1, 5))
    # Коридор 1: col 6, rows 2..5 (door variants)
    door1 = 2 + v % 4
    corridor1 = _vline(6, 1, 6, skip=(door1,))
    # Комната B: rows 2..5, cols 7..10
    room_b = (_hline(2, 7, 11) + _hline(5, 7, 11)
              + _vline(7, 2, 6) + _vline(10, 2, 6))
    # Коридор 2: row 5, cols 10..12
    door2 = 10 + (v % 2)
    corridor2 = _hline(5, 10, 13, ) if False else [_wall(f"w2_{v}", c * GRID, 5 * GRID,
                                                          (c + 1) * GRID, 5 * GRID)
                                                     for c in range(10, 13) if c != door2]
    # Комната C: rows 6..9, cols 10..13
    room_c = (_hline(6, 10, 14) + _hline(9, 10, 14)
              + _vline(10, 6, 10) + _vline(13, 6, 10))
    walls = room_a + corridor1 + room_b + corridor2 + room_c
    hero = (2, 2)       # Room A
    enemy = (7, 11)     # Room C
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _dual_room_with_gap(v: int) -> Dict[str, Any]:
    """Две комнаты, разделённые стеной с одноклеточным gap (variant определяет высоту gap)."""
    rows, cols = 12, 12
    # Полностью разделяющая стена с одним проходом
    gap_row = 5 + v % 3   # Пропуск на row 5, 6 или 7
    wall = _vline(6, 0, rows, skip=(gap_row,))
    # Дополнительные стены внутри комнат для интереса
    inner_a = _hline(2, 1, 6) + _vline(3, 1, 3)   # Помеха в левой комнате
    inner_b = _hline(9, 6, 11) + _vline(9, 9, 11)  # Помеха в правой комнате
    walls = wall + inner_a + inner_b
    hero = (1, 1)       # Левая комната
    enemy = (10, 10)    # Правая комната
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _crossroads(v: int) -> Dict[str, Any]:
    """Перекрёсток: центральный холл, четыре коридора во все стороны."""
    rows, cols = 14, 14
    walls: List[Dict[str, Any]] = []
    # Периметр
    walls += _hline(0, 0, cols) + _hline(rows - 1, 0, cols)
    walls += _vline(0, 0, rows) + _vline(cols - 1, 0, rows)
    # Центральный квадрат 6×6 (rows 4..9, cols 4..9) — открытый
    # Четверти-коридоры: горизонтальный и вертикальный через центр
    # Верхний коридор: cols 6..8, rows 1..3 (closed at top by perimeter)
    top_corr = (_vline(6, 1, 4) + _vline(8, 1, 4))
    # Нижний коридор: cols 6..8, rows 10..12
    bot_corr = (_vline(6, 10, 13) + _vline(8, 10, 13))
    # Левый коридор: rows 6..8, cols 1..3
    left_corr = (_hline(6, 1, 4) + _hline(8, 1, 4))
    # Правый коридор: rows 6..8, cols 10..12
    right_corr = (_hline(6, 10, 13) + _hline(8, 10, 13))
    # Variant определяет какой коридор закрыт (нужен обход)
    blocked = v % 4
    if blocked == 0:
        top_corr = []  # Верх закрыт
    elif blocked == 1:
        bot_corr = []  # Низ закрыт
    elif blocked == 2:
        left_corr = []  # Лево закрыто
    else:
        right_corr = []  # Право закрыто
    walls += top_corr + bot_corr + left_corr + right_corr
    # Перегородки в четвертях (комнаты по углам)
    # NW room
    walls += _hline(2, 1, 4) + _vline(2, 1, 3)
    # SE room
    walls += _hline(11, 10, 13) + _vline(11, 10, 13)
    hero = (1, 1)       # NW corner area
    enemy = (12, 12)    # SE corner area
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


_FAMILIES = {
    "corridor_long": _corridor_long,
    "dead_end": _dead_end,
    "u_shape": _u_shape,
    "multi_path": _multi_path,
    "unreachable": _unreachable,
    "chokepoint_oa": _chokepoint_oa,
    "range_los": _range_los,
    "fork": _fork,
    "loop": _loop,
    "multi_room": _multi_room,
    "wide_corridor": _wide_corridor,
    "narrow_passage": _narrow_passage,
    # Stage D additions
    "spiral_corridor": _spiral_corridor,
    "fork_bridge": _fork_bridge,
    "open_field_scattered": _open_field_scattered,
    "labyrinth_choke": _labyrinth_choke,
    "dual_room_with_gap": _dual_room_with_gap,
    "crossroads": _crossroads,
}


def families() -> Tuple[str, ...]:
    """Семь семейств §10.2 в фиксированном порядке (детерминированная ротация generate)."""
    return tuple(_FAMILIES)


# ────────────────────────────────────────────────────────────────────────────
# Сборка сцены
# ────────────────────────────────────────────────────────────────────────────

def _token(tid: str, name: str, disposition: int, cell: Tuple[int, int],
           initiative: int, weapons: Sequence[Dict[str, Any]], hp: int,
           maneuvers: Sequence[Dict[str, Any]] = (),
           reach_ft: float = 5) -> Dict[str, Any]:
    tok = {"id": tid, "name": name, "disposition": disposition, "cell": list(cell),
           "hp": hp, "speed": 30, "damage": "1d8", "reachFt": reach_ft, "hitChance": 0.5,
           "initiative": initiative, "weapons": [dict(w) for w in weapons]}
    if maneuvers:
        tok["maneuvers"] = [dict(m) for m in maneuvers]
    return tok


def _assemble(family: str, variant: int, seed: int, spec: Dict[str, Any],
              prefix: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Общая сборка сцены: holdout и train отличаются только префиксом имени.

    `enemy_hp` / `enemy_reach` в spec — точечные переопределения по id врага (категории
    живучести и дальнобойный страж); по умолчанию hp=20, reachFt=5.
    """
    weapons = spec["weapons"]
    maneuvers = spec.get("maneuvers", ())
    name = f"{prefix}{family}_{int(variant):02d}"
    enemies = spec["enemies"]
    enemy_hp = spec.get("enemy_hp", {})
    enemy_reach = spec.get("enemy_reach", {})
    tokens = [_token("H", "Герой", -1, spec["hero"], 20, weapons, 40, maneuvers)]
    tokens += [_token(eid, f"Враг {eid}", 1, cell, 10 + i, _MELEE,
                      enemy_hp.get(eid, 20),
                      reach_ft=enemy_reach.get(eid, 5))
               for i, (eid, cell) in enumerate(enemies)]
    raw = {
        "comment": f"route-critical {family} variant={variant} seed={seed}",
        "scene": {"width": spec["cols"] * GRID, "height": spec["rows"] * GRID,
                  "gridSize": GRID},
        "target": enemies[0][0],
        "walls": spec["walls"],
        "tokens": tokens,
        "hero": {"id": "H", "speed": 30, "weapons": [dict(w) for w in weapons],
                 "maneuvers": [dict(m) for m in maneuvers]},
    }
    params = {
        "seed": seed, "variant": int(variant), "family": family, "group_id": name,
        "field": [spec["rows"], spec["cols"]], "n_walls": len(spec["walls"]),
        "hero_cell": list(spec["hero"]), "target": enemies[0][0],
        "weapon_mode": spec.get("weapon_mode", spec["mode"]),
        "budget": float(spec.get("budget", 30)),
        "expect": spec["expect"],
    }
    return name, raw, params


def build(family: str, variant: int = 0, seed: int = 0
          ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """(имя, arena-raw, params) — одна holdout-сцена; один вход -> один выход."""
    if family not in _FAMILIES:
        raise ValueError(f"неизвестное семейство: {family!r}")
    return _assemble(family, int(variant), seed, _FAMILIES[family](int(variant)), ROUTE_PREFIX)


def generate(count: int, seed: int,
             families: Sequence[str] = ()
             ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """count сцен: семейства ротируются, вариант растёт на каждом круге (имена уникальны)."""
    fams = tuple(families) or _FAMILIES.keys()
    unknown = set(fams) - set(_FAMILIES)
    if unknown:
        raise ValueError(f"неизвестные семейства: {sorted(unknown)}")
    out: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(int(count)):
        family = tuple(fams)[i % len(fams)]
        out.append(build(family, i // len(fams), seed))
    return out


# ────────────────────────────────────────────────────────────────────────────
# Тренировочные семейства (D10): дистанции старта и категории живучести.
# Это НЕ holdout: имена с префиксом tr_route_, dataset.is_independent() = False.
# В _FAMILIES не входят, поэтому families() и holdout-ротация не меняются.
# ────────────────────────────────────────────────────────────────────────────

TRAIN_PREFIX = "tr_route_"
TRAIN_ROWS, TRAIN_COLS = 12, 14
TRAIN_BASE = {"rows": TRAIN_ROWS, "cols": TRAIN_COLS, "weapons": _MELEE,
              "maneuvers": _MANEUVERS, "mode": "melee", "weapon_mode": "melee"}


def _duel_distance(v: int) -> Dict[str, Any]:
    """Лестница стартовой дистанции: d = 2..9. Одна цель, hp 20 (не убивается одной атакой)."""
    d = 2 + int(v) % 8
    expect = "route_found" if d > 1 else "already_in_goal"
    return {**TRAIN_BASE, "walls": [], "hero": (5, 1), "enemies": [("E1", (5, 1 + d))],
            "enemy_hp": {"E1": 20}, "expect": expect}


def _duel_tiers(v: int) -> Dict[str, Any]:
    """Категории живучести: hp 4 (одна ожидаемая атака) / 9 и 14 (несколько) / 30 (устойчивый).

    v0..3 — старт на дистанции 4 (сближение); v4..5 — вплотную (атака на месте).
    v>=6 циклически повторяет шесть раскладок (раньше падал IndexError).
    """
    v = int(v) % 6
    if v <= 3:
        distance, hp = 4, (4, 9, 14, 30)[v]
    else:
        distance, hp = 1, (4, 30)[v - 4]
    expect = "already_in_goal" if distance <= 1 else "route_found"
    return {**TRAIN_BASE, "walls": [], "hero": (5, 1),
            "enemies": [("E1", (5, 1 + distance))], "enemy_hp": {"E1": hp},
            "expect": expect}


def _duo_mixed(v: int) -> Dict[str, Any]:
    """Две цели разной живучести: E1 убивается одной атакой (hp 4), E2 устойчив (hp 30)."""
    v = int(v)
    positions = [((5, 4), (7, 4)), ((5, 4), (5, 6)),
                 ((4, 3), (7, 5)), ((5, 3), (8, 5))]
    e1, e2 = positions[v % len(positions)]
    return {**TRAIN_BASE, "walls": [], "hero": (5, 1),
            "enemies": [("E1", e1), ("E2", e2)],
            "enemy_hp": {"E1": 4, "E2": 30}, "expect": "route_found"}


# ────────────────────────────────────────────────────────────────────────────
# Новые тренировочные семейства навигационной сложности (D11).
# Это НЕ holdout: имена с префиксом tr_nav_, dataset.is_independent() = False.
# В _FAMILIES не входят, поэтому families() и holdout-ротация не меняются.
# Каждая геометрия уникальна по canonical_geometry_hash.
# ────────────────────────────────────────────────────────────────────────────

NAV_PREFIX = "tr_nav_"
NAV_BASE = {"rows": 14, "cols": 16, "weapons": _MELEE,
            "maneuvers": _MANEUVERS, "mode": "melee", "weapon_mode": "melee"}


def _nav_long_corridor(v: int) -> Dict[str, Any]:
    """Длинный коридор с препятствиями на пути. Variant определяет позицию и количество стен."""
    rows, cols = 14 + v % 3, 20 + (v % 5) * 2
    # Два длинных коридора соединены вертикальными переходами
    walls: List[Dict[str, Any]] = []
    
    if v < 2:
        # Вариант A: два горизонтальных коридора с одним переходом
        top_r, bot_r = 3 + v * 2, 8 + v
        walls += _hline(top_r, 1, cols - 1) + _hline(top_r + 3, 1, cols - 1)
        walls += _hline(bot_r, 1, cols - 1) + _hline(bot_r + 3, 1, cols - 1)
        door_col = 5 + v * 2
        walls += _vline(door_col, 0, top_r + 3)
        walls += _vline(door_col, bot_r, bot_r + 4, skip=(door_col - 1,))
        walls += _vline(cols // 2, top_r + 3, bot_r, skip=(cols // 2,))
    else:
        # Вариант B: три коридора с перекрёстками
        r1, r2, r3 = 2, 6, 10
        walls += _hline(r1, 1, cols - 1) + _hline(r1 + 2, 1, cols - 1)
        walls += _hline(r2, 1, cols - 1) + _hline(r2 + 2, 1, cols - 1)
        walls += _hline(r3, 1, cols - 1) + _hline(r3 + 2, 1, cols - 1)
        # Вертикальные переходы смещаются по variant
        d1 = 4 + v % 5
        d2 = 10 + (v * 3) % 6
        walls += _vline(d1, r1 + 2, r2, skip=(d1,))
        walls += _vline(d2, r2 + 2, r3, skip=(d2,))
    
    # Боковые стены всегда
    walls += _vline(0, 0, rows) + _vline(cols - 1, 0, rows)
    
    hero = (rows // 4, 1)
    enemy = (rows * 3 // 4, cols - 2)
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_obstacle_avoid(v: int) -> Dict[str, Any]:
    """Обход крупного препятствия (стена с одним проходом). Variant меняет позицию и форму."""
    rows, cols = 14 + v % 2, 16 + v % 3
    
    # Позиция стены меняется по variant: col 7/8/9 или вертикальная/горизонтальная
    if v < 2:
        # Вертикальная стена с одним проходом (позиция зависит от variant)
        wall_col = 7 + v
        gap_row = 4 + v * 2
        walls: List[Dict[str, Any]] = _vline(wall_col, 0, rows, skip=(gap_row,))
        
        # Помеха в комнате с героем (заставляет обход)
        if v == 0:
            walls += _hline(3, 1, wall_col - 2) + _vline(wall_col - 3, 2, 5)
        else:
            walls += _hline(rows // 2, 1, wall_col - 2) + _vline(wall_col - 4, rows // 2 - 1, rows // 2 + 2)
        
        # Помеха в комнате с врагом
        if v == 0:
            walls += _hline(rows - 3, wall_col + 2, cols - 2)
        else:
            walls += _vline(cols - 4, rows // 2, rows - 3)
        
        hero = (3, 2)       # левая комната
        enemy = (rows - 4, cols - 3)  # правая комната
    
    elif v < 4:
        # Горизонтальная стена с одним проходом (variant определяет позицию и размер комнаты)
        gap_col = 6 + v % 3
        
        if v == 2:
            wall_row = 5
            # _hline не поддерживает skip — создаём вручную
            walls = []
            for c in range(cols):
                if c != gap_col:
                    walls.append(_wall(f"hw_{wall_row}_{c}", c * GRID, wall_row * GRID,
                                       (c + 1) * GRID, wall_row * GRID))
            # Вертикальные перегородки создают "комнаты" сверху и снизу
            walls += _vline(3, wall_row + 1, rows - 2)   # слева от стены вниз
            walls += _hline(rows - 4, 0, cols // 2)       # дно левой комнаты
        else:
            wall_row = 7
            # _hline не поддерживает skip — создаём вручную
            walls = []
            for c in range(cols):
                if c != gap_col:
                    walls.append(_wall(f"hw_{wall_row}_{c}", c * GRID, wall_row * GRID,
                                       (c + 1) * GRID, wall_row * GRID))
            # Вертикальные перегородки справа от стены вверх
            walls += _vline(cols - 4, 0, wall_row - 1)    # справа от стены вверх
            walls += _hline(3, cols // 2, cols - 1)       # потолок правой комнаты
        
        hero = (wall_row + 2 if v == 2 else rows - 3, 2)
        enemy = (rows - wall_row - 2 if v == 2 else 1, cols - 2)
    
    else:
        # L-образная стена с одним проходом — обход по периметру
        mid_col = cols // 2 + v % 3
        mid_row = rows // 2 + (v * 2) % 4
        
        walls = (_vline(mid_col, 0, min(mid_row + 1, rows))      # вертикаль сверху до середины
                 + _hline(min(mid_row, rows - 1), mid_col, cols - 1))  # горизонталь от середины вправо
        
        hero = (rows - 3, 1)   # левый нижний угол — далеко от стены
        enemy = (1, cols - 2)  # правый верхний угол — за стеной
    
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_s_curve(v: int) -> Dict[str, Any]:
    """S-образный маршрут через серию поворотов. Variant меняет количество и позицию зигзагов."""
    rows = 16 + v % 3
    cols = 18 + (v * 2) % 5
    
    walls: List[Dict[str, Any]] = []
    
    # Внешний периметр с входом слева внизу и выходом справа вверху
    top = _hline(0, v % 3, cols)       # верх (вход смещается по variant)
    bot = _hline(rows - 1, 0, cols - 2 - v % 2)   # низ (выход зависит от variant)
    left_bot = _vline(0, rows // 3 + v % 2, rows)  # лево снизу
    right_top = _vline(cols - 1, 0, rows // 2 + v % 2)  # право сверху
    
    walls += top + bot + left_bot + right_top
    
    # S-образные перегородки: variant определяет количество и позицию зигзагов
    mid_col = cols // 2 + (v - 1) % 3
    num_layers = 2 + v % 3  # 2, 3 или 4 слоя
    
    for layer_idx in range(num_layers):
        base_r = 2 + layer_idx * ((rows - 6) // max(num_layers, 1))
        
        if v < 3:
            # Чётные variant: Z-форма (вниз → вправо → вверх)
            r_start = min(base_r, rows - 4)
            walls += _vline(mid_col + layer_idx % 2, r_start, 
                          min(r_start + 4, rows))
            if base_r < rows - 6:
                walls += _hline(min(r_start + 3, rows), mid_col + layer_idx % 2,
                              min(mid_col + layer_idx % 2 + 5, cols))
        else:
            # Нечётные variant: обратная Z-форма (вверх → влево → вниз)
            r_end = max(base_r - 1, 3)
            walls += _vline(mid_col - layer_idx % 2, r_end, 
                          min(base_r + 2, rows))
            if base_r > 4:
                walls += _hline(r_end, max(mid_col - layer_idx % 2 - 4, 1),
                              mid_col - layer_idx % 2)
    
    hero = (rows - 3, v % 3 + 1)   # вход снизу слева (смещается по variant)
    enemy = (v % 2 + 2, cols - 3)  # выход сверху справа
    
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_multi_alternative(v: int) -> Dict[str, Any]:
    """Три альтернативных пути через стену с тремя проходами. Variant меняет позицию всех дверей."""
    rows = 14 + v % 2
    cols = 16 + (v * 3) % 5
    
    # Три двери в разных рядах — каждая зависит от variant
    door_rows = [
        2 + v,                    # первая дверь смещается на каждый variant
        7 + (v * 2) % 4,          # вторая дверь: 7/9/11/13 → ограничено rows
        min(10 + (v * 3), rows - 2)  # третья дверь внизу
    ]
    
    walls: List[Dict[str, Any]] = []
    
    # Стена с тремя проходами
    for r in range(rows):
        if r not in door_rows:
            walls.append(_wall(f"wd_{r}", 8 * GRID, r * GRID,
                               9 * GRID, (r + 1) * GRID))
    
    # Дополнительные стены внутри комнат для навигационной сложности
    left_room = _hline(2, 0, 7) + _vline(3, 1, 4)   # Помеха в левой комнате
    
    if v < 2:
        right_room = _hline(rows - 3, 9, cols - 1) + _vline(cols - 3, rows - 5, rows - 2)
    else:
        mid_col = cols // 2
        right_room = (_hline(4, mid_col, cols - 1) 
                      + _vline(mid_col, 0, min(rows // 2, 7)))
    
    walls += left_room + right_room
    
    hero = (3, 2)       # левая комната
    enemy = (rows - 4, cols - 3)  # правая комната
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_dead_end_return(v: int) -> Dict[str, Any]:
    """Тупик с необходимостью возврата. Герой в тупике, цель снаружи."""
    rows = 14 + v % 2
    cols = 16 + (v * 3) % 5
    
    walls: List[Dict[str, Any]] = []
    
    # Комната-тупик (rows ~8..rows-1, cols 2..5) — открыта только вверх через door_row
    door_row = 7 + v % 3
    room_walls = (_hline(rows - 1, 2, 6)      # дно тупика
                  + _vline(2, door_row + 1, rows)     # лево тупика (от потолка вниз)
                  + _vline(5, door_row + 1, rows))    # право тупика
    
    # Основная комната: rows 0..door_row с помехами
    main_walls = (_hline(door_row, 2, 6)   # потолок тупика (с дверью)
                  + _vline(0, 0, door_row + 1)  # лево основной комнаты
                  + _vline(cols - 1, 0, door_row + 1))  # право
    
    walls += room_walls + main_walls
    
    # Помеха в основной комнате (заставляет обход к двери)
    obs_r = 3 + v % 4
    if v < 2:
        obstacle_h = _hline(obs_r, 6, cols // 2)
        obstacle_v = _vline(cols // 2, max(0, obs_r - 1), min(rows, obs_r + 2))
    else:
        # Variant 2+: помеха смещается вправо и вниз
        obs_c = 8 + v % 3
        obstacle_h = _hline(obs_r, obs_c, cols // 2 + 2)
        obstacle_v = _vline(obs_c, max(0, obs_r - 1), min(rows, obs_r + 2))
    
    walls += list(obstacle_h) if isinstance(obstacle_h, list) else [obstacle_h]
    walls += list(obstacle_v) if isinstance(obstacle_v, list) else [obstacle_v]
    
    hero = (rows - 3, 3)       # внутри тупика
    enemy = (door_row // 2, cols - 3)  # основная комната далеко
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_long_approach(v: int) -> Dict[str, Any]:
    """Многоходовое сближение через длинный лабиринт. Hero далеко от цели."""
    rows = 16 + v % 4   # Размер меняется по variant (16..19)
    cols = 20 + (v * 3) % 7
    
    walls: List[Dict[str, Any]] = []
    
    # Лабиринт из горизонтальных стен с дверными проёмами
    for r in range(1, rows - 1):
        door_col = 4 + ((r * (v + 2)) % cols) // max((v + 1), 1)  # Дверь зависит от variant
        if r < rows // 2:
            # _hline не поддерживает skip — создаём вручную с пропуском двери
            for c in range(cols):
                if c != door_col:
                    walls.append(_wall(f"hw_{r}_{c}", c * GRID, r * GRID,
                                       (c + 1) * GRID, r * GRID))
    
    # Вертикальные перегородки для навигационной сложности (смещаются по variant)
    offset = v * 3 % 5
    for c in range(3 + offset, cols - 1, max(4, 5 - v % 2)):
        start_r = ((c + v) % rows) // 2
        end_r = min(start_r + 3 + v % 2, rows - 1)
        walls += _vline(c, start_r, end_r)
    
    hero = (rows - 3, 1 + v % 2)   # нижний левый угол (смещается по variant)
    enemy = (2, cols - 3 - v % 2)  # верхний правый угол
    
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)],
            "weapons": _MELEE, "mode": "melee", "expect": "route_found"}


def _nav_chokepoint_oa_train(v: int) -> Dict[str, Any]:
    """Узкий проход с OA-риском для обучения. Variant меняет позицию и конфигурацию."""
    rows = 14 + v % 2
    cols = 16 + (v * 3) % 5
    
    # Позиция двери меняется по variant: col 7/9/8/10/6 — все уникальны для v=0..4.
    # v>=5 циклически повторяет пять раскладок (раньше падал IndexError).
    door_col = 7 + [0, 2, -1, 3, 1][v % 5]
    
    walls: List[Dict[str, Any]] = []
    
    if v < 3:
        # Вариант A: одна стена с одним проходом + парапет стража
        door_row = 5 + (v * 2) % 4
        
        for r in range(rows):
            if r != door_row:
                walls.append(_wall(f"wd_{r}", door_col * GRID, r * GRID,
                                   (door_col + 1) * GRID, (r + 1) * GRID))
        
        # Парапет стража за стеной (reach=2, sight через парапет но не может быть достигнут за ход)
        low_wall = _low_wall("bal", door_col - 1, 5 * GRID, door_col + 3, 5 * GRID)
    else:
        # Вариант B: две стены с перекрёстком — нужно пройти через два chokepoint'а
        wall1_col = 6 + v % 2
        wall2_col = 10 + (v * 3) % 4
        
        door_row_1 = 5 + v % 3
        for r in range(rows):
            if r != door_row_1:
                walls.append(_wall(f"wd_{r}", wall1_col * GRID, r * GRID,
                                   (wall1_col + 1) * GRID, (r + 1) * GRID))
        
        door_row_2 = 8 + v % 3
        for r in range(rows):
            if r != door_row_2:
                walls.append(_wall(f"wd2_{r}", wall2_col * GRID, r * GRID,
                                   (wall2_col + 1) * GRID, (r + 1) * GRID))
        
        low_wall = None
    
    hero = (door_col if v < 3 else wall1_col, 1)       # перед первой стеной
    enemy = (door_col if v < 3 else wall2_col, rows - 2)   # за последней стеной
    
    return {"rows": rows, "cols": cols, 
            "walls": walls + ([low_wall] if low_wall and isinstance(low_wall, dict) else []),
            "hero": hero,
            "enemies": [("E1", enemy)],
            "enemy_reach": {f"E{v % 2 + 1}": 10},  # Страж reach=2 (reachFt=10)
            "weapons": _MELEE, "maneuvers": _MANEUVERS, 
            "mode": "melee", "expect": "route_found"}


_NAV_FAMILIES = {
    "nav_long_corridor": _nav_long_corridor,
    "nav_obstacle_avoid": _nav_obstacle_avoid,
    "nav_s_curve": _nav_s_curve,
    "nav_multi_alternative": _nav_multi_alternative,
    "nav_dead_end_return": _nav_dead_end_return,
    "nav_long_approach": _nav_long_approach,
    "nav_chokepoint_oa_train": _nav_chokepoint_oa_train,
}


def nav_families() -> Tuple[str, ...]:
    """Тренировочные семейства навигационной сложности (фиксированный порядок)."""
    return tuple(_NAV_FAMILIES)


def build_nav(family: str, variant: int = 0, seed: int = 0
              ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """(имя, arena-raw, params) тренировочной сцены навигационной сложности."""
    if family not in _NAV_FAMILIES:
        raise ValueError(f"неизвестное nav-семейство: {family!r}")
    return _assemble(family, int(variant), seed,
                     _NAV_FAMILIES[family](int(variant)), NAV_PREFIX)


def generate_nav(count: int, seed: int,
                 families: Sequence[str] = ()
                 ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """count тренировочных nav-сцен: семейства ротируются."""
    fams = tuple(families) or tuple(_NAV_FAMILIES)
    unknown = set(fams) - set(_NAV_FAMILIES)
    if unknown:
        raise ValueError(f"неизвестные nav-семейства: {sorted(unknown)}")
    out: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(int(count)):
        family = fams[i % len(fams)]
        out.append(build_nav(family, i // len(fams), seed))
    return out

# ────────────────────────────────────────────────────────────────────────────
# Тренировочные семейства (D10): дистанции старта и категории живучести.
# Это НЕ holdout: имена с префиксом tr_route_, dataset.is_independent() = False.
# В _FAMILIES не входят, поэтому families() и holdout-ротация не меняются.
# ────────────────────────────────────────────────────────────────────────────

_TRAIN_FAMILIES = {
    "duel_distance": _duel_distance,
    "duel_tiers": _duel_tiers,
    "duo_mixed": _duo_mixed,
}


def train_families() -> Tuple[str, ...]:
    """Тренировочные семейства в фиксированном порядке (детерминированная ротация)."""
    return tuple(_TRAIN_FAMILIES)


def build_train(family: str, variant: int = 0, seed: int = 0
                ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """(имя, arena-raw, params) тренировочной сцены; префикс tr_route_ (не holdout)."""
    if family not in _TRAIN_FAMILIES:
        raise ValueError(f"неизвестное тренировочное семейство: {family!r}")
    return _assemble(family, int(variant), seed,
                     _TRAIN_FAMILIES[family](int(variant)), TRAIN_PREFIX)


def generate_train(count: int, seed: int,
                   families: Sequence[str] = ()
                   ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """count тренировочных сцен: семейства ротируются, вариант растёт на каждом круге."""
    fams = tuple(families) or tuple(_TRAIN_FAMILIES)
    unknown = set(fams) - set(_TRAIN_FAMILIES)
    if unknown:
        raise ValueError(f"неизвестные тренировочные семейства: {sorted(unknown)}")
    out: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(int(count)):
        family = fams[i % len(fams)]
        out.append(build_train(family, i // len(fams), seed))
    return out


def manifest(scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
             seed: int) -> Dict[str, Any]:
    """Единый источник происхождения holdout: base_seed + params каждой сцены (§10.2)."""
    return {"base_seed": seed, "count": len(scenes),
            "scenarios": [{"name": name, "group_id": params["group_id"],
                           "seed": params["seed"], "family": params["family"],
                           "params": params}
                          for name, _raw, params in scenes]}


def write_manifest(path: str, scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
                   seed: int) -> Dict[str, Any]:
    """Манифест на диск (JSON); не пишет сами арены — они живут в памяти генератора."""
    data = manifest(scenes, seed)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return data


# ────────────────────────────────────────────────────────────────────────────
# v4.4a rich training pool (preparatory stage): 2300 уникальных геометрий.
#
# Зачем отдельный слой, а не правка старых формул:
#   * legacy-варианты 0..N остаются бит-в-бит прежними (пилоты v4.3/v4.4a
#     воспроизводятся), а новый пул идёт через build_v44() и tr_v44_-имена;
#   * пул не может случайно пересечься со старым train/holdout: build_v44
#     всегда добавляет padding (>=1 клетка) и сдвиг, поэтому размеры сцены
#     отличаются от legacy;
#   * уникальность геометрии обеспечивается тремя детерминированными слоями:
#       1) полный набор legacy-раскладок семейства (period),
#       2) размер арены + сдвиг шаблона (padding),
#       3) 0..3 коротких внутренних стен, выбранных seeded-RNG по (family, idx).
#     Итоговый набор хешей проверяет scenario_pool_v44.build_pool(), а не
#     «на глаз»: дубликат или невалидный маршрут отбрасываются.
# ────────────────────────────────────────────────────────────────────────────

V44_PREFIX = "tr_v44_"
V44_UNREACHABLE = "nav_unreachable_train"

# Безопасные периоды: первые N вариантов дают N разных геометрий (или полный
# набор различных раскладок). Для long_approach первый дубль — v=584.
_NAV_BASE_PERIOD: Dict[str, int] = {
    "nav_long_corridor": 32,
    "nav_obstacle_avoid": 10,
    "nav_s_curve": 33,
    "nav_multi_alternative": 20,
    "nav_dead_end_return": 62,
    "nav_long_approach": 584,
    "nav_chokepoint_oa_train": 5,
}
_TRAIN_BASE_PERIOD: Dict[str, int] = {
    "duel_distance": 8,
    "duel_tiers": 6,
    "duo_mixed": 4,
}
_UNREACHABLE_PERIOD = 6


def _nav_unreachable_train(v: int) -> Dict[str, Any]:
    """Герой и цель физически разделены сплошной стеной: маршрута быть не должно."""
    v = int(v) % _UNREACHABLE_PERIOD
    rows, cols = 10 + v % 3, 10 + (v * 2) % 4
    wall_col = cols // 2
    walls = _vline(wall_col, 0, rows)          # насквозь, без двери
    hero = (rows // 2, 1)
    enemy = (rows // 2, cols - 2)
    return {"rows": rows, "cols": cols, "walls": walls, "hero": hero,
            "enemies": [("E1", enemy)], "weapons": _MELEE, "mode": "melee",
            "expect": "route_blocked"}


def v44_families() -> Dict[str, str]:
    """family -> source для нового пула (порядок фиксирован)."""
    out: Dict[str, str] = {}
    for fam in _NAV_BASE_PERIOD:
        out[fam] = "nav"
    out[V44_UNREACHABLE] = "unreachable"
    for fam in _TRAIN_BASE_PERIOD:
        out[fam] = "train"
    return out


def _v44_source(family: str) -> str:
    fams = v44_families()
    if family not in fams:
        raise ValueError(f"неизвестное v4.4-семейство: {family!r}")
    return fams[family]


def v44_period(family: str) -> int:
    if family == V44_UNREACHABLE:
        return _UNREACHABLE_PERIOD
    if family in _NAV_BASE_PERIOD:
        return _NAV_BASE_PERIOD[family]
    if family in _TRAIN_BASE_PERIOD:
        return _TRAIN_BASE_PERIOD[family]
    raise ValueError(f"неизвестное v4.4-семейство: {family!r}")


def _seg_key(ax: int, ay: int, bx: int, by: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    return tuple(sorted(((int(ax), int(ay)), (int(bx), int(by)))))  # type: ignore[return-value]


def _v44_obstacles(family: str, idx: int, rows: int, cols: int,
                   base_walls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """1..3 коротких внутренних стен; seeded-RNG делает раскладку детерминированной.

    Минимум одна новая стена гарантирует, что сцена НЕ совпадает с legacy-геометрией
    (и, значит, не пересекается с v4.3/v4.4a train). Стена не добавляется, если такая
    грань уже есть в шаблоне; цикл продолжается до набора n.
    """
    n = 1 + int(idx) % 3
    rng = random.Random(f"v44:{family}:{int(idx)}")
    existing = {_seg_key(w["points"]["A"]["x"], w["points"]["A"]["y"],
                         w["points"]["B"]["x"], w["points"]["B"]["y"])
                for w in base_walls if w.get("points")}
    candidates: List[Tuple[str, int, int]] = []
    for r in range(1, rows):
        for c in range(cols):
            candidates.append(("h", r, c))
    for c in range(1, cols):
        for r in range(rows):
            candidates.append(("v", c, r))
    rng.shuffle(candidates)
    out: List[Dict[str, Any]] = []
    for kind, a, b in candidates:
        if kind == "h":
            ax, ay, bx, by = b * GRID, a * GRID, (b + 1) * GRID, a * GRID
        else:
            ax, ay, bx, by = a * GRID, b * GRID, a * GRID, (b + 1) * GRID
        key = _seg_key(ax, ay, bx, by)
        if key in existing:
            continue
        out.append(_wall(f"v44o_{int(idx)}_{kind}_{a}_{b}", ax, ay, bx, by))
        existing.add(key)
        if len(out) >= n:
            break
    if len(out) != n:  # pragma: no cover - tiny arenas still have enough edges
        raise RuntimeError("not enough free edges for %s idx=%d" % (family, idx))
    return out


def _v44_spec(family: str, idx: int) -> Dict[str, Any]:
    """Спецификация сцены: legacy-раскладка + 1..3 новых внутренних стены.

    Размер арены, стартовые клетки и семантика семейства берутся из legacy-шаблона
    без изменений. Padding не используется: он ломал сцены, где стена упиралась в
    границу арены (недостижимость обходилась по новой пустой полосе).
    """
    source = _v44_source(family)
    base_v = int(idx) % v44_period(family)
    if source == "nav":
        spec = dict(_NAV_FAMILIES[family](base_v))
    elif source == "train":
        spec = dict(_TRAIN_FAMILIES[family](base_v))
    else:
        spec = dict(_nav_unreachable_train(base_v))

    rows0, cols0 = int(spec["rows"]), int(spec["cols"])
    walls = list(spec.get("walls") or [])
    walls += _v44_obstacles(family, idx, rows0, cols0, walls)

    shifted = dict(spec)
    shifted["walls"] = walls
    return shifted



def _compute_expected_status(raw: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
    """Compute the real PathModule status for a built v4.4a scene.

    Legacy builders may declare expect="route_found" even when geometry blocks the
    path (known issue for some corridor / fork variants). We override the declared
    value here so training-phase labels are always self-consistent: teacher outputs
    never contradict PathModule's actual finding.
    """
    try:
        payload = arena.build_payload(raw, params.get("name") or "")
        ctx = BattleContext.from_payload(payload)
        targets = ctx.hostile_targets()
        if not targets or not ctx.weapons:
            return None
        route = PathModule(ctx).route(targets[0].id, float(ctx.speed_steps),
                                      params.get("weapon_mode") or "melee")
        return route.status.value
    except Exception:  # noqa: BLE001
        return None


def build_v44(family: str, variant: int = 0, seed: int = 0
              ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """(имя, arena-raw, params) тренировочной сцены v4.4a с уникальной геометрией.

    `params["expect"]` holds the legacy builder's intent; `params["declared_expect"]`
    is set by `build_pool` after PathModule confirms reality. This keeps build_v44
    fast (~ms) — heavy PathModule check is done in batch by scenario_pool_v44.
    """
    name, raw, params = _assemble(family, int(variant), seed, _v44_spec(family, int(variant)),
                                   V44_PREFIX)
    return name, raw, params

