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
from typing import Any, Dict, List, Sequence, Tuple

from arent import scenario_layout as sl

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
    # Стена с единственной дверью; страж (E2) стоит в reach у героя и провоцирует OA.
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


_FAMILIES = {
    "corridor_long": _corridor_long,
    "dead_end": _dead_end,
    "u_shape": _u_shape,
    "multi_path": _multi_path,
    "unreachable": _unreachable,
    "chokepoint_oa": _chokepoint_oa,
    "range_los": _range_los,
}


def families() -> Tuple[str, ...]:
    """Семь семейств §10.2 в фиксированном порядке (детерминированная ротация generate)."""
    return tuple(_FAMILIES)


# ────────────────────────────────────────────────────────────────────────────
# Сборка сцены
# ────────────────────────────────────────────────────────────────────────────

def _token(tid: str, name: str, disposition: int, cell: Tuple[int, int],
           initiative: int, weapons: Sequence[Dict[str, Any]], hp: int,
           maneuvers: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    tok = {"id": tid, "name": name, "disposition": disposition, "cell": list(cell),
           "hp": hp, "speed": 30, "damage": "1d8", "reachFt": 5, "hitChance": 0.5,
           "initiative": initiative, "weapons": [dict(w) for w in weapons]}
    if maneuvers:
        tok["maneuvers"] = [dict(m) for m in maneuvers]
    return tok


def build(family: str, variant: int = 0, seed: int = 0
          ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """(имя, arena-raw, params) — одна сцена семейства; один вход -> один выход."""
    if family not in _FAMILIES:
        raise ValueError(f"неизвестное семейство: {family!r}")
    spec = _FAMILIES[family](int(variant))
    weapons = spec["weapons"]
    maneuvers = spec.get("maneuvers", ())
    name = f"{ROUTE_PREFIX}{family}_{int(variant):02d}"
    enemies = spec["enemies"]
    tokens = [_token("H", "Герой", -1, spec["hero"], 20, weapons, 40, maneuvers)]
    tokens += [_token(eid, f"Враг {eid}", 1, cell, 10 + i, _MELEE, 20)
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
