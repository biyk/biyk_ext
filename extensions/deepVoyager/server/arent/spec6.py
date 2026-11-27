# arent/spec6.py — контракт SCHEMA=6: 33×33×9 spatial encoder + стратегические path-признаки.
#
# Схема 6 добавляет к v5:
#   1) grid расширяется с 11×11 до 33×33 и становится multi-channel (9 каналов),
#      чтобы сеть видела топологию карты вокруг героя в деталях;
#   2) me получает +5 стратегических признаков пути до закреплённой цели
#      (pathExists, pathCost, pathProgress, reachableThisTurn, distToTargetCells);
#   3) target slot получает +3 признака (pathExistsToTarget, pathCostToTarget,
#      reachableThisTurn) — стратегический взгляд на каждую цель из слота.
#
# State layout для encode_v6: flat_state (≈410) Идёт ПЕРЕД grid-блоком; grid-flat (9801)
# В КОНЦЕ state. Это позволяет obs0 строить обнулением route-канала без пересчёта
# остального state. Ключевое свойство: grid_offset = len(flat_state).
#
# Головы cells/targets/weapons/maneuvers — те же размеры что v5; меняется только
# состояние (state). Action space schema 6 = v5 (joint.legal_mask_v5 подходит).
from typing import Dict

from arent import spec, spec5

SCHEMA = 6

# Версия признаков v6: своя нумерация.
FEATURES_VERSION = 1

# ─── Stage 6: истинная 3D-комбинация target × action × mode ─────────────────────
# Ось режимов фиксирована и совпадает с planner.armament._MODES (единственный источник
# правды capabilities). Порядок значим: он задаёт индекс третьего измерения combo_mask.
from planner.armament import _MODES as MODES  # noqa: E402
MODE_INDEX = {m: i for i, m in enumerate(MODES)}
COMBO_RANK = 3                  # combo_mask[T][A][M]; старые 2D-чекпойнты несовместимы

# ─── Сетка 33×33×9 каналов ──────────────────────────────────────────────────────
GRID_R = 16                      # радиус поля: 2*16+1 = 33 клетки по каждой оси
GRID_SIZE = 2 * GRID_R + 1       # 33
GRID_CHANNELS = 9                # wall/enemy/ally/other/target/route/threat/terrain_cost/cover
GRID_FLAT = GRID_SIZE * GRID_SIZE * GRID_CHANNELS  # 9801

# Каналы (порядок фиксирован, код должен следовать):
#  0: wall     — непроходимо (1.0) / проходимо (0.0)
#  1: enemy    — враг (1.0) в клетке
#  2: ally     — союзник (1.0) в клетке
#  3: other    — прочий токен (1.0)
#  4: target   — закреплённая стратегическая цель (1.0)
#  5: route    — маршрут PathModule (1.0). Заполняется ТОЛЬКО в obs1; в obs0 = 0.0 повсюду.
#  6: threat   — клетка под melee-threat живого врага (1.0)
#  7: terrain_cost — нормированная стоимость: 1→0.5, 2→1.0 (константа пока terrain не реализован)
#  8: cover    — укрытие: 0 / 0.5 / 1.0; данных нет → 0.0
GRID_CHANNEL_NAMES = (
    "wall", "enemy", "ally", "other", "target", "route", "threat", "terrain_cost", "cover"
)

# ─── Признаки me +5 к v5 ─────────────────────────────────────────────────────────
# ME_FEATURES6 = spec.ME_FEATURES (25 шт) + path-* признаки.
# Индекс 24 = pathMarked (schema 5). Новые: 25-29.
ME_FEATURES6: tuple = spec.ME_FEATURES + (
    "pathExists",        # 25: есть ли маршрут до закреплённой цели (1/0)
    "pathCost",          # 26: стоимость полного маршрута (норма / speedSteps)
    "pathProgress",      # 27: уменьшение remaining cost за последний ход (>0 значит улучшается)
    "reachableThisTurn", # 28: цель достижима за этот ход (1/0)
    "distToTargetCells", # 29: расстояние по прямой до клетки цели (норма / D_SCALE)
)

# ─── Признаки target slot +3 к v5 ───────────────────────────────────────────────
# ENEMY_FEATURES5 = spec.ENEMY_FEATURES (22 шт). v5 не менял эти признаки.
# Новые 3 признака добавляются в конец:
ENEMY_FEATURES6: tuple = spec.ENEMY_FEATURES + (
    "pathExistsToTarget",  # 22: можно ли добраться до ЭТОЙ цели (1/0)
    "pathCostToTarget",    # 23: стоимость пути до цели (норма)
    "reachableThisTurn",   # 24: достижима ли цель за текущий ход (1/0)
)

# ─── Группы слотов — наследуются от v5 ───────────────────────────────────────────
CELL6_FEATURES: tuple = spec5.CELL5_FEATURES        # без изменений
WEAPON_FEATURES6: tuple = spec5.WEAPON_FEATURES5    # без изменений
RESOURCE_FEATURES: tuple = spec5.RESOURCE_FEATURES  # без изменений

K_MOVEPLAN = spec5.K_MOVEPLAN
K_TARGETS = spec5.K_TARGETS
K_ALLIES = spec5.K_ALLIES
K_WEAPONS = spec5.K_WEAPONS
PATCH_R = spec5.PATCH_R
PATCH_SIZE = spec5.PATCH_SIZE
NONE_SLOT = spec5.NONE_SLOT
K_MANEUVERS = spec5.K_MANEUVERS
MANEUVER_NONE = spec5.MANEUVER_NONE


def dims6() -> Dict[str, int]:
    """Размерности v6: state = flat_base + GRID_FLAT, головы как v5."""
    # flat_base: me(25+5) + targets(K_TARGETS * 22+3) + allies(K_ALLIES * len(ALLY))
    #            + weapons((K_WEAPONS+1) * 11) + maneuvers(K_MANEUVERS+1 * 5)
    # Затем GRID_FLAT (9801).
    d = dict(spec5.dims5())
    d["schema"] = SCHEMA
    d["feat_version"] = FEATURES_VERSION
    d["combo_rank"] = COMBO_RANK        # версия контракта combo (3D против старого 2D)
    d["modes"] = len(MODES)             # ширина оси M в combo_mask
    d["grid_r"] = GRID_R
    d["grid_size"] = GRID_SIZE
    d["grid_channels"] = GRID_CHANNELS
    d["grid_flat"] = GRID_FLAT
    d["me_feat"] = len(ME_FEATURES6)
    d["enemy_feat"] = len(ENEMY_FEATURES6)
    # Переопределяем target_feat на расширенный набор v6 (специфичен для каждой цели)
    d["target_feat"] = len(ENEMY_FEATURES6)
    # state = old_state - old_me_feature_count - old_enemy_feature_count*K_TARGETS
    #         + new_me_count + new_enemy_count*K_TARGETS + grid_flat
    # Проще: flat часть + grid в конце.
    flat_state = (len(ME_FEATURES6)
                  + K_TARGETS * len(ENEMY_FEATURES6)
                  + K_ALLIES * len(spec.ALLY_FEATURES)
                  + (K_WEAPONS + 1) * len(spec.WEAPON_FEATURES)
                  + len(spec5.MANEUVER_FEATURES) * (K_MANEUVERS + 1))
    d["flat_state"] = flat_state
    d["state"] = flat_state + GRID_FLAT
    return d
