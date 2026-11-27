# tests/test_arent_encode_v6.py — спецификация схемы 6: размеры, каналы, path-фичи.
#
# RED-фаза этапа 6: проверяем контракт spec6/encode_v6 ДО написания реализации.
import pytest

from arent import spec, spec5, spec6


def test_schema_constant():
    assert spec6.SCHEMA == 6


def test_dims_shape():
    d = spec6.dims6()
    assert d["schema"] == 6
    assert d["grid_size"] == 33
    assert d["grid_channels"] == 9
    assert d["grid_flat"] == 33 * 33 * 9          # 9801
    assert d["feat_version"] == 1


def test_grid_channels_order():
    """Каналы идут в фиксированном порядке: wall/enemy/ally/other/target/route/threat/terrain_cost/cover."""
    expected = ("wall", "enemy", "ally", "other", "target", "route",
                "threat", "terrain_cost", "cover")
    assert spec6.GRID_CHANNEL_NAMES == expected
    assert len(spec6.GRID_CHANNEL_NAMES) == 9


def test_me_features_extended_by_5():
    """ME_FEATURES6 = spec.ME_FEATURES + 5 стратегических path-признаков."""
    assert len(spec6.ME_FEATURES6) == len(spec.ME_FEATURES) + 5
    extra = spec6.ME_FEATURES6[len(spec.ME_FEATURES):]
    assert extra == ("pathExists", "pathCost", "pathProgress",
                     "reachableThisTurn", "distToTargetCells")


def test_enemy_features_extended_by_3():
    """ENEMY_FEATURES6 = spec.ENEMY_FEATURES + 3 path-признака на цель."""
    assert len(spec6.ENEMY_FEATURES6) == len(spec.ENEMY_FEATURES) + 3
    extra = spec6.ENEMY_FEATURES6[len(spec.ENEMY_FEATURES):]
    assert extra == ("pathExistsToTarget", "pathCostToTarget", "reachableThisTurn")


def test_heads_inherit_from_v5():
    """Головы клеток/оружия/манёвров — побитово те же, что v5."""
    assert spec6.CELL6_FEATURES == spec5.CELL5_FEATURES
    assert spec6.WEAPON_FEATURES6 == spec5.WEAPON_FEATURES5
    assert spec6.RESOURCE_FEATURES == spec5.RESOURCE_FEATURES


def test_state_layout_flat_then_grid():
    """state = flat_base (≈410) + grid_flat (9801); grid_offset совпадает с шириной flat части."""
    d = spec6.dims6()
    flat = d["flat_state"]
    grid = d["grid_flat"]
    assert d["state"] == flat + grid
    # Проверим расчёт вручную
    expected_flat = (len(spec6.ME_FEATURES6)
                     + spec6.K_TARGETS * len(spec6.ENEMY_FEATURES6)
                     + spec6.K_ALLIES * len(spec.ALLY_FEATURES)
                     + (spec6.K_WEAPONS + 1) * len(spec.WEAPON_FEATURES)
                     + len(spec5.MANEUVER_FEATURES) * (spec6.K_MANEUVERS + 1))
    assert d["flat_state"] == expected_flat


def test_dims_vs_spec6_consistent():
    """dims6() → согласованные ширины признаков для всех групп."""
    d = spec6.dims6()
    assert d["cell_feat"] == len(spec6.CELL6_FEATURES)
    assert d["weapon_feat"] == len(spec6.WEAPON_FEATURES6)
    assert d["maneuver_feat"] == len(spec5.MANEUVER_FEATURES)
    assert d["target_feat"] == len(spec6.ENEMY_FEATURES6)
    assert d["me_feat"] == len(spec6.ME_FEATURES6)
