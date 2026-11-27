# tests/test_arent_combo3d_compat.py — Stage E: совместимость выборки/чекпойнта/генератора.
#
# Пиннится approved-контракт Stage 6 (combo rank 3):
#   * dataset.assert_compatible отвергает старую 2D combo-маску и combo_label без mode_index;
#   * net._check_feature_compat отвергает старые v6-чекпойнты без combo_rank==3 / modes;
#   * gen_stream_v6 помечает новую версию генератора и не даёт записать 2D-пару в 3D-датасет.
import copy

import pytest

from arent import dataset, gen_stream_v6, net, spec6


def _sample_v6():
    """Минимальный синтетический пример v6 с корректными ширинами и 3D combo-маской."""
    d = spec6.dims6()
    return {
        "schema": spec6.SCHEMA,
        "feat_version": spec6.FEATURES_VERSION,
        "state": [0.0] * d["state"],
        "cells": [[0.0] * d["cell_feat"] for _ in range(d["cells"])],
        "targets": [[0.0] * d["target_feat"] for _ in range(d["targets"])],
        "weapons": [[0.0] * d["weapon_feat"] for _ in range(d["weapons"])],
        "maneuvers": [[0.0] * d["maneuver_feat"] for _ in range(d["maneuvers"])],
        "combo_label": {"target": 0, "weapon": 0, "mode": "melee", "mode_index": 0},
        "combo_mask": [[[1] + [0] * (len(spec6.MODES) - 1)
                        for _ in range(d["weapons"])]
                       for _ in range(d["targets"])],
        "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": spec6.MANEUVER_NONE},
        "value": 0.0,
    }


# ── dataset.assert_compatible ────────────────────────────────────────────────────
def test_assert_compatible_accepts_3d_combo():
    dataset.assert_compatible(_sample_v6())


def test_assert_compatible_rejects_2d_combo_mask():
    s = _sample_v6()
    s["combo_mask"] = [[1] * len(s["combo_mask"][0][0])
                       for _ in s["combo_mask"]]
    with pytest.raises(dataset.SchemaMismatch, match="combo_mask|3D|rank 2"):
        dataset.assert_compatible(s)


def test_assert_compatible_rejects_label_without_mode_index():
    s = _sample_v6()
    s["combo_label"] = {"target": 0, "weapon": 0, "mode": "melee"}
    with pytest.raises(dataset.SchemaMismatch, match="mode_index"):
        dataset.assert_compatible(s)


def test_assert_compatible_rejects_wrong_mode_axis_width():
    s = _sample_v6()
    s["combo_mask"] = [[row[:1] for row in t] for t in s["combo_mask"]]
    with pytest.raises(dataset.SchemaMismatch, match="combo_mask|modes|M"):
        dataset.assert_compatible(s)


# ── net._check_feature_compat ────────────────────────────────────────────────────
def _checkpoint(**overrides):
    dims = dict(spec6.dims6())
    dims.update(overrides)
    return {"schema": spec6.SCHEMA, "dims": dims}


def test_check_feature_compat_accepts_current_s6():
    net._check_feature_compat(_checkpoint(), "test")


def test_check_feature_compat_rejects_missing_combo_rank():
    dims = dict(spec6.dims6())
    dims.pop("combo_rank")
    with pytest.raises(ValueError, match="combo_rank"):
        net._check_feature_compat({"schema": spec6.SCHEMA, "dims": dims}, "test")


def test_check_feature_compat_rejects_2d_combo_rank():
    with pytest.raises(ValueError, match="combo_rank"):
        net._check_feature_compat(_checkpoint(combo_rank=2), "test")


def test_check_feature_compat_rejects_wrong_mode_count():
    with pytest.raises(ValueError, match="modes"):
        net._check_feature_compat(_checkpoint(modes=len(spec6.MODES) - 1), "test")


# ── generator version ────────────────────────────────────────────────────────────
def test_generator_version_marks_combo_rank_3():
    assert gen_stream_v6.COMBO_RANK == spec6.COMBO_RANK == 3
    assert "3d" in gen_stream_v6.GENERATOR_VERSION.lower()


def test_generator_config_carries_version_and_rank():
    cfg = gen_stream_v6._config_of(
        "ds", 4, 7, 2, 1, spec6.SCHEMA, [], {"pool_digest": "abc", "scenes": []})
    assert cfg["generator_version"] == gen_stream_v6.GENERATOR_VERSION
    assert cfg["combo_rank"] == spec6.COMBO_RANK


def test_generator_rejects_2d_pair_rows():
    s = _sample_v6()
    s["meta"] = {"phase": "obs0", "pair": "p1"}
    s1 = copy.deepcopy(s)
    s1["meta"] = {"phase": "obs1", "pair": "p1"}
    assert gen_stream_v6._valid_pair_rows([s, s1])
    # Старая 2D-маска не должна попасть в новый 3D-датасет.
    flat = [[1] * len(s["combo_mask"][0][0]) for _ in s["combo_mask"]]
    s["combo_mask"] = flat
    s1["combo_mask"] = copy.deepcopy(flat)
    assert not gen_stream_v6._valid_pair_rows([s, s1])
