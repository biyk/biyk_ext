# tests/test_arent_net_schema.py — F-B.2b: net-профиль по схеме + отказ несовместимых весов.
#
# Значение по умолчанию во всём профиле = схема 2, поэтому прежние вызовы (и весь v2-путь)
# работают бит-в-бит. Схема 3 меняет только голову клеток: ширину признаков (CELL3_FEATURES),
# число слотов (K_MOVEPLAN+1) и ключ метки (plan вместо cell). Проверяем профиль, инициализацию,
# обучение/предсказание pure-политика на schema-3 выборке, save/load и то, что v2-веса в v3
# сеть (и наоборот) ОТКАЗЫВАЮТСЯ с явной ошибкой.
import pytest

from arent import backend, net, rl_setup, spec, spec3, spec5


def _v3_sample():
    d = spec3.dims3()
    return {
        "schema": 3, "state": [0.1] * d["state"],
        "cells": [[0.1] * d["cell_feat"] for _ in range(d["cells"])],
        "targets": [[0.1] * d["target_feat"] for _ in range(d["targets"])],
        "weapons": [[0.1] * d["weapon_feat"] for _ in range(d["weapons"])],
        "mask": {"cells": [1] * d["cells"], "targets": [1] * d["targets"],
                 "weapons": [1] * d["weapons"]},
        # A(s) = всё (маска всех единиц => декартова): joint NLL == сумма независимых CE.
        "legal": [[[1 for _ in range(d["weapons"])] for _ in range(d["targets"])]
                  for _ in range(d["cells"])],
        "y": {"plan": 0, "target": 0, "weapon": 0},
        "value": 0.3, "meta": {"arena": "gen_x"},
    }


def test_profile_defaults_to_schema2_parity():
    # схема 2 = прежнее поведение: dims/slot_size/y_key без аргумента совпадают с v2-константами
    assert net.dims_for(2) == spec.dims() and net.dims_for() == spec.dims()
    assert net.slot_size("cells") == len(spec.CELL_FEATURES)
    assert net.slot_size("cells", 2) == len(spec.CELL_FEATURES)
    assert net.y_key(2) == net.Y_KEY
    # схема 3 отличается ТОЛЬКО головой клеток
    assert net.dims_for(3) == spec3.dims3()
    assert net.slot_size("cells", 3) == len(spec3.CELL3_FEATURES) != len(spec.CELL_FEATURES)
    assert net.slot_size("targets", 3) == len(spec.ENEMY_FEATURES)      # цели/оружие общие
    assert net.y_key(3)["cells"] == "plan" and net.y_key(3)["targets"] == "target"


def test_init_params_and_param_count_track_schema():
    cfg3 = net.Config(schema=3, hidden=8, head=6)
    p3 = net.init_params(cfg3)
    assert len(p3["headW"]["cells"][0]) == cfg3.head + len(spec3.CELL3_FEATURES)
    assert len(p3["headW"]["targets"][0]) == cfg3.head + len(spec.ENEMY_FEATURES)
    assert net.param_count(cfg3) == net.param_count(cfg3, spec3.dims3())
    cfg2 = net.Config(hidden=8, head=6)
    assert net.slot_size("cells", cfg2.schema) == len(spec.CELL_FEATURES)


def test_pure_policy_trains_and_saves_schema3(tmp_path):
    cfg = net.Config(schema=3, hidden=8, head=6, epochs=1)
    model = backend.build(cfg, kind="pure")
    sample = _v3_sample()
    report = model.step_batch([sample], lr=0.1)
    assert "plan" in report                                    # отчёт головы клеток — по ключу схемы 3
    out = model.predict(sample)
    assert "plan" in out and "cell" not in out
    assert net.y_index(sample, "cells", 3) == 0
    path = net.save(model, str(tmp_path / "m3.json"), metrics={"n": 1})
    ckpt = net.load(path, expect_schema=3)
    assert ckpt["schema"] == 3 and ckpt["dims"] == spec3.dims3()
    assert ckpt["config"]["schema"] == 3
    # reload -> тот же предсказательный контракт
    again = backend.load_policy(path, kind="pure")
    assert "plan" in again.predict(sample)


def test_cross_schema_weights_are_rejected(tmp_path):
    v2 = backend.build(net.Config(schema=2, hidden=8, head=6), kind="pure")
    v3 = backend.build(net.Config(schema=3, hidden=8, head=6), kind="pure")
    p2 = net.save(v2, str(tmp_path / "m2.json"))
    p3 = net.save(v3, str(tmp_path / "m3.json"))
    # load с нужной схемой ок, с чужой — ValueError
    assert net.load(p3, expect_schema=3)["schema"] == 3
    with pytest.raises(ValueError, match="SCHEMA"):
        net.load(p3, expect_schema=2)
    with pytest.raises(ValueError, match="SCHEMA"):
        net.load(p2, expect_schema=3)
    # compat-guard PPO: v2-весы в v3-контур и наоборот — RuntimeError
    with pytest.raises(RuntimeError, match="схем"):
        rl_setup._guard_compat(net.load(p2), net.Config(schema=3, hidden=8, head=6), p2)
    with pytest.raises(RuntimeError, match="схем"):
        rl_setup._guard_compat(net.load(p3), net.Config(schema=2, hidden=8, head=6), p3)


def test_load_still_rejects_unknown_schema(tmp_path):
    import json
    path = tmp_path / "weird.json"
    path.write_text(json.dumps({"format": net.FORMAT, "schema": 7,
                                "config": {}, "params": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="SCHEMA"):
        net.load(str(path))


# ─── schema 6 — профиль и загрузка -------------------------------------------


def _v6_sample(pair_id="p1"):
    from arent import spec6
    d = spec6.dims6()
    rng = __import__('random').Random(hash(pair_id) % 2**31)
    state0 = [rng.uniform(-1, 1) for _ in range(d["state"])]
    state1 = list(state0)
    # obs0: route-канал обнулён; obs1: route-канал заполнен (несколько единичных ячеек).
    # Grid layout: grid_flat = R*R*C channels × (R*R cells per channel). Route = канал 5.
    cell_size = d["grid_size"] * d["grid_size"]       # 1089
    ch_off = 5 * cell_size                             # начало route-канала
    for k in (d["flat_state"] + ch_off,
              d["flat_state"] + ch_off + 1,
              d["flat_state"] + ch_off + cell_size):   # следующая строка канала
        state1[k] = 1.0
    # §8: combo-метка и маска (obs0 = стратегическое намерение). Stage 6 combo
    # rank 3: маска [T][A][M], ось M фиксирована spec6.MODES, метка несёт mode_index.
    total_t, total_w, total_m = d["targets"], d["weapons"], len(spec6.MODES)
    combo_mask = [[[0] * total_m for _ in range(total_w)] for _ in range(total_t)]
    for ti in range(min(2, total_t)):
        for wi in range(min(2, total_w)):
            combo_mask[ti][wi][0] = 1
    return {
        "schema": 6,
        "state": state1,
        "cells": [[rng.uniform(-1, 1) for _ in range(d["cell_feat"])]
                  for _ in range(d["cells"])],
        "targets": [[rng.uniform(-1, 1) for _ in range(d["target_feat"])]
                     for _ in range(d["targets"])],
        "weapons": [[rng.uniform(-1, 1) for _ in range(d["weapon_feat"])]
                    for _ in range(d["weapons"])],
        "maneuvers": [[rng.uniform(-1, 1) for _ in range(d["maneuver_feat"])]
                      for _ in range(d["maneuvers"])],
        "mask": {g: [1] * d[g] for g in ("cells", "targets", "weapons", "maneuvers")},
        "legal": [[[[1 for _ in range(d["maneuvers"])]
                     for _ in range(d["weapons"])]
                    for _ in range(d["targets"])]
                   for _ in range(d["cells"])],
        "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": spec5.MANEUVER_NONE},
        "combo_label": {"target": 0, "weapon": 0, "mode": "melee", "mode_index": 0},
        "combo_mask": combo_mask,
        "value": 0.2,
        "meta": {"pair": pair_id, "phase": "obs1"},
    }


def _v6_pair(pair_id="p1"):
    """Целая пара (obs0, obs1): одинаковые головы/метка/value, разные фазы."""
    from arent import spec6
    d = spec6.dims6()
    base = _v6_sample(pair_id)
    o0 = dict(base, meta={"pair": pair_id, "phase": "obs0"})
    return o0, base


def test_profile_schema6_dims_and_heads():
    from arent import spec6
    d = spec6.dims6()
    assert d["schema"] == 6
    assert d["grid_size"] == 33
    assert d["grid_channels"] == 9
    assert d["grid_flat"] == 33 * 33 * 9
    assert d["feat_version"] == 1
    # flat+grid layout: state = flat_part + grid_flat
    assert d["state"] == d["flat_state"] + d["grid_flat"]
    # heads share v5 geometry
    assert d["cell_feat"] == len(spec5.CELL5_FEATURES)
    assert d["target_feat"] == len(spec.ENEMY_FEATURES) + 3
    assert d["weapon_feat"] == len(spec5.WEAPON_FEATURES5)
    assert d["maneuver_feat"] == len(spec5.MANEUVER_FEATURES)
    # param_count учитывает conv-ядро 4×4 (вместо 3×3 у v2-v5)
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    params = net.init_params(cfg, dims=d)
    assert "conv1W" in params and "conv2W" in params


def test_init_params_schema6_has_conv_weights():
    from arent import spec6
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    params = net.init_params(cfg)
    assert all(k in params for k in ("conv1W", "conv1B", "conv2W", "conv2B"))
    # плотные веса: trunk1/W+b (state+conv -> hidden), trunk2 + heads + value
    assert "trunk1" in params and "headW" in params and "valueW" in params


def test_save_load_roundtrip_schema6(tmp_path):
    from arent import spec6
    # training requires torch backend (pure raises NotImplementedError on schema 6 step_batch)
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    model = backend.build(cfg, kind="torch")
    o0, o1 = _v6_pair("rt1")
    report = model.step_batch([o0, o1], lr=0.1)
    assert "loss" in report
    out = model.predict(o1)
    assert "target" in out and "weapon" in out
    path = net.save(model, str(tmp_path / "s6.json"), metrics={"n": 1})
    ckpt = net.load(path, expect_schema=6)
    assert ckpt["schema"] == 6
    assert ckpt["dims"] == spec6.dims6()
    # production inference — pure (Foundry-машина без torch/numpy)
    again = backend.load_policy(path, kind="pure")
    got = again.predict(o1)
    assert got["target"] == out["target"] and got["weapon"] == out["weapon"]
