# tests/test_arent_transfer_v5_state.py — partial-transfer schema 5 -> 5 при росте state.
#
# pathMarked (Этап 3) добавляет 25-й признак в me-блок: state 501 -> 502. Старый
# чекпойнт v5 обязан грузиться (разница ровно один признак допустима), а _warm_params —
# расширять trunk1 нулевой колонкой, сохраняя старые веса колонка-в-колонку. Всё
# остальное (b1, trunk2/b2, головы, value) переносится побитово.
import copy
import json

import pytest

from arent import backend, net, spec5, train


def _dims_with_state(state: int):
    dims = dict(spec5.dims5())
    dims["state"] = state
    return dims


def _trunk1_without_last_column(params):
    out = copy.deepcopy(params)
    out["trunk1"] = [row[:-1] for row in params["trunk1"]]
    return out


def test_check_compat_accepts_state_diff_one():
    """Чекпойнт v5 с state на 1 меньше текущего — совместим (partial-transfer)."""
    good = {"schema": 5, "dims": _dims_with_state(spec5.dims5()["state"] - 1)}
    net._check_feature_compat(good, "test")  # не должен бросить


def test_check_compat_rejects_state_diff_two():
    """Разница в 2+ признака — уже другая схема, молча грузить нельзя."""
    bad = {"schema": 5, "dims": _dims_with_state(spec5.dims5()["state"] - 2)}
    with pytest.raises(ValueError, match="состояние"):
        net._check_feature_compat(bad, "test")


def test_transfer_5_to_5_pads_trunk1_and_keeps_rest():
    cfg = net.Config(schema=5, hidden=8, head=4, seed=5)
    model = backend.build(cfg, kind="pure")
    new_state = spec5.dims5()["state"]
    old_state = new_state - 1
    old = _trunk1_without_last_column(model.params)

    out = train._transfer_5_to_5(old, old_state, new_state)

    assert len(out["trunk1"]) == len(old["trunk1"])
    assert len(out["trunk1"][0]) == new_state
    for old_row, new_row in zip(old["trunk1"], out["trunk1"]):
        assert new_row[:-1] == old_row       # старые колонки — точный префикс
        assert new_row[-1] == 0.0            # новый признак = нулевой вклад
    for key in ("b1", "trunk2", "b2", "headW", "headB", "headU", "headUB",
                "valueW", "valueB"):
        assert out[key] == old[key]


def test_warm_params_accepts_v5_checkpoint_with_state_501(tmp_path):
    """Интеграция: сохранённый v5-чекпойнт state=501 грузится и расширяется до 502."""
    cfg = net.Config(schema=5, hidden=8, head=4, seed=5)
    model = backend.build(cfg, kind="pure")
    path = net.save(model, str(tmp_path / "v5_state501.json"), metrics={"n": 1})

    checkpoint = json.loads(open(path, encoding="utf-8").read())
    checkpoint["dims"]["state"] -= 1
    checkpoint["params"]["trunk1"] = [row[:-1] for row in checkpoint["params"]["trunk1"]]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f)

    params, warm_from, from_schema = train._warm_params(cfg, path)

    assert warm_from == path
    assert from_schema is None               # та же схема 5, не кросс-схема
    assert len(params["trunk1"][0]) == spec5.dims5()["state"]
    assert params["trunk1"][0][:-1] == checkpoint["params"]["trunk1"][0]
    assert params["trunk1"][0][-1] == 0.0
