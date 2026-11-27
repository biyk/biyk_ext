# tests/test_arent_checkpoint_conv.py — RED: чекпойнт схемы 6 обязан нести conv-слои.
#
# Аудит нашёл два дефекта production-контракта:
#   1) TorchPolicy.params не включал conv1/conv2 -> net.save писал чекпойнт без энкодера,
#      а set_params грузил conv только «если ключ есть» (т.е. никогда) -> после save/load
#      схема 6 играла случайными свёртками;
#   2) net.param_count считал ядро 3×3 при фактическом 4×4 -> отчёт врал на 1400 весов.
# Здесь фиксируем: строгая загрузка схемы 6, бит-в-бит save/load, честный param_count
# для всех схем и отсутствие регрессии у схемы 5.
import copy
import json

import pytest

from arent import net

torch = pytest.importorskip("torch")


def _count(obj) -> int:
    """Сколько скаляров в структуре параметров (словари/списки/float)."""
    if isinstance(obj, dict):
        return sum(_count(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count(v) for v in obj)
    return 1


def _sample(schema: int, seed: int = 3) -> dict:
    from arent import spec6
    dims = net.dims_for(schema)
    import random
    rng = random.Random(seed)
    groups = net.groups_for(schema)
    sample = {"schema": schema,
              "state": [rng.uniform(-1, 1) for _ in range(dims["state"])],
              "mask": {}, "y": {}, "value": 0.0}
    for g in groups:
        width = net.slot_size(g, schema)
        sample[g] = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(dims[g])]
        sample["mask"][g] = [1] * dims[g]
    return sample


@pytest.mark.parametrize("schema", [2, 3, 4, 5, 6])
def test_param_count_matches_initialized_weights(schema):
    """Отчётное число весов == фактическое число в net.init_params (включая conv 4×4)."""
    cfg = net.Config(schema=schema, hidden=16, head=8, seed=7)
    actual = _count(net.init_params(cfg))
    assert net.param_count(cfg) == actual


def test_torch_params_carry_conv_and_roundtrip_exactly():
    """params схемы 6 содержит conv, и save->load через конструктор не теряет ни одного веса."""
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
    first = TorchPolicy(cfg, copy.deepcopy(net.init_params(cfg)), device="cpu")
    p1 = first.params
    assert {"conv1W", "conv1B", "conv2W", "conv2B"} <= set(p1)

    second = TorchPolicy(cfg, p1, device="cpu")
    p2 = second.params
    assert _count(p1) == net.param_count(cfg)
    assert p1["conv1W"] == p2["conv1W"]
    assert p1["conv2W"] == p2["conv2W"]
    assert p1["trunk1"] == p2["trunk1"]

    sample = _sample(6)
    assert first.predict(sample) == second.predict(sample)


def test_checkpoint_roundtrip_through_json(tmp_path):
    """net.save -> net.load -> новый TorchPolicy: предсказание и conv побитово те же."""
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
    model = TorchPolicy(cfg, copy.deepcopy(net.init_params(cfg)), device="cpu")
    path = str(tmp_path / "model.json")
    net.save(model, path)

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    assert {"conv1W", "conv1B", "conv2W", "conv2B"} <= set(raw["params"])

    restored = TorchPolicy(net.Config.from_dict(raw["config"]), net.load(path)["params"],
                           device="cpu")
    sample = _sample(6)
    assert model.predict(sample) == restored.predict(sample)
    assert model.params["conv2W"] == restored.params["conv2W"]


def test_torch_s6_rejects_checkpoint_without_conv():
    """Строгая загрузка: чекпойнт схемы 6 без conv — ValueError, а не тихий мусор."""
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
    params = copy.deepcopy(net.init_params(cfg))
    for key in ("conv1W", "conv1B", "conv2W", "conv2B"):
        params.pop(key)
    with pytest.raises(ValueError, match="conv"):
        TorchPolicy(cfg, params, device="cpu")
    with pytest.raises(ValueError, match="conv"):
        net.save_params(params, cfg, "torch", "unused.json")


def test_torch_s5_has_no_conv_keys_and_still_loads():
    """Схема 5 не задета: conv-ключей нет, save/load работает как раньше."""
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=5, hidden=8, head=4, seed=3)
    model = TorchPolicy(cfg, copy.deepcopy(net.init_params(cfg)), device="cpu")
    params = model.params
    assert "conv1W" not in params
    again = TorchPolicy(cfg, params, device="cpu")
    sample = _sample(5)
    assert model.predict(sample) == again.predict(sample)


def test_pure_and_torch_agree_after_checkpoint(tmp_path):
    """Чекпойнт схемы 6, записанный torch, читается pure с тем же ответом (перенос модели)."""
    from arent import backend
    from arent.pure_net import PurePolicy
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
    model = TorchPolicy(cfg, copy.deepcopy(net.init_params(cfg)), device="cpu")
    path = str(tmp_path / "model.json")
    net.save(model, path)

    loaded = backend.load_policy(path, kind="torch")
    assert isinstance(loaded, TorchPolicy)
    pure = PurePolicy(cfg, net.load(path)["params"])
    sample = _sample(6)
    tv, pv = loaded.predict(sample), pure.predict(sample)
    assert pv["value"] == pytest.approx(tv["value"], abs=1e-4)
    for key in ("plan", "target", "weapon", "maneuver"):
        assert pv[key] == tv[key]


def test_fallback_to_pure_is_loud(tmp_path, monkeypatch, capsys):
    """Нет torch, чекпойнт обучен torch: auto-загрузка идёт в pure, но громко и с причиной."""
    from arent import backend

    cfg = net.Config(schema=5, hidden=8, head=4, seed=3)
    params = copy.deepcopy(net.init_params(cfg))
    path = str(tmp_path / "torch_model.json")
    net.save_params(params, cfg, "torch", path)

    monkeypatch.setattr(backend, "torch_ready", lambda: False)
    policy = backend.load_policy(path, kind="auto")
    assert policy.loaded_as == "pure"
    assert policy.expected_kind == "torch"
    assert policy.fallback_reason and "torch" in policy.fallback_reason
    out = capsys.readouterr().out
    assert "ВНИМАНИЕ" in out and "pure" in out


def test_no_fallback_when_backend_matches(tmp_path):
    """Чекпойнт pure и torch доступен: отката нет, fallback_reason пустой."""
    from arent import backend

    cfg = net.Config(schema=5, hidden=8, head=4, seed=3)
    path = str(tmp_path / "pure_model.json")
    net.save_params(copy.deepcopy(net.init_params(cfg)), cfg, "pure", path)
    policy = backend.load_policy(path, kind="auto")
    assert policy.loaded_as == "pure"
    assert policy.fallback_reason is None
