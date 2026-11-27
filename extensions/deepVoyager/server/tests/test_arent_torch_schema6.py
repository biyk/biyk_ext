# tests/test_arent_torch_schema6.py — RED: проверка torch forward + loss для schema 6.
#
# Тесты проверяют:
#   1. _pass(v6) принимает state[10228] и возвращает logits по 4 головам + value.
#   2. Итоговые формы тензоров: logits[cells/targets/weapons/maneuvers], value[B].
#   3. Веса conv существуют и загружаются.
#   4. Нет regressii на schema 2–5.
#   5. step_batch работает без падений.
import pytest
import torch

from arent import net, spec5, spec6
from arent.torch_net import TorchPolicy


def _make_sample_v6(seed: int = 42) -> dict:
    """Синтетический пример schema 6: state=[0.1]*10228, головы v5, legal v5."""
    from arent import spec6, net as _net
    d = spec6.dims6()
    rng = __import__('random').Random(seed)
    state = [rng.uniform(-1, 1) for _ in range(d["state"])]
    cells = [[rng.uniform(-1, 1) for _ in range(d["cell_feat"])]
             for _ in range(d["cells"])]
    targets = [[rng.uniform(-1, 1) for _ in range(d["target_feat"])]
               for _ in range(d["targets"])]
    weapons = [[rng.uniform(-1, 1) for _ in range(d["weapon_feat"])]
               for _ in range(d["weapons"])]
    maneuvers = [[rng.uniform(-1, 1) for _ in range(d["maneuver_feat"])]
                 for _ in range(d["maneuvers"])]
    mask = {
        "cells": [1] * d["cells"],
        "targets": [1] * d["targets"],
        "weapons": [1] * d["weapons"],
        "maneuvers": [1] * d["maneuvers"],
    }
    # §8: combo-метка живёт ОТДЕЛЬНО от y (действие хода) и нормируется по 3D-маске
    # [T][A][M] (combo rank 3). Маска непустая, метка (0, 0, 0) лежит внутри неё.
    n_modes = len(spec6.MODES)
    combo_mask = [[[0] * n_modes for _ in range(d["weapons"])]
                  for _ in range(d["targets"])]
    for ti in range(min(2, d["targets"])):
        for wi in range(min(2, d["weapons"])):
            combo_mask[ti][wi][0] = 1
    return {
        "schema": 6,
        "state": state,
        "cells": cells, "targets": targets,
        "weapons": weapons, "maneuvers": maneuvers,
        "mask": mask,
        # Совместная маска v5-пространства: cells × targets × weapons × maneuvers.
        # Схема 6 наследует action space v5, поэтому legal четырёхмерна (§8).
        "legal": [[[[1 for _ in range(d["maneuvers"])]
                    for _ in range(d["weapons"])]
                   for _ in range(d["targets"])]
                  for _ in range(d["cells"])],
        "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": spec5.MANEUVER_NONE},
        "combo_label": {"target": 0, "weapon": 0, "mode": "melee",
                        "mode_index": spec6.MODE_INDEX["melee"]},
        "combo_mask": combo_mask,
        "value": 0.0,
    }


def test_pass_accepts_v6_state():
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    s = _make_sample_v6()
    # Проверка: state имеет правильную длину
    want_len = spec6.dims6()["state"]
    got_len = len(s["state"])
    assert got_len == want_len, f"state length {got_len} != expected {want_len}"
    print(f"\nDEBUG: state_len={got_len}, want={want_len}, dims={spec6.dims6()['state']}")
    # Прямой проход: должен вернуть non-empty logits и scalar value
    logits, val = p._pass(torch.tensor([s["state"]]),
                          {g: torch.tensor([s[g]]) for g in p._groups},
                          {g: torch.tensor([s["mask"][g]]) for g in p._groups})
    assert isinstance(logits, dict)
    assert set(logits.keys()) == {"cells", "targets", "weapons", "maneuvers"}
    # Каждая голова — 2D tensor [B, slot_count]
    for g in p._groups:
        assert logits[g].dim() == 2
        assert logits[g].shape[0] == 1
        assert logits[g].shape[1] == net.group_total(g, 6)
    assert val.dim() == 1
    assert val.shape[0] == 1


def test_conv_weights_exist_and_load():
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    params = net.init_params(cfg)
    # Conv-ключа должны быть
    assert "conv1W" in params
    assert "conv1B" in params
    assert "conv2W" in params
    assert "conv2B" in params
    # Загрузить
    p.set_params(params)
    # Проверить, что веса не нулевые после загрузки
    assert p.layers["conv1"].weight.norm().item() > 0
    assert p.layers["conv2"].weight.norm().item() > 0


def test_predict_returns_legal_plan():
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    s = _make_sample_v6()
    out = p.predict(s)
    assert "plan" in out
    assert "target" in out
    assert "weapon" in out
    assert "maneuver" in out
    assert "value" in out
    # Значение — float
    assert isinstance(out["value"], float)
    # Индексы в пределах диапазона
    assert -1 <= out["plan"] < net.group_total("cells", 6)
    assert -1 <= out["target"] < net.group_total("targets", 6)
    assert -1 <= out["weapon"] < net.group_total("weapons", 6)
    assert -1 <= out["maneuver"] < net.group_total("maneuvers", 6)


def _make_pair_v6(seed: int = 42):
    """Пара (obs0, obs1) одного состояния: общий meta.pair, разные фазы (§8)."""
    o0 = _make_sample_v6(seed)
    o1 = _make_sample_v6(seed)
    o0["meta"] = {"pair": f"syn:{seed}", "phase": "obs0"}
    o1["meta"] = {"pair": f"syn:{seed}", "phase": "obs1"}
    return o0, o1


def test_step_batch_v6_needs_and_counts_pairs():
    """§8: батч схемы 6 режется по парам — combo_NLL(obs0) + joint_NLL(obs1)."""
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    batch = [sample for seed in range(2) for sample in _make_pair_v6(seed)]
    report = p.step_batch(batch)
    assert report["pairs"] == 2, "две пары -> два combo+joint слагаемых"
    assert report["n"] == 4, "n — число строк батча (обе фазы)"
    assert {"loss", "combo", "joint", "value"} <= set(report)


def test_step_batch_v6_rejects_unpaired_sample():
    """Непарный пример валит шаг: доучивать половину objective молча нельзя."""
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    with pytest.raises(ValueError, match="вместо 2"):
        p.step_batch([_make_sample_v6(1)])


def _nonzero_crf_pair(seed: int = 42):
    """Пара schema 6 с ненулевым candidate_route_feat — W_m обязан получить градиент."""
    o0, o1 = _make_pair_v6(seed)
    d = spec6.dims6()
    crf = [[[[0.0] * 5 for _ in range(len(spec6.MODES))]
            for _ in range(d["weapons"])] for _ in range(d["targets"])]
    crf[0][0][0][0] = 3.0
    o0["candidate_route_feat"] = crf
    return o0, o1


def test_combo_batch_unifies_inputs_to_logits_device():
    """RED: lm_weight на чужом устройстве не должен тащить вычисления за собой.

    Целевое устройство задаётся логитами (lts/las). Используем meta как «не CPU»
    устройство, чтобы тест воспроизводился и на машине без CUDA: после фикса все
    входы и результат обязаны оказаться на lts.device, а не на lm_weight.device.
    """
    from arent.torch_net import _combo_batch

    target = torch.device("meta")
    lts = torch.zeros(1, 2, device=target)
    las = torch.zeros(1, 2, device=target)
    mask = torch.zeros(1, 2, 2, 3, device=target)
    mask[0, 0, 0, 0] = 1.0
    feats = torch.zeros(1, 2, 2, 3, 5, device=target)
    # Вес «заехал» не туда: старый код переносил feats на CPU вместо того, чтобы
    # привести вес к целевому устройству.
    weight = torch.nn.Parameter(torch.ones(3, 5, device="cpu"))
    logp, _logz = _combo_batch(lts, las, mask, feats, weight)
    assert logp.device == target
    assert str(_logz.device) == str(target)


def test_combo_lm_w_is_optimized_and_updated():
    """Один лишь device fix недостаточно: W_m должен быть в optim, иметь grad и меняться."""
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    cfg.lr = 0.05
    cfg.weight_decay = 0.0
    p = TorchPolicy(cfg, device="cpu")
    optim_params = [id(x) for group in p.optim.param_groups for x in group["params"]]
    assert id(p._combo_lm_w) in optim_params
    before = p._combo_lm_w.detach().clone()
    pair = _nonzero_crf_pair()
    p.step_batch(list(pair), lr=0.05)
    grad = p._combo_lm_w.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum().item()) > 0.0
    assert not torch.equal(p._combo_lm_w.detach(), before), "W_m не обновился optimizer step"


def test_combo_lm_w_checkpoint_roundtrip_cpu(tmp_path):
    """Save/load чекпойнта схемы 6 обязан сохранить выученный W_m."""
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg, device="cpu")
    w = [[0.35 + 0.17 * m + 0.06 * k for k in range(5)] for m in range(3)]
    with torch.no_grad():
        p._combo_lm_w.copy_(torch.tensor(w, dtype=torch.float32))
    path = str(tmp_path / "model.json")
    net.save_params(p.params, cfg, "torch", path)
    loaded = net.load(path)
    q = TorchPolicy(cfg, loaded["params"], device="cpu")
    assert torch.allclose(q._combo_lm_w.detach(), p._combo_lm_w.detach(), atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="нет CUDA")
def test_combo_lm_w_cuda_device_grad_and_checkpoint(tmp_path):
    """CUDA: W_m живёт на устройстве модели, учится и переживает save/load."""
    cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
    cfg.lr = 0.05
    cfg.weight_decay = 0.0
    p = TorchPolicy(cfg, device="cuda")
    layer_dev = next(p.layers.parameters()).device
    assert p._combo_lm_w.device == layer_dev
    assert p._combo_lm_w.device.type == "cuda"
    before = p._combo_lm_w.detach().clone()
    p.step_batch(list(_nonzero_crf_pair()), lr=0.05)
    assert p._combo_lm_w.grad is not None
    assert float(p._combo_lm_w.grad.abs().sum().item()) > 0.0
    assert not torch.equal(p._combo_lm_w.detach(), before)
    path = str(tmp_path / "model_cuda.json")
    net.save_params(p.params, cfg, "torch", path)
    loaded = net.load(path)
    q = TorchPolicy(cfg, loaded["params"], device="cpu")
    assert torch.allclose(q._combo_lm_w.detach(), p._combo_lm_w.detach().cpu(), atol=1e-6)


def test_backward_compatibility_schema_5():
    """Schema 5 не должна сломаться: тот же forward без conv."""
    from arent import spec5
    cfg = net.Config(schema=5, hidden=8, head=4, seed=7)
    p = TorchPolicy(cfg)
    # Пример v5 генерируется обычной функцией
    d = spec5.dims5()
    rng = __import__('random').Random(1)
    state = [rng.uniform(-1, 1) for _ in range(d["state"])]
    sample = {
        "schema": 5,
        "state": state,
        "cells": [[rng.uniform(-1, 1) for _ in range(d["cell_feat"])]
                  for _ in range(d["cells"])],
        "targets": [[rng.uniform(-1, 1) for _ in range(d["target_feat"])]
                    for _ in range(d["targets"])],
        "weapons": [[rng.uniform(-1, 1) for _ in range(d["weapon_feat"])]
                    for _ in range(d["weapons"])],
        "maneuvers": [[rng.uniform(-1, 1) for _ in range(d["maneuver_feat"])]
                      for _ in range(d["maneuvers"])],
        "mask": {g: [1] * d[g] for g in ("cells", "targets", "weapons", "maneuvers")},
        "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": 0},
        "value": 0.0,
    }
    out = p.predict(sample)
    assert isinstance(out["plan"], int)
    assert isinstance(out["value"], float)