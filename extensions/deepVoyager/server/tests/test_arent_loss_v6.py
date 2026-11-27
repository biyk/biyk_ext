# tests/test_arent_loss_v6.py — loss §8 и парная нарезка батчей схемы 6.
#
# Пиннится:
#   * pair_batches режет по ЦЕЛЫМ парам (obs0+obs1 в одном батче), непарная выборка — ошибка;
#   * _combo_batch нормирует комбинации (target × weapon) СОВМЕСТНО, а не как
#     произведение независимых голов: масса только на допущенных парах, сумма = 1;
#   * _step_batch_v6 на реальной паре считает combo+joint+value и учится (loss не растёт);
#   * непарный пример валит шаг явной ошибкой, а не «доучивает половину».
import copy
import functools
import math

import pytest

torch = pytest.importorskip("torch")

from arent import dataset, net, scores, spec6, torch_net
from arent.teacher import pinned
from arent.teachers import get_teacher
from planner.context import BattleContext


@functools.lru_cache(maxsize=1)
def _pair():
    pool, _stats = dataset.scenario_sources(6, seed=7)
    teacher = get_teacher("greedy", rounds=1)
    for name, payload in pool:
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue
        with pinned(rounds=1):
            rows = dataset.sample_one_v6(
                name, payload, teacher, {"src": ctx.src_id, "rounds": 0, "variant": 0})
        if rows[0][0] is not None:
            return [row[0] for row in rows]
    return None


def _samples():
    pair = _pair()
    assert pair, "нужна боеспособная сцена схемы 6"
    return pair


# ─── pair_batches ───────────────────────────────────────────────────────────────

def test_pair_batches_keeps_both_phases_together():
    pair = _samples()
    chunks = scores.pair_batches(list(reversed(pair)), 64)
    assert len(chunks) == 1
    phases = sorted(sample["meta"]["phase"] for sample in chunks[0])
    assert phases == ["obs0", "obs1"]


def test_pair_batches_shrinks_batch_to_whole_pairs():
    pair = _samples()
    other = [dict(sample) for sample in pair]
    for sample in other:
        sample["meta"] = dict(sample["meta"], pair="other")
    chunks = scores.pair_batches(pair + other, 3)      # 3 -> 2 (одна пара на батч)
    assert all(len(chunk) == 2 for chunk in chunks)
    for chunk in chunks:
        assert {s["meta"]["pair"] for s in chunk} == {chunk[0]["meta"]["pair"]}


def test_pair_batches_rejects_split_pair():
    pair = _samples()
    with pytest.raises(ValueError, match="вместо 2"):
        scores.pair_batches([pair[0]], 64)


def test_pairs_v6_rejects_unpaired_sample():
    pair = _samples()
    with pytest.raises(ValueError, match="вместо 2"):
        torch_net._pairs_v6([pair[0]])


# ─── combo-нормировка ───────────────────────────────────────────────────────────

def test_combo_batch_normalizes_jointly_not_independently():
    # Головы: target ~ (0.9, 0.1), weapon ~ (0.9, 0.1). Легальны тройки (0,0,m0) и (1,1,m1).
    # Ось M имеет 3 режима, но у каждой пары легален ровно один — совместная норма
    # по 3D-маске [B,T,A,M] обязана дать ту же арифметику 0.81 / 0.82.
    lt = torch.tensor([[math.log(0.9), math.log(0.1)]])
    lw = torch.tensor([[math.log(0.9), math.log(0.1)]])
    mask = torch.zeros(1, 2, 2, 3)
    mask[0, 0, 0, 0] = 1.0
    mask[0, 1, 1, 1] = 1.0
    logp, _logz = torch_net._combo_batch(lt, lw, mask)
    probs = logp.exp()
    assert bool((probs[0, 0, 1] == 0.0).all())      # нелегальная пара — нуль во всех режимах
    assert bool((probs[0, 1, 0] == 0.0).all())
    assert abs(probs[0, 0, 0, 0].item() - 0.81 / 0.82) < 1e-5
    assert abs(probs[0, 1, 1, 1].item() - 0.01 / 0.82) < 1e-5
    assert abs(probs[0][mask[0] > 0].sum().item() - 1.0) < 1e-5


def test_combo_batch_differs_from_independent_ce():
    lt = torch.tensor([[math.log(0.9), math.log(0.1)]])
    lw = torch.tensor([[math.log(0.9), math.log(0.1)]])
    mask = torch.zeros(1, 2, 2, 3)
    mask[0, 0, 0, 0] = 1.0
    mask[0, 1, 1, 1] = 1.0
    logp, _ = torch_net._combo_batch(lt, lw, mask)
    nll_joint = -logp[0, 0, 0, 0].item()
    nll_independent = -(lt[0, 0].item() + lw[0, 0].item())
    # Независимое произведение оставляет массу на нелегальной паре (0.18), поэтому
    # совместная нормировка ПОДНИМАЕТ вероятность легальной пары -> NLL меньше.
    assert abs(nll_joint - nll_independent) > 1e-3, \
        "совместная нормировка обязана отличаться от суммы независимых CE"
    assert nll_joint < nll_independent


# ─── шаг обучения ───────────────────────────────────────────────────────────────

def _model():
    cfg = net.Config(schema=6, hidden=8, head=6, seed=5)
    return torch_net.TorchPolicy(cfg, net.init_params(cfg), device="cpu")


def test_step_batch_v6_reports_combo_and_joint_and_learns():
    pair = _samples()
    model = _model()
    first = model.step_batch(pair, lr=0.05)
    assert first["pairs"] == 1 and first["n"] == 2
    assert {"combo", "joint", "value"} <= set(first)
    for _ in range(4):
        last = model.step_batch(pair, lr=0.05)
    assert math.isfinite(last["loss"])
    assert last["combo"] <= first["combo"] + 1e-6, "combo-часть должна учиться"
    assert last["joint"] <= first["joint"] + 1e-6, "joint-часть должна учиться"


def test_step_batch_v6_accepts_shuffled_pairs():
    pair = _samples()
    model = _model()
    report = model.step_batch([pair[1], pair[0]], lr=0.01)
    assert report["pairs"] == 1


# ─── pure ↔ torch паритет парного BC-шага ────────────────────────────────────────

def _same_models():
    """Один и тот же cfg/веса из net.init_params для обоих бэкендов."""
    from arent.pure_net import PurePolicy
    cfg = net.Config(schema=6, hidden=8, head=6, seed=5)
    params = net.init_params(cfg)
    return cfg, PurePolicy(cfg, copy.deepcopy(params)), torch_net.TorchPolicy(
        cfg, copy.deepcopy(params), device="cpu")


def test_pure_torch_v6_step_losses_match_at_zero_lr():
    """lr=0 убирает разницу оптимизаторов: сравниваются forward+loss, а не обновление."""
    pair = _samples()
    _cfg, pure, th = _same_models()
    pr = pure.step_batch(pair, lr=0.0)
    tr = th.step_batch(pair, lr=0.0)
    for key in ("loss", "combo", "joint", "value"):
        assert pr[key] == pytest.approx(tr[key], abs=2e-3), (key, pr[key], tr[key])
    assert pr["pairs"] == tr["pairs"] == 1
    assert pr["n"] == tr["n"] == 2


def test_pure_torch_v6_conv_gradients_match():
    """Conv-градиент pure — рукописный, но обязан совпадать с autograd torch."""
    pair = _samples()
    _cfg, pure, th = _same_models()
    # pure._update обнуляет grad-буферы после шага; снимаем снимок ДО обновления.
    pure._update = lambda _lr: None
    pure.step_batch(pair, lr=0.0)
    th.step_batch(pair, lr=0.0)
    mapping = {
        "conv1W": th.layers["conv1"].weight.grad,
        "conv1B": th.layers["conv1"].bias.grad,
        "conv2W": th.layers["conv2"].weight.grad,
        "conv2B": th.layers["conv2"].bias.grad,
    }
    for key, tensor in mapping.items():
        want = [float(x) for x in tensor.detach().cpu().reshape(-1).tolist()]
        got = _flat(pure.grad[key])
        assert len(got) == len(want), key
        assert all(abs(a - b) <= 2e-4 for a, b in zip(got, want)), key


def _flat(obj):
    if isinstance(obj, list):
        out = []
        for item in obj:
            out.extend(_flat(item))
        return out
    return [float(obj)]
