# tests/test_arent_pure_conv.py — RED: pure-python forward схемы 6 (spatial encoder 33×33×9).
#
# До этой правки PurePolicy игнорировал grid: trunk1 получал flat_state и первые 1024
# значения grid как обычные входы, а свёрточный энкодер существовал только в torch_net.
# Здесь фиксируем контракт: pure-политик схемы 6 обязан:
#   1. читать grid и считать conv1(9->8,k4,s2,p1) -> relu -> conv2(8->16,k4,s2,p1) -> relu;
#   2. подавать в trunk1 [flat_state ; flatten(conv_out)] ровно как torch (parity <=1e-5);
#   3. падать явным ValueError на несовпадении ширин state (а не молча предсказывать мусор);
#   4. не меняться для схем 2–5;
#   5. уметь парный BC-шаг схемы 6: непарный батч -> ValueError, пара ->
#      тот же objective, что у torch (паритет проверяется в test_arent_loss_v6).
import copy
import random

import pytest

from arent import net, spec5, spec6
from arent.pure_net import PurePolicy

CONV1 = (9, 8, 4, 2, 1)      # in, out, k, s, p
CONV2 = (8, 16, 4, 2, 1)


def _sample_v6(seed: int = 42) -> dict:
    """Синтетический пример схемы 6: state = flat_state + grid_flat, головы v5."""
    d = spec6.dims6()
    rng = random.Random(seed)
    state = [rng.uniform(-1, 1) for _ in range(d["state"])]
    slots = {
        "cells": [[rng.uniform(-1, 1) for _ in range(d["cell_feat"])] for _ in range(d["cells"])],
        "targets": [[rng.uniform(-1, 1) for _ in range(d["target_feat"])]
                    for _ in range(d["targets"])],
        "weapons": [[rng.uniform(-1, 1) for _ in range(d["weapon_feat"])]
                    for _ in range(d["weapons"])],
        "maneuvers": [[rng.uniform(-1, 1) for _ in range(d["maneuver_feat"])]
                      for _ in range(d["maneuvers"])],
    }
    return {
        "schema": 6, "state": state, **slots,
        "mask": {g: [1] * d[g] for g in ("cells", "targets", "weapons", "maneuvers")},
        "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": spec5.MANEUVER_NONE},
        "value": 0.0,
    }


def _policy(schema: int = 6, hidden: int = 16, head: int = 8, seed: int = 7) -> PurePolicy:
    cfg = net.Config(schema=schema, hidden=hidden, head=head, seed=seed)
    return PurePolicy(cfg, copy.deepcopy(net.init_params(cfg)))


def test_pure_s6_forward_sees_grid():
    """Обнуление grid-блока меняет выход: раньше pure читал его как обычные входы trunk1."""
    p = _policy()
    s = _sample_v6()
    base = p.predict(s)

    no_grid = copy.deepcopy(s)
    flat = spec6.dims6()["flat_state"]
    no_grid["state"][flat:] = [0.0] * (len(no_grid["state"]) - flat)
    assert p.predict(no_grid) != base


def test_pure_s6_route_channel_changes_output():
    """route-канал (ch 5) — осмысленный вход: его включение меняет value/prediction."""
    p = _policy()
    s = _sample_v6()
    d = spec6.dims6()
    size = d["grid_size"]
    cell = 16 * size + 16                     # центр патча (dr=dc=0)
    idx = 5 * (size * size) + cell            # канал route в channel-major раскладке
    s["state"][d["flat_state"] + idx] = 1.0
    assert p.predict(s) != p.predict(_sample_v6())


def test_pure_s6_rejects_wrong_state_width():
    """Для схемы 6 длина state обязана быть flat_state + grid_flat (иначе — явная ошибка)."""
    p = _policy()
    s = _sample_v6()
    s["state"] = s["state"][:-1]
    with pytest.raises(ValueError, match="schema 6|схем"):
        p.predict(s)


def test_pure_s5_unchanged_by_conv_branch():
    """Схемы 2–5 не трогают conv: тот же forward, что и раньше (state без grid)."""
    cfg = net.Config(schema=5, hidden=8, head=4, seed=3)
    p = PurePolicy(cfg, copy.deepcopy(net.init_params(cfg)))
    d = spec5.dims5()
    rng = random.Random(1)
    s = {
        "schema": 5, "state": [rng.uniform(-1, 1) for _ in range(d["state"])],
        "cells": [[rng.uniform(-1, 1) for _ in range(d["cell_feat"])] for _ in range(d["cells"])],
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
    out = p.predict(s)
    assert {"plan", "target", "weapon", "maneuver", "value"} <= set(out)
    assert len(p.params["trunk1"][0]) == d["state"]


def test_pure_s6_step_batch_is_not_silently_wrong():
    """BC-шаг схемы 6 реализован: непарный батч валится ValueError, а не
    NotImplementedError. Полный паритет loss/градиентов с torch — в test_arent_loss_v6.
    """
    p = _policy()
    with pytest.raises(ValueError, match="вместо 2"):
        p.step_batch([_sample_v6()])


def test_pure_s6_conv_forward_matches_torch():
    """Паритет pure ↔ torch на одних весах: расхождение <= 1e-5 по всем логитам и value."""
    torch = pytest.importorskip("torch")
    from arent.torch_net import TorchPolicy

    cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
    params = copy.deepcopy(net.init_params(cfg))
    pure = PurePolicy(cfg, copy.deepcopy(params))
    th = TorchPolicy(cfg, copy.deepcopy(params), device="cpu")
    s = _sample_v6(seed=5)

    pv = pure.predict(s)
    tv = th.predict({**s, "state": list(s["state"])})
    assert pv["value"] == pytest.approx(tv["value"], abs=1e-4)
    for key in ("plan", "target", "weapon", "maneuver"):
        assert pv[key] == tv[key], key

    # Логиты сверяем не только по argmax: замаскированный softmax каждой головы.
    *_, logits, _cache, value = pure.forward(s)
    state = torch.tensor([s["state"]], dtype=torch.float32)
    slots = {g: torch.tensor([s[g]], dtype=torch.float32) for g in pure._groups}
    masks = {g: torch.tensor([s["mask"][g]], dtype=torch.float32) for g in pure._groups}
    with torch.no_grad():
        t_logits, t_value = th._pass(state, slots, masks)
    assert float(value) == pytest.approx(float(t_value.item()), abs=1e-5)
    for g in pure._groups:
        allowed, values = logits[g]
        got = [values[allowed.index(i)] for i in range(len(s[g]))]
        want = [float(x) for x in t_logits[g][0].tolist()]
        for a, b in zip(got, want):
            assert a == pytest.approx(b, abs=1e-5), g
