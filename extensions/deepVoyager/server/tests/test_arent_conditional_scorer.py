# tests/test_arent_conditional_scorer.py — conditional scorer per-triple candidate features.

import copy
import functools
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from arent import dataset, encode_v6, net, spec6
from arent.teacher import pinned
from arent.teachers import get_teacher
from arent.torch_net import TorchPolicy, _combo_batch
from arent.pure_net import PurePolicy, _logp_map
from planner.context import BattleContext


def _make_combo_mask(n_targets=2, n_weapons=2):
    """Simple mask: all triples valid."""
    M = len(spec6.MODES)
    return [[[1] * M for _ in range(n_weapons)] for _ in range(n_targets)]


def _zero_crf(batch_size=1, T=2, A=2, R=5):
    """Zero candidate_route_feat [B,T,A,M,R]."""
    M = len(spec6.MODES)
    return [[[[[0.0] * R for _ in range(M)] for _ in range(A)] for _ in range(T)] for _ in range(batch_size)]


class TestConditionalScorerPerTriple:
    """Проверка что lm(t,a,m) зависит от candidate features тройки (t,a,m), а не obs1."""

    def test_different_modes_get_different_scores_same_target_action(self):
        """Одна цель + одно действие, два режима → разные scores при разных candidate features.

        Если scorer использует per-triple candidate features, то изменение R-вектора
        для (t=0,a=0,m=melee) vs (t=0,a=0,ranged) должно давать разные lm значения.
        """
        import torch
        cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
        p = TorchPolicy(cfg)

        # Non-zero lm_weight to make scores differ
        n_modes = len(spec6.MODES)
        R_feat = 5
        lm_w = torch.tensor([[0.1] * R_feat for _ in range(n_modes)], dtype=torch.float32)

        lts = torch.zeros(1, 2)   # [B,T] - zero logits for targets
        las = torch.zeros(1, 2)   # [B,A] - zero logits for weapons
        mask = torch.tensor(_make_combo_mask(), dtype=torch.float32).unsqueeze(0)  # [1,T,A,M]

        # Candidate features: (t=0,a=0,melee=0) has high path_exists; (ranged=1) has low.
        crf = _zero_crf()
        # Set different features for mode 0 vs mode 1 at (t=0, a=0).
        crf[0][0][0][0] = [1.0, 0.5, 1.0, 0.0, 1.0]   # melee: reachable, has_route
        crf[0][0][1][0] = [0.0, 0.8, 0.0, 0.0, 0.0]    # ranged: no route

        combo_logp, _z = _combo_batch(lts, las, mask, torch.tensor(crf), lm_w)
        assert combo_logp.shape == (1, 2, 2, n_modes)

        # The log-prob at (t=0,a=0,m=melee) should differ from (t=0,a=0,m=ranged).
        lp_melee = float(combo_logp[0, 0, 0, 0])
        lp_ranged = float(combo_logp[0, 0, 1, 0])
        # With different candidate features and non-zero lm_w, scores should differ.
        assert abs(lp_melee - lp_ranged) > 0.001, \
            f"Scores should differ for different candidate features: melee={lp_melee:.4f} ranged={lp_ranged:.4f}"

    def test_different_actions_get_different_scores_same_target(self):
        """Два разных action для одной цели → разные scores при разных candidate features.

        Если scorer использует per-triple features, то (t=0,a=0) и (t=0,a=1) с разными
        R-векторами должны давать разные lm значения.
        """
        import torch
        cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
        p = TorchPolicy(cfg)

        n_modes = len(spec6.MODES)
        R_feat = 5
        lm_w = torch.tensor([[0.1] * R_feat for _ in range(n_modes)], dtype=torch.float32)

        lts = torch.zeros(1, 2)   # [B,T] - zero logits for targets
        las = torch.zeros(1, 2)   # [B,A] - zero logits for weapons
        mask = torch.tensor(_make_combo_mask(), dtype=torch.float32).unsqueeze(0)

        crf = _zero_crf()
        # Different features for (t=0,a=0,m=melee) vs (t=0,a=1,m=melee).
        crf[0][0][0][0] = [1.0, 0.2, 1.0, 1.0, 1.0]   # a=0: good route
        crf[0][1][0][0] = [0.0, 0.9, 0.0, 0.0, 0.0]    # a=1: no route

        combo_logp, _z = _combo_batch(lts, las, mask, torch.tensor(crf), lm_w)
        assert combo_logp.shape == (1, 2, 2, n_modes)

        lp_a0 = float(combo_logp[0, 0, 0, 0])
        lp_a1 = float(combo_logp[0, 0, 1, 0])
        assert abs(lp_a0 - lp_a1) > 0.001, \
            f"Scores should differ for different action features: a0={lp_a0:.4f} a1={lp_a1:.4f}"

    def test_zero_crf_gives_same_scores_as_no_feat(self):
        """Нулевые candidate features → те же scores что без lm (lm=0)."""
        import torch
        cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
        p = TorchPolicy(cfg)

        n_modes = len(spec6.MODES)
        lts = torch.randn(1, 2) * 0.5
        las = torch.randn(1, 2) * 0.5
        mask = torch.tensor(_make_combo_mask(), dtype=torch.float32).unsqueeze(0)

        # With zero candidate features (lm=0 effectively).
        crf_zero = _zero_crf()
        lm_w = torch.ones(n_modes, 5, dtype=torch.float32) * 0.1

        logp_with_zerofeat, _z1 = _combo_batch(lts, las, mask, torch.tensor(crf_zero), lm_w)

        # Without candidate features (lm=0).
        logp_no_feat, _z2 = _combo_batch(lts, las, mask, None, None)

        diff = float((logp_with_zerofeat - logp_no_feat).abs().max())
        assert diff < 1e-6, f"Zero CRF should equal no feat: max_diff={diff:.8f}"

    def test_pure_policy_candidate_features(self):
        """Pure policy корректно читает candidate_route_feat из s0 и вычисляет lm."""
        cfg = net.Config(schema=6, hidden=16, head=8, seed=42)
        p = PurePolicy(cfg)

        # Create a minimal sample with candidate_route_feat.
        d = spec6.dims6()
        rng = __import__('random').Random(99)
        state0 = [rng.uniform(-0.1, 0.1) for _ in range(d["state"])]
        cells = [[rng.uniform(-0.1, 0.1) for _ in range(d["cell_feat"])] for _ in range(d["cells"])]
        targets = [[rng.uniform(-0.1, 0.1) for _ in range(d["target_feat"])] for _ in range(d["targets"])]
        weapons = [[rng.uniform(-0.1, 0.1) for _ in range(d["weapon_feat"])] for _ in range(d["weapons"])]
        maneuvers = [[rng.uniform(-0.1, 0.1) for _ in range(d["maneuver_feat"])] for _ in range(d["maneuvers"])]

        M = len(spec6.MODES)
        combo_mask = [[[1] * M for _ in range(d["weapons"])] for _ in range(d["targets"])]
        # Make a small subset valid.
        for ti in range(2):
            for ai in range(2):
                combo_mask[ti][ai][0] = 1

        # Candidate features: [T][A][M][R=5].
        crf = [[[[0.0]*5 for _ in range(M)] for _ in range(d["weapons"])] for _ in range(d["targets"])]
        crf[0][0][0] = [1.0, 0.3, 1.0, 0.5, 1.0]

        s0 = {
            "schema": 6,
            "state": state0,
            "cells": cells, "targets": targets,
            "weapons": weapons, "maneuvers": maneuvers,
            "mask": {"cells": [1]*d["cells"], "targets": [1]*d["targets"],
                     "weapons": [1]*d["weapons"], "maneuvers": [1]*d["maneuvers"]},
            "legal": [[[[1 for _ in range(d["maneuvers"])] for _ in range(d["weapons"])]
                       for _ in range(d["targets"])] for _ in range(d["cells"])],
            "y": {"plan": 0, "target": 0, "weapon": 0, "maneuver": spec6.MANEUVER_NONE},
            "combo_label": {"target": 0, "weapon": 0, "mode": "melee", "mode_index": 0},
            "combo_mask": combo_mask,
            "value": 0.0,
            "candidate_route_feat": crf,
        }

        # obs1 sample (minimal).
        s1 = dict(s0)
        s1["state"] = state0[:]  # same dims

        acc = {"pairs": 1, "n_valid": 1, "combo_sum": 0.0, "combo_valid": 0,
               "joint_sum": 0.0, "value_sum": 0.0}
        try:
            p._accumulate_v6_pair(s0, s1, acc)
            assert acc["combo_valid"] > 0, f"combo should be valid, got combo_valid={acc['combo_valid']}"
        except Exception as e:
            pytest.fail(f"_accumulate_v6_pair with candidate_route_feat raised: {e}")


class TestCandidateFeatureIndexMapping:
    """Соответствие индексов candidate_route_feat слотам target/action и combo_mask."""

    def test_full_shape_and_slot_indices_multiple_targets_actions(self):
        """[T][A][M][R] имеет ПОЛНУЮ форму голов (9×9), id мапятся в первые позиции."""
        T = net.group_total("targets", spec6.SCHEMA)
        A = net.group_total("weapons", spec6.SCHEMA)
        M = len(spec6.MODES)
        assert (T, A) == (9, 9)

        target_ids = ["tA", "tB"]
        action_ids = ["a1", "a2"]
        route = SimpleNamespace(status=SimpleNamespace(value="route_found"))
        candidates = [
            SimpleNamespace(target_id="tB", action_id="a2", mode="melee",
                            route=route, path_cost=2.0,
                            reachable=True, strategic=True),
            SimpleNamespace(target_id="tA", action_id="a2", mode="ranged",
                            route=None, path_cost=float("inf"),
                            reachable=False, strategic=False),
        ]

        feat = encode_v6._encode_candidate_features(candidates, target_ids, action_ids)
        assert len(feat) == T
        assert all(len(row) == A for row in feat)
        assert all(len(cell) == M for row in feat for cell in row)
        assert all(len(vec) == 5 for row in feat for cell in row for vec in cell)

        # Реальные слоты: tB→ti=1, a2→ai=1, melee→mi=0.
        assert feat[1][1][0] == [1.0, 0.25, 1.0, 1.0, 1.0]
        # Второй кандидат: tA→ti=0, a2→ai=1, ranged→mi=1, маршрута нет → все нули.
        assert feat[0][1][1] == [0.0] * 5
        # Остальные слоты (включая padding 2..8) — нули.
        for ti in range(T):
            for ai in range(A):
                for mi in range(M):
                    if (ti, ai, mi) != (1, 1, 0):
                        assert feat[ti][ai][mi] == [0.0] * 5, (ti, ai, mi)

    def test_scorer_reads_features_of_exact_triple_multi_target_action(self):
        """Torch combo logp совпадает с ручным расчётом lm(t,a,m) для 9×9×3."""
        T, A, M = 9, 9, len(spec6.MODES)
        w = [[0.01 * (m + 1) * (k + 1) for k in range(5)] for m in range(M)]
        crf = [[[[0.0] * 5 for _ in range(M)] for _ in range(A)] for _ in range(T)]
        # Три разные тройки: (0,0,melee), (1,2,ranged), (2,4,spell).
        triples = [(0, 0, 0), (1, 2, 1), (2, 4, 2)]
        for n, (t, a, m) in enumerate(triples, start=1):
            crf[t][a][m] = [float(n), 0.2 * n, 0.3 * n, 0.4 * n, 1.0]

        mask = [[[1] * M for _ in range(A)] for _ in range(T)]
        lts = torch.tensor([[0.07 * t for t in range(T)]], dtype=torch.float32)
        las = torch.tensor([[-0.05 * a for a in range(A)]], dtype=torch.float32)
        logp, _z = _combo_batch(lts, las, torch.tensor(mask, dtype=torch.float32).unsqueeze(0),
                                torch.tensor(crf).unsqueeze(0), torch.tensor(w, dtype=torch.float32))
        assert logp.shape == (1, T, A, M)

        u = torch.full((1, T, A, M), float("-inf"), dtype=torch.float32)
        for t in range(T):
            for a in range(A):
                for m in range(M):
                    lm = sum(w[m][k] * crf[t][a][m][k] for k in range(5))
                    u[0, t, a, m] = float(lts[0, t] + las[0, a] + lm)
        expected = u - torch.logsumexp(u.reshape(1, -1), dim=1)[:, None, None, None]
        assert torch.allclose(logp, expected, atol=1e-6), \
            f"candidate scorer ignores per-triple features: max_diff={(logp - expected).abs().max().item()}"


@functools.lru_cache(maxsize=1)
def _v6_pair():
    """Одна реальная пара schem'ы 6 с candidate_route_feat (генератор, teacher-pinned)."""
    pool, _stats = dataset.scenario_sources(6, seed=7)
    teacher = get_teacher("greedy", rounds=1)
    for name, payload in pool:
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue
        with pinned(rounds=1):
            rows = dataset.sample_one_v6(
                name, payload, teacher, {"src": ctx.src_id, "rounds": 0, "variant": 0})
        if rows[0][0] is not None and rows[0][0].get("candidate_route_feat"):
            return [row[0] for row in rows]
    pytest.skip("нет сцены схемы 6 с candidate_route_feat")


def _pair_with_candidate_features():
    """Пара с заведомо ненулевыми per-triple фичами на нескольких легальных тройках."""
    pair = copy.deepcopy(_v6_pair())
    s0 = pair[0]
    T = net.group_total("targets", spec6.SCHEMA)
    A = net.group_total("weapons", spec6.SCHEMA)
    M = len(spec6.MODES)
    crf = [[[[0.0] * 5 for _ in range(M)] for _ in range(A)] for _ in range(T)]
    filled = 0
    for t in range(T):
        for a in range(A):
            for m in range(M):
                if s0["combo_mask"][t][a][m] and filled < 4:
                    crf[t][a][m] = [0.2 * (filled + 1), 0.1, 0.3, 0.4, 1.0]
                    filled += 1
    assert filled > 0, "нужна непустая combo-маска"
    s0["candidate_route_feat"] = crf
    return pair


class TestTorchPureCandidateParity:
    """Parity Torch/Pure на одинаковых весах, батче и candidate_route_feat."""

    @staticmethod
    def _params():
        cfg = net.Config(schema=6, hidden=8, head=6, seed=5)
        cfg.weight_decay = 0.0
        cfg.momentum = 0.0
        params = net.init_params(cfg)
        M = len(spec6.MODES)
        params["combo_lm_w"] = [[0.01 * (m + 1) * (k + 1) for k in range(5)]
                                for m in range(M)]
        return cfg, params

    def test_forward_metrics_and_candidate_gradients_match(self):
        """candidate scores, combo/joint/value, loss и градиент combo_lm_w совпадают."""
        pair = _pair_with_candidate_features()
        cfg, params = self._params()
        pure = PurePolicy(cfg, copy.deepcopy(params))
        th = TorchPolicy(cfg, copy.deepcopy(params), device="cpu")

        # Градиент combo_lm_w — прямое доказательство, что ОБА бэкенда читают
        # candidate_route_feat той же тройки (t,a,m). Pure_zeroing _update после шага,
        # поэтому снимаем снимок до обновления (как в test_arent_loss_v6).
        captured = {}
        original_update = pure._update

        def capture(lr):
            captured["combo_lm_w"] = copy.deepcopy(pure.grad.get("combo_lm_w"))
            original_update(lr)

        pure._update = capture
        pr = pure.step_batch(pair, lr=0.0)
        tr = th.step_batch(pair, lr=0.0)
        for key in ("loss", "combo", "joint", "value"):
            assert pr[key] == pytest.approx(tr[key], abs=2e-3), (key, pr[key], tr[key])

        want = captured["combo_lm_w"]
        got = [[float(x) for x in row] for row in th._combo_lm_w.grad.detach().cpu().tolist()]
        assert want is not None
        assert len(want) == len(got) == len(spec6.MODES)
        for m in range(len(got)):
            assert got[m] == pytest.approx(want[m], abs=2e-5), f"combo_lm_w grad row {m}"

    def test_nonzero_lr_updates_combo_lm_w_in_same_direction(self):
        """Оба бэкенда обновляют combo_lm_w при lr>0 против одного и того же градиента."""
        pair = _pair_with_candidate_features()
        cfg, params = self._params()
        pure = PurePolicy(cfg, copy.deepcopy(params))
        th = TorchPolicy(cfg, copy.deepcopy(params), device="cpu")

        before_p = copy.deepcopy(pure.params["combo_lm_w"])
        before_t = th.params["combo_lm_w"]
        pr = pure.step_batch(pair, lr=0.05)
        tr = th.step_batch(pair, lr=0.05)
        after_p = pure.params["combo_lm_w"]
        after_t = th.params["combo_lm_w"]

        assert math.isfinite(pr["loss"]) and math.isfinite(tr["loss"])
        changed_p = any(abs(after_p[m][k] - before_p[m][k]) > 1e-9
                        for m in range(len(after_p)) for k in range(5))
        changed_t = any(abs(after_t[m][k] - before_t[m][k]) > 1e-9
                        for m in range(len(after_t)) for k in range(5))
        assert changed_p and changed_t, "candidate scorer должен обновляться при lr>0"
        # Направление обновления совпадает на значимых компонентах (Adam даёт
        # микро-сдвиги там, где рукописный градиент строго нулевой).
        meaningful = []
        for m in range(len(after_p)):
            for k in range(5):
                dp = after_p[m][k] - before_p[m][k]
                dt = after_t[m][k] - before_t[m][k]
                if abs(dp) > 1e-6 and abs(dt) > 1e-6:
                    meaningful.append((m, k, dp, dt))
        assert meaningful, "должны быть значимые обновления combo_lm_w"
        assert all(dp * dt > 0 for _m, _k, dp, dt in meaningful), meaningful


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
