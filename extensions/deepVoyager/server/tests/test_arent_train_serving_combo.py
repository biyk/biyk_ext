# tests/test_arent_train_serving_combo.py — train/serving mismatch схемы 6 (stage 6).
#
# Единственная формула combo:
#   u(t,a,m) = lts[t] + lws[a] + W_m · CRF[t,a,m]
#Joint-нормировка — по ВСЕМ допустимым тройкам 3D combo_mask[T][A][M], не по головам.
#
# Тесты намеренно берут НЕНУЛЕВЫЕ и РАЗНЫЕ по режимам W_m: при нулевой инициализации
# дефект не проявлялся (старый pure-inference preflight проверял только загрузку).
# Проверяется содержательное совпадениеtraining и serving, а не «модель загрузилась».
import copy
import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from arent import backend, encode_v6, joint as joint_mod, net, play, pure_net, scores, slots_v3, spec6, torch_net
from arent.observe import observe
from planner.context import BattleContext

from tests.conftest import make_npc, make_scene_payload, make_weapon

GS = 50
M = len(spec6.MODES)
R = 5


# ─────────────────────────── helpers ───────────────────────────

def _cfg():
    cfg = net.Config(schema=6, hidden=8, head=6, seed=5)
    cfg.weight_decay = 0.0
    return cfg


def _weights():
    """Ненулевые, РАЗНЫЕ по режимам W_m [M][5] — нули не ловят дефект."""
    return [[0.35 + 0.17 * m + 0.06 * k for k in range(R)] for m in range(M)]


def _params():
    p = net.init_params(_cfg())
    p["combo_lm_w"] = _weights()
    return p


def _crf(t_n, a_n):
    return [[[[0.0] * R for _ in range(M)] for _ in range(a_n)] for _ in range(t_n)]


def _full_mask(t_n, a_n):
    return [[[1] * M for _ in range(a_n)] for _ in range(t_n)]


def _slots(t_ids, a_ids):
    return SimpleNamespace(targets=[{"id": x} for x in t_ids],
                           weapons=[{"id": x} for x in a_ids])


def _utility(lts, lws, crf, w, t, a, m):
    return (float(lts[t]) + float(lws[a])
            + sum(float(w[m][k]) * float(crf[t][a][m][k]) for k in range(R)))


def _logz(lts, lws, mask, crf, w):
    vals = [_utility(lts, lws, crf, w, t, a, m)
            for t, row in enumerate(mask)
            for a, modes in enumerate(row)
            for m, ok in enumerate(modes) if ok]
    top = max(vals)
    return top + math.log(sum(math.exp(v - top) for v in vals))


def _sample(lts, lws, mask, crf, label=(0, 0, 0)):
    """Sample с подменёнными головами: метрика/chooser тестируются изолированно."""
    d = net.dims_for(6)
    sample = {"schema": 6, "state": [0.0] * d["state"], "value": 0.0,
              "combo_mask": mask, "candidate_route_feat": crf,
              "combo_label": {"target": label[0], "weapon": label[1],
                              "mode_index": label[2]},
              "meta": {"phase": "obs0", "pair": "unit"}}
    model = SimpleNamespace(cfg=_cfg(), params={"combo_lm_w": _weights()},
                            all_head_logp=lambda s: (
                                [0.0] * d["cells"], lts, lws,
                                [0.0] * d["maneuvers"], 0.0))
    return sample, model


def _payload():
    sword = make_weapon("sword", sure_ft=5, doubt_ft=5, bonus=4)
    bow = make_weapon("bow", sure_ft=30, doubt_ft=120, ranged=True, bonus=3)
    spell = {"id": "fb", "name": "Fire Bolt", "actionKind": "spell",
             "modes": ["spell"], "damage": "1d10", "attackBonus": 5,
             "sureFt": 30, "doubtFt": 30, "ranged": True}
    payload = make_scene_payload(
        walls=[],
        npcs=[make_npc("A", 0, 0, disposition=-1),
              make_npc("E_near", 2 * GS, 0, disposition=1),
              make_npc("E_far", 6 * GS, 0, disposition=1)],
        weapons=[sword, bow],
    )
    payload["actions"] = [sword, bow, spell]
    payload["speed"] = 30
    return payload


def _ctx_slots(payload):
    ctx = BattleContext.from_payload(payload)
    obs = observe(ctx)
    obs["action_space"] = "actions"
    slots = slots_v3.build(ctx, obs, action_space="actions")
    slots.maneuvers = list(payload.get("maneuvers", []))
    return ctx, obs, slots


# ─────────────────────── 1. Чувствительность chooser'а ───────────────────────

def test_crf_alone_can_flip_selected_mode():
    slots = _slots(["t0"], ["a0"])
    w = _weights()
    a, b = _crf(1, 1), _crf(1, 1)
    a[0][0][0][0] = 5.0
    b[0][0][1][0] = 5.0
    pick_a = play._combo_argmax3d([0.0], [0.0], _full_mask(1, 1), slots,
                                  candidate_feat=a, lm_weight=w)
    pick_b = play._combo_argmax3d([0.0], [0.0], _full_mask(1, 1), slots,
                                  candidate_feat=b, lm_weight=w)
    assert pick_a[2] == spec6.MODES[0]
    assert pick_b[2] == spec6.MODES[1]


def test_lm_weight_alone_can_flip_selected_mode():
    slots = _slots(["t0"], ["a0"])
    crf = _crf(1, 1)
    crf[0][0][0][0] = crf[0][0][1][0] = 5.0
    wa, wb = [[0.0] * R for _ in range(M)], [[0.0] * R for _ in range(M)]
    wa[0][0], wb[1][0] = 5.0, 5.0
    pick_a = play._combo_argmax3d([0.0], [0.0], _full_mask(1, 1), slots,
                                  candidate_feat=crf, lm_weight=wa)
    pick_b = play._combo_argmax3d([0.0], [0.0], _full_mask(1, 1), slots,
                                  candidate_feat=crf, lm_weight=wb)
    assert pick_a[2] == spec6.MODES[0]
    assert pick_b[2] == spec6.MODES[1]


def test_lm_weight_is_mode_specific():
    slots = _slots(["t0"], ["a0"])
    crf = _crf(1, 1)
    crf[0][0][0][0] = crf[0][0][1][0] = 1.0
    w0, w1 = _weights(), _weights()
    w0[0][0] += 7.0
    mask0 = [[[1 if m == 0 else 0 for m in range(M)]]]
    mask1 = [[[1 if m == 1 else 0 for m in range(M)]]]
    before0 = play._combo_argmax3d([0.0], [0.0], mask0, slots,
                                   candidate_feat=crf, lm_weight=w1)[3]
    before1 = play._combo_argmax3d([0.0], [0.0], mask1, slots,
                                   candidate_feat=crf, lm_weight=w1)[3]
    after0 = play._combo_argmax3d([0.0], [0.0], mask0, slots,
                                  candidate_feat=crf, lm_weight=w0)[3]
    after1 = play._combo_argmax3d([0.0], [0.0], mask1, slots,
                                  candidate_feat=crf, lm_weight=w0)[3]
    assert after0 == pytest.approx(before0 + 7.0)
    assert after1 == pytest.approx(before1)


def test_same_target_action_different_modes_score_differently():
    crf = _crf(1, 1)
    crf[0][0][0][0] = 1.0
    crf[0][0][2][0] = 4.0
    w = _weights()
    assert _utility([0.0], [0.0], crf, w, 0, 0, 0) != \
        _utility([0.0], [0.0], crf, w, 0, 0, 2)
    lts, lws = [0.0], [0.0]
    mask = _full_mask(1, 1)
    sample, model = _sample(lts, lws, mask, crf, label=(0, 0, 0))
    other = copy.deepcopy(sample)
    other["combo_label"]["mode_index"] = 2
    nll0, _ = scores._combo_bits(model, sample)
    nll2, _ = scores._combo_bits(model, other)
    assert nll0 != pytest.approx(nll2, abs=1e-4)


# ─────────────────────── 2. scores.py ───────────────────────

def test_scores_combo_bits_uses_training_formula():
    lts, lws = [0.13, -0.4], [0.27, 0.05]
    mask = _full_mask(2, 2)
    crf = _crf(2, 2)
    crf[0][1][2][0] = 1.7
    crf[1][0][1][0] = 0.9
    w = _weights()
    sample, model = _sample(lts, lws, mask, crf, label=(0, 1, 2))

    got, ok = scores._combo_bits(model, sample)
    want = _logz(lts, lws, mask, crf, w) - _utility(lts, lws, crf, w, 0, 1, 2)
    simplified = _logz(lts, lws, mask, crf, w) - (lts[0] + lws[1])
    assert got == pytest.approx(want, abs=1e-6)
    assert ok == 1
    assert abs(got - simplified) > 1e-3, "метрика обязана чувствовать W_m·CRF"


# ─────────────────────── 3. TORCH ↔ Pure parity ───────────────────────

def test_torch_pure_parity_at_nonzero_w():
    cfg, params = _cfg(), _params()
    pure = pure_net.PurePolicy(cfg, copy.deepcopy(params))
    tp = torch_net.TorchPolicy(cfg, copy.deepcopy(params), device="cpu")

    slots = _slots(["t0", "t1"], ["a0", "a1"])
    mask = _full_mask(2, 2)
    crf = _crf(2, 2)
    crf[0][1][2][0] = crf[1][0][1][0] = 2.0
    lts, lws = [0.31, -0.12], [-0.07, 0.44]

    out = []
    for model in (pure, tp):
        model.all_head_logp = lambda s, _l=(lts, lws): (
            [0.0] * net.group_total("cells", 6), _l[0], _l[1],
            [0.0] * net.group_total("maneuvers", 6), 0.0)
        nll, ok = scores._combo_bits(model, {
            "schema": 6, "combo_mask": mask, "candidate_route_feat": crf,
            "combo_label": {"target": 0, "weapon": 1, "mode_index": 2}})
        pick = play._combo_argmax3d(lts, lws, mask, slots,
                                    candidate_feat=crf, lm_weight=params["combo_lm_w"])
        out.append((nll, ok, pick))

    assert out[0][0] == pytest.approx(out[1][0], abs=1e-6)
    assert out[0][1] == out[1][1]
    assert out[0][2] == out[1][2]
    assert out[0][2][2] == spec6.MODES[2]


# ─────────────────────── 4. obs0 получает CRF из кандидатов ───────────────────────

def test_obs0_carries_crf_from_combo_candidates(monkeypatch):
    payload = _payload()
    ctx, obs, slots = _ctx_slots(payload)
    combo = encode_v6.combo_entries(ctx, slots)
    tids = [str(t.get("id")) for t in slots.targets]
    aids = [str(a.get("id")) for a in slots.weapons]

    seen = {}
    real_entries = encode_v6.combo_entries

    def capture_entries(c, s):
        value = real_entries(c, s)
        seen["combo"] = value
        return value

    model = backend.build(_cfg(), kind="pure")
    real_logp = model.all_head_logp

    def capture_logp(sample):
        seen.setdefault("obs0", sample)
        return real_logp(sample)

    model.all_head_logp = capture_logp
    monkeypatch.setattr(encode_v6, "combo_entries", capture_entries)
    play.act(model, payload)

    obs0 = seen["obs0"]
    crf = obs0["candidate_route_feat"]
    want = encode_v6._encode_candidate_features(seen["combo"]["candidates"], tids, aids)
    assert crf == want
    d = net.dims_for(6)
    assert len(crf) == d["targets"] and len(crf[0]) == d["weapons"]
    assert len(crf[0][0]) == len(spec6.MODES) and len(crf[0][0][0]) == R


# ─────────────────────── 5. Полный путь load_policy → act ───────────────────────

def test_load_policy_to_play_pins_selected_combo(monkeypatch, tmp_path):
    payload = _payload()
    ctx, obs, slots = _ctx_slots(payload)
    combo = encode_v6.combo_entries(ctx, slots)

    def idx(entry_id, entries):
        return next(i for i, e in enumerate(entries) if str(e.get("id")) == str(entry_id))

    usable = [c for c in combo["candidates"]
              if c.route is not None and c.reason == "ok"
              and str(c.target_id) in [str(t.get("id")) for t in slots.targets]
              and str(c.action_id) in [str(a.get("id")) for a in slots.weapons]]
    # Обе кандидатуры обязаны быть совместно легальны в A(s); иначе forward #2
    # честно снимает пин (недостижимую melee-атаку закрепить нельзя).
    legal_probe = joint_mod.legal_mask_v5(slots, ctx, 6, action_available=True)

    def jointly_legal(c):
        probe = copy.deepcopy(legal_probe)
        play._mode_compatible_mask(probe, slots, ctx, c.mode)
        return play._pair_in_legal(probe, slots, str(c.target_id), str(c.action_id))

    near = next(c for c in usable if c.target_id == "E_near" and c.action_id == "sword"
                and jointly_legal(c))
    far = next(c for c in usable if c.target_id == "E_far" and c.action_id == "bow"
               and jointly_legal(c))
    assert near.target_id != far.target_id

    nt, na = idx(near.target_id, slots.targets), idx(near.action_id, slots.weapons)
    ft, fa = idx(far.target_id, slots.targets), idx(far.action_id, slots.weapons)
    nm, fm = spec6.MODE_INDEX[near.mode], spec6.MODE_INDEX[far.mode]

    mask = [[[0] * M for _ in range(net.group_total("weapons", 6))]
            for _ in range(net.group_total("targets", 6))]
    mask[nt][na][nm] = mask[ft][fa][fm] = 1

    crf = _crf(net.group_total("targets", 6), net.group_total("weapons", 6))
    crf[ft][fa][fm][0] = 1.0
    weights = [[0.0] * R for _ in range(M)]
    weights[fm][0] = 20.0
    params = _params()
    params["combo_lm_w"] = weights

    path = str(tmp_path / "model.json")
    net.save_params(params, _cfg(), "pure", path)
    policy = backend.load_policy(path, kind="auto")
    assert policy.params["combo_lm_w"][fm][0] == 20.0

    seen = {}

    def forced_logp(sample):
        seen.setdefault("obs0", sample)
        d = net.dims_for(6)
        return ([0.0] * d["cells"], [0.0] * d["targets"], [0.0] * d["weapons"],
                [0.0] * d["maneuvers"], 0.0)

    policy.all_head_logp = forced_logp
    monkeypatch.setattr(encode_v6, "combo_entries", lambda c, s: dict(combo, mask=mask))
    monkeypatch.setattr(encode_v6, "_encode_candidate_features",
                        lambda _c, _t, _a: crf)

    def forbidden_fallback(*a, **k):
        pytest.fail("nearest-enemy fallback не должен подменять выбранный combo")

    monkeypatch.setattr(play, "_serve_route_nearest_3d", forbidden_fallback)
    route_calls = []
    real_route_for = play._route_for_intent

    def spy(candidates, target_id, mode):
        r = real_route_for(candidates, target_id, mode)
        route_calls.append((target_id, mode, r))
        return r

    monkeypatch.setattr(play, "_route_for_intent", spy)

    result = play.act(policy, payload)

    assert seen["obs0"]["candidate_route_feat"] == crf
    assert result["intent"] == {"target": str(far.target_id),
                                "action": str(far.action_id), "mode": far.mode,
                                "pinned": True, "fallback": False}
    assert result["mode"] == far.mode
    assert result["route"]["mode"] == far.mode
    assert result["route"]["target"] == str(far.target_id)
    assert result["route"]["pinned_combo"] is True
    assert result["actions"] and all(a.get("mode") == far.mode for a in result["actions"])
    assert route_calls and route_calls[0][0] == str(far.target_id)
    assert route_calls[0][1] == far.mode
    assert route_calls[0][2] is far.route


# ─────────────────────── 6. Пустая маска и legacy ───────────────────────

def test_empty_combo_mask_skips_combo_loss_but_keeps_joint(monkeypatch):
    payload = _payload()
    ctx, obs, slots = _ctx_slots(payload)
    combo = encode_v6.combo_entries(ctx, slots)
    d = net.dims_for(6)
    empty = [[[0] * M for _ in range(d["weapons"])] for _ in range(d["targets"])]
    monkeypatch.setattr(encode_v6, "combo_entries", lambda c, s: dict(combo, mask=empty))

    model = backend.build(_cfg(), kind="pure")
    result = play.act(model, payload)
    assert result["intent"]["pinned"] is False
    assert result["intent"]["fallback"] is True
    assert result["route"]["pinned_combo"] is False


def test_legacy_2d_combo_checkpoint_rejected(tmp_path):
    params = net.init_params(_cfg())
    path = str(tmp_path / "m.json")
    net.save_params(params, _cfg(), "pure", path)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    raw["dims"]["combo_rank"] = 2
    legacy = str(tmp_path / "legacy2d.json")
    with open(legacy, "w", encoding="utf-8") as f:
        json.dump(raw, f)
    with pytest.raises(ValueError, match="combo_rank|2D|3D"):
        net.load(legacy)


# ─────────────────────── 7. Checkpoint round-trip ───────────────────────

def test_checkpoint_roundtrip_keeps_nonzero_w(tmp_path):
    cfg, params = _cfg(), _params()
    path = str(tmp_path / "m.json")
    net.save_params(params, cfg, "torch", path)
    loaded_t = backend.load_policy(path, kind="torch")
    loaded_p = backend.load_policy(path, kind="pure")
    for loaded in (loaded_t, loaded_p):
        assert len(loaded.params["combo_lm_w"]) == len(params["combo_lm_w"])
        for row_got, row_want in zip(loaded.params["combo_lm_w"], params["combo_lm_w"]):
            assert row_got == pytest.approx(row_want, abs=1e-6)

    slots = _slots(["t0"], ["a0"])
    crf = _crf(1, 1)
    crf[0][0][0][0] = 3.0
    mask = _full_mask(1, 1)
    picks = [play._combo_argmax3d([0.0], [0.0], mask, slots,
                                  candidate_feat=crf, lm_weight=m.params["combo_lm_w"])
             for m in (loaded_t, loaded_p)]
    assert picks[0][:3] == picks[1][:3]
    assert picks[0][3] == pytest.approx(picks[1][3], abs=1e-5)


# ─────────────────────── 8. Паритет на РЕАЛЬНЫх сетях + формула обучения ───────────────────────
def test_real_torch_and_pure_match_training_formula_at_nonzero_w():
    """Метрика и chooser на настоящих политиках считают ровно u(t,a,m) обучения.

    Вход — настоящий obs0 генератора датасета (CRF из combo['candidates'] в том же
    порядке T/A/M), веса W_m ненулевые. Ожидание считается независимым хелпером
    _logz/_utility, а не вызовом тех же функций, которые тестируем.
    """
    cfg, params = _cfg(), _params()
    payload = _payload()
    ctx, obs, slots = _ctx_slots(payload)
    combo = encode_v6.combo_entries(ctx, slots)
    mask = combo["mask"]
    nz = [(t, a, m) for t, row in enumerate(mask)
          for a, modes in enumerate(row) for m, ok in enumerate(modes) if ok]
    assert nz, "нужна непустая combo-маска"
    t_lab, a_lab, m_lab = nz[0]

    tids = [str(x.get("id")) for x in slots.targets]
    aids = [str(x.get("id")) for x in slots.weapons]
    crf = encode_v6._encode_candidate_features(combo["candidates"], tids, aids)
    crf[t_lab][a_lab][m_lab][0] = 1.0
    weights = [[0.0] * R for _ in range(M)]
    weights[m_lab][0] = 3.0
    params["combo_lm_w"] = weights

    sample = encode_v6.encode(
        ctx, obs, slots, {"plan": 0, "target": t_lab, "weapon": a_lab,
                          "maneuver": spec6.MODES[m_lab]},
        0.0, {"pair": "parity"}, phase="obs0", per_target={},
        combo_label={"target": t_lab, "weapon": a_lab, "mode_index": m_lab},
        combo_mask=mask, candidates=combo["candidates"],
        target_ids=tids, action_ids=aids)
    sample["candidate_route_feat"] = crf

    got = []
    for model in (pure_net.PurePolicy(cfg, copy.deepcopy(params)),
                  torch_net.TorchPolicy(cfg, copy.deepcopy(params), device="cpu")):
        nll, ok = scores._combo_bits(model, sample)
        _lcs, lts, lws, _lms, _v = model.all_head_logp(sample)
        want = _logz(lts, lws, mask, crf, weights) - _utility(
            lts, lws, crf, weights, t_lab, a_lab, m_lab)
        pick = play._combo_argmax3d(lts, lws, mask, slots,
                                    candidate_feat=crf, lm_weight=weights)
        best = max(((_utility(lts, lws, crf, weights, t, a, m), t, a, m)
                    for t, row in enumerate(mask)
                    for a, modes in enumerate(row)
                    for m, flag in enumerate(modes) if flag))
        assert nll == pytest.approx(want, abs=1e-4)
        assert ok == int((best[1], best[2], best[3]) == (t_lab, a_lab, m_lab))
        assert pick[:3] == (str(tids[best[1]]), str(aids[best[2]]), spec6.MODES[best[3]])
        assert pick[3] == pytest.approx(best[0], abs=1e-4)
        got.append((nll, ok, pick))

    assert got[0][0] == pytest.approx(got[1][0], abs=1e-4)
    assert got[0][1] == got[1][1]
    assert got[0][2][:3] == got[1][2][:3]
    assert got[0][2][3] == pytest.approx(got[1][2][3], abs=1e-4)
