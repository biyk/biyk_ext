# tests/test_arent_combo3d_execution.py — Stage D: исполнение с 3D-intent target × action × mode.
#
# Пиннится approved-контракт Stage 6:
#   * forward #1 выбирает ТРОЙКУ (target, action, mode) joint argmax по 3D combo-маске;
#     отдельной mode-головы нет, режим приходит из оси M;
#   * маршрут forward #2 переиспользует ЗАРАНЕЕ посчитанный Candidate3D.route —
#     никакого route_mode_for / повторного PathModule.route в комбо-пути;
#   * M_action = M_legal_v5 ∩ M_compatible: ось действий obs1 ограничена действиями,
#     совместимыми с предсказанным режимом;
#   * action.mode наследует intent.mode; execution API версионирован (combo_rank=3);
#   * старые 2D combo-маски отвергаются.
import copy

import pytest

from arent import backend, dataset, net, play, slots_v3, spec6
from arent.encode_v6 import per_target_routes
from arent.observe import observe
from planner.context import BattleContext

from tests.conftest import make_npc, make_scene_payload, make_weapon

GS = 50


def _spell_action(aid="fb", sure_ft=30):
    return {"id": aid, "name": "Fire Bolt", "actionKind": "spell",
            "modes": ["spell"], "damage": "1d10", "attackBonus": 5,
            "sureFt": sure_ft, "doubtFt": sure_ft, "ranged": True}


def _payload():
    sword = make_weapon("sword", sure_ft=5, doubt_ft=5, bonus=4)
    bow = make_weapon("bow", sure_ft=30, doubt_ft=120, ranged=True, bonus=3)
    payload = make_scene_payload(
        walls=[],
        npcs=[make_npc("A", 0, 0, disposition=-1),
              make_npc("E", GS, 0, disposition=1)],
        weapons=[sword, bow],
    )
    payload["actions"] = [sword, bow, _spell_action()]
    return payload


def _slots(ctx=None, payload=None):
    payload = payload or _payload()
    ctx = ctx or BattleContext.from_payload(payload)
    obs = observe(ctx)
    obs["action_space"] = "actions"
    slots = slots_v3.build(ctx, obs, action_space="actions")
    slots.maneuvers = list(payload.get("maneuvers", []))
    return ctx, obs, slots


def _model():
    return backend.build(net.Config(schema=6, hidden=8, head=6, seed=3), kind="pure")


# ── 3D argmax ───────────────────────────────────────────────────────────────────

def test_combo_argmax3d_selects_mode_axis():
    ctx, obs, slots = _slots()
    # Искусственные лог-векторы:行动 axis — 3 действия; режим — ось M.
    lts = [0.9, 0.1]
    las = [0.2, 0.7, 0.5]
    # Легальны (t0,a0,melee), (t0,a1,ranged), (t0,a2,spell); лучший — a1/ranged.
    mask = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]]]
    tid, aid, mode, score = play._combo_argmax3d(lts, las, mask, slots)
    assert tid == slots.targets[0]["id"]
    assert aid == slots.weapons[1]["id"]
    assert mode == spec6.MODES[1]  # ranged
    assert score == pytest.approx(lts[0] + las[1])


def test_combo_argmax3d_empty_mask_returns_none():
    _ctx, _obs, slots = _slots()
    mask = [[[0] * len(spec6.MODES) for _ in slots.weapons] for _ in slots.targets]
    assert play._combo_argmax3d([0.0] * len(slots.targets),
                                [0.0] * len(slots.weapons), mask, slots)[:3] == \
        (None, None, None)


# ── переиспользование маршрута ──────────────────────────────────────────────────

def test_route_reuses_precomputed_candidate(monkeypatch):
    from arent import encode_v6, pathmodule as pm

    payload = _payload()
    ctx = BattleContext.from_payload(payload)
    _c, _o, slots = _slots(ctx, payload)
    combo = encode_v6.combo_entries(ctx, slots)
    ok = [c for c in combo["candidates"]
          if c.reason == "ok" and c.route is not None]
    assert ok
    chosen = ok[0]

    def forbidden(*a, **k):
        pytest.fail("PathModule.route не должен вызываться повторно в комбо-пути")

    monkeypatch.setattr(pm.PathModule, "route", forbidden)
    route = play._route_for_intent(combo["candidates"], chosen.target_id, chosen.mode)
    assert route is chosen.route


# ── M_action = M_legal_v5 ∩ M_compatible ────────────────────────────────────────

def test_mode_compatible_mask_restricts_action_axis():
    ctx, obs, slots = _slots()
    from arent import joint
    legal = joint.legal_mask_v5(slots, ctx, spec6.SCHEMA,
                                action_available=encode_has_action(obs))
    before = sum(sum(sum(row) for row in t) for p in legal for t in p)
    assert before > 0
    play._mode_compatible_mask(legal, slots, ctx, "spell")
    after = sum(sum(sum(row) for row in t) for p in legal for t in p)
    assert 0 < after <= before
    # Все не-spell действия в слотах должны быть обнулены на оси действий.
    for w, entry in enumerate(slots.weapons):
        action = ctx.action(entry["id"])
        if action is not None and not action.supports_mode("spell"):
            assert all(not legal[p][t][w][m]
                       for p in range(len(legal))
                       for t in range(len(legal[p]))
                       for m in range(len(legal[p][t][w]))), \
                f"действие {entry['id']} несовместимо со spell и должно быть запрещено"


def encode_has_action(obs):
    from arent.encode_v6 import _has_action
    return _has_action(obs)


# ── execution contract ──────────────────────────────────────────────────────────

def test_play_result_carries_intent_mode_and_execution_version():
    result = play.act(_model(), _payload())
    assert result["schema"] == spec6.SCHEMA
    assert result["combo_rank"] == spec6.COMBO_RANK == 3
    assert result["execution_version"] >= 2
    assert result["intent"]["mode"] in spec6.MODES
    assert result["mode"] == result["intent"]["mode"]
    assert result["route"]["mode"] == result["intent"]["mode"]
    # Каждое действие исполнения наследует режим намерения.
    assert result["actions"]
    assert all(a.get("mode") == result["intent"]["mode"] for a in result["actions"])


def test_play_rejects_legacy_2d_combo_mask(monkeypatch):
    """Старый 2D combo_mask больше не принимается исполнением (combo rank 3)."""
    import arent.encode_v6 as ev6

    payload = _payload()
    real = ev6.combo_entries

    def legacy(*a, **k):
        out = real(*a, **k)
        out["mask"] = [[1 for _ in range(len(out["mask"][0]))]
                       for _ in out["mask"]]
        return out

    monkeypatch.setattr(ev6, "combo_entries", legacy)
    with pytest.raises(ValueError, match="combo_mask|rank 3|3D"):
        play.act(_model(), payload)
