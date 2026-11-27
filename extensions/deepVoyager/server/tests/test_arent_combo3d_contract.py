# tests/test_arent_combo3d_contract.py — Stage B: истинная 3D-комбинация target × action × mode.
#
# Пиннитсяapproved-контракт §4.4/§6 (схема 6):
#   * каноническая кандидатура — [T, A, M, R] (цель, действие, режим, ЗАРАНЕЕ посчитанный маршрут);
#   * перебор идёт по ЕДИНОМУ каталогу ctx.actions (оружия + spell-атаки), а не только ctx.weapons;
#   * capability: supports_mode() статичен, mode_available() — baseline; реальная доступность
#     решается при генерации кандидатов и кодируется причиной (reason code);
#   * стратегическая маска — [T][A][M], ось M фиксирована (melee, ranged, spell);
#   * маршрут строится ОДИН раз на пару (цель, режим) и переиспользуется в label/obs1;
#   * никакого неявного route_mode_for в комбо-пути.
import pytest

from arent import spec6, teacher_combo as tc
from arent.pathmodule import RouteStatus
from planner.context import BattleContext
from tests.conftest import make_npc, make_scene_payload, make_weapon

GS = 50


def _spell_action(aid="fb", sure_ft=25):
    return {"id": aid, "name": "Fire Bolt", "actionKind": "spell",
            "modes": ["spell"], "damage": "1d10", "attackBonus": 5,
            "sureFt": sure_ft, "doubtFt": sure_ft, "ranged": True}


def _payload():
    melee = make_weapon("sword", sure_ft=5, doubt_ft=5, bonus=4)
    ranged = make_weapon("bow", sure_ft=30, doubt_ft=120, ranged=True, bonus=3)
    spell = _spell_action()
    payload = make_scene_payload(
        walls=[],
        npcs=[make_npc("A", 0, 0, disposition=-1),
              make_npc("E", GS, 0, disposition=1)],
        weapons=[melee, ranged],
    )
    # Единый каталог = weapon-записи + spell-атака (как шлёт JS /plan в Stage A).
    payload["actions"] = [melee, ranged, spell]
    return payload


def _ctx():
    return BattleContext.from_payload(_payload())


def _enemy(ctx):
    return [e for e in ctx.hostile_targets() if e.is_alive]


# ── [T, A, M, R] ────────────────────────────────────────────────────────────────

def test_candidate3d_is_fixed_four_tuple_with_precomputed_route():
    ctx = _ctx()
    cands = tc.TeacherCombo().candidates(ctx, _enemy(ctx), ctx.actions)
    assert cands, "кандидатуры должны перечисляться"
    c = next(c for c in cands if c.reason == tc.REASON_OK)
    assert isinstance(c, tc.Candidate3D)
    t, a, m, r = c.tuple4
    assert t == c.target_id and a == c.action_id and m == c.mode
    assert r is c.route, "R — тот же RouteResult, что хранится в кандидате"
    assert hasattr(r, "status") and hasattr(r, "path_cost")


def test_enumeration_uses_unified_catalog_including_spell():
    ctx = _ctx()
    cands = tc.TeacherCombo().candidates(ctx, _enemy(ctx), ctx.actions)
    action_ids = {c.action_id for c in cands}
    assert {"sword", "bow", "fb"} <= action_ids, (
        "каталог действий обязан включать и оружие, и spell-атаку")
    # spell-атака доступна ТОЛЬКО в режиме spell.
    assert {c.mode for c in cands if c.action_id == "fb" and c.reason == tc.REASON_OK} <= {"spell"}


def test_reason_codes_for_unsupported_capability():
    ctx = _ctx()
    cands = tc.TeacherCombo().candidates(ctx, _enemy(ctx), ctx.actions)
    melee_at_ranged = [c for c in cands if c.action_id == "sword" and c.mode == "ranged"]
    assert melee_at_ranged and all(c.reason == tc.REASON_UNSUPPORTED for c in melee_at_ranged)
    spell_at_melee = [c for c in cands if c.action_id == "fb" and c.mode == "melee"]
    assert spell_at_melee and all(c.reason == tc.REASON_UNSUPPORTED for c in spell_at_melee)
    assert all(c.reason == tc.REASON_OK for c in cands if c.action_id == "sword" and c.mode == "melee")


def test_route_built_once_per_target_mode_and_reused_by_label(monkeypatch):
    ctx = _ctx()
    teacher = tc.TeacherCombo()
    cands = teacher.candidates(ctx, _enemy(ctx), ctx.actions)
    ok = [c for c in cands if c.reason == tc.REASON_OK]
    # Один и тот же (target, mode) даёт один и тот же объект маршрута.
    by_key = {}
    for c in ok:
        key = (c.target_id, c.mode)
        if key in by_key:
            assert c.route is by_key[key]
        else:
            by_key[key] = c.route

    calls = {"n": 0}
    from arent import pathmodule as pm

    def counted(self, target_id, budget, mode):
        calls["n"] += 1
        return by_key[(target_id, mode)]

    monkeypatch.setattr(pm.PathModule, "route", counted)
    label = teacher.label(ctx, _enemy(ctx), ctx.actions, candidates=cands)
    assert label is not None
    assert calls["n"] == 0, "label обязан переиспользовать уже посчитанные кандидаты"
    assert label.route is not None and label.mode == label.weapon_mode


def test_no_implicit_route_mode_for_in_combo_path(monkeypatch):
    ctx = _ctx()
    monkeypatch.setattr("arent.routeteacher.route_mode_for", lambda *a, **k: pytest.fail(
        "route_mode_for не должен вызываться в комбо-пути"), raising=True)
    teacher = tc.TeacherCombo()
    cands = teacher.candidates(ctx, _enemy(ctx), ctx.actions)
    label = teacher.label(ctx, _enemy(ctx), ctx.actions, candidates=cands)
    assert cands and label is not None


# ── 3D-маска ────────────────────────────────────────────────────────────────────

def test_strategic_mask_is_three_dimensional_with_fixed_mode_axis():
    ctx = _ctx()
    teacher = tc.TeacherCombo()
    cands = teacher.candidates(ctx, _enemy(ctx), ctx.actions)
    target_ids = [str(t.id) for t in _enemy(ctx)]
    action_ids = [str(a.id) for a in ctx.actions]
    mask = teacher.strategic_mask(cands, target_ids, action_ids)
    assert len(mask) == len(target_ids)
    assert all(len(row) == len(action_ids) for row in mask)
    assert all(len(cell) == len(spec6.MODES) for row in mask for cell in row)
    ai = {a: i for i, a in enumerate(action_ids)}
    mi = {m: i for i, m in enumerate(spec6.MODES)}
    assert mask[0][ai["sword"]][mi["melee"]] == 1
    assert mask[0][ai["bow"]][mi["ranged"]] == 1
    assert mask[0][ai["fb"]][mi["spell"]] == 1
    assert mask[0][ai["sword"]][mi["ranged"]] == 0
    assert mask[0][ai["fb"]][mi["melee"]] == 0


def test_spec6_combo_rank_version():
    assert spec6.COMBO_RANK == 3
    assert spec6.MODES == ("melee", "ranged", "spell")
    assert spec6.dims6()["combo_rank"] == 3
