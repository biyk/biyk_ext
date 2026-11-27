# tests/test_arent_schema6_combo_contract.py — контракт §8: combo_label ≠ action_label.
#
# Пиннится:
#   * combo_label несёт ВСЕ три компонента (target, weapon, mode) и переживает
#     сериализацию -> загрузку -> канонизацию -> loss без потерь;
#   * combo_NLL берёт метку из combo_label, а НЕ из y (действие текущего хода);
#   * combo_label вне непустой combo_mask -> ValueError (маску §4.4 не ослабляем);
#   * пустая combo_mask -> combo-слагаемое пропускается, joint/value считаются;
#   * единый источник OA-реакций у dataset / dagger_route / routeteacher;
#   * стратегическая маска включает NO_BUDGET и исключает ROUTE_BLOCKED/NO_GOAL_CELLS.
import functools
import math
from typing import Any, Dict, List

import pytest

torch = pytest.importorskip("torch")

from arent import dagger_route, dataset, net, routeteacher, scores, spec, spec6, torch_net
from arent.pathmodule import RouteStatus
from arent.routeteacher import RouteTeacher, actions_for_route, reactions_of, route_mode_for
from arent.teacher import Labeled, pinned
from arent.teacher_combo import Candidate3D, REASON_OK, TeacherCombo
from arent.teachers import get_teacher
from planner.context import BattleContext
from tests.conftest import make_npc

GS = 90


# ────────────────────────────────────────────────────────────────────────────
# Фикстуры сцен
# ────────────────────────────────────────────────────────────────────────────

def _payload(npcs: List[Dict[str, Any]], speed: int = None) -> Dict[str, Any]:
    payload = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "Меч", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": "t", "width": GS * 12, "height": GS * 12,
                      "gridSize": GS},
            "npcs": npcs,
            "walls": [],
        },
    }
    if speed is not None:
        payload["speed"] = speed
    return payload


def _no_budget_payload() -> Dict[str, Any]:
    return _payload([make_npc("H", 2 * GS, 2 * GS, disposition=-1),
                     make_npc("E", 9 * GS, 2 * GS, disposition=1)], speed=10)


class _FixedTeacher:
    name = "fixed"

    def __init__(self, ctx: BattleContext, actions: List[Any]):
        self.ctx = ctx
        self.actions = list(actions)

    def label(self, payload: Dict[str, Any]) -> Labeled:
        return Labeled(ctx=self.ctx, actions=list(self.actions), value=0.0,
                       score=0.0, depth=1)


def _no_budget_pair():
    """Пара (obs0, obs1) состояния NO_BUDGET: действие хода не атакует, намерение — да."""
    payload = _no_budget_payload()
    ctx = BattleContext.from_payload(payload)
    teacher = _FixedTeacher(ctx, [])
    rows = dataset.sample_one_v6("contract", payload, teacher,
                                 {"src": "H", "variant": 0})
    assert rows[0][0] is not None, f"пример отброшен: {rows[0][1]}"
    return [row[0] for row in rows]


@functools.lru_cache(maxsize=1)
def _route_pair():
    """Пара сцены с непустым маршрутом (для combo-mask/loss)."""
    pool, _stats = dataset.scenario_sources(6, seed=7)
    teacher = get_teacher("greedy", rounds=1)
    for name, payload in pool:
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue
        with pinned(rounds=1):
            rows = dataset.sample_one_v6(
                name, payload, teacher, {"src": ctx.src_id, "rounds": 0, "variant": 0})
        if rows[0][0] is not None and rows[0][0].get("combo_label") is not None:
            return [row[0] for row in rows]
    return None


def _samples():
    pair = _route_pair()
    assert pair, "нужна сцена схемы 6 со стратегической combo-меткой"
    return pair


def _model():
    cfg = net.Config(schema=6, hidden=8, head=6, seed=5)
    return torch_net.TorchPolicy(cfg, net.init_params(cfg), device="cpu")


# ────────────────────────────────────────────────────────────────────────────
# 1. combo_label: три компонента + сериализация/загрузка/канонизация/loss
# ────────────────────────────────────────────────────────────────────────────

def test_no_budget_combo_label_has_three_components_while_action_is_canonical():
    o0, o1 = _no_budget_pair()
    label = o0["combo_label"]
    assert label is not None
    assert {"target", "weapon", "mode"} <= set(label)
    assert label["mode"] in {"melee", "ranged", "spell"}
    assert label["target_id"] == "E" and label["weapon_id"] == "sword"
    assert label["route_status"] == "no_budget"
    # Действие текущего хода канонизировано: цель/оружие NONE.
    assert o1["y"]["target"] == spec.NONE_SLOT
    assert o1["y"]["weapon"] == spec.NONE_SLOT
    # Канонизация obs1 не трогает стратегическую метку.
    ip, it, iw, im = _ensure(o1)
    assert it == net.group_total("targets", 6) - 1
    assert iw == net.group_total("weapons", 6) - 1
    assert o0["combo_label"] == o1["combo_label"]


def _ensure(sample):
    from arent import joint
    return joint.ensure_jointly_legal_v5(sample, 6)


def test_combo_label_and_mask_survive_save_load(tmp_path):
    o0, o1 = _samples()
    path = tmp_path / "contract_s6.jsonl"
    dataset.save([o0, o1], str(path))
    loaded = dataset.load(str(path))
    assert len(loaded) == 2
    for original, restored in zip((o0, o1), loaded):
        assert restored["combo_label"] == original["combo_label"]
        assert restored["combo_mask"] == original["combo_mask"]
        assert restored["y"] == original["y"]


def test_combo_label_reaches_loss_unchanged():
    """loss получает ровно тот индекс, что лежит в combo_label (не y)."""
    o0, o1 = _samples()
    label = o0["combo_label"]
    t, w, m = (int(label["target"]), int(label["weapon"]),
               int(label["mode_index"]))
    assert o0["combo_mask"][t][w][m] == 1
    # y может указывать на другую пару — combo-слагаемое обязано игнорировать y.
    sample = dict(o0)
    other_t = next(i for i, row in enumerate(o0["combo_mask"])
                   if any(any(modes) for modes in row) and i != t)
    other_w = next(j for j, modes in enumerate(o0["combo_mask"][other_t])
                   if any(modes))
    sample["y"] = dict(o0["y"], target=other_t, weapon=other_w)

    model = _model()
    nll, _ok = scores._combo_bits(model, sample)
    assert nll is not None
    lcs, lts, lws, _lms, _v = model.all_head_logp(sample)
    allowed = [(ti, wi, mi) for ti, row in enumerate(sample["combo_mask"])
               for wi, modes in enumerate(row) for mi, ok in enumerate(modes) if ok]
    vals = [lts[ti] + lws[wi] for ti, wi, _mi in allowed]
    top = max(vals)
    logz = top + math.log(sum(math.exp(v - top) for v in vals))
    expected = logz - (lts[t] + lws[w])
    assert abs(nll - expected) < 1e-6, "combo_NLL обязан считаться по combo_label"


def test_combo_bits_uses_label_not_action_label():
    """Смена только y не меняет combo_NLL; смена combo_label — меняет."""
    o0, _o1 = _samples()
    model = _model()
    base = dict(o0)
    first, _ = scores._combo_bits(model, base)
    changed_y = dict(o0)
    t, w = int(o0["combo_label"]["target"]), int(o0["combo_label"]["weapon"])
    other = [(ti, wi) for ti, row in enumerate(o0["combo_mask"])
             for wi, modes in enumerate(row)
             if any(modes) and (ti, wi) != (t, w)]
    if not other:
        pytest.skip("нужна маска хотя бы из двух пар")
    changed_y["y"] = dict(o0["y"], target=other[0][0], weapon=other[0][1])
    assert abs(scores._combo_bits(model, changed_y)[0] - first) < 1e-12
    moved = dict(o0)
    moved["combo_label"] = dict(o0["combo_label"], target=other[0][0],
                                weapon=other[0][1])
    assert abs(scores._combo_bits(model, moved)[0] - first) > 1e-6


# ────────────────────────────────────────────────────────────────────────────
# 2. Маска §4.4: вне непустой маски -> ValueError, пустая -> skip
# ────────────────────────────────────────────────────────────────────────────

def _masked(o0, allowed):
    total_t = net.group_total("targets", 6)
    total_w = net.group_total("weapons", 6)
    n_modes = len(spec6.MODES)
    mask = [[[0] * n_modes for _ in range(total_w)] for _ in range(total_t)]
    for ti, wi, mi in allowed:
        mask[ti][wi][mi] = 1
    out = dict(o0)
    out["combo_mask"] = mask
    return out


def test_step_batch_v6_rejects_combo_outside_nonempty_mask():
    o0, o1 = _samples()
    label = o0["combo_label"]
    t, w, m = int(label["target"]), int(label["weapon"]), int(label["mode_index"])
    # Непустая маска, но без тройки метки -> обучение обязано упасть, а не ослабить маску.
    other = (0, 0, 0) if (t, w, m) != (0, 0, 0) else (1, 1, 1)
    bad = _masked(o0, [other])
    bad["combo_label"] = dict(o0["combo_label"], target=t, weapon=w, mode_index=m)
    with pytest.raises(ValueError, match="вне combo_mask"):
        _model().step_batch([bad, o1])


def test_step_batch_v6_skips_combo_when_mask_empty():
    o0, o1 = _samples()
    empty = _masked(o0, [])
    empty["combo_label"] = dict(o0["combo_label"])
    report = _model().step_batch([empty, o1], lr=0.01)
    assert report["combo_pairs"] == 0
    assert report["combo_skipped"] == 1
    assert report["combo"] == 0.0
    assert math.isfinite(report["joint"]), "joint-слагаемое считается независимо"


def test_step_batch_v6_requires_combo_mask():
    o0, o1 = _samples()
    broken = {k: v for k, v in o0.items() if k != "combo_mask"}
    with pytest.raises(ValueError, match="без combo_mask"):
        _model().step_batch([broken, o1])


# ────────────────────────────────────────────────────────────────────────────
# 3. Единый источник OA-реакций
# ────────────────────────────────────────────────────────────────────────────

def test_reactions_of_is_single_source():
    assert dataset.reactions_of is routeteacher.reactions_of
    assert dagger_route.reactions_of is routeteacher.reactions_of


def test_reactions_of_reads_reaction_and_defaults_to_available():
    ctx = BattleContext.from_payload(_no_budget_payload())
    assert reactions_of(ctx) == {"E": True}, "без записи реакция доступна"
    assert reactions_of(ctx, {"E": {"reaction": 0}}) == {"E": False}
    assert reactions_of(ctx, {"E": {"reaction": 1}}) == {"E": True}
    # Запись о другом юните не влияет на врага.
    assert reactions_of(ctx, {"H": {"reaction": 0}}) == {"E": True}


# ────────────────────────────────────────────────────────────────────────────
# 4. Стратегическая маска: NO_BUDGET входит, BLOCKED/NO_GOAL_CELLS — нет
# ────────────────────────────────────────────────────────────────────────────

def _cand(target, action, status, order):
    return Candidate3D(target_id=target, action_id=action, mode="melee", route=None,
                       status=status, path_cost=1.0, order=order, reason=REASON_OK)


def test_strategic_mask_includes_no_budget_and_excludes_blocked():
    cands = [
        _cand("E1", "sword", RouteStatus.NO_BUDGET, 0),
        _cand("E2", "sword", RouteStatus.ROUTE_BLOCKED, 1),
        _cand("E3", "sword", RouteStatus.NO_GOAL_CELLS, 2),
        _cand("E4", "sword", RouteStatus.ROUTE_FOUND, 3),
        _cand("E5", "sword", RouteStatus.ALREADY_IN_GOAL, 4),
    ]
    ids = ["E1", "E2", "E3", "E4", "E5"]
    mask = TeacherCombo.strategic_mask(cands, ids, ["sword"])
    # Маска [T][A][M]: проверяем, что режим melee выставлен только у стратегических пар.
    mi = spec6.MODE_INDEX["melee"]
    assert [mask[i][0][mi] for i in range(len(ids))] == [1, 0, 0, 1, 1]


def test_no_budget_route_action_has_no_target_action():
    """При NO_BUDGET actions_for_route не добавляет target/use — только движение."""
    payload = _no_budget_payload()
    ctx = BattleContext.from_payload(payload)
    route = __import__("arent.pathmodule", fromlist=["PathModule"]).PathModule(ctx).route(
        "E", float(ctx.speed_steps), route_mode_for(ctx, "sword", "E"))
    assert route.status is RouteStatus.NO_BUDGET
    decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                     {"action": 1, "bonus": 1}, reactions_of(ctx))
    acts = actions_for_route(ctx, decision, "E", "sword")
    assert decision.dirs, "NO_BUDGET: идём максимальный достижимый участок"
    assert [a.action for a in acts] == ["move"] * len(decision.dirs)
    assert all(a.action != "target" for a in acts)
