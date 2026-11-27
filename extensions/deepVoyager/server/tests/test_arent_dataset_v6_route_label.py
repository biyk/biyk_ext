# tests/test_arent_dataset_v6_route_label.py — §8: метку движения ставит RouteTeacher.
#
# Контракт plan.md §8:
#   * ROUTE_FOUND / ALREADY_IN_GOAL / NO_BUDGET -> cell/maneuver из RouteTeacher;
#   * стратегическое намерение (target) остаётся учительским, weapon может быть NONE;
#   * ROUTE_BLOCKED / NO_GOAL_CELLS -> старая v5-разметка;
#   * ensure_plan() не должен подменять маршрутную метку старой тактической;
#   * encode/decode сохраняет cell_label.
from typing import Any, Dict, List

from arent import dataset, encode_v6, observe, slots_v3, spec
from arent.pathmodule import PathModule
from arent.routeteacher import RouteTeacher, actions_for_route, route_mode_for
from arent.teacher import Labeled
from planner.action import move_action, target_action
from planner.context import BattleContext
from planner.geometry import apply_moves
from tests.conftest import make_npc, make_wall

GS = 90


def _payload(npcs: List[Dict[str, Any]], walls: List[Dict[str, Any]] = None,
             weapons: List[Dict[str, Any]] = None, token: str = "H",
             speed: int = None) -> Dict[str, Any]:
    if weapons is None:
        weapons = [{"id": "sword", "name": "Меч", "damage": "1d6+2", "attackBonus": 4,
                    "sureFt": 5, "doubtFt": 5}]
    payload = {
        "src": token, "token": token, "mode": "direct", "weapons": weapons,
        "data": {
            "scene": {"id": "s", "name": "t", "width": GS * 12, "height": GS * 12,
                      "gridSize": GS},
            "npcs": npcs,
            "walls": walls or [],
        },
    }
    if speed is not None:
        payload["speed"] = speed
    return payload


def _hero(row: int, col: int) -> Dict[str, Any]:
    return make_npc("H", col * GS, row * GS, disposition=-1)


def _enemy(row: int, col: int) -> Dict[str, Any]:
    return make_npc("E", col * GS, row * GS, disposition=1)


def _wall(x1, y1, x2, y2) -> Dict[str, Any]:
    return make_wall("w", x1, y1, x2, y2)


class _FixedTeacher:
    """Учитель с заранее заданным ctx/actions: sample_one_v6 читает только label()."""

    name = "fixed"

    def __init__(self, ctx: BattleContext, actions: List[Any]):
        self.ctx = ctx
        self.actions = list(actions)

    def label(self, payload: Dict[str, Any]) -> Labeled:
        return Labeled(ctx=self.ctx, actions=list(self.actions), value=0.0,
                       score=0.0, depth=1)


def _slots(ctx: BattleContext):
    obs = observe.observe(ctx, None, ctx.src_id,
                          resources={ctx.src_id: {"buildRoute": 1}})
    slots = slots_v3.build(ctx, obs)
    slots.maneuvers = list(ctx.maneuver_items)
    return obs, slots


def _route_decision(ctx: BattleContext, target_id: str, weapon_id: str):
    route = PathModule(ctx).route(target_id, float(ctx.speed_steps),
                                 route_mode_for(ctx, weapon_id, target_id))
    reactions = {t.id: True for t in ctx.hostile_targets() if t.is_alive}
    decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                     {"action": 1, "bonus": 1}, reactions)
    return route, decision


def _actions_for(ctx: BattleContext, target_id: str, weapon_id: str):
    route, decision = _route_decision(ctx, target_id, weapon_id)
    return route, decision, actions_for_route(ctx, decision, target_id, weapon_id)


def _run_sample(ctx: BattleContext, payload: Dict[str, Any], old_actions: List[Any]):
    rows = dataset.sample_one_v6("audit", payload, _FixedTeacher(ctx, old_actions),
                                 {"src": ctx.src_id, "variant": 0})
    assert rows[0][0] is not None, f"пример отброшен: {rows[0][1]}"
    assert rows[1][0] is not None, f"пример отброшен: {rows[1][1]}"
    return rows[0][0], rows[1][0]


def _old_actions(ctx: BattleContext, direction: str = "left") -> List[Any]:
    return [target_action("E"), move_action(direction)]


def _target_index(ctx: BattleContext) -> int:
    _obs, slots = _slots(ctx)
    return next(i for i, t in enumerate(slots.targets) if str(t.get("id")) == "E")


def _weapon_index(ctx: BattleContext) -> int:
    _obs, slots = _slots(ctx)
    return next(i for i, w in enumerate(slots.weapons) if str(w.get("id")) == "sword")


def _decode(ctx: BattleContext, y: Dict[str, int], expected: List[Any]) -> List[Any]:
    """Собрать слоты так же, как их собрал sampler, и декодировать метку."""
    _obs, slots = _slots(ctx)
    slots_v3.ensure_plan(slots, ctx, expected)
    return slots_v3.decode_v5(slots, y)


def _dirs(actions: List[Any]) -> List[str]:
    return [a.conf["direction"] for a in actions if a.action == "move"]


# ────────────────────────────────────────────────────────────────────────────
# 1. ROUTE_FOUND -> cell из RouteTeacher
# ────────────────────────────────────────────────────────────────────────────

def test_route_found_cell_label_comes_from_routeteacher():
    payload = _payload([_hero(2, 2), _enemy(2, 8)])
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    route, decision, rt_actions = _actions_for(ctx, "E", "sword")
    assert route.status.value == "route_found"
    assert decision.dirs, "маршрут есть — RouteTeacher обязан двигаться"

    _o0, o1 = _run_sample(ctx, payload, old)
    y = o1["y"]
    decoded = _decode(ctx, y, rt_actions)
    assert _dirs(decoded) == list(decision.dirs)
    assert _dirs(decoded) != _dirs(old)
    assert y["target"] == _target_index(ctx), "стратегическая цель сохраняется"


# ────────────────────────────────────────────────────────────────────────────
# 2. ALREADY_IN_GOAL -> семантика RouteTeacher (стоять, не переставляться)
# ────────────────────────────────────────────────────────────────────────────

def test_already_in_goal_uses_routeteacher_hold_semantics():
    payload = _payload([_hero(2, 2), _enemy(2, 3)])
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    route, decision, rt_actions = _actions_for(ctx, "E", "sword")
    assert route.status.value == "already_in_goal"
    assert decision.dirs == (), "ALREADY_IN_GOAL: движения нет"

    _o0, o1 = _run_sample(ctx, payload, old)
    y = o1["y"]
    decoded = _decode(ctx, y, rt_actions)
    assert _dirs(decoded) == [], "старый учитель уводил героя — метка обязана стоять"
    assert _dirs(decoded) != _dirs(old)
    assert y["target"] == _target_index(ctx)


# ────────────────────────────────────────────────────────────────────────────
# 3. NO_BUDGET -> максимальный достижимый участок + стратегическое намерение
# ────────────────────────────────────────────────────────────────────────────

def test_no_budget_uses_max_reachable_segment_and_keeps_intent():
    payload = _payload([_hero(2, 2), _enemy(2, 9)], speed=10)
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    route, decision, rt_actions = _actions_for(ctx, "E", "sword")
    assert route.status.value == "no_budget"
    assert 0 < len(decision.dirs) <= int(ctx.speed_steps)
    # достижимый участок — префикс реального маршрута, а не произвольный шаг
    path = route.cells[1:] if route.cells and route.cells[0] == ctx.src_cell else route.cells
    assert decision.dest_cell == apply_moves(ctx.src_cell, decision.dirs)
    assert decision.dest_cell == path[len(decision.dirs) - 1]

    _o0, o1 = _run_sample(ctx, payload, old)
    y = o1["y"]
    decoded = _decode(ctx, y, rt_actions)
    assert _dirs(decoded) == list(decision.dirs)
    # §8: действие ТЕКУЩЕГО хода не атакует — цель вне дистанции, поэтому канонический
    # action label = (NONE target, NONE weapon). Стратегическое намерение живёт отдельно.
    assert y["target"] == spec.NONE_SLOT, "action_label без цели при NO_BUDGET"
    assert y["weapon"] == spec.NONE_SLOT, "action_weapon=NONE при NO_BUDGET"
    combo = o1["combo_label"]
    assert combo is not None, "combo_label обязан сохранять стратегическую цель"
    assert combo["target"] == _target_index(ctx), "намерение (target) сохраняется"
    assert combo["target_id"] == "E"
    assert combo["route_status"] == "no_budget"
    assert combo["weapon_id"] == "sword", "стратегическое оружие не подменяется NONE"
    assert o1["combo_mask"][combo["target"]][combo["weapon"]][combo["mode_index"]] == 1


# ────────────────────────────────────────────────────────────────────────────
# 4. ROUTE_BLOCKED -> старая разметка v5
# ────────────────────────────────────────────────────────────────────────────

def test_route_blocked_keeps_old_v5_label():
    walls = [_wall(0, GS * 3, GS * 12, GS * 3)]      # полная стена: пути нет
    payload = _payload([_hero(2, 2), _enemy(5, 5)], walls=walls, speed=100)
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    route, _decision, _rt = _actions_for(ctx, "E", "sword")
    assert route.status.value == "route_blocked"

    _o0, o1 = _run_sample(ctx, payload, old)
    y = o1["y"]
    _obs, slots = _slots(ctx)
    slots_v3.ensure_plan(slots, ctx, old)
    assert y == slots_v3.label_of_v5(ctx, slots, old), "ROUTE_BLOCKED: метка v5"
    assert _dirs(_decode(ctx, y, old)) == _dirs(old)


# ────────────────────────────────────────────────────────────────────────────
# 5. ensure_plan() не подменяет маршрутную метку старой тактической
# ────────────────────────────────────────────────────────────────────────────

def test_ensure_plan_is_called_with_routeteacher_actions_not_old(monkeypatch):
    payload = _payload([_hero(2, 2), _enemy(2, 8)])
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    _route, _decision, rt_actions = _actions_for(ctx, "E", "sword")

    calls: List[List[Any]] = []
    real = slots_v3.ensure_plan

    def spy(slots, c, actions):
        calls.append(list(actions))
        return real(slots, c, actions)

    monkeypatch.setattr(dataset.slots_v3, "ensure_plan", spy)
    _o0, o1 = _run_sample(ctx, payload, old)
    assert calls, "ensure_plan обязан вызываться"
    assert any(_dirs(a) == _dirs(rt_actions) and _dirs(a) for a in calls), \
        "в слоты попадает маршрутная метка RouteTeacher"
    assert not any(_dirs(a) == _dirs(old) for a in calls), \
        "старая тактическая метка не должна попадать в слоты при наличии маршрута"

    y = o1["y"]
    _obs, slots = _slots(ctx)
    idx_rt = slots_v3.ensure_plan(slots, ctx, rt_actions)
    ac, ec, din, dout = slots_v3.split_turn(ctx, old)
    idx_old = slots_v3.plan_index(slots, ac, ec, din, dout)
    assert y["plan"] == idx_rt, "cell_label указывает на маршрутный план"
    assert idx_old != idx_rt, "маршрутный план не совпадает со старым тактическим"


# ────────────────────────────────────────────────────────────────────────────
# 6. encode/decode сохраняет cell_label
# ────────────────────────────────────────────────────────────────────────────

def test_encode_decode_preserves_cell_label():
    payload = _payload([_hero(2, 2), _enemy(2, 8)])
    ctx = BattleContext.from_payload(payload)
    old = _old_actions(ctx, "left")
    _route, _decision, rt_actions = _actions_for(ctx, "E", "sword")

    _o0, o1 = _run_sample(ctx, payload, old)
    y = o1["y"]
    obs, slots = _slots(ctx)
    idx = slots_v3.ensure_plan(slots, ctx, rt_actions)
    rebuilt = encode_v6.encode(ctx, obs, slots, y, 0.0,
                               {"arena": "audit"}, route_result=None, phase="obs0")
    assert rebuilt["y"]["plan"] == y["plan"] == idx
    assert slots_v3.decode_v5(slots, rebuilt["y"]) == rt_actions
    assert _dirs(slots_v3.decode_v5(slots, rebuilt["y"])) == list(_decision.dirs)
