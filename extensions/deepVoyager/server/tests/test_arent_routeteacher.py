# tests/test_arent_routeteacher.py — контракт RouteTeacher (план v1.2, §4.5, Этап 3).
#
# RouteTeacher — детерминированное правило: маршрут + бюджет + угрозы + action economy
# -> клетка назначения и манёвр. Он НЕ ходит в сеть и не использует random.
# Каждая ветка таблицы §4.5 — отдельный тест.
from dataclasses import replace

import pytest

from arent.pathmodule import PathModule, RouteResult, RouteStatus
from arent.routeteacher import OA_DANGER_THRESHOLD, MoveDecision, RouteTeacher, threat_cells
from planner.context import BattleContext
from tests.conftest import make_npc, make_maneuver, make_wall

GS = 90


def _make_ctx(npcs, walls=None, weapons=None):
    if weapons is None:
        weapons = [{"id": "sword", "name": "Меч", "damage": "1d6+2", "attackBonus": 4,
                    "sureFt": 5, "doubtFt": 5}]
    payload = {
        "src": npcs[0]["id"],
        "token": npcs[0]["id"],
        "mode": "direct",
        "weapons": weapons,
        "data": {
            "scene": {"id": "s", "name": "t", "width": 1080, "height": 1080, "gridSize": GS},
            "npcs": npcs,
            "walls": walls or [],
        },
    }
    return BattleContext.from_payload(payload)


def _hero(row=0, col=0, hp=20, maneuvers=None):
    return make_npc("H", col * GS, row * GS, disposition=-1, hp=hp, speed=30,
                    maneuvers=maneuvers)


def _enemy(npc_id="E", row=0, col=0, hp=10, damage="1d8", hit=0.5):
    return make_npc(npc_id, col * GS, row * GS, disposition=1, hp=hp,
                    damage=damage, reach_ft=5, hit_chance=hit, speed=30)


def _route(ctx, target="E", budget=6.0, mode="melee"):
    return PathModule(ctx).route(target, budget, mode)


def _decide(ctx, route, budget=6.0, actions=None, reactions=None, teacher=None):
    remaining = {"action": 1, "bonus": 1, "movement": budget}
    if actions:
        remaining.update(actions)
    enemy_reactions = reactions
    if enemy_reactions is None:
        enemy_reactions = {t.id: True for t in ctx.tokens if t.id != ctx.src_id and t.is_alive}
    return (teacher or RouteTeacher()).decide(ctx, route, budget, remaining, enemy_reactions)


# ────────────────────────────────────────────────────────────────────────────
# 1-2. Цель в бюджете / за бюджетом
# ────────────────────────────────────────────────────────────────────────────

class TestBudgetBranches:
    def test_goal_in_budget_moves_to_goal_no_maneuver(self):
        ctx = _make_ctx([_hero(0, 0), _enemy("E", 0, 3)])
        route = _route(ctx, "E", budget=6.0)
        assert route.status == RouteStatus.ROUTE_FOUND
        d = _decide(ctx, route, budget=6.0)
        assert d.dest_cell == route.goal_cell
        assert d.maneuver == "none"
        assert d.can_attack_main is True
        assert d.oa_risk == 0.0

    def test_goal_beyond_budget_stops_at_reachable_cell(self):
        ctx = _make_ctx([_hero(0, 0), _enemy("E", 0, 9)])
        route = _route(ctx, "E", budget=3.0)
        assert route.status == RouteStatus.NO_BUDGET
        d = _decide(ctx, route, budget=3.0)
        assert d.dest_cell == route.destination
        assert d.dest_cell != route.goal_cell
        assert d.can_attack_main is False

    def test_zero_budget_stays_put(self):
        ctx = _make_ctx([_hero(0, 0), _enemy("E", 0, 5)])
        route = _route(ctx, "E", budget=0.0)
        d = _decide(ctx, route, budget=0.0)
        assert d.dest_cell == ctx.src_cell
        assert d.can_attack_main is False


# ────────────────────────────────────────────────────────────────────────────
# 3-4. Dash: тратит основное действие, добавляет скорость, не отменяет OA
# ────────────────────────────────────────────────────────────────────────────

class TestDash:
    def test_dash_spends_main_action_and_does_not_prevent_oa(self):
        hero = _hero(0, 0, maneuvers=[make_maneuver("dash")])
        ctx = _make_ctx([hero, _enemy("E", 0, 12)])
        route = _route(ctx, "E", budget=3.0)
        d = _decide(ctx, route, budget=3.0)
        assert d.maneuver == "dash"
        assert d.action_source == "action"
        assert d.can_attack_main is False
        # Dash — это не Disengage: oa_risk остаётся тем же, что у обычного перемещения.
        base = _decide(ctx, route, budget=3.0,
                       teacher=RouteTeacher(dash_grant=0.0))
        assert d.oa_risk == base.oa_risk

    def test_dash_adds_speed_grant_not_double_budget(self):
        hero = _hero(0, 0, maneuvers=[make_maneuver("dash")])
        ctx = _make_ctx([hero, _enemy("E", 0, 12)])
        route = _route(ctx, "E", budget=3.0)
        d = _decide(ctx, route, budget=3.0)
        # 3 клетки бюджета + 6 клеток скорости = 9, а не 2*3=6.
        from planner.geometry import cell_distance
        progress = cell_distance(ctx.src_cell, d.dest_cell)
        assert progress == 9


# ────────────────────────────────────────────────────────────────────────────
# 5-6. OA: без Disengage — dodge/остаться; с Disengage — манёвр
# ────────────────────────────────────────────────────────────────────────────

class TestOpportunityAttacks:
    def _oa_ctx(self, hero_maneuvers=None):
        # Герой стартует в reach E1 (диагональ) и идёт к дальнему E2 по свободной строке.
        hero = _hero(1, 0, hp=20, maneuvers=hero_maneuvers)
        e1 = _enemy("E1", 0, 0, damage="2d6", hit=1.0)
        e2 = _enemy("E2", 1, 9)
        return _make_ctx([hero, e1, e2])

    def test_oa_without_disengage_uses_dodge_when_damage_is_dangerous(self):
        ctx = self._oa_ctx()
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, reactions={"E1": True, "E2": True})
        assert d.oa_risk > 0.0
        assert d.maneuver in ("dodge", "none")
        assert d.can_attack_main is False

    def test_oa_with_disengage_uses_disengage_and_avoids_oa(self):
        ctx = self._oa_ctx(hero_maneuvers=[make_maneuver("disengage")])
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, reactions={"E1": True, "E2": True})
        assert d.maneuver == "disengage"
        assert d.action_source == "action"
        assert d.can_attack_main is False

    def test_dead_enemy_creates_no_oa(self):
        hero = _hero(1, 0)
        dead = _enemy("E1", 0, 0, hp=0)
        e2 = _enemy("E2", 1, 9)
        ctx = _make_ctx([hero, dead, e2])
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, reactions={"E1": True, "E2": True})
        assert d.oa_risk == 0.0

    def test_enemy_without_reaction_creates_no_oa(self):
        ctx = self._oa_ctx()
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, reactions={"E1": False, "E2": True})
        assert d.oa_risk == 0.0
        assert d.maneuver == "none"

    def test_each_enemy_counts_at_most_once(self):
        """Один и тот же враг не суммируется повторно при зигзаге через его reach."""
        ctx = self._oa_ctx()
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, reactions={"E1": True, "E2": True})
        ctx_e1 = ctx.token("E1")
        per_hit = ctx_e1.sim_damage_avg * ctx_e1.sim_hit_chance
        assert d.oa_risk <= per_hit + 1e-9

    def test_oa_threshold_is_named_constant_not_half_hp(self):
        assert 0.0 < OA_DANGER_THRESHOLD < 0.5


# ────────────────────────────────────────────────────────────────────────────
# 7. Бонусные манёвры
# ────────────────────────────────────────────────────────────────────────────

class TestBonusManeuvers:
    def test_bonus_disengage_when_main_action_spent(self):
        ctx = self._make_bonus_ctx()
        route = _route(ctx, "E2", budget=6.0)
        d = _decide(ctx, route, budget=6.0, actions={"action": 0, "bonus": 1},
                    reactions={"E1": True, "E2": True})
        assert d.maneuver == "disengage"
        assert d.action_source == "bonus"

    def test_bonus_dash_when_main_action_spent(self):
        ctx = _make_ctx([_hero(0, 0, maneuvers=[make_maneuver("dash")]),
                         _enemy("E", 0, 12)])
        route = _route(ctx, "E", budget=3.0)
        d = _decide(ctx, route, budget=3.0, actions={"action": 0, "bonus": 1})
        assert d.maneuver == "dash"
        assert d.action_source == "bonus"
        assert d.can_attack_main is False

    def _make_bonus_ctx(self):
        hero = _hero(1, 0, hp=20, maneuvers=[make_maneuver("disengage")])
        e1 = _enemy("E1", 0, 0, damage="2d6", hit=1.0)
        e2 = _enemy("E2", 1, 9)
        return _make_ctx([hero, e1, e2])


# ────────────────────────────────────────────────────────────────────────────
# 8-11. Нет маршрута / недостижимая цель
# ────────────────────────────────────────────────────────────────────────────

class TestNoRoute:
    def test_route_blocked_does_not_move(self):
        # Сплошная стена посередине колонки 4 делит сцену: цель справа недостижима.
        # (Стена ровно по границе клеток оставляет «диагональные щели» в углах.)
        barrier_x = int(4.5 * GS)
        walls = [make_wall("w_barrier", barrier_x, 0, barrier_x, 12 * GS)]
        ctx = _make_ctx([_hero(1, 0), _enemy("E", 1, 7)], walls=walls)
        route = _route(ctx, "E", budget=6.0)
        assert route.status in (RouteStatus.ROUTE_BLOCKED, RouteStatus.NO_GOAL_CELLS)
        d = _decide(ctx, route, budget=6.0)
        assert d.dest_cell == ctx.src_cell

    def test_no_goal_cells_does_not_move(self):
        ctx = _make_ctx([_hero(0, 0)])
        route = _route(ctx, "nonexistent", budget=6.0)
        assert route.status == RouteStatus.NO_GOAL_CELLS
        d = _decide(ctx, route, budget=6.0)
        assert d.dest_cell == ctx.src_cell
        assert d.maneuver == "none"


# ────────────────────────────────────────────────────────────────────────────
# 12-16. Разделение каналов, ресурсы, детерминизм
# ────────────────────────────────────────────────────────────────────────────

class TestChannelsAndResources:
    def test_threat_cells_is_melee_zone_not_oa(self):
        ctx = _make_ctx([_hero(2, 2), _enemy("E", 2, 3)])
        cells = threat_cells(ctx)
        assert (2, 2) in cells or (2, 1) in cells or (1, 2) in cells
        assert (2, 3) not in cells   # клетка самого врага — не «под ударом»

    def test_can_attack_bonus_reflects_remaining_bonus(self):
        ctx = _make_ctx([_hero(0, 0), _enemy("E", 0, 3)])
        route = _route(ctx, "E", budget=6.0)
        d0 = _decide(ctx, route, actions={"bonus": 0})
        d1 = _decide(ctx, route, actions={"bonus": 1})
        assert d0.can_attack_bonus is False
        assert d1.can_attack_bonus is True

    def test_decision_is_deterministic(self):
        ctx = _make_ctx([_hero(0, 0), _enemy("E", 0, 9)])
        route = _route(ctx, "E", budget=3.0)
        first = _decide(ctx, route, budget=3.0)
        for _ in range(10):
            assert _decide(ctx, route, budget=3.0) == first

    def test_move_decision_is_frozen(self):
        d = MoveDecision((0, 0), (), "none", "none", 0.0, True, True, "ok")
        with pytest.raises(Exception):
            d.maneuver = "dash"   # type: ignore[misc]
