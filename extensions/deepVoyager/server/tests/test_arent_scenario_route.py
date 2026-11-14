# tests/test_arent_scenario_route.py — контракт генератора route-critical сцен (план §10.2).
#
# Семь семейств геометрий holdout: corridor_long, dead_end, u_shape, multi_path,
# unreachable, chokepoint_oa, range_los. Требования §10.2:
#   • фиксированный seed и манифест;
#   • префикс ho_route_ (независимый набор, никогда не попадает в обучение);
#   • детерминизм: один (family, variant, seed) -> идентичная сцена.
# Инварианты каждого семейства проверяются через РЕАЛЬНЫЙ PathModule/RouteTeacher,
# а не по координатам: тест ловит поломку геометрии, а не переписывание чисел.
import pytest

from arent import dataset, scenario_route
from arent.pathmodule import PathModule, RouteStatus
from arent.routeteacher import RouteTeacher
from playground import arena
from planner.context import BattleContext

FAMILIES = ("corridor_long", "dead_end", "u_shape", "multi_path",
            "unreachable", "chokepoint_oa", "range_los")
SEED = 7


def _ctx(name_raw_params):
    name, raw, _params = name_raw_params
    return BattleContext.from_payload(arena.build_payload(raw, name))


def _route(family, variant=0, mode="melee", budget=60.0, target=None):
    scene = scenario_route.build(family, variant, SEED)
    ctx = _ctx(scene)
    tid = target or scene[2]["target"]
    return ctx, PathModule(ctx).route(tid, budget, mode)


# ────────────────────────────────────────────────────────────────────────────
# 1. Набор и префикс
# ────────────────────────────────────────────────────────────────────────────

class TestSet:
    def test_all_seven_families_exist(self):
        assert scenario_route.families() == FAMILIES

    def test_generate_covers_every_family_with_unique_names(self):
        scenes = scenario_route.generate(len(FAMILIES), SEED)
        got = {p["family"] for _n, _r, p in scenes}
        assert got == set(FAMILIES)
        names = [n for n, _r, _p in scenes]
        assert len(names) == len(set(names))

    def test_every_name_is_reserved_ho_route(self):
        for name, _raw, _params in scenario_route.generate(14, SEED):
            assert name.startswith("ho_route_")
            assert dataset.is_independent(name) is True

    def test_manifest_records_seed_and_params(self):
        scenes = scenario_route.generate(7, SEED)
        man = scenario_route.manifest(scenes, SEED)
        assert man["base_seed"] == SEED
        assert man["count"] == len(scenes)
        assert [s["name"] for s in man["scenarios"]] == [n for n, _r, _p in scenes]
        for rec in man["scenarios"]:
            assert rec["seed"] == SEED
            assert rec["family"] in FAMILIES
            assert rec["params"]["field"]


# ────────────────────────────────────────────────────────────────────────────
# 2. Детерминизм и валидность payload
# ────────────────────────────────────────────────────────────────────────────

class TestDeterminismAndValidity:
    @pytest.mark.parametrize("family", FAMILIES)
    def test_build_is_deterministic(self, family):
        first = scenario_route.build(family, 1, SEED)
        for _ in range(5):
            assert scenario_route.build(family, 1, SEED) == first

    @pytest.mark.parametrize("family", FAMILIES)
    def test_payload_is_valid_and_hero_leads(self, family):
        scene = scenario_route.build(family, 0, SEED)
        payload = arena.build_payload(scene[1], scene[0])
        ctx = BattleContext.from_payload(payload)
        assert ctx.src.is_alive
        assert ctx.weapons
        assert ctx.hostile_targets()
        assert scene[2]["hero_cell"] == list(ctx.src_cell)


# ────────────────────────────────────────────────────────────────────────────
# 3. Инварианты семейств
# ────────────────────────────────────────────────────────────────────────────

class TestCorridorLong:
    def test_route_found_and_long(self):
        _ctx_, route = _route("corridor_long")
        assert route.status == RouteStatus.ROUTE_FOUND
        assert route.path_steps >= 12, "коридор обязан быть многоходовым"
        # path_steps считает стартовую клетку, path_cost — нет (шаг 1.0 по прямой).
        assert route.path_cost == route.path_steps - 1


class TestDeadEnd:
    def test_route_must_leave_the_pocket(self):
        ctx, route = _route("dead_end")
        assert route.status == RouteStatus.ROUTE_FOUND
        # Прямая Чебышёва короче фактического пути: комната заставляет вернуться/обойти.
        direct = max(abs(ctx.src_cell[0] - ctx.cell_of(ctx.token("E1"))[0]),
                     abs(ctx.src_cell[1] - ctx.cell_of(ctx.token("E1"))[1]))
        assert route.path_cost > direct


class TestUShape:
    def test_detour_costs_more_than_direct(self):
        ctx, route = _route("u_shape")
        assert route.status == RouteStatus.ROUTE_FOUND
        enemy = ctx.cell_of(ctx.token("E1"))
        direct = max(abs(ctx.src_cell[0] - enemy[0]), abs(ctx.src_cell[1] - enemy[1]))
        assert route.path_cost > direct


class TestMultiPath:
    def test_tie_break_is_deterministic(self):
        scene = scenario_route.build("multi_path", 0, SEED)
        ctx = _ctx(scene)
        module = PathModule(ctx)
        first = module.route("E1", 60.0, "melee")
        assert first.status == RouteStatus.ROUTE_FOUND
        for _ in range(20):
            assert module.route("E1", 60.0, "melee").cells == first.cells

    def test_two_equal_detours_share_optimal_cost(self):
        # Верхний и нижний обход равны по стоимости: путь идёт через row 3 или row 9.
        _ctx_, route = _route("multi_path")
        rows = {cell[0] for cell in route.cells}
        assert route.status == RouteStatus.ROUTE_FOUND
        assert rows & {3, 9}, f"обход должен уходить на row 3/9, got {sorted(rows)}"


class TestUnreachable:
    def test_no_false_route_through_wall(self):
        _ctx_, route = _route("unreachable")
        assert route.status == RouteStatus.ROUTE_BLOCKED
        assert route.cells == ()
        assert route.reachable_this_turn is False


class TestChokepointOA:
    def test_teacher_avoids_oa_with_disengage(self):
        scene = scenario_route.build("chokepoint_oa", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", float(ctx.speed_steps), "melee")
        assert route.status == RouteStatus.ROUTE_FOUND
        decision = RouteTeacher().decide(
            ctx, route, float(ctx.speed_steps),
            {"action": 1, "bonus": 1, "movement": float(ctx.speed_steps)},
            {t.id: True for t in ctx.hostile_targets()},
        )
        assert decision.oa_risk > 0.0, "проход через дверь обязан провоцировать OA"
        assert decision.maneuver in ("disengage", "dash"), decision.reason
        assert decision.can_attack_main is False


class TestRangeLoS:
    def test_start_has_no_los_and_route_finds_a_firing_position(self):
        scene = scenario_route.build("range_los", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", 60.0, "ranged")
        assert route.status == RouteStatus.ROUTE_FOUND
        assert route.path_cost > 0, "из стартовой клетки LoS перекрыт, нужен проход"
        assert route.goal_cell is not None
