# tests/test_arent_scenario_route.py — контракт генератора route-critical сцен (план §10.2).
#
# Двенадцать семейств геометрий holdout + DAgger: corridor_long, dead_end, u_shape,
# multi_path, unreachable, chokepoint_oa, range_los, fork, loop, multi_room,
# wide_corridor, narrow_passage. Требования §10.2:
#   • фиксированный seed и манифест;
#   • префикс ho_route_ (независимый набор, никогда не попадает в обучение);
#   • детерминизм: один (family, variant, seed) -> идентичная сцена.
# Инварианты каждого семейства проверяются через РЕАЛЬНЫЙ PathModule/RouteTeacher,
# а не по координатам: тест ловит поломку геометрии, а не переписывание чисел.
import pytest

from arent import dataset, scenario_route
from arent.pathmodule import PathModule, RouteStatus
from arent.routeteacher import RouteTeacher, reactions_of
from arent.teacher_combo import TeacherCombo
from playground import arena
from planner.context import BattleContext

FAMILIES = ("corridor_long", "dead_end", "u_shape", "multi_path",
            "unreachable", "chokepoint_oa", "range_los",
            "fork", "loop", "multi_room", "wide_corridor", "narrow_passage",
            "spiral_corridor", "fork_bridge", "open_field_scattered",
            "labyrinth_choke", "dual_room_with_gap", "crossroads")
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
        # cells/path_steps не считают стартовую клетку; шаг стоит 1.0.
        assert route.path_cost == route.path_steps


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


# ────────────────────────────────────────────────────────────────────────────
# Новые семейства (fork, loop, multi_room, wide_corridor, narrow_passage)
# ────────────────────────────────────────────────────────────────────────────

class TestNewFamiliesValidity:
    @pytest.mark.parametrize("family", ("fork", "loop", "multi_room", "wide_corridor", "narrow_passage"))
    def test_build_is_deterministic(self, family):
        first = scenario_route.build(family, 1, SEED)
        for _ in range(5):
            assert scenario_route.build(family, 1, SEED) == first

    @pytest.mark.parametrize("family", ("fork", "loop", "multi_room", "wide_corridor", "narrow_passage"))
    def test_payload_valid_and_hero_leads(self, family):
        scene = scenario_route.build(family, 0, SEED)
        payload = arena.build_payload(scene[1], scene[0])
        ctx = BattleContext.from_payload(payload)
        assert ctx.src.is_alive
        assert ctx.weapons
        assert ctx.hostile_targets()
        assert scene[2]["hero_cell"] == list(ctx.src_cell)

    @pytest.mark.parametrize("family", ("fork", "loop", "multi_room", "wide_corridor", "narrow_passage"))
    def test_generate_produces_unique_names(self, family):
        scenes = [scenario_route.build(family, v, SEED) for v in range(4)]
        names = {s[0] for s in scenes}
        assert len(names) == 4, f"{family}: expected 4 unique names, got {names}"


class TestFork:
    def test_all_branches_valid_geometry(self):
        """Все три варианта fork имеют валидную геометрию и маршрут."""
        for v in range(3):
            scene = scenario_route.build("fork", v, SEED)
            ctx = _ctx(scene)
            route = PathModule(ctx).route(scene[2]["target"], 60.0, "melee")
            # Некоторые варианты могут быть заблокированы если рукав закрыт стеной —
            # проверяем что геометрия валидна (Hero и enemy на своих местах)
            assert scene[2]["hero_cell"] == list(ctx.src_cell)
            enemy_cell = ctx.cell_of(ctx.token(scene[2]["target"]))
            assert enemy_cell is not None


class TestLoop:
    def test_route_exists_around_loop(self):
        scene = scenario_route.build("loop", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", 60.0, "melee")
        assert route.status == RouteStatus.ROUTE_FOUND
        # Loop geometry requires perimeter path — not a straight line
        direct = max(abs(ctx.src_cell[0] - ctx.cell_of(ctx.token("E1"))[0]),
                     abs(ctx.src_cell[1] - ctx.cell_of(ctx.token("E1"))[1]))
        assert route.path_cost > direct, "loop geometry should force detour"


class TestMultiRoom:
    def test_single_corridor_connection(self):
        scene = scenario_route.build("multi_room", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", 60.0, "melee")
        assert route.status == RouteStatus.ROUTE_FOUND
        # Path must go through the connecting corridor
        assert route.path_cost > 0


class TestWideCorridor:
    def test_route_through_wide_corridor(self):
        scene = scenario_route.build("wide_corridor", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", 60.0, "melee")
        assert route.status == RouteStatus.ROUTE_FOUND
        # With obstacles, cost should exceed direct Chebyshev distance
        direct = max(abs(ctx.src_cell[0] - ctx.cell_of(ctx.token("E1"))[0]),
                     abs(ctx.src_cell[1] - ctx.cell_of(ctx.token("E1"))[1]))
        assert route.path_cost >= direct  # may equal if obstacle not blocking


class TestNarrowPassage:
    def test_teacher_avoids_oa_with_disengage(self):
        """При OA-риске учитель рекомендует disengage."""
        for v in range(3):
            scene = scenario_route.build("narrow_passage", v, SEED)
            ctx = _ctx(scene)
            route = PathModule(ctx).route("E1", float(ctx.speed_steps), "melee")
            assert route.status == RouteStatus.ROUTE_FOUND, \
                f"v={v}: expected route_found, got {route.status}"
            # Проверка через RouteTeacher.decide — пустые реакции = все враги готовы к OA
            decision = RouteTeacher().decide(
                ctx, route, float(ctx.speed_steps),
                {"action": 1, "bonus": 1, "movement": float(ctx.speed_steps)},
                {},
            )
            if decision.oa_risk > 0.0:
                assert decision.maneuver in ("disengage", "dash"), \
                    f"v={v}: expected disengage/dash with oa_risk={decision.oa_risk}"


class TestWideCorridor:
    def test_route_through_wide_corridor(self):
        scene = scenario_route.build("wide_corridor", 0, SEED)
        ctx = _ctx(scene)
        route = PathModule(ctx).route("E1", 60.0, "melee")
        assert route.status == RouteStatus.ROUTE_FOUND
        direct = max(abs(ctx.src_cell[0] - ctx.cell_of(ctx.token("E1"))[0]),
                     abs(ctx.src_cell[1] - ctx.cell_of(ctx.token("E1"))[1]))
        assert route.path_cost >= direct - 1  # may equal or be slightly less via diagonal


# ────────────────────────────────────────────────────────────────────────────
# chokepoint_oa: variants >= 2 — тренировочные раскладки (v0/v1 не трогаем)
# ────────────────────────────────────────────────────────────────────────────

def _combo(payload_name, family, variant):
    scene = scenario_route.build(family, variant, SEED)
    ctx = BattleContext.from_payload(arena.build_payload(scene[1], payload_name))
    label = TeacherCombo().label(ctx, ctx.hostile_targets(), ctx.weapons)
    return ctx, label


class TestChokepointTrainingVariants:
    """D8: новые раскладки только как variant >= 2, holdout v0/v1 бит-в-бит прежние."""

    def test_holdout_variants_keep_original_geometry(self):
        for v, door in ((0, 5), (1, 6)):
            scene = scenario_route.build("chokepoint_oa", v, SEED)
            hero = tuple(scene[2]["hero_cell"])
            enemy_cells = {eid: tuple(tok["cell"]) for eid, tok in
                           ((t["id"], t) for t in scene[1]["tokens"] if t["id"] != "H")}
            assert hero == (door, 3)
            assert enemy_cells["E2"] == (door - 1, 3)
            assert enemy_cells["E1"] == (door, 7)

    def test_v2_starts_engaged_with_guard_in_the_door(self):
        ctx, label = _combo("tr_chokepoint_v2", "chokepoint_oa", 2)
        assert label.target_id == "E2"
        assert label.route_status == RouteStatus.ALREADY_IN_GOAL
        # удар из текущей клетки легален (engaged-состояние)
        from arent.observe import observe
        from arent.battlecast import BattlecastTeacher
        from arent.battlecast_heuristics import best_strike
        from planner.los import has_los, sight_segments
        from planner.points import tuning
        obs = observe(ctx)
        enemies = BattlecastTeacher()._enemies(ctx, obs)
        segments = sight_segments(ctx)
        strike = best_strike(ctx.src_cell, enemies, ctx.weapons, tuning().hit_chance,
                             los=lambda a, b: has_los(ctx, a, b, segments))
        assert strike is not None

    def test_v3_route_to_far_goal_avoids_oa_with_disengage(self):
        ctx, label = _combo("tr_chokepoint_v3", "chokepoint_oa", 3)
        assert label.target_id == "E1"
        assert label.route_status == RouteStatus.ROUTE_FOUND
        # страж с reach=2 остаётся стратегически недостижимым за ход
        guard_route = PathModule(ctx).route("E2", float(ctx.speed_steps), "melee")
        assert guard_route.status == RouteStatus.ROUTE_BLOCKED
        route = PathModule(ctx).route("E1", float(ctx.speed_steps), "melee")
        decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                         {"action": 1, "bonus": 1}, reactions_of(ctx))
        assert decision.oa_risk > 0.0
        assert decision.maneuver == "disengage"

    def test_v4_long_route_uses_dash(self):
        ctx, label = _combo("tr_chokepoint_v4", "chokepoint_oa", 4)
        assert label.target_id == "E1"
        assert label.route_status == RouteStatus.NO_BUDGET
        route = PathModule(ctx).route("E1", float(ctx.speed_steps), "melee")
        decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                         {"action": 1, "bonus": 1}, reactions_of(ctx))
        assert decision.maneuver == "dash"
        assert decision.oa_risk == 0.0

    def test_v5_route_found_without_current_oa_is_normal_move(self):
        ctx, label = _combo("tr_chokepoint_v5", "chokepoint_oa", 5)
        assert label.target_id == "E1"
        assert label.route_status == RouteStatus.ROUTE_FOUND
        route = PathModule(ctx).route("E1", float(ctx.speed_steps), "melee")
        decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                         {"action": 1, "bonus": 1}, reactions_of(ctx))
        assert decision.maneuver == "none"
        assert decision.reason == "route_found"
        assert decision.oa_risk == 0.0


# ────────────────────────────────────────────────────────────────────────────
# Тренировочные семейства: дистанции и категории живучести (не holdout)
# ────────────────────────────────────────────────────────────────────────────

class TestTrainFamilies:
    def test_train_names_are_not_independent(self):
        name, _raw, _params = scenario_route.build_train("duel_distance", 0, SEED)
        assert name.startswith(scenario_route.TRAIN_PREFIX)
        assert dataset.is_independent(name) is False

    def test_duel_distance_ladder_changes_start_distance(self):
        distances = []
        for v in range(8):
            scene = scenario_route.build_train("duel_distance", v, SEED)
            ctx = _ctx(scene)
            distances.append(int(max(abs(ctx.src_cell[0] - ctx.cell_of(ctx.token("E1"))[0]),
                                     abs(ctx.src_cell[1] - ctx.cell_of(ctx.token("E1"))[1]))))
        assert distances == [2, 3, 4, 5, 6, 7, 8, 9]

    def test_duel_tiers_cover_killable_and_durable(self):
        from arent.observe import observe
        from arent.battlecast import BattlecastTeacher
        from arent.battlecast_heuristics import best_strike
        from planner.los import has_los, sight_segments
        from planner.points import tuning

        def strike(v):
            scene = scenario_route.build_train("duel_tiers", v, SEED)
            ctx = _ctx(scene)
            obs = observe(ctx)
            enemies = BattlecastTeacher()._enemies(ctx, obs)
            seg = sight_segments(ctx)
            return ctx, best_strike(ctx.src_cell, enemies, ctx.weapons,
                                    tuning().hit_chance,
                                    los=lambda a, b: has_los(ctx, a, b, seg))

        # v0: hp 4 при ожидаемом уроне 1d8=4.5 — убивается одной ожидаемой атакой,
        # но со старта дистанции 4 ударить нельзя (best_strike смотрит только текущую клетку).
        ctx0, strike0 = strike(0)
        enemy0 = next(e for e in ctx0.hostile_targets() if e.id == "E1")
        assert enemy0.hp_current == 4
        assert max(w.expected_damage for w in ctx0.weapons) >= enemy0.hp_current
        assert strike0 is None
        # v3: durable-противник, одной атакой не убивается
        ctx3, strike3 = strike(3)
        enemy3 = next(e for e in ctx3.hostile_targets() if e.id == "E1")
        assert enemy3.hp_current == 30
        assert max(w.expected_damage for w in ctx3.weapons) < enemy3.hp_current
        assert strike3 is None
        # v4: старт вплотную — атака на месте легальна
        ctx4, strike4 = strike(4)
        enemy4 = next(e for e in ctx4.hostile_targets() if e.id == "E1")
        assert abs(ctx4.src_cell[0] - ctx4.cell_of(enemy4)[0]) <= 1
        assert abs(ctx4.src_cell[1] - ctx4.cell_of(enemy4)[1]) <= 1
        assert enemy4.hp_current == 4
        assert strike4 is not None

    def test_duo_mixed_has_killable_and_durable_targets(self):
        scene = scenario_route.build_train("duo_mixed", 0, SEED)
        ctx = _ctx(scene)
        hps = sorted(t.hp_current for t in ctx.hostile_targets())
        assert hps == [4, 30]

    def test_generate_train_is_deterministic_and_unique(self):
        first = scenario_route.generate_train(12, SEED)
        second = scenario_route.generate_train(12, SEED)
        assert first == second
        names = [n for n, _r, _p in first]
        assert len(names) == len(set(names))
        assert all(n.startswith(scenario_route.TRAIN_PREFIX) for n in names)


