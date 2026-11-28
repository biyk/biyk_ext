# tests/test_arent_bench_pathskill.py — контрольные для Этапа 4 бенч-харнесса.
#
# Проверяют: детерминизм эпизодов, корректность смены сторон, три режима запуска,
# вычисление метрик §10.1, bootstrap CI, обработку unreachable сцен.
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arent import backend, bench_pathskill as bp, paths
from arent.bench_pathskill import (
    MetricTracker,
    _flip_dispositions,
    _make_episode_payloads,
    run_episodes,
    summarize_episodes,
    gate_verdict,
)
from arent.scenario_route import generate
from planner.action import Action


def _payload(name):
    scenes = generate(1, seed=42)
    assert len(scenes) == 1
    n, raw, _p = scenes[0]
    return name, raw


class TestSideSwap:
    def test_flip_preserves_token_count(self):
        """Смена сторон не меняет число токенов."""
        scenes = generate(1, seed=7)
        _, raw = _payload("swap_test")
        from playground import arena
        payload = arena.build_payload(raw, "test")
        orig_count = len(payload["data"]["npcs"])
        flipped = _flip_dispositions(payload)
        assert len(flipped["data"]["npcs"]) == orig_count

    def test_flip_changes_hero_disposition(self):
        """Герой (disposition=-1) после换位 получает disposition=+1."""
        scenes = generate(1, seed=7)
        _, raw = _payload("swap_test")
        from playground import arena
        payload = arena.build_payload(raw, "test")
        npcs = payload["data"]["npcs"]
        hero_orig = next(t for t in npcs if t.get("disposition") == -1)
        flipped = _flip_dispositions(payload)
        flipped_npcs = flipped["data"]["npcs"]
        same_id = next(t for t in flipped_npcs if t["id"] == hero_orig["id"])
        assert int(same_id["disposition"]) == 1

    def test_make_episode_payloads_produces_two_for_swap(self):
        """Одна сцена -> два payload (прямая и换位)."""
        scenes = generate(1, seed=7)
        payloads = _make_episode_payloads(scenes, swap_sides=True)
        assert len(payloads) == 2
        # Проверим что имена разные
        names = [p[0] for p in payloads]
        assert names[0] != names[1]
        assert names[1].endswith("_swapped")

    def test_swap_changes_src_to_enemy(self):
        """После换位 src должен стать бывшим врагом."""
        scenes = generate(1, seed=7)
        payloads = _make_episode_payloads(scenes, swap_sides=True)
        orig_name, orig_payload, orig_params = payloads[0]
        sw_name, sw_payload, sw_params = payloads[1]
        # Новый src — бывший E1 (он стал disposition=-1)
        new_src = sw_payload.get("src")
        assert new_src is not None
        assert new_src != orig_payload.get("src")

    def test_swap_target_is_former_hero_not_current_src(self):
        """При смене сторон target обязан быть бывшим героем (не текущим src).

        Это проверяет фикс бага, когда swapped["target"] устанавливался как
        params.get("target"), что после флипа давало тот же id, что и новый
        герой (src), делая эпизод вырожденным.
        """
        scenes = generate(1, seed=42)
        payloads = _make_episode_payloads(scenes, swap_sides=True)
        orig_name, orig_payload, orig_params = payloads[0]
        sw_name, sw_payload, sw_params = payloads[1]

        # Orig: hero = H, enemy = E1 (target in params, not payload)
        orig_hero = orig_payload.get("src")
        orig_enemy = orig_params.get("target")
        assert orig_hero != orig_enemy

        # Swapped: hero = former enemy, enemy = former hero
        new_hero = sw_payload.get("src")
        new_target = sw_payload.get("target") or sw_params.get("target")

        # Новый герой = бывший враг
        assert new_hero == orig_enemy
        # Новая цель = бывший герой (НЕ совпадает с новым героем)
        assert new_target == orig_hero
        assert new_target != new_hero

        # Также проверяем, что в params целевой id тоже сменился
        assert sw_params.get("target") == orig_hero

    def test_direct_payload_token_is_original_target(self):
        """Прямая сторона: `token` (контракт BattleContext) = цель сцены."""
        from planner.context import BattleContext
        scenes = generate(1, seed=42)
        name, payload, params = _make_episode_payloads(scenes, swap_sides=True)[0]
        assert payload["token"] == params["target"]
        assert BattleContext.from_payload(payload).target_id == params["target"]

    def test_swapped_payload_token_is_former_hero(self):
        """Своп: `token` должен стать бывшим героем, а не остаться старым врагом.

        `BattleContext.from_payload()` читает `payload["token"]`; старый код правил
        только `payload["target"]`, поэтому симулятор видел своей целью СЕБЯ.
        """
        from planner.context import BattleContext
        from planner.sim import Simulation
        scenes = generate(1, seed=42)
        orig, swapped = _make_episode_payloads(scenes, swap_sides=True)
        new_target = swapped[1]["token"]
        assert new_target == orig[1]["src"], "цель свопа — бывший герой"
        assert new_target != swapped[1]["src"], "цель не должна быть новым героем"
        ctx = BattleContext.from_payload(swapped[1])
        assert ctx.target_id == new_target
        assert Simulation.of(ctx, env_seed=7)._target_id == new_target

    def test_swapped_payload_token_and_target_agree(self):
        """Оба ключа (`token` и legacy `target`) несут один и тот же id цели."""
        scenes = generate(1, seed=42)
        swapped = _make_episode_payloads(scenes, swap_sides=True)[1][1]
        assert swapped["token"] == swapped["target"]




class TestMetricTracker:
    def test_initial_state_is_zero(self):
        tr = MetricTracker()
        assert tr.steps == 0
        assert tr.move_steps == 0
        assert tr.oa_taken == 0
        assert tr.zero_move_turns == 0
        assert tr.oscillation_turns == 0

    def test_records_single_turn(self):
        tr = MetricTracker()
        tr.record_turn(1.0, in_threat=True, oa=2, move_steps=1, oscillated=False)
        assert tr.steps == 1
        assert tr.move_steps == 1
        assert tr.oa_taken == 2
        assert tr.threat_turns == 1

    def test_records_oa(self):
        tr = MetricTracker()
        tr.record_turn(0.5, oa=3)
        assert tr.oa_taken == 3
        assert tr.steps == 1

    def test_goal_reached_flag(self):
        tr = MetricTracker()
        tr.mark_goal_reached(0)
        assert tr.goal_reached is True
        assert tr.first_reach_step == 0


class TestStage7MetricDefinitions:
    """§10.1: три раздельных показателя с явными числителями и знаменателями."""

    def test_standing_rate_counts_every_zero_move_turn(self):
        from arent.bench_pathskill import _compute_metrics
        tr = MetricTracker()
        tr.record_turn(0.0)
        tr.record_turn(0.2)          # ≤ 0.5 клетки — тоже стояние
        tr.record_turn(1.0)
        m = _compute_metrics(tr, {})
        assert (m["standing_turns"], m["total_steps"]) == (2, 3)
        assert m["standing_rate"] == 0.6667

    def test_stuck_requires_two_consecutive_no_progress_turns(self):
        from arent.bench_pathskill import _compute_metrics
        tr = MetricTracker()
        tr.record_turn(0.0)          # первый no-progress — ещё не stuck
        tr.record_turn(0.2)          # второй подряд → stuck #1
        tr.record_turn(1.0)          # прогресс разрывает цепочку
        tr.record_turn(0.0)
        tr.record_turn(0.5)          # второй подряд → stuck #2
        tr.record_turn(0.6)          # прогресс (ровно > 0.5)
        m = _compute_metrics(tr, {})
        assert (m["stuck_turns"], m["total_steps"]) == (2, 6)
        assert m["stuck_rate"] == 0.3333
        # standing считается независимо и включает одиночные standing
        assert m["standing_turns"] == 4
        assert m["standing_rate"] == 0.6667

    def test_already_in_goal_with_successful_attack_is_not_stuck(self):
        """ALREADY_IN_GOAL + успешный удар входит в знаменатель, но не в stuck."""
        from arent.bench_pathskill import _compute_metrics
        tr = MetricTracker()
        tr.record_turn(0.0, in_strike=True, attacked=True, damage_dealt=3.0)
        tr.record_turn(0.0, in_strike=True, attacked=True, damage_dealt=2.0)
        m = _compute_metrics(tr, {})
        assert m["stuck_turns"] == 0
        assert m["stuck_rate"] == 0.0
        assert (m["standing_turns"], m["total_steps"]) == (2, 2)
        assert m["standing_rate"] == 1.0
        assert (m["standing_in_strike_turns"], m["total_steps"]) == (2, 2)
        assert m["standing_in_strike_rate"] == 1.0

    def test_standing_in_strike_rate_needs_no_move_strike_and_attack(self):
        from arent.bench_pathskill import _compute_metrics
        tr = MetricTracker()
        tr.record_turn(0.0, in_strike=True, attacked=True, damage_dealt=1.0)  # да
        tr.record_turn(0.0, in_strike=True, attacked=False)                   # нет
        tr.record_turn(0.0, in_strike=False, attacked=True)                   # нет
        tr.record_turn(1.0, in_strike=True, attacked=True, damage_dealt=1.0)  # нет
        m = _compute_metrics(tr, {})
        assert (m["standing_in_strike_turns"], m["total_steps"]) == (1, 4)
        assert m["standing_in_strike_rate"] == 0.25

    def test_failed_attack_does_not_excuse_standing_from_stuck(self):
        """Без урона standing в позиции атаки остаётся no-progress по §10.1."""
        from arent.bench_pathskill import _compute_metrics
        tr = MetricTracker()
        tr.record_turn(0.0, in_strike=True, attacked=True, damage_dealt=0.0)
        tr.record_turn(0.0, in_strike=True, attacked=True, damage_dealt=0.0)
        m = _compute_metrics(tr, {})
        assert m["stuck_turns"] == 1
        assert m["standing_in_strike_turns"] == 2


class TestRunEpisodesSmall:
    def test_run_returns_one_row_per_scenario_mode_combo(self):
        """На 1 сцене -> строка на каждый режим (без换位)."""
        scenes = generate(1, seed=42)
        rows = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        assert len(rows) == 1
        assert rows[0]["mode"] == "teacher"
        assert "scene" in rows[0]
        assert "route_validity" in rows[0]

    def test_teacher_mode_uses_route_every_turn(self):
        """teacher режим на каждом ходу вызывает PathModule+RouteTeacher (rate ≈ 1.0)."""
        scenes = generate(2, seed=42)
        rows = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        for row in rows:
            if row["mode"] == "teacher":
                pm = row.get("used_pathmodule_rate", 0)
                rt = row.get("used_routeteacher_rate", 0)
                assert pm >= 0.9, f"teacher pathmodule rate={pm}"
                assert rt >= 0.9, f"teacher routeteacher rate={rt}"

    def test_unreachable_does_not_crash(self):
        """unreachable сцена не должна вызывать исключений."""
        scenes = generate(7, seed=0)  # включает unreachable при variant=0
        rows = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        for row in rows:
            assert isinstance(row.get("goal_reach"), int)

    def test_deterministic_episodes_same_seed(self):
        """Два прогона одного и того же сета дают одинаковые goal_reached."""
        scenes = generate(3, seed=7)
        rows1 = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                             rounds_max=3, swap_sides=False)
        rows2 = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                             rounds_max=3, swap_sides=False)
        assert len(rows1) == len(rows2)
        for r1, r2 in zip(rows1, rows2):
            assert r1["scene"] == r2["scene"]
            assert r1["mode"] == r2["mode"]
            assert r1.get("goal_reached") == r2.get("goal_reached")


class TestSummarizeEpisodes:
    def test_summarizes_metrics_for_all_modes(self):
        rows = [
            {"mode": "teacher", "scene": "ho_route_corridor_long_00",
             "goal_reach": True, "route_validity": 1.0, "stuck_rate": 0.0},
            {"mode": "baseline", "scene": "ho_route_corridor_long_00",
             "goal_reach": False, "route_validity": 1.0, "stuck_rate": 0.3},
        ]
        summary = summarize_episodes(rows)
        assert "teacher" in summary
        assert "baseline" in summary
        assert summary["teacher"]["goal_reach_rate"] == 1.0
        assert summary["baseline"]["goal_reach_rate"] == 0.0

    def test_bootstrap_ci_structure(self):
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"ho_r_{i}",
                         "goal_reach": True, "first_reach_efficiency": 0.95 + 0.01 * i,
                         "stuck_rate": 0.05, "oa_taken": 0.0, "route_validity": 1.0})
            rows.append({"mode": "baseline", "scene": f"ho_r_{i}",
                         "goal_reach": True, "first_reach_efficiency": 0.90 + 0.01 * i,
                         "stuck_rate": 0.15, "oa_taken": 0.5, "route_validity": 1.0})
            rows.append({"mode": "planner_assisted", "scene": f"ho_r_{i}",
                         "goal_reach": True, "first_reach_efficiency": 0.93 + 0.01 * i,
                         "stuck_rate": 0.08, "oa_taken": 0.2, "route_validity": 1.0})
        summary = summarize_episodes(rows, ci_resamples=200)
        assert "teacher" in summary
        assert "ci_assisted_vs_baseline" in summary
        ci = summary["ci_assisted_vs_baseline"]
        assert "first_reach_efficiency" in ci
        assert ci["first_reach_efficiency"]["n"] == 40


class TestGateVerdict:
    def test_pass_when_all_conditions_met(self):
        """Все DoD-условия выполнены -> gate=pass."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.90, "stuck_rate": 0.1,
                         "used_pathmodule_rate": 0.0, "used_routeteacher_rate": 0.0})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.96, "stuck_rate": 0.05,
                         "used_pathmodule_rate": 1.0, "used_routeteacher_rate": 1.0})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "pass"

    def test_fail_when_teacher_goal_reach_not_100(self):
        """teacher не достиг цели хотя бы в одной сцене -> gate=fail."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reach": i < 39,  # одна сбойная
                         "route_validity": 1.0, "first_reach_efficiency": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.90, "stuck_rate": 0.1})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.96, "stuck_rate": 0.05})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "fail"
        assert len(verdict.get("issues", [])) > 0

    def test_fail_when_assisted_worse_stuck_than_baseline(self):
        """planner_assisted хуже baseline по stuck_rate -> fail."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.90, "stuck_rate": 0.02})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reach": True, "route_validity": 1.0,
                         "first_reach_efficiency": 0.92, "stuck_rate": 0.15})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "fail"

    def test_baseline_does_not_use_route(self):
        """baseline не должен вызывать PathModule/RouteTeacher — diagnostic metric."""
        rows = [
            {"mode": "baseline", "scene": "s1", "used_pathmodule_rate": 0.0,
             "used_routeteacher_rate": 0.0}
        ]
        summary = summarize_episodes(rows)
        assert summary["baseline"]["used_pathmodule_rate"] == 0.0
        assert summary["baseline"]["used_routeteacher_rate"] == 0.0


class TestAssistedRouteCalls:
    def test_assisted_calls_pathmodule_and_routeteacher(self):
        """planner_assisted режим обязан вызывать PathModule и RouteTeacher."""
        scenes = generate(2, seed=42)
        rows = run_episodes(scenes, checkpoint=None,
                            modes=("planner_assisted",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        for row in rows:
            if row["mode"] == "planner_assisted":
                pm = row.get("used_pathmodule_rate", 0)
                rt = row.get("used_routeteacher_rate", 0)
                assert pm >= 0.9, f"PathModule not called (rate={pm})"
                assert rt >= 0.9, f"RouteTeacher not called (rate={rt})"


class TestRouteValidity:
    def test_route_validity_detects_injected_illegal_move(self):
        """route_validity обязана падать при наличии нелегальных MOVE-шагов."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        from planner.action import move_action

        tr = MetricTracker()
        # Симулируем ход с нелегальным движением
        tr.record_turn(0.0, move_steps=1, illegal=1)
        metrics = _compute_metrics(tr, {})
        # Если есть 1 нелегальный шаг из 1 MOVE -> validity = 0.0
        assert metrics["route_validity"] == 0.0

        tr2 = MetricTracker()
        tr2.record_turn(1.0, move_steps=1, illegal=0)
        metrics2 = _compute_metrics(tr2, {})
        # Легальный шаг -> validity = 1.0
        assert metrics2["route_validity"] == 1.0

        tr3 = MetricTracker()
        tr3.record_turn(1.0, move_steps=2, illegal=1)
        metrics3 = _compute_metrics(tr3, {})
        # 1 illegal из 2 шагов -> validity = 0.5
        assert abs(metrics3["route_validity"] - 0.5) < 1e-6


class TestFirstReachEfficiency:
    def test_bounds_are_zero_to_one(self):
        """first_reach_efficiency всегда в диапазоне [0, 1]."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics

        # цель не достигнута -> 0.0
        tr1 = MetricTracker()
        m1 = _compute_metrics(tr1, {})
        assert m1["first_reach_efficiency"] == 0.0

        # достижение за 0 шагов (старт уже в позиции удара) -> 1.0
        tr2 = MetricTracker()
        tr2.mark_goal_reached(0)
        m2 = _compute_metrics(tr2, {})
        assert m2["first_reach_efficiency"] == 1.0

        # оптимальный маршрут (= фактический) -> 1.0
        tr3 = MetricTracker()
        tr3.mark_goal_reached(1)
        tr3.optimal_cost = 5.0
        tr3.distance_to_first_reach = 5.0
        m3 = _compute_metrics(tr3, {})
        assert abs(m3["first_reach_efficiency"] - 1.0) < 1e-6

        # длинный маршрут -> эффективность < 1.0
        tr4 = MetricTracker()
        tr4.mark_goal_reached(2)
        tr4.optimal_cost = 5.0
        tr4.distance_to_first_reach = 10.0
        m4 = _compute_metrics(tr4, {})
        assert abs(m4["first_reach_efficiency"] - 0.5) < 1e-6

        # unreachable -> 0.0 даже если цель достигнута
        tr5 = MetricTracker()
        tr5.mark_goal_reached(3)
        tr5.optimal_reachable = False
        m5 = _compute_metrics(tr5, {})
        assert m5["first_reach_efficiency"] == 0.0


class TestOscillationMetrics:
    def test_oscillation_rate_vs_episodes_consistency(self):
        """oscillation_rate > 0 означает что хотя бы один эпизод цикличен."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics

        # Эпизод без осцилляций
        tr1 = MetricTracker()
        tr1.record_turn(1.0, oscillated=False)
        m1 = _compute_metrics(tr1, {})
        assert m1["oscillation_rate"] == 0.0
        assert m1["oscillation_episodes"] == 0

        # Эпизод с осцилляцией
        tr2 = MetricTracker()
        tr2.record_turn(1.0, oscillated=True)
        m2 = _compute_metrics(tr2, {})
        assert m2["oscillation_rate"] > 0.0
        assert m2["oscillation_episodes"] == 1

        # Несколько ходов, один с осцилляцией
        tr3 = MetricTracker()
        tr3.record_turn(1.0, oscillated=False)
        tr3.record_turn(1.0, oscillated=True)
        tr3.record_turn(1.0, oscillated=False)
        m3 = _compute_metrics(tr3, {})
        assert abs(m3["oscillation_rate"] - round(1/3, 4)) < 1e-4
        assert m3["oscillation_episodes"] == 1


# ────────────────────────────────────────────────────────────────────────────────
# Stage B audit: action economy, weapon selection consistency, metric edge cases
# ────────────────────────────────────────────────────────────────────────────────

def _make_test_payload():
    """Минимальная арена с melee+bow и всеми манёврами; герой рядом с E1."""
    from playground import arena
    raw = {
        "scene": {"width": 500, "height": 500, "gridSize": 50},
        "hero": {
            "id": "H", "name": "Hero", "disposition": -1,
            "speed": 30,
            "weapons": (
                {"id": "sword", "name": "Sword", "damage": "1d8", "attackBonus": 4,
                 "sureFt": 5, "doubtFt": 5},
                {"id": "bow", "name": "Bow", "damage": "1d6", "attackBonus": 4,
                 "sureFt": 60, "doubtFt": 120, "ranged": True},
            ),
            "maneuvers": (
                {"id": "dash", "kind": "dash", "name": "Dash"},
                {"id": "disengage", "kind": "disengage", "name": "Disengage"},
                {"id": "dodge", "kind": "dodge", "name": "Dodge"},
            ),
        },
        "tokens": [
            {"id": "H", "name": "Hero", "disposition": -1, "cell": [1, 1], "hp": 40},
            {"id": "E1", "name": "Orc", "disposition": 1, "cell": [1, 2], "hp": 30,
             "damage": "1d8+2", "reachFt": 5, "hitChance": 0.6},
        ],
        "walls": [],
        "target": "E1",
        "mode": "melee",
    }
    return arena.build_payload(raw, "audit_test")


class TestActionEconomy:
    """Проверка действия economy при добавлении USE в _build_route_actions."""

    def test_move_plus_use_allowed_when_reachable(self):
        """MOVE + USE разрешены если цель в strike range из dest_cell и can_attack_main=True."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.sim import Simulation
        from playground import arena
        from planner.action import ACTION_USE, ACTION_MOVE, ACTION_TARGET

        payload = _make_test_payload()
        from planner.context import BattleContext
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        # Hero at (1,1), E1 at (1,2) — adjacent melee range
        decision = MoveDecision(
            dest_cell=(1, 2), dirs=("right",), maneuver="none",
            action_source="none", oa_risk=0.0,
            can_attack_main=True, can_attack_bonus=False, reason="route_found",
        )
        route = RouteResult(
            status=RouteStatus.ROUTE_FOUND, cells=((1, 2),), dirs=("right",),
            path_steps=1, path_cost=1.0, movement_budget=6.0,
            goal_cell=(1, 2), destination=(1, 2), reachable_this_turn=True,
            reason=None,
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        kinds = [a.action for a in actions]
        # target + move + use (attack)
        assert ACTION_TARGET in kinds
        assert ACTION_MOVE in kinds
        assert ACTION_USE in kinds
        # USE должно быть атакой (не маневром)
        use_acts = [a for a in actions if a.action == ACTION_USE]
        assert len(use_acts) == 1
        assert "maneuver" not in use_acts[0].conf

    def test_dash_blocks_attack(self):
        """Dash потребляет действие: MOVEs добавляются, но USE(атака) не добавляется."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.sim import Simulation
        from playground import arena
        from planner.action import ACTION_USE, ACTION_MOVE

        payload = _make_test_payload()
        from planner.context import BattleContext
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        # Dash: dirs clipped до speed_steps, can_attack_main=False
        decision = MoveDecision(
            dest_cell=(1, 3), dirs=("right",), maneuver="dash",
            action_source="action", oa_risk=0.0,
            can_attack_main=False, can_attack_bonus=False, reason="dash_to_escape",
        )
        route = RouteResult(
            status=RouteStatus.ROUTE_FOUND, cells=((1, 2), (1, 3)), dirs=("right", "right"),
            path_steps=2, path_cost=2.0, movement_budget=6.0,
            goal_cell=(1, 3), destination=(1, 3), reachable_this_turn=True,
            reason=None,
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        kinds = [a.action for a in actions]
        # MOVEs должны быть
        assert kinds.count(ACTION_MOVE) >= 1
        # USE должен быть ТОЛЬКО для dash-маневра, НЕ атаки
        use_acts = [a for a in actions if a.action == ACTION_USE]
        assert len(use_acts) == 1
        assert use_acts[0].conf.get("maneuver") == "dash"

    def test_disengage_blocks_attack(self):
        """Disengage потребляет действие: атаки нет."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.action import ACTION_USE, ACTION_MOVE

        payload = _make_test_payload()
        from planner.context import BattleContext
        from planner.sim import Simulation
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        decision = MoveDecision(
            dest_cell=(1, 3), dirs=("right",), maneuver="disengage",
            action_source="action", oa_risk=0.0,
            can_attack_main=False, can_attack_bonus=True, reason="oa_avoided",
        )
        route = RouteResult(
            status=RouteStatus.ROUTE_FOUND, cells=((1, 2),), dirs=("right",),
            path_steps=1, path_cost=1.0, movement_budget=6.0,
            goal_cell=(1, 3), destination=(1, 3), reachable_this_turn=True,
            reason=None,
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        use_acts = [a for a in actions if a.action == ACTION_USE]
        # Только disengage-use, атаки нет
        assert all(a.conf.get("maneuver") == "disengage" for a in use_acts)
        assert len(use_acts) == 1

    def test_dodge_blocks_attack(self):
        """Dodge: dirs пустые, но USE(dodge) добавляется; атаки нет."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.action import ACTION_USE, ACTION_MOVE

        payload = _make_test_payload()
        from planner.context import BattleContext
        from planner.sim import Simulation
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        decision = MoveDecision(
            dest_cell=(1, 1), dirs=(), maneuver="dodge",
            action_source="action", oa_risk=0.0,
            can_attack_main=False, can_attack_bonus=False, reason="oa_danger_dodge",
        )
        route = RouteResult(
            status=RouteStatus.ALREADY_IN_GOAL, cells=(), dirs=(),
            path_steps=0, path_cost=0.0, movement_budget=6.0,
            goal_cell=(1, 1), destination=(1, 1), reachable_this_turn=True,
            reason=None,
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        kinds = [a.action for a in actions]
        # Никаких MOVE, только USE(dodge) или ничего
        assert ACTION_MOVE not in kinds
        use_acts = [a for a in actions if a.action == ACTION_USE]
        if use_acts:
            assert use_acts[0].conf.get("maneuver") == "dodge"

    def test_no_attack_when_can_attack_main_false(self):
        """can_attack_main=False → USE(атака) не добавляется даже если цель в reachable."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.action import ACTION_USE

        payload = _make_test_payload()
        from planner.context import BattleContext
        from planner.sim import Simulation
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        # HERO adjacent to E1 — достанет мечом, но can_attack_main=False
        decision = MoveDecision(
            dest_cell=(1, 2), dirs=(), maneuver="none",
            action_source="none", oa_risk=0.0,
            can_attack_main=False, can_attack_bonus=False, reason="no_budget",
        )
        route = RouteResult(
            status=RouteStatus.NO_BUDGET, cells=(), dirs=(),
            path_steps=0, path_cost=0.0, movement_budget=0.0,
            goal_cell=None, destination=(1, 1), reachable_this_turn=False,
            reason="movement_budget_exceeded",
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        attack_uses = [a for a in actions
                       if a.action == ACTION_USE and "maneuver" not in a.conf]
        assert len(attack_uses) == 0


class TestWeaponSelectionFromDestCell:
    """strike_cells ↔ _pick_weapon согласованность."""

    def test_pick_weapon_respects_dest_cell_reach(self):
        """Если из dest_cell достает только ranged — использовать ranged, не melee."""
        from arent.bench_pathskill import _pick_weapon
        from playground import arena
        from planner.context import BattleContext

        # Герой на cell [1,1], враг на cell [1,10] — дистанция 9 клеток.
        # sword: sure=5ft=1cell, doubt=5ft=1cell → cannot reach 9cells from anywhere nearby
        # bow: sure=60ft=12cells, doubt=120ft=24cells → reaches from (1,1) to (1,10)=9cells
        raw = {
            "scene": {"width": 500, "height": 500, "gridSize": 50},
            "hero": {
                "id": "H", "name": "Hero", "disposition": -1,
                "speed": 30,
                "weapons": (
                    {"id": "sword", "name": "Sword", "damage": "1d8", "attackBonus": 4,
                     "sureFt": 5, "doubtFt": 5},
                    {"id": "bow", "name": "Bow", "damage": "1d6", "attackBonus": 4,
                     "sureFt": 60, "doubtFt": 120, "ranged": True},
                ),
            },
            "tokens": [
                {"id": "H", "name": "Hero", "disposition": -1, "cell": [1, 1], "hp": 40},
                {"id": "E1", "name": "Orc", "disposition": 1, "cell": [1, 10], "hp": 30},
            ],
            "walls": [],
        }
        payload = arena.build_payload(raw, "weapon_sel_test")
        ctx = BattleContext.from_payload(payload)
        # Из клетки (1,5) до E1(1,10) = 5 клеток; sword reaches only 1cell, bow reaches 12
        weapon = _pick_weapon(ctx, "E1", (1, 5))
        assert weapon is not None
        assert weapon.id == "bow", f"expected 'bow', got {weapon.id!r}"

    def test_no_illegal_melee_attack_from_far_cell(self):
        """Из дальней клетки не генерируется нелегальная атака мечом."""
        from arent.bench_pathskill import _build_route_actions
        from arent.pathmodule import RouteResult, RouteStatus
        from arent.routeteacher import MoveDecision
        from planner.action import ACTION_USE
        from planner.sim import Simulation
        from playground import arena
        from planner.context import BattleContext

        # Герой на cell [1,1], E1 на cell [1,10]. Из (1,5) достает только лук.
        raw = {
            "scene": {"width": 500, "height": 500, "gridSize": 50},
            "hero": {
                "id": "H", "name": "Hero", "disposition": -1,
                "speed": 30,
                "weapons": (
                    {"id": "sword", "name": "Sword", "damage": "1d8", "attackBonus": 4,
                     "sureFt": 5, "doubtFt": 5},
                    {"id": "bow", "name": "Bow", "damage": "1d6", "attackBonus": 4,
                     "sureFt": 60, "doubtFt": 120, "ranged": True},
                ),
            },
            "tokens": [
                {"id": "H", "name": "Hero", "disposition": -1, "cell": [1, 1], "hp": 40},
                {"id": "E1", "name": "Orc", "disposition": 1, "cell": [1, 10], "hp": 30},
            ],
            "walls": [],
            "target": "E1",
            "mode": "melee",
        }
        payload = arena.build_payload(raw, "far_attack_test")
        ctx = BattleContext.from_payload(payload)
        state = Simulation.of(ctx)
        # move_decision: hero moves from (1,1) to (1,5), no maneuver
        decision = MoveDecision(
            dest_cell=(1, 5), dirs=("right", "right", "right", "right"),
            maneuver="none", action_source="none", oa_risk=0.0,
            can_attack_main=True, can_attack_bonus=False, reason="approach",
        )
        route = RouteResult(
            status=RouteStatus.ROUTE_FOUND,
            cells=((1, 2), (1, 3), (1, 4), (1, 5)),
            dirs=("right",) * 4,
            path_steps=4, path_cost=4.0, movement_budget=6.0,
            goal_cell=(1, 5), destination=(1, 5), reachable_this_turn=True,
            reason=None,
        )
        actions = _build_route_actions(ctx, state, route, decision,
                                        {"action": 1, "bonus": 1},
                                        target_id="E1")
        # Атака должна быть bow (ranged), НЕ sword (melee, не достаёт)
        attack_uses = [a for a in actions
                       if a.action == ACTION_USE and "maneuver" not in a.conf]
        assert len(attack_uses) == 1
        assert attack_uses[0].conf.get("itemId") == "bow", \
            f"expected bow but got {attack_uses[0].conf.get('itemId')!r}"


class TestMetricEdgeCases:
    """Пограничные случаи метрик контракта §10.1."""

    def test_stuck_rate_with_attack_no_move(self):
        """Один ход без смещения ещё не stuck: §10.1 требует двух подряд."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        tr = MetricTracker()
        # Ход: moved=0 (стоит на месте) — standing, но цепочка no-progress из одного
        tr.record_turn(moved=0.0)
        metrics = _compute_metrics(tr, {})
        assert metrics["standing_rate"] == 1.0
        assert metrics["stuck_turns"] == 0
        assert metrics["stuck_rate"] == 0.0
        # При этом цель всё ещё не достигнута (герой не двигался к strike cell)
        assert metrics["goal_reach"] == 0

    def test_route_validity_zero_moves_explicit_one(self):
        """При отсутствии MOVE-шагов route_validity явно 1.0 (нет нарушенного маршрута)."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        tr = MetricTracker()
        # Ни одного MOVE за всё время
        tr.record_turn(moved=1.0, move_steps=0, illegal=0)
        tr.record_turn(moved=0.0, move_steps=0, illegal=0)
        metrics = _compute_metrics(tr, {})
        # move_steps=0 → по формуле validity=1.0 (не делить на ноль)
        assert metrics["route_validity"] == 1.0
        assert metrics["illegal_moves"] == 0

    def test_compute_metrics_exposes_reference_flag(self):
        """Эталон пути известен не всегда: `optimal_cost=0` — это ещё и «старт в цели».

        Наружу нужен явный флаг `optimal_reachable`, иначе ноль стоимости не отличить
        от отсутствия маршрута, и метрика качества пути считается по разным знаменателям.
        """
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        no_path = MetricTracker()
        no_path.optimal_reachable = False
        assert _compute_metrics(no_path, {})["optimal_reachable"] == 0
        at_goal = MetricTracker()
        at_goal.mark_goal_reached(0)
        at_goal.optimal_cost = 0.0
        m = _compute_metrics(at_goal, {})
        assert m["optimal_reachable"] == 1, "нулевая стоимость при известном эталоне"
        assert m["first_reach_efficiency"] == 1.0

    def test_first_reach_efficiency_same_units_maze_cost(self):
        """optimal_cost и distance_to_first_reach — обе в maze_cost (клеточных шагах через стены)."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        import math
        tr = MetricTracker()
        # Цель достигнута; optimal = 5 maze_cost steps; фактический путь = 10 maze_cost steps
        tr.mark_goal_reached(step=10)
        tr.optimal_cost = 5.0
        tr.distance_to_first_reach = 10.0
        tr.optimal_reachable = True
        metrics = _compute_metrics(tr, {})
        eff = metrics["first_reach_efficiency"]
        assert abs(eff - 0.5) < 1e-6, f"expected 0.5 got {eff}"
        # Если опт = факту → efficiency=1.0
        tr2 = MetricTracker()
        tr2.mark_goal_reached(step=5)
        tr2.optimal_cost = 5.0
        tr2.distance_to_first_reach = 5.0
        tr2.optimal_reachable = True
        m2 = _compute_metrics(tr2, {})
        assert m2["first_reach_efficiency"] == 1.0

    def test_oscillation_requires_return_not_static(self):
        """Неподвижность A→A→A не считается осцилляцией (oscillation = возврат в клетку 2 хода назад)."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        tr = MetricTracker()
        # Три хода подряд на месте, oscillated=False каждый раз
        tr.record_turn(moved=0.0, oscillated=False)
        tr.record_turn(moved=0.0, oscillated=False)
        tr.record_turn(moved=0.0, oscillated=False)
        metrics = _compute_metrics(tr, {})
        assert metrics["oscillation_rate"] == 0.0
        assert metrics["oscillation_episodes"] == 0
        # Теперь A→B→A (осцилляция на 3-м ходу)
        tr2 = MetricTracker()
        tr2.record_turn(moved=1.0, oscillated=False)   # A→B
        tr2.record_turn(moved=0.0, oscillated=False)   # стоит на B
        tr2.record_turn(moved=1.0, oscillated=True)    # B→A (возврат)
        m2 = _compute_metrics(tr2, {})
        assert m2["oscillation_rate"] > 0.0
        assert m2["oscillation_episodes"] == 1

    def test_goal_reach_starts_in_strike_cell(self):
        """Старт уже в strike-cell: goal_reach=True с первого хода (distance_to_first_reach=0)."""
        from arent.bench_pathskill import MetricTracker, _compute_metrics
        tr = MetricTracker()
        # Герой начинает в strike-range (mark_goal_reached(0) := первый ход = шаг 0)
        tr.mark_goal_reached(0)
        # Не двигался вообще
        metrics = _compute_metrics(tr, {})
        assert metrics["goal_reach"] == 1
        assert metrics["first_reach_efficiency"] == 1.0
        assert metrics["total_travel_distance"] == 0.0


# ────────────────────────────────────────────────────────────────────────────────
# Stage 7 fix: actor lifecycle, route context alignment, oscillation detection
# ────────────────────────────────────────────────────────────────────────────────

def _adjacent_use_state():
    """Арена, где герой сразу стоит в melee-дальности до.sim_target."""
    from playground import arena
    payload = arena.load_arena("two_weapons")
    state = bp.Simulation.of(bp.BattleContext.from_payload(payload), env_seed=7)
    target = state._target_id
    weapon = state.context_for(state.hero_id).weapons[0].id
    return payload, state, target, weapon


def _use_only_turn(seen, target, weapon):
    """Ход: target+use, без движения; пишет ресурсы и HP в `seen`."""
    def turn(state):
        hero = state.hero_id
        row = {
            "action_before": state.units[hero].action,
            "hp_before": state.units[target].hp,
        }
        actions = [Action("target", {"id": target}),
                   Action("use", {"itemId": weapon})]
        new_state = state.apply_actor_seq(hero, actions, reactions=True)
        row["action_after"] = new_state.units[hero].action
        row["hp_after"] = new_state.units[target].hp
        seen.append(row)
        return new_state, 0.0, {"actions": actions}
    return turn


class TestSimTargetAlignment:
    """`sim_target` в отчёте обязан быть id юнита, которому реально нанесён урон."""

    def test_sim_target_equals_actually_damaged_unit(self):
        payload, state, target, weapon = _adjacent_use_state()
        seen = []
        metrics = bp._run_episode_custom(
            payload, {"group_id": "dmg_alignment", "family": "dev"},
            _use_only_turn(seen, target, weapon), rounds_max=1, env_seed=7)
        assert seen[0]["hp_after"] < seen[0]["hp_before"], "удар должен нанести урон"
        assert metrics["sim_target"] == target
        # Те же действия в прямом симуляторе: урон обязан пойти ровно в sim_target.
        actions = [Action("target", {"id": target}),
                   Action("use", {"itemId": weapon})]
        after = state.apply_actor_seq(state.hero_id, actions, reactions=True)
        damaged = [uid for uid, u in state.units.items()
                   if after.units[uid].hp < u.hp]
        assert damaged == [metrics["sim_target"]]

    def test_damage_follows_explicit_target_action(self):
        """Симулятор бьёт по id из ACTION_TARGET, а не по id самого актёра."""
        payload, state, target, weapon = _adjacent_use_state()
        hero = state.hero_id
        actions = [Action("target", {"id": target}),
                   Action("use", {"itemId": weapon})]
        new_state = state.apply_actor_seq(hero, actions, reactions=True)
        damaged = [uid for uid, u in state.units.items()
                   if new_state.units[uid].hp < u.hp]
        assert damaged == [target]
        assert target != hero


class TestBenchActorLifecycle:
    def test_use_spends_action_and_next_turn_refills_it(self):
        """Действие тратится в ходу USE и восстанавливается на следующем ходу."""
        payload, _state, target, weapon = _adjacent_use_state()
        seen = []
        metrics = bp._run_episode_custom(
            payload, {"group_id": "lifecycle", "family": "dev"},
            _use_only_turn(seen, target, weapon), rounds_max=3, env_seed=7)
        assert len(seen) == 3
        assert [r["action_before"] for r in seen] == [1, 1, 1]
        assert [r["action_after"] for r in seen] == [0, 0, 0]
        assert all(r["hp_after"] < r["hp_before"] for r in seen), seen
        assert metrics["target_defeated"] in (0, 1)

    def test_action_is_not_refilled_inside_same_turn(self):
        """Повторный USE в том же ходу не получает новое действие."""
        payload, state, target, weapon = _adjacent_use_state()
        ctx = state.context_for(state.hero_id)
        actions = [Action("target", {"id": target}),
                   Action("use", {"itemId": weapon}),
                   Action("use", {"itemId": weapon})]
        new_state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
        assert state.units[state.hero_id].action == 1
        assert new_state.units[state.hero_id].action == 0
        assert new_state.units[target].hp < state.units[target].hp

    def test_several_consecutive_turns_keep_damaging(self):
        """Три последовательных хода с USE наносят урон трижды (не только первый)."""
        payload, _state, target, weapon = _adjacent_use_state()
        seen = []
        bp._run_episode_custom(
            payload, {"group_id": "lifecycle", "family": "dev"},
            _use_only_turn(seen, target, weapon), rounds_max=3, env_seed=7)
        drops = [r["hp_before"] - r["hp_after"] for r in seen]
        assert len(drops) == 3
        assert min(drops) > 0, drops

    def test_guided_baseline_teacher_share_same_lifecycle(self, monkeypatch):
        """Все три режима Stage 7 проходят через один reset на границе хода."""
        from arent import backend, bench_s6_route as bb, net
        from planner.sim import Simulation
        from playground import arena

        original = Simulation.reset_actor_turn
        calls = {"n": 0}

        def counted(self, actor_id):
            calls["n"] += 1
            return original(self, actor_id)

        monkeypatch.setattr(Simulation, "reset_actor_turn", counted)
        payload = arena.load_arena("two_weapons")
        params = {"group_id": "lifecycle", "family": "dev"}
        model = backend.build(net.Config(schema=6, hidden=8, head=6, seed=3), kind="pure")
        for mode, turn in (
            ("s6_guided", bb._turn_for(bb.MODE_GUIDED, model)),
            ("s6_baseline", bb._turn_for(bb.MODE_BASELINE, model)),
            ("teacher", bb._turn_for(bb.MODE_TEACHER, model)),
        ):
            calls["n"] = 0
            met = bp._run_episode_custom(payload, params, turn, mode=mode,
                                         rounds_max=3, env_seed=7)
            assert calls["n"] == met["total_steps"] > 0, (mode, calls["n"], met["total_steps"])


class TestRouteContextAlignment:
    def test_chosen_target_weapon_mode_and_goal_cells_match_route(self):
        """Эталон считается по выбранной политикой цели/оружию/режиму и тем же goal_cells."""
        payload, state, target, weapon = _adjacent_use_state()
        ctx = state.context_for(state.hero_id)
        actions = [Action("target", {"id": target}), Action("use", {"itemId": weapon})]
        chosen = bp.chosen_route_context(state, ctx, actions, state._target_id)
        assert chosen["target"] == target
        assert chosen["weapon"] == weapon
        assert chosen["mode"] == "melee"
        assert set(chosen["goal_cells"])
        assert (5, 5) in chosen["goal_cells"] or state.hero.cell in chosen["goal_cells"]
        assert chosen["optimal_reachable"] is True
        assert chosen["optimal_cost"] == 0.0

    def test_target_mismatch_is_exposed_and_not_silently_dropped(self):
        """Если политика выбрала не sim_target, это отдельная метрика строки эпизода."""
        from playground import arena
        payload = arena.load_arena("five_surround")
        other = "M2"

        def turn(state):
            actions = [Action("target", {"id": other}),
                       Action("use", {"itemId": state.context_for(state.hero_id).weapons[0].id})]
            return state.apply_actor_seq(state.hero_id, actions, reactions=True), 0.0, \
                {"actions": actions}

        met = bp._run_episode_custom(
            payload, {"group_id": "mismatch", "family": "dev"}, turn,
            rounds_max=2, env_seed=7)
        assert met["sim_target"] != other
        assert met["path_target"] == other
        assert met["target_mismatch_turns"] >= 1
        assert met["target_mismatch"] > 0
        assert "optimal_cost" in met and "optimal_reachable" in met

    def test_path_optimality_counts_mismatched_episode_with_aligned_reference(
            self):
        """Mismatch не исключается из path_optimality: эталон уже согласован с целью агента."""
        from arent import bench_s6_route as bb
        rows = [
            {"scene": "m", "mode": bb.MODE_GUIDED, "goal_reach": 1,
             "route_validity": 1.0, "first_reach_efficiency": 1.0,
             "stuck_rate": 0.1, "target_mismatch": 1.0,
             "optimal_cost": 4.0, "optimal_reachable": 1},
            {"scene": "m", "mode": bb.MODE_BASELINE, "goal_reach": 0,
             "route_validity": 1.0, "first_reach_efficiency": 0.0,
             "stuck_rate": 0.5, "target_mismatch": 0.0,
             "optimal_cost": 4.0, "optimal_reachable": 1},
        ]
        summary = bb.summarize(rows, ci_resamples=100)
        g = summary[bb.MODE_GUIDED]
        assert g["path_optimality_n"] == 1
        assert g["path_optimality"] == 1.0
        assert g["target_mismatch_rate"] == 1.0


class TestBenchOscillationDetection:
    def test_stand_is_not_return_to_visited_cell(self):
        """A→A→A — standing, не oscillation; A→B→A — настоящая осцилляция."""
        assert bp.is_oscillation((1, 1), (1, 1), [(1, 1)], 0.0) is False
        assert bp.is_oscillation((1, 2), (1, 1), [(1, 1), (1, 2)], 1.0) is True
        assert bp.is_oscillation((1, 2), (1, 2), [(1, 1), (1, 2)], 0.0) is False
        assert bp.is_oscillation((1, 3), (1, 2), [(1, 1), (1, 2), (1, 3)], 1.0) is True

    def test_episode_with_only_standing_has_zero_oscillation(self):
        """3 standing-хода → stuck 2/3 по §10.1, но oscillation_rate=0."""
        payload, _state, _target, _weapon = _adjacent_use_state()

        def turn(state):
            actions = [Action("target", {"id": state._target_id})]
            return state.apply_actor_seq(state.hero_id, actions, reactions=True), 0.0, \
                {"actions": actions}

        met = bp._run_episode_custom(
            payload, {"group_id": "stand", "family": "dev"}, turn,
            rounds_max=3, env_seed=7)
        assert met["total_steps"] == 3
        assert met["standing_rate"] == 1.0
        assert met["stuck_turns"] == 2
        assert met["stuck_rate"] == 0.6667
        assert met["oscillation_rate"] == 0.0
        assert met["oscillation_episodes"] == 0
