# tests/test_arent_bench_pathskill.py — контрольные для Этапа 4 бенч-харнесса.
#
# Проверяют: детерминизм эпизодов, корректность смены сторон, три режима запуска,
# вычисление метрик §10.1, bootstrap CI, обработку unreachable сцен.
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arent import backend, paths
from arent.bench_pathskill import (
    MetricTracker,
    _flip_dispositions,
    _make_episode_payloads,
    run_episodes,
    summarize_episodes,
    gate_verdict,
)
from arent.scenario_route import generate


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


class TestMetricTracker:
    def test_initial_state_is_zero(self):
        tr = MetricTracker()
        assert tr.steps == 0
        assert tr.oa_taken == 0
        assert tr.threat_time == 0
        assert tr.route_recalls == 0
        assert tr.stuck_count == 0

    def test_records_single_step(self):
        tr = MetricTracker()
        tr.record(hero_cell=(5, 5), enemy_alive=True, goal_achievable=True)
        assert tr.steps == 1
        assert tr.goal_alive_steps == 1
        assert tr.oa_taken == 0

    def test_records_oa(self):
        tr = MetricTracker()
        tr.record(hero_cell=(0, 0), enemy_alive=True, goal_achievable=True, oa_count=3)
        assert tr.oa_taken == 3
        assert tr.steps == 1

    def test_goal_reached_flag(self):
        tr = MetricTracker()
        tr.mark_goal_reached()
        assert tr.goal_reached is True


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

    def test_teacher_mode_has_route_recalc_rate_near_one(self):
        """teacher режим пересчитывает маршрут на каждом ходу."""
        scenes = generate(2, seed=42)
        rows = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        for row in rows:
            if row["mode"] == "teacher":
                assert row.get("route_recalc_rate", 0) >= 0.9

    def test_unreachable_does_not_crash(self):
        """unreachable сцена не должна вызывать исключений."""
        scenes = generate(7, seed=0)  # включает unreachable при variant=0
        rows = run_episodes(scenes, checkpoint=None, modes=("teacher",), episodes_per_scene=1,
                            rounds_max=2, swap_sides=False)
        for row in rows:
            assert isinstance(row.get("goal_reached"), int)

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
             "goal_reached": True, "route_validity": 1.0, "stuck_rate": 0.0},
            {"mode": "baseline", "scene": "ho_route_corridor_long_00",
             "goal_reached": False, "route_validity": 1.0, "stuck_rate": 0.3},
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
                         "goal_reached": True, "path_optimality": 0.95 + 0.01 * i,
                         "stuck_rate": 0.05, "oa_taken": 0.0, "route_validity": 1.0})
            rows.append({"mode": "baseline", "scene": f"ho_r_{i}",
                         "goal_reached": True, "path_optimality": 0.90 + 0.01 * i,
                         "stuck_rate": 0.15, "oa_taken": 0.5, "route_validity": 1.0})
            rows.append({"mode": "planner_assisted", "scene": f"ho_r_{i}",
                         "goal_reached": True, "path_optimality": 0.93 + 0.01 * i,
                         "stuck_rate": 0.08, "oa_taken": 0.2, "route_validity": 1.0})
        summary = summarize_episodes(rows, ci_resamples=200)
        assert "teacher" in summary
        assert "ci_assisted_vs_baseline" in summary
        ci = summary["ci_assisted_vs_baseline"]
        assert "path_optimality" in ci
        assert ci["path_optimality"]["n"] == 40


class TestGateVerdict:
    def test_pass_when_all_conditions_met(self):
        """Все DoD-условия выполнены -> gate=pass."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.90, "stuck_rate": 0.1})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.96, "stuck_rate": 0.05})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "pass"

    def test_fail_when_teacher_goal_reach_not_100(self):
        """teacher не достиг цели хотя бы в одной сцене -> gate=fail."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reached": i < 39,  # одна сбойная
                         "route_validity": 1.0, "path_optimality": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.90, "stuck_rate": 0.1})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.96, "stuck_rate": 0.05})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "fail"
        assert len(verdict.get("issues", [])) > 0

    def test_fail_when_assisted_worse_stuck_than_baseline(self):
        """planner_assisted хуже baseline по stuck_rate -> fail."""
        rows = []
        for i in range(40):
            rows.append({"mode": "teacher", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.98, "stuck_rate": 0.0})
            rows.append({"mode": "baseline", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.90, "stuck_rate": 0.02})
            rows.append({"mode": "planner_assisted", "scene": f"s{i}",
                         "goal_reached": True, "route_validity": 1.0,
                         "path_optimality": 0.92, "stuck_rate": 0.15})
        summary = summarize_episodes(rows)
        verdict = gate_verdict(summary, min_episodes=30)
        assert verdict["gate"] == "fail"
