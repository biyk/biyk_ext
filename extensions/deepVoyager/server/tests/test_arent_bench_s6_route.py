# tests/test_arent_bench_s6_route.py — контракт гейта этапа 7 (schema 6, holdout ho_route_*).
#
#   * guided-ход вызывает PathModule (used_pathmodule=1) и возвращает легальный набор действий;
#   * baseline-ход идёт по obs0 без маршрута (used_pathmodule=0, route_status="no_route");
#   * summarize() считает метрики контракта §10.1 и парный CI guided − baseline;
#   * gate_verdict() валит гейт при route_validity < 0.99 / path_opt < 0.95 и при отсутствии
#     роста goal_reach / падения stuck_rate относительно baseline.
from arent import backend, bench_s6_route as bb, net, spec6
from arent.scenario_route import generate
from planner.context import BattleContext
from planner.sim import Simulation
from playground import arena


def _state():
    name, raw, params = generate(7, seed=7)[0]
    payload = arena.build_payload(raw, name)
    return Simulation.of(BattleContext.from_payload(payload), env_seed=7), params


def _model():
    return backend.build(net.Config(schema=6, hidden=8, head=6, seed=3), kind="pure")


def test_guided_turn_uses_pathmodule_and_returns_actions():
    state, _params = _state()
    new_state, value, info = bb.hero_turn_guided(state, _model())
    assert info["used_pathmodule"] == 1, "guided обязан строить маршрут"
    assert info["used_routeteacher"] == 0
    assert info["route_status"], "статус маршрута должен быть заполнен"
    assert isinstance(value, float)
    assert new_state.hero.cell is not None


def test_baseline_turn_has_no_route():
    state, _params = _state()
    _new_state, _value, info = bb.hero_turn_baseline(state, _model())
    assert info["used_pathmodule"] == 0
    assert info["route_status"] == "no_route"


def test_actions_are_action_objects():
    """play.act отдаёт dict'ы — ход обязан вернуть объекты Action для симулятора."""
    from planner.action import Action, DIRECTIONS
    state, _params = _state()
    _ns, _v, info = bb.hero_turn_guided(state, _model())
    for action in info["actions"]:
        assert isinstance(action, Action)
        if action.action == "move":
            assert action.conf["direction"] in DIRECTIONS


def _row(scene, mode, reach, valid, eff, stuck, optimal_cost=10.0, optimal_reachable=1):
    return {"scene": scene, "mode": mode, "goal_reach": reach, "target_defeated": 0,
            "win": 0, "route_validity": valid, "first_reach_efficiency": eff,
            "stuck_rate": stuck, "oscillation_rate": 0.0, "oa_taken": 0.0,
            "used_pathmodule_rate": 1.0 if mode == bb.MODE_GUIDED else 0.0,
            "used_routeteacher_rate": 0.0, "total_travel_distance": 3.0,
            "optimal_cost": optimal_cost, "optimal_reachable": optimal_reachable}


def test_summarize_counts_rates_and_pairs_ci():
    rows = [
        _row("ho_route_a", bb.MODE_GUIDED, 1, 1.0, 1.0, 0.0),
        _row("ho_route_a", bb.MODE_BASELINE, 0, 1.0, 0.0, 0.5),
        _row("ho_route_b", bb.MODE_GUIDED, 1, 1.0, 0.9, 0.1),
        _row("ho_route_b", bb.MODE_BASELINE, 0, 1.0, 0.0, 0.4),
    ]
    summary = bb.summarize(rows, ci_resamples=200)
    g = summary[bb.MODE_GUIDED]
    assert g["n"] == 2
    assert g["goal_reach_rate"] == 1.0
    assert summary[bb.MODE_BASELINE]["goal_reach_rate"] == 0.0
    assert summary["paired_scenes"] == 2
    ci = summary["ci_guided_vs_baseline"]["stuck_rate"]
    assert ci["mean"] < 0, "guided застревает реже baseline (stuck падает)"


def test_gate_passes_on_strong_guided_rows():
    rows = []
    for i in range(3):
        scene = f"ho_route_{i}"
        rows.append(_row(scene, bb.MODE_GUIDED, 1, 1.0, 0.99, 0.0))
        rows.append(_row(scene, bb.MODE_BASELINE, 0, 1.0, 0.0, 0.6))
    verdict = bb.gate_verdict(bb.summarize(rows, ci_resamples=100), min_episodes=3)
    assert verdict["gate"] == "pass", verdict.get("issues")


def test_gate_fails_on_low_validity_and_missing_growth():
    rows = []
    for i in range(3):
        scene = f"ho_route_{i}"
        # guided не лучше baseline по goal_reach и нарушает маршрут
        rows.append(_row(scene, bb.MODE_GUIDED, 0, 0.90, 0.90, 0.6))
        rows.append(_row(scene, bb.MODE_BASELINE, 0, 1.0, 0.0, 0.6))
    verdict = bb.gate_verdict(bb.summarize(rows, ci_resamples=100), min_episodes=3)
    assert verdict["gate"] == "fail"
    joined = " | ".join(verdict["issues"])
    assert "route_validity" in joined
    assert "goal_reach_rate" in joined
    assert "stuck_rate" in joined


def test_gate_fails_when_pathmodule_is_never_used():
    """Если режим не строит маршрут, это не guided — гейт обязан это заметить."""
    rows = []
    for i in range(3):
        scene = f"ho_route_{i}"
        guided = _row(scene, bb.MODE_GUIDED, 1, 1.0, 0.99, 0.0)
        guided["used_pathmodule_rate"] = 0.0
        rows.append(guided)
        rows.append(_row(scene, bb.MODE_BASELINE, 0, 1.0, 0.0, 0.6))
    verdict = bb.gate_verdict(bb.summarize(rows, ci_resamples=100), min_episodes=3)
    assert verdict["gate"] == "fail"
    assert any("PathModule" in issue for issue in verdict["issues"])


def test_thresholds_are_fixed():
    """Пороги §9 не двигаются ради зелёного результата."""
    assert bb.GATE_ROUTE_VALIDITY == 0.99
    assert bb.GATE_PATH_OPTIMALITY == 0.95


def test_path_optimality_skips_scenes_without_reference():
    """`optimal_reachable=0` = эталона нет (геометрия не нашла путь до клетки удара).

    Такие эпизоды не должны ни попадать в знаменатель path_optimality, ни притворяться
    «достигнутыми»: метрика качества маршрута определена только там, где путь существует.
    """
    rows = [
        _row("ho_route_ok", bb.MODE_GUIDED, 1, 1.0, 1.0, 0.0, optimal_cost=9.0),
        _row("ho_route_nopath", bb.MODE_GUIDED, 0, 1.0, 0.0, 0.0,
             optimal_cost=0.0, optimal_reachable=0),
    ]
    g = bb.summarize(rows, ci_resamples=100)[bb.MODE_GUIDED]
    assert g["path_optimality_n"] == 1
    assert g["path_optimality"] == 1.0, "сцена без эталона не тянет метрику вниз"
    assert g["no_reference_rate"] == 0.5, "доля сцен без эталона видна в отчёте"
    assert g["goal_reach_rate"] == 0.5, "goal_reach считается по всем эпизодам, как раньше"
    assert g["first_reach_efficiency"] == 0.5, "старая метрика остаётся для сравнения"


def test_path_optimality_keeps_zero_cost_scene_with_reference():
    """Старт уже в клетке удара: `optimal_cost=0`, но эталон известен → в знаменателе."""
    rows = [
        _row("ho_route_start_in_reach", bb.MODE_GUIDED, 1, 1.0, 1.0, 0.0,
             optimal_cost=0.0, optimal_reachable=1),
        _row("ho_route_nopath", bb.MODE_GUIDED, 0, 1.0, 0.0, 0.0,
             optimal_cost=0.0, optimal_reachable=0),
    ]
    g = bb.summarize(rows, ci_resamples=100)[bb.MODE_GUIDED]
    assert g["path_optimality_n"] == 1
    assert g["path_optimality"] == 1.0
    assert g["no_reference_rate"] == 0.5


def test_path_optimality_counts_unreached_scene_with_known_reference():
    """Если путь был, а политика не дошла — это честный ноль, а не пропуск из метрики."""
    rows = [
        _row("ho_route_a", bb.MODE_GUIDED, 1, 1.0, 1.0, 0.0, optimal_cost=8.0),
        _row("ho_route_b", bb.MODE_GUIDED, 0, 1.0, 0.0, 0.3, optimal_cost=12.0),
    ]
    g = bb.summarize(rows, ci_resamples=100)[bb.MODE_GUIDED]
    assert g["path_optimality_n"] == 2
    assert g["path_optimality"] == 0.5


def test_gate_compares_path_optimality_not_the_zero_padded_mean():
    """Гейт смотрит на path_optimality: сцены без эталона не валят его через ноль."""
    rows = []
    for i in range(4):
        scene = f"ho_route_{i}"
        rows.append(_row(scene, bb.MODE_GUIDED, 1, 1.0, 1.0, 0.0, optimal_cost=10.0))
        rows.append(_row(scene, bb.MODE_BASELINE, 0, 1.0, 0.0, 0.6, optimal_cost=10.0))
    for i in range(4, 7):
        scene = f"ho_route_{i}"
        rows.append(_row(scene, bb.MODE_GUIDED, 0, 1.0, 0.0, 0.0,
                         optimal_cost=0.0, optimal_reachable=0))
        rows.append(_row(scene, bb.MODE_BASELINE, 0, 1.0, 0.0, 0.0,
                         optimal_cost=0.0, optimal_reachable=0))
    summary = bb.summarize(rows, ci_resamples=100)
    assert summary[bb.MODE_GUIDED]["first_reach_efficiency"] < bb.GATE_PATH_OPTIMALITY
    verdict = bb.gate_verdict(summary, min_episodes=3)
    assert verdict["gate"] == "pass", verdict.get("issues")


def test_make_scenes_skips_blocked_by_design():
    """Сцены `expect=route_blocked` (эталона нет) в holdout гейта не попадают."""
    scenes = bb.make_scenes(40, seed=7)
    assert len(scenes) == 20
    for name, _raw, params in scenes:
        assert params.get("expect") == "route_found", (name, params.get("expect"))


def test_make_scenes_covers_every_solvable_family():
    """20 сцен должны покрыть все семейства с путём, а не первые попавшиеся 7."""
    from arent.scenario_route import families
    scenes = bb.make_scenes(40, seed=7)
    got = {params.get("family") for _n, _r, params in scenes}
    solvable = set(families()) - {"unreachable"}
    assert solvable <= got, f"нет сцен семейств: {sorted(solvable - got)}"
    assert len({name for name, _r, _p in scenes}) == len(scenes), "имена сцен уникальны"



def test_schema6_dims_are_the_ones_the_bench_assumes():
    dims = net.dims_for(spec6.SCHEMA)
    assert dims["state"] == spec6.dims6()["state"]
    assert dims["grid_flat"] == spec6.GRID_FLAT == 9801
