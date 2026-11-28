# arent/bench_s6_route.py — Этап 7: честный гейт СХЕМЫ 6 на замороженном holdout.
#
# Что проверяем (§9 плана, гейт этапа 7):
#   route_validity ≥ 0.99, path_optimality (first_reach_efficiency) ≥ 0.95,
#   goal_reach_rate растёт vs baseline, stuck_rate падает vs baseline.
#
# Сцены — ТОЛЬКО `ho_route_*` (scenario_route.generate, §10.2): в обучение они не попадают
# никогда (dataset.INDEPENDENT_PREFIXES + is_independent), поэтому оценка честная.
#
# Режимы:
#   s6_guided   — штатный двухпроходный инференс §7: obs0 выбирает combo (цель×оружие),
#                 PathModule строит маршрут, obs1 (с route-каналом) декодирует plan/maneuver.
#   s6_baseline — ТЕ ЖЕ веса, но декод по obs0 (route-канал обнулён, маршрута нет):
#                 изолирует вклад маршрута, а не другой модели.
#   s5_baseline — предыдущая схема 5 (опционально, --checkpoint5): преемственность с этапом 4.
#   teacher     — только PathModule+RouteTeacher, модель не участвует (эталон навигации).
#
# Метрики и цикл эпизода переиспользуются из bench_pathskill (одна проверка цели/легальности
# на все режимы). Отчёт: runs/s6_route_gate/report.json + report.md.
#
# Знаменатель path_optimality: только эпизоды с известным эталоном (`optimal_cost > 0`).
# Сцена без пути по геометрии (или `expect=route_blocked`) эталона не имеет, и её ноль
# занижал бы метрику при любой политике, включая teacher; такие сцены в make_scenes
# не попадают вовсе, а на всякий случай ещё и исключаются из среднего.
import json
import os
from random import Random
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from arent import backend, bench_pathskill as bp, encode_v6, joint as joint_mod, \
    net, observe, paths, play, slots_v3, spec6
from arent.paired import align, bootstrap_ci, diff_series
from arent.scenario_route import generate
from planner.action import Action

RUN_NAME = "s6_route_gate"

MODE_GUIDED = "s6_guided"
MODE_BASELINE = "s6_baseline"
MODE_S5 = "s5_baseline"
MODE_TEACHER = "teacher"

# Пороги гейта §9 — фиксированы, не двигаются ради PASS.
GATE_ROUTE_VALIDITY = 0.99
GATE_PATH_OPTIMALITY = 0.95

CI_METRICS = ("goal_reach", "first_reach_efficiency", "stuck_rate", "standing_rate",
              "standing_in_strike_rate", "route_validity", "oa_taken",
              "oscillation_rate", "target_mismatch")


# ────────────────────────────────────────────────────────────────────────────────
# Ходы героя
# ────────────────────────────────────────────────────────────────────────────────

def _actions(raw: List[Dict[str, Any]]) -> List[Action]:
    """Действия из ответа play.act обратно в объекты Action (для симулятора)."""
    return [Action(str(a.get("action")), dict(a.get("conf") or {})) for a in (raw or [])]


def _slots(state) -> Tuple[Any, Dict[str, Any], Any]:
    """ctx/obs/слоты для текущего состояния симулятора (манёвры — как в serving)."""
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    slots.maneuvers = list(ctx.maneuver_items)
    return ctx, obs, slots


def _step(state, actions: List[Action], info: Dict[str, Any]):
    """Применить ход героя и досчитать общие для режимов поля info."""
    new_state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
    info["actions"] = list(actions)
    info["oa_count"] = bp._count_oa(state, new_state, state.hero_id)
    return new_state, state.round_value(list(actions)), info


def _nearest_enemy_id(ctx) -> Optional[str]:
    """Ближайший живой враг — только для диагностики, не как замена intent."""
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return None
    return min(enemies,
               key=lambda t: (bp.cell_distance(ctx.cell_of(t), ctx.src_cell),
                              str(t.id))).id


def hero_turn_guided(state, model):
    """Штатный ход схемы 6: obs0 -> combo -> PathModule -> obs1 -> plan/maneuver."""
    if model is None:
        return bp._hero_turn_teacher(state)
    ctx, obs, slots = _slots(state)
    # Зовём тот же serving-путь, что и play.act, но на ctx/obs симулятора:
    # play.act пересобрал бы BattleContext из payload, а у Simulation._raw()
    # нет обёртки {src, data}. payload нужен только ради слотов манёвров.
    res = play._act_v6(model, {"maneuvers": list(ctx.maneuver_items)}, ctx, obs)
    route = res.get("route") or {}
    intent = dict(res.get("intent") or {})
    pinned = bool(route.get("pinned_combo"))
    intent_target = intent.get("target") or route.get("target")
    route_target = route.get("target")
    mode = intent.get("mode") or route.get("mode")
    nearest = _nearest_enemy_id(ctx)
    info = {
        "used_pathmodule": 1 if route else 0,
        "used_routeteacher": 0,
        "route_status": str(route.get("status") or "no_route"),
        "pinned_combo": pinned,
        "phase": res.get("phase"),
        "intent": intent,
        "intent_target": intent_target,
        "route_target": route_target,
        "intent_route_mismatch": int(bool(intent_target and route_target
                                          and intent_target != route_target)),
    }
    actions = _actions(res.get("actions"))
    if not actions:
        declared = intent_target or route_target
        if declared:
            actions = bp._fallback_actions(ctx, state, target_id=declared, mode=mode)
            fallback_target = declared
            target_source = "declared_intent"
        else:
            # Стратегической цели действительно нет: ближайший враг допустим,
            # но это явно помечается как fallback, а не как ход модели.
            actions = bp._fallback_actions(ctx, state, mode=mode)
            fallback_target = nearest
            target_source = "nearest_enemy"

        reasons = ["decode_empty"]
        if not pinned:
            reasons.append("no_legal_combo" if intent.get("fallback")
                           else "combo_pin_reset")
        if not declared:
            reasons.append("no_declared_intent")
        info.update({
            "fallback": 1,
            "fallback_mode": mode,
            "fallback_target": fallback_target,
            "fallback_target_source": target_source,
            "fallback_target_mismatch": int(bool(declared)
                                            and fallback_target != declared),
            "fallback_reason": "|".join(reasons),
            "no_pinned_combo": int(not pinned),
            "strategy_fallback": int(bool(intent.get("fallback"))),
            "nearest_enemy": nearest,
        })
    return _step(state, actions, info)


def hero_turn_baseline(state, model):
    """Те же веса без маршрута: декод по obs0 (route-канал обнулён)."""
    if model is None:
        return bp._hero_turn_teacher(state)
    ctx, obs, slots = _slots(state)
    sample = encode_v6.make_obs0(ctx, obs, slots)
    sample["legal"] = joint_mod.legal_mask_v5(
        slots, ctx, spec6.SCHEMA, action_available=encode_v6._has_action(obs))
    dec = joint_mod.decode_v5(model, sample, slots, ctx, schema=spec6.SCHEMA) or {}
    label = dec.get("label") or {}
    actions = slots_v3.decode_v5(slots, label) if label else []
    info = {"used_pathmodule": 0, "used_routeteacher": 0, "route_status": "no_route"}
    if not actions:
        actions = bp._fallback_actions(ctx, state)
        info["fallback"] = 1
    return _step(state, actions, info)


def _turn_for(mode: str, model, model5=None):
    """Режим -> функция хода героя (единственное место выбора стратегии)."""
    if mode == MODE_GUIDED:
        return lambda s: hero_turn_guided(s, model)
    if mode == MODE_BASELINE:
        return lambda s: hero_turn_baseline(s, model)
    if mode == MODE_S5:
        return lambda s: bp._hero_turn_baseline(s, model5)
    if mode == MODE_TEACHER:
        return lambda s: bp._hero_turn_teacher(s)
    raise ValueError(f"unknown mode={mode!r}")


# ────────────────────────────────────────────────────────────────────────────────
# Прогон и агрегация
# ────────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint: str):
    """Имя прогона или путь -> политика нужного бэкенда."""
    path = checkpoint if os.path.exists(checkpoint) \
        else paths.file_in(paths.run_dir(checkpoint), "model_best.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"чекпойнт не найден: {checkpoint}")
    return backend.load_policy(path, kind="auto"), path


def make_scenes(episodes: int = 40, seed: int = 7) -> List[Tuple[str, Dict, Dict]]:
    """`episodes//2` уникальных ho_route_* сцен (swap сторон даёт вторую половину).

    Сцены с `expect != "route_found"` (`unreachable`: пути нет по построению) в гейт
    не идут: у них нет эталона `optimal_cost`, поэтому метрика качества маршрута на них
    не определена — они валили бы её нулём при ЛЮБОЙ политике, включая teacher.
    Семейства перебираются по кругу, чтобы 20 сцен покрывали весь набор, а не 7 первых.
    """
    from arent.scenario_route import families as route_families

    unique = max(1, episodes // 2)
    fams = list(route_families())
    per_family = max(1, -(-unique // len(fams)) + 1)
    pool = generate(per_family * len(fams), seed=seed)

    buckets: Dict[str, List[Tuple[str, Dict, Dict]]] = {}
    for scene in pool:
        params = scene[2] or {}
        if params.get("expect") != "route_found":
            continue
        buckets.setdefault(params.get("family"), []).append(scene)

    picked: List[Tuple[str, Dict, Dict]] = []
    for round_i in range(per_family):
        for fam in fams:
            bucket = buckets.get(fam) or []
            if round_i >= len(bucket):
                continue
            picked.append(bucket[round_i])
            if len(picked) >= unique:
                return picked
    return picked


def run_bench(checkpoint: str, checkpoint5: Optional[str] = None,
              modes: Tuple[str, ...] = (MODE_GUIDED, MODE_BASELINE, MODE_TEACHER),
              episodes: int = 40, rounds_max: int = 10, seed: int = 7,
              log=None) -> List[Dict[str, Any]]:
    """Все сцены × все режимы; плоский список строк-отчётов (по строке на эпизод)."""
    say = log or print
    model, path = load_model(checkpoint)
    say(f"модель: {path}")
    model5 = None
    if MODE_S5 in modes:
        model5, path5 = load_model(checkpoint5 or "route_s5_v1")
        # старые чекпойнты схемы 5 обучены на state=501 (без pathMarked)
        model5.state_dim = bp._checkpoint_state_dim(path5)
        say(f"модель s5: {path5} (state={model5.state_dim})")

    scenes = make_scenes(episodes, seed)
    payloads = bp._make_episode_payloads(scenes, swap_sides=True)
    say(f"сцен: {len(scenes)}, эпизодов: {len(payloads)}, режимов: {len(modes)}")

    rng = Random(seed)
    rows: List[Dict[str, Any]] = []
    for name, payload, params in payloads:
        for mode in modes:
            met = bp._run_episode_custom(payload, params, _turn_for(mode, model, model5),
                                         mode=mode, rounds_max=rounds_max,
                                         env_seed=rng.randint(0, 2 ** 31))
            met["mode"] = mode
            met["scene"] = name           # уникально и для swapped-стороны
            rows.append(met)
            say(f"  {name:<34} {mode:<12} reach={met['goal_reach']} "
                f"eff={met['first_reach_efficiency']} valid={met['route_validity']} "
                f"stuck={met['stuck_rate']} oa={met['oa_taken']} status={met['route_status']}")
    return rows


def _has_reference(row: Dict[str, Any]) -> bool:
    """Известен ли эталон маршрута в эпизоде (`maze_cost` действительно нашёл путь).

    Флаг берём у трекера: `optimal_cost = 0` сам по себе двусмыслен — это и «старт уже
    в клетке удара» (эталон есть, эффективность 1.0), и «пути нет» (эталона нет вовсе).
    Отсутствие поля — старая строка отчёта: считаем эталон известным.
    """
    if "optimal_reachable" in row and row.get("optimal_reachable") is not None:
        return bool(row.get("optimal_reachable"))
    cost = row.get("optimal_cost")
    if cost is None:
        return True
    return float(cost) > 0.0


def summarize(rows: List[Dict[str, Any]], ci_resamples: int = 4000) -> Dict[str, Any]:
    """Средние по режимам + парный bootstrap CI (guided − baseline) по сценам.

    `path_optimality` (гейт §9) считается ТОЛЬКО по эпизодам с известным эталоном:
    ноль за недостижимую сцену — это не плохой маршрут, а отсутствие эталона.
    Не дошёл там, где эталон есть, — по-прежнему честный ноль.
    `first_reach_efficiency` остаётся средним по всем эпизодам (для сравнения).
    """
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    keys = ("route_validity", "first_reach_efficiency", "stuck_rate", "standing_rate",
            "standing_in_strike_rate", "oscillation_rate", "target_mismatch", "oa_taken",
            "used_pathmodule_rate", "used_routeteacher_rate",
            "total_travel_distance")
    # Числители и общий знаменатель трёх метрик standing/stuck (§10.1).
    count_keys = ("stuck_turns", "standing_turns", "standing_in_strike_turns",
                  "total_steps")
    summary: Dict[str, Any] = {}
    for mode, mrows in by_mode.items():
        n = len(mrows)
        out: Dict[str, Any] = {"n": n}
        for k in keys:
            vs = [float(r[k]) for r in mrows if r.get(k) is not None]
            out[k] = round(mean(vs), 4) if vs else 0.0
        for k in count_keys:
            out[k] = int(sum(int(r.get(k) or 0) for r in mrows))
        # Публичный ключ метрики согласования цели (в CI — `target_mismatch`).
        out["target_mismatch_rate"] = out["target_mismatch"]
        known = [r for r in mrows if _has_reference(r)]
        out["path_optimality_n"] = len(known)
        out["path_optimality"] = (round(mean(float(r["first_reach_efficiency"])
                                            for r in known), 4) if known else 0.0)
        out["no_reference_rate"] = round(1.0 - len(known) / max(1, n), 4)
        for k in ("goal_reach", "target_defeated", "win"):
            out[f"{k}_rate"] = round(sum(1 for r in mrows if r.get(k)) / max(1, n), 4)
        out["fallback_rate"] = round(sum(1 for r in mrows if r.get("fallback")) / max(1, n), 4)
        summary[mode] = out

    g = by_mode.get(MODE_GUIDED, [])
    b = by_mode.get(MODE_BASELINE, [])
    if g and b:
        paired = align(g, b, key="scene")
        summary["ci_guided_vs_baseline"] = {
            m: bootstrap_ci(diff_series(paired, m), resamples=ci_resamples, seed=7)
            for m in CI_METRICS}
        summary["paired_scenes"] = len(paired)
    return summary


def mark_holdout_used(summary: Dict[str, Any],
                      note: str = "original holdout opened once for diagnostic re-evaluation; "
                                  "results are not used for model tuning or gate thresholds") \
        -> Dict[str, Any]:
    """Пометить исходный holdout как использованный для диагностической оценки.

    Пороги и модель от этой оценки не меняются; пометка живёт только в отчёте.
    """
    summary["holdout"] = {
        "status": "used_for_diagnostic_evaluation",
        "note": note,
        "used_for_model_tuning": False,
        "thresholds_changed": False,
    }
    return summary


def gate_verdict(summary: Dict[str, Any], min_episodes: int = 30) -> Dict[str, Any]:
    """Гейт §9 по метрикам guided-режима и его разнице с baseline."""
    issues: List[str] = []
    g = summary.get(MODE_GUIDED, {})
    b = summary.get(MODE_BASELINE, {})
    if g.get("n", 0) < min_episodes:
        issues.append(f"guided n={g.get('n', 0)} < min_episodes={min_episodes}")
    if g.get("route_validity", 0.0) < GATE_ROUTE_VALIDITY:
        issues.append(f"route_validity={g.get('route_validity')} < {GATE_ROUTE_VALIDITY}")
    optimality = g.get("path_optimality")
    if optimality is None:                        # старый отчёт без поля
        optimality = g.get("first_reach_efficiency", 0.0)
    if optimality < GATE_PATH_OPTIMALITY:
        issues.append(f"path_optimality={optimality} < {GATE_PATH_OPTIMALITY} "
                      f"(эпизодов с эталоном: {g.get('path_optimality_n')})")
    if g.get("path_optimality_n", 0) <= 0:
        issues.append("нет ни одного эпизода с известным эталоном пути — "
                      "path_optimality не измерен")
    if b:
        if g.get("goal_reach_rate", 0.0) <= b.get("goal_reach_rate", 0.0):
            issues.append(f"goal_reach_rate {g.get('goal_reach_rate')} не вырос vs "
                          f"baseline {b.get('goal_reach_rate')}")
        if g.get("stuck_rate", 1.0) >= b.get("stuck_rate", 1.0):
            issues.append(f"stuck_rate {g.get('stuck_rate')} не упал vs "
                          f"baseline {b.get('stuck_rate')}")
    else:
        issues.append("нет baseline-режима: сравнение goal_reach/stuck невозможно")
    if g.get("used_pathmodule_rate", 0.0) <= 0.0:
        issues.append("guided не вызывает PathModule (rate=0) — режим не тот")
    if issues:
        return {"gate": "fail", "issues": issues}
    return {"gate": "pass", "checks_passed": 6}


def _markdown(summary: Dict[str, Any], verdict: Dict[str, Any], checkpoint: str) -> str:
    """Короткий отчёт в markdown — рядом с report.json."""
    lines = [
        "# Этап 7 — schema 6 route gate (holdout ho_route_*)",
        "",
        f"**checkpoint:** `{checkpoint}`",
        f"**episodes:** {summary.get(MODE_GUIDED, {}).get('n', 0)} (×2 стороны)",
        f"**gate:** `{verdict['gate']}`",
        "",
        "| режим | n | goal_reach | route_validity | path_opt | opt_n | eff_all | "
        "stuck | stand | osc | mismatch | oa | pm_rate | fallback |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in (MODE_TEACHER, MODE_GUIDED, MODE_BASELINE, MODE_S5):
        s = summary.get(mode)
        if not s:
            continue
        lines.append(
            f"| {mode} | {s['n']} | {s['goal_reach_rate']} | {s['route_validity']} "
            f"| {s['path_optimality']} | {s['path_optimality_n']} "
            f"| {s['first_reach_efficiency']} | {s['stuck_rate']} "
            f"| {s.get('standing_rate', s['stuck_rate'])} | {s['oscillation_rate']} "
            f"| {s.get('target_mismatch', 0.0)} | {s['oa_taken']} "
            f"| {s['used_pathmodule_rate']} | {s['fallback_rate']} |")
    ci = summary.get("ci_guided_vs_baseline", {})
    if ci:
        lines += ["", "## Bootstrap CI (guided − baseline)", ""]
        for metric, data in ci.items():
            if data.get("n"):
                lines.append(f"- `{metric}`: mean={data['mean']} "
                             f"CI=[{data['ci_lo']}, {data['ci_hi']}] n={data['n']} "
                             f"positive_share={data['positive_share']}")
    holdout = summary.get("holdout")
    if holdout:
        lines += [
            "", "## Holdout status", "",
            f"- status: `{holdout.get('status')}`",
            f"- note: {holdout.get('note')}",
            f"- used_for_model_tuning: `{holdout.get('used_for_model_tuning')}`",
            f"- thresholds_changed: `{holdout.get('thresholds_changed')}`",
        ]
    lines += ["", "## Verdict", ""]
    if verdict["gate"] == "pass":
        lines.append("PASS: пороги §9 выполнены, baseline обыгран по goal_reach и stuck.")
    else:
        lines.append("FAIL:")
        lines += [f"- {iss}" for iss in verdict.get("issues", [])]
    return "\n".join(lines) + "\n"


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Этап 7: schema 6 route gate на ho_route_*")
    ap.add_argument("--checkpoint", default="route_s6_10k",
                    help="имя прогона или путь к model_best.json схемы 6")
    ap.add_argument("--checkpoint5", default=None,
                    help="опционально: чекпойнт схемы 5 для режима s5_baseline")
    ap.add_argument("--episodes", type=int, default=40, help="эпизодов (с swap сторон)")
    ap.add_argument("--rounds-max", type=int, default=10, help="потолок раундов на бой")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    modes = (MODE_GUIDED, MODE_BASELINE, MODE_TEACHER)
    if args.checkpoint5:
        modes = modes + (MODE_S5,)
    rows = run_bench(args.checkpoint, args.checkpoint5, modes=modes,
                     episodes=args.episodes, rounds_max=args.rounds_max, seed=args.seed)
    summary = summarize(rows)
    summary = mark_holdout_used(summary)
    verdict = gate_verdict(summary)
    summary["verdict"] = verdict
    summary["experiment"] = "s6_route_gate"
    summary["checkpoint"] = args.checkpoint
    summary["seed"] = args.seed
    summary["rounds_max"] = args.rounds_max
    summary["rows"] = rows

    out_dir = paths.run_dir(RUN_NAME)
    out_path = args.out or os.path.join(out_dir, "report.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, sort_keys=True)
    with open(os.path.join(os.path.dirname(out_path), "report.md"), "w",
              encoding="utf-8") as f:
        f.write(_markdown(summary, verdict, args.checkpoint))
    print(f"\nreport written to {out_path}")
    print(f"Gate: {verdict['gate']}")
    for iss in verdict.get("issues", []):
        print(f"  - {iss}")


if __name__ == "__main__":
    main()
