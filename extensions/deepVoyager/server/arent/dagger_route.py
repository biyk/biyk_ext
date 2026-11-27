# arent/dagger_route.py — малая DAgger-итерация для маршрутного скилла (schema 5).
#
# Отличие от arent/dagger.py: тот гоняет PolyFightEnv и учителей battlecast/greedy.
# Здесь ученик — route_s5_v4 (state=502), эксперт — RouteTeacher: в каждом состоянии,
# куда ученик САМ пришёл, эксперт размечает ход (target/weapon + маршрут + манёвр).
# Разметка идёт через общий core dataset.sample_from_labeled_v5, поэтому пример бит-в-бит
# совместим с BC-датасетом (roundtrip проверяется там же: decode_v5 == actions).
#
# Геометрия. scenario_route.build детерминирован по (family, variant) и НЕ зависит от seed,
# поэтому «новый seed» сам по себе не даёт новых карт. Резерв [7..46] (BC) и [100,200]
# (holdout) содержит variant 0 всех семейств + corridor_long variant 1. DAgger берёт
# variant 1..2 из generate() и отбрасывает всё, чей геометрический отпечаток совпал с
# резервом, — так карты действительно не пересекаются, а не только имена.
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from arent import dataset, encode_v5, joint, observe, slots_v3, spec5
from arent.pathmodule import PathModule
from arent.routeteacher import RouteTeacher, reactions_of
from arent.scenario_route import generate as route_generate
from arent.teacher import Labeled
from planner.action import move_action, target_action, use_action
from planner.context import BattleContext
from planner.explore import best_strike
from planner.geometry import apply_moves, cell_distance
from planner.sim import Simulation

TRAIN_SEEDS: Tuple[int, ...] = tuple(range(7, 47))
HOLDOUT_SEEDS: Tuple[int, ...] = (100, 200)
RESERVED_SEEDS: Tuple[int, ...] = TRAIN_SEEDS + HOLDOUT_SEEDS
DEFAULT_SEED = 300
SCENES_PER_SEED = 8          # столько сцен на seed было и в BC, и в holdout


def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def geometry(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Геометрия сцены без имён/оружия: размеры, стены, клетки и стороны токенов."""
    scene = raw.get("scene") or {}
    walls = sorted(
        tuple(sorted(((w["points"]["A"]["x"], w["points"]["A"]["y"]),
                      (w["points"]["B"]["x"], w["points"]["B"]["y"]))))
        for w in (raw.get("walls") or []))
    tokens = sorted((str(t.get("id")), list(t.get("cell") or []),
                     int(t.get("disposition", 0))) for t in (raw.get("tokens") or []))
    return {"width": scene.get("width"), "height": scene.get("height"),
            "grid": scene.get("gridSize"), "walls": walls, "tokens": tokens}


def geometry_key(raw: Dict[str, Any]) -> str:
    return _sha1(geometry(raw))


@lru_cache(maxsize=1)
def _reserved_map_key() -> str:
    """Ключ кеша: seed-набор резерва (строкой, чтобы lru_cache видел хешируемый аргумент)."""
    return ",".join(str(s) for s in RESERVED_SEEDS)


@lru_cache(maxsize=4)
def _reserved_cached(seeds_key: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(отпечатки, имена) всех сцен резерва; кеш один на набор seed."""
    keys: List[str] = []
    names: List[str] = []
    for seed in (int(s) for s in seeds_key.split(",")):
        for name, raw, _params in route_generate(SCENES_PER_SEED, seed):
            keys.append(geometry_key(raw))
            names.append(f"{name}_s{seed}")
    return tuple(keys), tuple(names)


def reserved_geometry() -> Dict[str, List[str]]:
    """Отпечатки всех сцен резерва с их именами (seed в имени — для отчёта)."""
    keys, names = _reserved_cached(_reserved_map_key())
    out: Dict[str, List[str]] = {}
    for key, name in zip(keys, names):
        out.setdefault(key, []).append(name)
    return out


def reserved_keys_for(seed: int) -> List[str]:
    """Отпечатки сцен одного seed (для проверки независимости геометрии от seed)."""
    return [geometry_key(raw) for _name, raw, _params
            in route_generate(SCENES_PER_SEED, int(seed))]


def scene_provenance(seed: int, raw: Dict[str, Any],
                     params: Dict[str, Any]) -> Dict[str, Any]:
    """Происхождение сцены: семейство/вариант/seed + геометрический отпечаток."""
    return {"family": params.get("family"), "variant": int(params.get("variant", 0)),
            "seed": int(seed), "expect": params.get("expect"),
            "geometry_key": geometry_key(raw), "geometry": geometry(raw)}


def route_scenes(seed: int = DEFAULT_SEED, count: int = 21,
                 limit: int = 6) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """До `limit` route-сцен, чья геометрия не встречалась в резерве.

    count=21 даёт variant 0..2 по всем семействам; variant 0/1 в резерве, поэтому
    остаются новые variant 1 (кроме семейств с period 1/2) и corridor_long variant 2.
    """
    if int(seed) in RESERVED_SEEDS:
        raise ValueError(f"seed {seed} зарезервирован: train={TRAIN_SEEDS[0]}..{TRAIN_SEEDS[-1]}, "
                         f"holdout={HOLDOUT_SEEDS}")
    reserved = reserved_geometry()
    picked: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    seen: set = set()
    for _name, raw, params in route_generate(count, seed):
        key = geometry_key(raw)
        if key in reserved or key in seen:
            continue
        seen.add(key)
        name = f"dg_route_{params['family']}_{int(params['variant']):02d}_s{seed}"
        picked.append((name, raw, params))
        if len(picked) >= limit:
            break
    if not picked:
        raise RuntimeError("не найдено ни одной новой route-геометрии — проверьте резерв/шаблоны")
    return picked


def _is_ranged(ctx: BattleContext) -> bool:
    return any(bool(w.ranged) for w in ctx.weapons)


def _maneuver_item(ctx: BattleContext, kind: str) -> Optional[str]:
    for item in ctx.maneuver_items or []:
        if item.get("kind") == kind and item.get("id"):
            return str(item["id"])
    return None


def expert_label(state: Simulation) -> Optional[Labeled]:
    """Ход RouteTeacher в текущем состоянии: цель/оружие + движение/манёвр.

    Атака добавляется только из клетки, куда RouteTeacher реально пришёл (dest_cell),
    поэтому label всегда исполнимое намерение, а не «пожелание».
    """
    ctx = state.context_for(state.hero_id)
    enemies = [t for t in ctx.hostile_targets() if t.is_alive]
    if not enemies:
        return None
    primary = min(enemies, key=lambda e: (cell_distance(ctx.src_cell, ctx.cell_of(e)), e.id))
    mode = "ranged" if _is_ranged(ctx) else "melee"
    route = PathModule(ctx).route(primary.id, float(ctx.speed_steps), mode)
    decision = RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                     {"action": 1, "bonus": 1},
                                     reactions_of(ctx, state.units))
    moves = [move_action(d) for d in decision.dirs]
    if decision.maneuver != "none":
        item_id = _maneuver_item(ctx, decision.maneuver)
        actions = moves + ([use_action(item_id, decision.maneuver)] if item_id else [])
    else:
        strike = best_strike(ctx, decision.dest_cell, enemies)
        target = strike[0].id if strike else primary.id
        actions = [target_action(target)] + moves
        if strike:
            actions.append(use_action(strike[1].id))
    value = float(state.round_value(actions)) if actions else 0.0
    return Labeled(ctx=ctx, actions=actions, value=value, score=0.0, depth=1)


def learner_actions(state: Simulation, policy: Any) -> List[Any]:
    """Один ход ученика: тот же путь, что serving (observe -> encode_v5 -> joint.decode_v5)."""
    ctx = state.context_for(state.hero_id)
    obs = observe.observe(ctx)
    slots = slots_v3.build(ctx, obs)
    slots.maneuvers = list(ctx.maneuver_items)      # как dataset.sample_from_labeled_v5
    sample = encode_v5.observation(ctx, obs, slots)
    dec = joint.decode_v5(policy, sample, slots, ctx, schema=spec5.SCHEMA)
    return list(slots_v3.decode_v5(slots, dec["label"]))


def _target_of(actions: Sequence[Any]) -> Optional[str]:
    return next((a.conf.get("id") for a in actions if a.action == "target"), None)


def _dest_of(actions: Sequence[Any], src: Tuple[int, int]) -> Tuple[int, int]:
    return apply_moves(src, [a.conf["direction"] for a in actions if a.action == "move"])


def _env_seed(name: str) -> int:
    return int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16)


def _start_hero_turn(state: Simulation) -> Simulation:
    """Начало хода героя: экономика героя и реакции врагов полны (5e).

    Без этого `action` героя остаётся 0 после первого USE и все следующие раунды
    политика не может атаковать — траектория перестаёт быть честной.
    """
    state = state.reset_actor_turn(state.hero_id)
    units = {uid: (replace(u, reaction=1)
                   if u.is_alive and u.hostile_to_hero else u)
             for uid, u in state.units.items()}
    return state._clone(units)


def collect(policy: Any, scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
            rounds_max: int = 6, seed: int = DEFAULT_SEED,
            max_samples: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Прокатить ученика по сценам и разметить посещённые им состояния экспертом."""
    from playground import arena

    samples: List[Dict[str, Any]] = []
    seen: set = set()
    reserved = reserved_geometry()
    stats: Dict[str, Any] = {
        "dagger": True, "learner": getattr(policy, "name", "policy"),
        "teacher": "routeteacher", "seed": int(seed), "rounds_max": rounds_max,
        "sources": len(scenes), "visited": 0, "kept": 0, "skip": {}, "scenes": [],
        "sample_state": "schema5/state502",
        "agreement": {"steps": 0, "match": 0, "rate": None,
                      "target_matches": 0, "dest_gap_sum": 0.0, "dest_gap_n": 0,
                      "mean_dest_gap": None},
        "geometry_guard": {"reserved_seeds": list(RESERVED_SEEDS),
                           "reserved_fingerprints": len(reserved),
                           "reserved_scenes": sum(len(v) for v in reserved.values()),
                           "reserved_map": {k: sorted(set(v))
                                            for k, v in sorted(reserved.items())}},
    }
    for name, raw, params in scenes:
        payload = arena.build_payload(raw, name)
        state = Simulation.of(BattleContext.from_payload(payload), env_seed=_env_seed(name))
        scene_rows = {"scene": name, **scene_provenance(seed, raw, params),
                      "visited": 0, "kept": 0, "trace": [],
                      "terminate": "rounds_limit"}
        for _round in range(int(rounds_max)):
            state = _start_hero_turn(state)
            if not state.hero.is_alive:
                scene_rows["terminate"] = "hero_dead"
                break
            ctx = state.context_for(state.hero_id)
            if not any(t.is_alive for t in ctx.hostile_targets()):
                scene_rows["terminate"] = "no_enemies"
                break
            stats["visited"] += 1
            scene_rows["visited"] += 1
            cell_before = state.hero.cell
            labeled = expert_label(state)
            if labeled is None:
                stats["skip"]["no_expert_label"] = stats["skip"].get("no_expert_label", 0) + 1
                scene_rows["terminate"] = "no_expert_label"
                break
            try:
                actions = learner_actions(state, policy)
                learner_error = None
            except Exception as exc:                     # политика не смогла — сцена стоп
                actions, learner_error = None, f"learner_error:{type(exc).__name__}"
                stats["skip"][learner_error] = stats["skip"].get(learner_error, 0) + 1
                scene_rows["terminate"] = "learner_error"
            agree = (actions is not None and
                     [a.to_dict() for a in actions] == [a.to_dict() for a in labeled.actions])
            stats["agreement"]["steps"] += 1
            stats["agreement"]["match"] += int(agree)
            expert_dest = _dest_of(labeled.actions, cell_before)
            step = {"round": _round, "cell": list(cell_before),
                    "expert_actions": len(labeled.actions),
                    "expert_dest": list(expert_dest),
                    "learner_actions": None if actions is None else len(actions),
                    "dest_gap": None, "target_match": False,
                    "agree": agree, "learner_error": learner_error}
            if actions is not None:
                learner_dest = _dest_of(actions, cell_before)
                step["learner_dest"] = list(learner_dest)
                step["dest_gap"] = round(cell_distance(expert_dest, learner_dest), 2)
                step["target_match"] = _target_of(actions) == _target_of(labeled.actions)
                stats["agreement"]["target_matches"] += int(step["target_match"])
                stats["agreement"]["dest_gap_sum"] += step["dest_gap"]
                stats["agreement"]["dest_gap_n"] += 1
            meta = {"dagger": True, "learner": stats["learner"], "teacher": "routeteacher",
                    "scene": name, "family": params.get("family"),
                    "variant": params.get("variant"), "seed": int(seed),
                    "geometry_key": scene_rows["geometry_key"]}
            sample, reason = dataset.sample_from_labeled_v5(
                name, labeled, meta, state.initiative_order, resources=state.units)
            if sample is None:
                stats["skip"][reason] = stats["skip"].get(reason, 0) + 1
            else:
                key = dataset.state_key(sample)
                if key in seen:
                    stats["skip"]["duplicate_state"] = stats["skip"].get("duplicate_state", 0) + 1
                else:
                    seen.add(key)
                    samples.append(sample)
                    stats["kept"] += 1
                    scene_rows["kept"] += 1
            if max_samples is not None and len(samples) >= max_samples:
                scene_rows["terminate"] = "max_samples"
                break
            if actions is None:
                break
            state = state.apply_actor_seq(state.hero_id, actions, reactions=True)
            state, _penalty = state.foes_act()
            step["cell_after"] = list(state.hero.cell)
            scene_rows["trace"].append(step)
        stats["scenes"].append(scene_rows)
        if max_samples is not None and len(samples) >= max_samples:
            break
    stats["kept_per_visited"] = round(stats["kept"] / stats["visited"], 4) if stats["visited"] else 0.0
    steps = stats["agreement"]["steps"]
    stats["agreement"]["rate"] = round(stats["agreement"]["match"] / steps, 4) if steps else None
    gaps = stats["agreement"]["dest_gap_n"]
    stats["agreement"]["mean_dest_gap"] = (round(stats["agreement"]["dest_gap_sum"] / gaps, 4)
                                           if gaps else None)
    stats["agreement"].pop("dest_gap_sum", None)
    stats["agreement"].pop("dest_gap_n", None)
    return samples, stats


def save_dagger(samples: List[Dict[str, Any]], stats: Dict[str, Any],
                name: str) -> str:
    """Датасет DAgger + сайдкар происхождения (dataset.save пишет .meta.json)."""
    return dataset.save(samples, name, stats)


def merge_with_bc(bc_samples: Iterable[Dict[str, Any]],
                  dagger_samples: Iterable[Dict[str, Any]]
                  ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """BC + DAgger без повторной разметки: дедуп по dataset.state_key, DAgger приоритетнее."""
    dagger_list = list(dagger_samples)
    bc_list = list(bc_samples)
    merged: List[Dict[str, Any]] = []
    seen: set = set()
    for sample in dagger_list + bc_list:
        key = dataset.state_key(sample)
        if key in seen:
            continue
        seen.add(key)
        merged.append(sample)
    bc_keys = {dataset.state_key(s) for s in bc_list}
    dagger_keys = {dataset.state_key(s) for s in dagger_list}
    return merged, {"bc": len(bc_list), "bc_unique": len(bc_keys),
                    "dagger": len(dagger_list), "dagger_unique": len(dagger_keys),
                    "overlap": len(bc_keys & dagger_keys), "merged": len(merged)}
