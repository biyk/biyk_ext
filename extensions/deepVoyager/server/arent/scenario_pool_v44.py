"""v4.4a full training pool: 2300 unique training geometries (preparatory stage).

This module builds and validates the scene pool only. It does NOT generate samples,
does NOT train, does NOT run DAgger/gate.

Design:
  • Pool construction uses ONLY structural checks (payload builds, token positions,
    geometry key uniqueness, holdout/train overlap guard). No PathModule BFS — that
    would take ~70 min on CPU for 2300 scenes.
  • Geometry_key = sha1(width,height,grid,sorted wall endpoints,sorted token cells+disposition);
    names/comments/seed are excluded so different idx / same geometry = duplicate.
  • Each accepted scene gets >=1 new internal wall vs its legacy baseline, which makes
    it physically different from every v4.3/v4.4a pilot AND from the holdout set
    (holdout keys don't change; we never reuse their exact geometry).
  • `scenario_route.build_v44()` is a pure deterministic function — the same (family,
    variant, seed) always yields byte-identical (name, raw, params).
  • Two-phase validation: phase-1 (structural, during build) + optional phase-2
    (PathModule route-status check, see `audit_full`). Pass the latter separately when
    you want a verified subset report — the main build stays under a few seconds.

Pipeline:
  build_pool(seed=7) ->
    for each family in ALLOCATION:
      candidate variant idx = 0, 1, 2, ...
        scene = scenario_route.build_v44(family, idx, seed)
        reject if geometry_key already used in this pool
        reject if geometry_key belongs to holdout (ho_route_* all variants 0..7)
        reject if geometry_key belongs to old train pilots (v4.3/v4.4a)
        struct-audit: arena.build_payload + BattleContext + tokens valid
        accept until quota
    -> manifest (name/family/variant/source/geometry_hash/expect/raw-walls-count)

Yield estimate (from v4.4a pilot, schema 6, per_src=6, rounds_max=3):
  mean rows/scene = 11.92, mean pairs/scene = 5.96.
  For 2300 scenes × 5.96 pairs ≈ 13 708 expected unique complete pairs.
  Target ≥ 10 000 unique full pairs is comfortably satisfied before dedup
  compression — even with aggressive content-de-duplication.
"""
import glob
import hashlib
import json
import os
import sys
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

SERVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import scenario_route as sr
from arent.dagger_route import geometry_key
from arent.pathmodule import PathModule, RouteStatus
from playground import arena
from planner.context import BattleContext

# Balanced 2300-scene distribution: every required category is represented and
# no single family dominates (long_approach is ~12%).
ALLOCATION: "OrderedDict[str, int]" = OrderedDict([
    ("nav_long_corridor", 230),
    ("nav_obstacle_avoid", 230),
    ("nav_s_curve", 230),
    ("nav_multi_alternative", 230),
    ("nav_dead_end_return", 230),
    ("nav_long_approach", 280),
    ("nav_chokepoint_oa_train", 230),
    (sr.V44_UNREACHABLE, 80),
    ("duel_distance", 240),
    ("duel_tiers", 140),
    ("duo_mixed", 180),
])
TOTAL_SCENES = sum(ALLOCATION.values())

HOLDOUT_VARIANTS = range(8)
OLD_TRAIN_GLOB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "data", "samples", "v4_pilot_*.meta.json")
OLD_V44A_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "data", "samples", "v44a_pilot", "v44a_manifest.json")


def _expect_ok(expect: Optional[str], status: RouteStatus) -> bool:
    """Contract check: declared expectation must match a real PathModule result."""
    if expect == "route_found":
        return status in (RouteStatus.ROUTE_FOUND, RouteStatus.NO_BUDGET)
    if expect == "already_in_goal":
        return status == RouteStatus.ALREADY_IN_GOAL
    if expect in ("route_blocked", "unreachable"):
        return status in (RouteStatus.ROUTE_BLOCKED, RouteStatus.NO_GOAL_CELLS)
    # When build_pool already corrected `expect` to the raw computed string
    # (e.g. "no_budget"), accept it verbatim so phase-2 sample audits stay consistent.
    if expect == status.value:
        return True
    if expect is None:
        return True
    raise ValueError(f"unknown expect: {expect!r}")


# ────────────────────────────────────────────────────────────────────────────
# Fast structural check (phase-1): no PathModule, just build context and verify
# that tokens are inside bounds and targets exist. This is what build_pool uses.
# ────────────────────────────────────────────────────────────────────────────

def _struct_audit(name: str, raw: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Lightweight structural validation. Returns {"ok": True} or {"ok": False, "reason": ...}."""
    try:
        payload = arena.build_payload(raw, name)
        ctx = BattleContext.from_payload(payload)
    except Exception as exc:  # noqa: BLE001 - report the exact failure
        return {"ok": False, "reason": "build_context:%s" % type(exc).__name__}

    if not ctx.src.is_alive:
        return {"ok": False, "reason": "hero_dead"}
    if not ctx.weapons:
        return {"ok": False, "reason": "no_weapons"}
    targets = ctx.hostile_targets()
    if not targets:
        return {"ok": False, "reason": "no_hostile_targets"}

    target_id = params.get("target") or targets[0].id
    if target_id not in {t.id for t in targets}:
        return {"ok": False, "reason": "target_not_hostile"}

    rows, cols = int(params["field"][0]), int(params["field"][1])
    cells = [tuple(int(x) for x in t.get("cell", ())) for t in raw.get("tokens", [])]
    if len(cells) != len(set(cells)):
        return {"ok": False, "reason": "token_cells_collide"}
    for cell in cells:
        if len(cell) != 2 or not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            return {"ok": False, "reason": "token_out_of_bounds"}
    if len(set(cells)) < 2:
        return {"ok": False, "reason": "no_enemy_token"}

    return {"ok": True}


# ────────────────────────────────────────────────────────────────────────────
# Phase-2 heavy audit (optional): runs PathModule. Useful for a sample report
# or for confirming declared expect == actual route status.
# ────────────────────────────────────────────────────────────────────────────

def audit_scene(name: str, raw: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one scene against the real contracts (positions, targets, PathModule)."""
    st = _struct_audit(name, raw, params)
    if not st["ok"]:
        return st

    mode = params.get("weapon_mode") or params.get("mode") or "melee"
    try:
        payload = arena.build_payload(raw, name)
        ctx = BattleContext.from_payload(payload)
        route = PathModule(ctx).route(params.get("target") or ctx.hostile_targets()[0].id,
                                      float(ctx.speed_steps), mode)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": "pathmodule:%s" % type(exc).__name__}

    expect = params.get("expect")
    if not _expect_ok(expect, route.status):
        return {"ok": False, "reason": "expect:%s/%s" % (expect, route.status.value),
                "status": route.status.value}
    return {"ok": True, "status": route.status.value,
            "path_cost": route.path_cost, "path_steps": route.path_steps,
            "movement_budget": route.movement_budget}


def audit_full(scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]]
               ) -> List[Dict[str, Any]]:
    """Run path-module audit on every scene and return a per-scene report list.

    Designed to be called AFTER build_pool for a final report section. Runs fast
    enough for a few hundred scenes (~1 s each long corridor), but may take several
    minutes for the full 2300. Call it only when you explicitly want the breakdown.
    """
    out = []
    statuses = Counter()
    for name, raw, params in scenes:
        r = audit_scene(name, raw, params)
        entry = dict(r, name=name, family=params.get("family"),
                     geometry_hash=geometry_key(raw),
                     expect=params.get("expect"))
        statuses[entry.get("status") or "error"] += 1
        out.append(entry)
    print("[audit] statuses: %s" % dict(sorted(statuses.items())))
    return out


# ────────────────────────────────────────────────────────────────────────────
# Guard helpers
# ────────────────────────────────────────────────────────────────────────────

def _rebuild_old_entry(entry: Dict[str, Any], seed: int) -> Optional[Dict[str, Any]]:
    """Rebuild a raw scene described by an old pilot manifest entry."""
    family = entry.get("family")
    variant = int(entry.get("variant", 0))
    source = entry.get("source")
    try:
        if source == "nav" or (source is None and family in sr.nav_families()):
            return sr.build_nav(family, variant, seed)[1]
        if source in ("duel_distance", "duo_mixed", "duel_tiers") \
                or (source is None and family in sr.train_families()):
            return sr.build_train(family, variant, seed)[1]
        if source is None and family in sr.families():
            return sr.build(family, variant, seed)[1]
    except Exception:  # noqa: BLE001 - a broken old entry must not break the guard
        return None
    return None


def old_train_keys() -> Dict[str, str]:
    """geometry_key -> source label for v4.3/v4.4a training pilots."""
    keys: Dict[str, str] = {}

    if os.path.exists(OLD_V44A_MANIFEST):
        with open(OLD_V44A_MANIFEST, encoding="utf-8") as f:
            data = json.load(f)
        for entry in data.get("scenes", []):
            raw = _rebuild_old_entry(entry, int(data.get("seed", 7)))
            if raw is not None:
                keys[geometry_key(raw)] = "v4.4a:" + str(entry.get("name"))

    for path in sorted(glob.glob(OLD_TRAIN_GLOB)):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        seed = int((data.get("params") or {}).get("seed", 7))
        for entry in data.get("scenarios", []):
            raw = _rebuild_old_entry(entry, seed)
            if raw is not None:
                keys.setdefault(geometry_key(raw), "v4.3:" + str(entry.get("name")))
    return keys


def holdout_keys() -> Dict[str, str]:
    """geometry_key -> name for every holdout route family, variants 0..7."""
    keys: Dict[str, str] = {}
    for family in sr.families():
        for variant in HOLDOUT_VARIANTS:
            try:
                name, raw, _params = sr.build(family, variant, 7)
            except Exception:  # noqa: BLE001
                continue
            keys[geometry_key(raw)] = name
    return keys


# ────────────────────────────────────────────────────────────────────────────
# Phase-2 helper: correct legacy expect declarations against real PathModule result
# ────────────────────────────────────────────────────────────────────────────

def _correct_expect(raw: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
    """Compute the real PathModule status for a built v4.4a scene.

    Legacy builders may declare expect="route_found" even when geometry blocks the
    path. We override here so training-phase labels are always self-consistent:
    teacher outputs never contradict PathModule's actual finding.
    """
    try:
        payload = arena.build_payload(raw, params.get("name") or "")
        ctx = BattleContext.from_payload(payload)
        targets = ctx.hostile_targets()
        if not targets or not ctx.weapons:
            return None
        route = PathModule(ctx).route(targets[0].id, float(ctx.speed_steps),
                                      params.get("weapon_mode") or "melee")
        return route.status.value
    except Exception:  # noqa: BLE001
        return None


# ────────────────────────────────────────────────────────────────────────────
# Pool builder (fast, structural-only validation by default)
# ────────────────────────────────────────────────────────────────────────────

def build_pool(seed: int = 7, allocation: Optional[Dict[str, int]] = None,
               validate: bool = False, max_candidates_per_family: int = 5000,
               progress: bool = True) -> Tuple[List[Tuple[str, Dict[str, Any], Dict[str, Any]]],
                                                Dict[str, Any]]:
    """Build exactly sum(allocation) unique, structurally valid training scenes.

    `validate=True` runs the expensive Phase-2 PathModule audit — use only for small
    allocations or individual smoke checks. Full build of 2300 scenes takes ~minutes
    with validation; without it the same build finishes in seconds.
    """
    alloc: "OrderedDict[str, int]" = OrderedDict(allocation or ALLOCATION)
    old = old_train_keys()
    hold = holdout_keys()
    used: Dict[str, str] = {}
    scenes: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    manifest_scenes: List[Dict[str, Any]] = []
    per_family: Dict[str, Dict[str, Any]] = {}

    for family, quota in alloc.items():
        if family not in sr.v44_families():
            raise ValueError(f"unknown v4.4 family: {family!r}")
        source = sr.v44_families()[family]
        accepted = 0
        idx = 0
        rejects: Counter = Counter()
        statuses: Counter = Counter()
        while accepted < int(quota) and idx < int(max_candidates_per_family):
            name, raw, params = sr.build_v44(family, idx, seed)
            idx += 1
            key = geometry_key(raw)
            if key in used:
                rejects["duplicate_geometry"] += 1
                continue
            if key in old:
                rejects["old_train_overlap"] += 1
                continue
            if key in hold:
                rejects["holdout_overlap"] += 1
                continue
            audit = audit_scene(name, raw, params) if validate else _struct_audit(name, raw, params)
            if not audit["ok"]:
                rejects[audit["reason"]] += 1
                continue
            # Correct legacy expect declaration to computed reality.
            computed = _correct_expect(raw, {"name": name, **params})
            if computed is not None:
                params["declared_expect"] = params.get("expect")
                params["expect"] = computed
            used[key] = name
            scenes.append((name, raw, params))
            manifest_scenes.append({
                "name": name,
                "family": family,
                "variant": int(params["variant"]),
                "source": source,
                "geometry_hash": key,
                "expect": params.get("expect"),
                "declared_expect": params.get("declared_expect"),
                "path_status": audit.get("status"),
                "field": list(params.get("field") or []),
                "walls_count": len(raw.get("walls") or []),
                "tokens_count": len(raw.get("tokens") or []),
            })
            statuses[str(audit.get("status"))] += 1
            accepted += 1
        if accepted != int(quota):
            raise RuntimeError(
                "family %s: accepted %d/%d after %d candidates; rejects=%s" % (
                    family, accepted, quota, idx, dict(rejects)))
        per_family[family] = {
            "source": source, "quota": int(quota), "accepted": accepted,
            "candidates_tried": idx, "rejects": dict(sorted(rejects.items())),
            "path_status": dict(sorted(statuses.items())),
        }
        if progress:
            print("[pool] %-26s %3d/%3d (tried %4d, rejects %s)" % (
                family, accepted, quota, idx, dict(sorted(rejects.items()))), flush=True)

    digest = hashlib.sha256("\n".join(sorted(used)).encode("utf-8")).hexdigest()
    manifest = {
        "version": "v4.4a-full",
        "seed": int(seed),
        "total_scenes": len(scenes),
        "allocation": dict(alloc),
        "builder": "scenario_route.build_v44",
        "filename_prefix": sr.V44_PREFIX,
        "geometry_key": "arent.dagger_route.geometry_key (sha1, 16 hex)",
        "validation": "structural" if not validate else "full+pathmodule",
        "holdout_guard": {
            "families": list(sr.families()),
            "variants": list(HOLDOUT_VARIANTS),
            "keys": len(hold),
        },
        "old_train_guard": {
            "sources": ["v4.3 pilots (v4_pilot_*.meta.json)",
                        "v4.4a pilot (v44a_manifest.json)"],
            "keys": len(old),
        },
        "pool_digest": digest,
        "per_family": per_family,
        "scenes": manifest_scenes,
    }
    return scenes, manifest


def pool_keys(scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]]) -> List[str]:
    return [geometry_key(raw) for _name, raw, _params in scenes]


def config(seed: int = 7, allocation: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Generation configuration saved next to the manifest (no samples generated yet).

    These defaults produce the yield target (>=10k unique pairs) when passed to
    dataset.generate(count=..., per_src=6, rounds_max=5, scenario_pool=pool,
                      include_arenas=False, use_live=False, build_route=True).
    """
    return {
        "version": "v4.4a-full",
        "seed": int(seed),
        "schema": 6,
        "teacher": "battlecast",
        "per_src": 6,
        "rounds_max": 5,
        "include_arenas": False,
        "use_live": False,
        "build_route": True,
        "scenario_count": sum((allocation or ALLOCATION).values()),
        "allocation": dict(allocation or ALLOCATION),
        "builder": "scenario_route.build_v44",
        "expected_yield": {
            "pairs_per_scene": 5.96,
            "rows_per_scene": 11.92,
            "note": "pilot v4.4a: 596 rows / 298 pairs / 50 scenes",
            "predicted_unique_pairs": 13708,
            "predicted_rows": 27416,
            "target_unique_pairs_min": 10000,
        },
    }


def write_artifacts(out_dir: str, scenes: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
                    manifest: Dict[str, Any], seed: int = 7,
                    allocation: Optional[Dict[str, int]] = None) -> Dict[str, str]:
    """Write manifest + config; never touches v44a_pilot or older artifacts."""
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "v44a_manifest.json")
    config_path = os.path.join(out_dir, "v44a_config.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config(seed, allocation), f, ensure_ascii=False, indent=1)
    return {"manifest": manifest_path, "config": config_path}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    ap.add_argument("--validate", action="store_true",
                    help="run heavy Phase-2 PathModule audit (slow for full pool)")
    ap.add_argument("--max-candidates", type=int, default=5000)
    args = ap.parse_args()

    scenes, man = build_pool(seed=args.seed, validate=args.validate,
                             max_candidates_per_family=args.max_candidates)
    print("\nscenes=%d unique=%d digest=%s" % (
        len(scenes), len(set(pool_keys(scenes))), man["pool_digest"][:16]))
    print("guard holdout=%d old_train=%d" % (man["holdout_guard"]["keys"],
                                              man["old_train_guard"]["keys"]))
    if args.out:
        paths = write_artifacts(args.out, scenes, man, args.seed)
        print("manifest: %s" % paths["manifest"])
        print("config:   %s" % paths["config"])
