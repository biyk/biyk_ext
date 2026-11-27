"""Подготовка и проверка расширенного пула сцен для s6_combo3d_v45a.

Режимы:
  --verify MANIFEST   проверить готовый манифест (3190 сцен) без записи;
  --build             детерминированно достроить 890 сцен тем же билдером
                      scenario_route.build_v44(seed=7) с теми же guard'ами;
  --out DIR           каталог для v45a_manifest.json / v45a_config.json.

Инварианты (не ослабляются):
  • первые 2300 сцен — побайтово те же name/family/variant/geometry_hash
    и в том же порядке, что в v44a_full/v44a_manifest.json;
  • Ram_check: каждая сцена пересобирается build_v44 и geometry_hash совпадает;
  • holdout (ho_route_*, variant 0..7) и old_train (v4.3/v4.4a pilot)
    пересечений не дают;
  • production geometry_key уникальны; независимый sha256-хеш полной
    геометрии тоже уникален;
  • pool_digest и config_hash пересчитываются заново;
  • seed=7, per_src=6, rounds_max=5, schema=6, combo_rank=3 не меняются.

Скрипт НЕ генерирует примеры, НЕ обучает и НЕ запускает Ray.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

SERVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import scenario_pool_v44, scenario_route as sr
from arent.dagger_route import geometry, geometry_key
from arent.gen_s6_v44a import compute_geometry_keys_from_manifest

OLD_MANIFEST = os.path.join(SERVER, "arent", "data", "samples",
                            "v44a_full", "v44a_manifest.json")
TARGET_TOTAL = 3190
ORIGINAL_TOTAL = 2300
EXTRA_TOTAL = TARGET_TOTAL - ORIGINAL_TOTAL  # 890

# Пропорциональное продолжение исходного ALLOCATION: 890 / 2300.
EXTRA_ALLOCATION = OrderedDict([
    ("nav_long_corridor", 89),
    ("nav_obstacle_avoid", 89),
    ("nav_s_curve", 89),
    ("nav_multi_alternative", 89),
    ("nav_dead_end_return", 89),
    ("nav_long_approach", 108),
    ("nav_chokepoint_oa_train", 89),
    (sr.V44_UNREACHABLE, 31),
    ("duel_distance", 93),
    ("duel_tiers", 54),
    ("duo_mixed", 70),
])
assert sum(EXTRA_ALLOCATION.values()) == EXTRA_TOTAL


def independent_hash(raw: Dict[str, Any]) -> str:
    """Независимый от production geometry_key отпечаток полной геометрии.

   SHA1/16 из dagger_route использует только (w,h,grid,стены,клетки+disposition).
    Здесь SHA256 по каноническому raw с учётом идентификаторов стен, флагов
    low_wall и полного набора полей токенов — независимый контроль коллизий.
    """
    g = geometry(raw)
    extra = {
        "walls_full": sorted(
            json.dumps(w, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for w in (raw.get("walls") or [])),
        "tokens_full": sorted(
            json.dumps(t, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for t in (raw.get("tokens") or [])),
    }
    blob = json.dumps({**g, **extra}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _manifest_entry(family: str, source: str, name: str, variant: int,
                    raw: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": name,
        "family": family,
        "variant": int(variant),
        "source": source,
        "geometry_hash": geometry_key(raw),
        "expect": params.get("expect"),
        "declared_expect": params.get("declared_expect"),
        "path_status": None,
        "field": list(params.get("field") or []),
        "walls_count": len(raw.get("walls") or []),
        "tokens_count": len(raw.get("tokens") or []),
    }


def _rebuild_and_check(entry: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    family = entry["family"]
    variant = int(entry["variant"])
    name, raw, params = sr.build_v44(family, variant, seed)
    if name != entry["name"]:
        raise RuntimeError("name mismatch: %s != %s" % (name, entry["name"]))
    key = geometry_key(raw)
    if key != entry["geometry_hash"]:
        raise RuntimeError("geometry_hash mismatch for %s: %s != %s" % (
            name, key, entry["geometry_hash"]))
    return raw, params


def _guard_sets() -> Tuple[Dict[str, str], Dict[str, str]]:
    return scenario_pool_v44.holdout_keys(), scenario_pool_v44.old_train_keys()


def check_manifest(manifest: Dict[str, Any], old: Dict[str, Any],
                   verbose: bool = True) -> Dict[str, Any]:
    """Все проверки расширенного манифеста. Возвращает отчёт."""
    scenes = manifest.get("scenes") or []
    old_scenes = old.get("scenes") or []
    seed = int(manifest.get("seed", 7))
    report: Dict[str, Any] = {}

    if len(scenes) != TARGET_TOTAL:
        raise RuntimeError("scenes=%d, expected %d" % (len(scenes), TARGET_TOTAL))
    if len(old_scenes) != ORIGINAL_TOTAL:
        raise RuntimeError("old manifest scenes=%d, expected %d" % (
            len(old_scenes), ORIGINAL_TOTAL))
    report["total_scenes"] = len(scenes)

    # 1. Префикс 2300 сцен — строго прежний порядок и поля.
    for i, (new, prev) in enumerate(zip(scenes[:ORIGINAL_TOTAL], old_scenes)):
        for field in ("name", "family", "variant", "geometry_hash"):
            if new.get(field) != prev.get(field):
                raise RuntimeError("prefix[%d].%s: %r != %r" % (
                    i, field, new.get(field), prev.get(field)))
    report["prefix_2300_identical"] = True

    # 2. Пересборка каждой сцены и сверка geometry_hash.
    hold, oldtrain = _guard_sets()
    used_prod: Dict[str, str] = {}
    used_indep: Dict[str, str] = {}
    overlaps: List[str] = []
    geoms: List[Dict[str, Any]] = []
    for i, entry in enumerate(scenes):
        raw, _params = _rebuild_and_check(entry, seed)
        geoms.append(raw)
        key = entry["geometry_hash"]
        ih = independent_hash(raw)
        if key in used_prod:
            overlaps.append("production_key[%d]:%s==%s" % (i, key, used_prod[key]))
        used_prod[key] = entry["name"]
        if ih in used_indep:
            overlaps.append("independent_hash[%d]:%s==%s" % (i, ih[:16], used_indep[ih]))
        used_indep[ih] = entry["name"]
        if key in hold:
            overlaps.append("holdout[%d]:%s" % (i, hold[key]))
        if key in oldtrain:
            overlaps.append("old_train[%d]:%s" % (i, oldtrain[key]))
    if overlaps:
        raise RuntimeError("overlaps/collisions: " + "; ".join(overlaps[:10]))
    report["unique_production_keys"] = len(used_prod)
    report["unique_independent_hashes"] = len(used_indep)
    report["holdout_overlap"] = 0
    report["old_train_overlap"] = 0
    report["guard_holdout_keys"] = len(hold)
    report["guard_old_train_keys"] = len(oldtrain)

    # 3. pool_digest.
    keys, digest = compute_geometry_keys_from_manifest(manifest)
    expected = manifest.get("pool_digest", "")
    if digest != expected:
        raise RuntimeError("pool_digest mismatch: %s != %s" % (expected[:16], digest[:16]))
    report["pool_digest"] = digest
    report["pool_digest_match"] = True

    # 4. Покрытие семейств и распределение.
    fam = Counter(e["family"] for e in scenes)
    report["families"] = dict(sorted(fam.items()))
    report["extra_families"] = dict(sorted(
        Counter(e["family"] for e in scenes[ORIGINAL_TOTAL:]).items()))

    if verbose:
        print("[verify] scenes=%d prefix=OK keys_unique=%d indep_unique=%d" % (
            len(scenes), len(used_prod), len(used_indep)))
        print("[verify] holdout=%d old_train=%d overlaps=0" % (len(hold), len(oldtrain)))
        print("[verify] pool_digest=%s" % digest)
        print("[verify] families=%s" % dict(sorted(fam.items())))
    return report


def build_manifest(old: Dict[str, Any], seed: int = 7,
                   verbose: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Детерминированно продолжить пул: 2300 исходных + 890 новых геометрий."""
    old_scenes = old.get("scenes") or []
    if len(old_scenes) != ORIGINAL_TOTAL:
        raise RuntimeError("old pool must contain exactly 2300 scenes")
    scenes: List[Dict[str, Any]] = [dict(e) for e in old_scenes]
    hold, oldtrain = _guard_sets()
    used = {e["geometry_hash"] for e in scenes}
    max_variant: Dict[str, int] = {}
    for e in scenes:
        f = e["family"]
        max_variant[f] = max(max_variant.get(f, -1), int(e["variant"]))

    v44fams = sr.v44_families()
    extra: List[Dict[str, Any]] = []
    rejects: Counter = Counter()
    for family, quota in EXTRA_ALLOCATION.items():
        accepted = 0
        idx = max_variant.get(family, -1) + 1
        while accepted < quota:
            name, raw, params = sr.build_v44(family, idx, seed)
            idx += 1
            key = geometry_key(raw)
            if key in used:
                rejects["duplicate_geometry"] += 1
                continue
            if key in hold:
                rejects["holdout_overlap"] += 1
                continue
            if key in oldtrain:
                rejects["old_train_overlap"] += 1
                continue
            struct = scenario_pool_v44._struct_audit(name, raw, params)
            if not struct["ok"]:
                rejects[struct["reason"]] += 1
                continue
            computed = scenario_pool_v44._correct_expect(
                raw, {"name": name, **params})
            if computed is not None:
                params["declared_expect"] = params.get("expect")
                params["expect"] = computed
            used.add(key)
            scenes.append(_manifest_entry(family, v44fams[family], name, idx - 1,
                                          raw, params))
            extra.append(scenes[-1])
            accepted += 1
        if verbose:
            print("[build] %-26s +%3d (tried from v%d, rejects %s)" % (
                family, accepted, max_variant.get(family, -1) + 1,
                dict(sorted(rejects.items()))), flush=True)

    digest = hashlib.sha256("\n".join(sorted(used)).encode("utf-8")).hexdigest()
    manifest = {
        "version": "v4.5a-full-extended",
        "generator_target": "s6_combo3d_v45a",
        "seed": int(seed),
        "total_scenes": len(scenes),
        "original_scenes": ORIGINAL_TOTAL,
        "extra_scenes": len(extra),
        "allocation": dict(scenario_pool_v44.ALLOCATION),
        "extra_allocation": dict(EXTRA_ALLOCATION),
        "builder": "scenario_route.build_v44",
        "filename_prefix": sr.V44_PREFIX,
        "geometry_key": "arent.dagger_route.geometry_key (sha1, 16 hex)",
        "validation": "structural + independent sha256 geometry check",
        "holdout_guard": {
            "families": list(sr.families()),
            "variants": list(scenario_pool_v44.HOLDOUT_VARIANTS),
            "keys": len(hold),
            "overlap": 0,
        },
        "old_train_guard": {
            "sources": ["v4.3 pilots (v4_pilot_*.meta.json)",
                        "v4.4a pilot (v44a_manifest.json)"],
            "keys": len(oldtrain),
            "overlap": 0,
        },
        "pool_digest": digest,
        "source_pool": {
            "path": OLD_MANIFEST,
            "sha256": hashlib.sha256(open(OLD_MANIFEST, "rb").read()).hexdigest(),
            "prefix_scenes": ORIGINAL_TOTAL,
            "order": "unchanged",
        },
        "scenes": scenes,
    }
    return scenes, manifest


def config_for(scenes: Sequence[Dict[str, Any]], seed: int = 7) -> Dict[str, Any]:
    return {
        "version": "v4.5a-full-extended",
        "generator_target": "s6_combo3d_v45a",
        "seed": int(seed),
        "schema": 6,
        "teacher": "battlecast",
        "per_src": 6,
        "rounds_max": 5,
        "include_arenas": False,
        "use_live": False,
        "build_route": True,
        "generator_version": "s6_combo3d_v45a",
        "combo_rank": 3,
        "target_unique_pairs": 10000,
        "scenario_count": len(scenes),
        "builder": "scenario_route.build_v44",
        "params_locked": True,
        "note": "seed/per_src/rounds_max/schema/combo_rank/uniqueness unchanged; "
                "only the scene pool is extended to 3190",
    }


def sha256_files(paths: Sequence[str]) -> Dict[str, str]:
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()
            for p in paths}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", default="", help="проверить готовый манифест")
    ap.add_argument("--build", action="store_true",
                    help="детерминированно построить расширенный манифест")
    ap.add_argument("--out", default="", help="каталог для manifest/config")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--name", default="s6_gen_10k_v45a_full")
    args = ap.parse_args()

    old = _load_json(OLD_MANIFEST)
    if args.verify:
        rep = check_manifest(_load_json(args.verify), old)
        print(json.dumps(rep, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if not args.build:
        ap.error("нужен --verify MANIFEST или --build")
        return 2

    scenes, manifest = build_manifest(old, seed=args.seed)
    check_manifest(manifest, old, verbose=True)

    out_dir = args.out or os.path.join(SERVER, "arent", "data", "samples",
                                       "s6_gen_10k_v45a_full")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "v45a_manifest.json")
    config_path = os.path.join(out_dir, "v45a_config.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    cfg = config_for(scenes, seed=args.seed)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)

    print("[write] manifest=%s" % manifest_path)
    print("[write] config=%s" % config_path)
    print("[write] sha256=%s" % json.dumps(
        sha256_files([manifest_path, config_path]), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
