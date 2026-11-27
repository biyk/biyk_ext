"""v4.4a preparatory stage: capacity report for existing training families.

WHAT THIS MEASURES (exact algorithm):
  For each family and every variant v in [0, max_variants):
    1. Build the scene with the *current* builder (build_nav / build_train).
       - If it raises, record (v, exc_type, message) and do not add a hash.
    2. Compute the canonical geometry key with dagger_route.geometry_key(raw):
       sha1 of {width, height, grid, sorted wall endpoints, sorted token cells+disposition}.
       Names, comments, seed and other metadata are NOT part of the key.
    3. Insert the key into a set. If it was already present, this variant is a *repeat*
       and we remember the earliest variant that produced the same key (first_dup).
  unique_hashes = |set|
  built         = number of variants that built successfully
  repeats       = built - unique_hashes
  first_dup     = smallest v whose key was already seen earlier

WHY unique_hashes CAN EXCEED first_dup:
  first_dup is only the FIRST repeat. A family may repeat a key at v=17 and still
  introduce brand-new keys at v=40 or v=200. With a cycling parameter space this is
  normal: the sequence is not a prefix of distinct values followed by pure repeats.
  Distribution by variant ranges below shows exactly where new keys appear.

Run:
  arent\\.venv\\Scripts\\python.exe arent/scenario_capacity_v44.py --max-variants 400
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

SERVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import scenario_route as sr
from arent.dagger_route import geometry_key

DEFAULT_MAX = 400
DEFAULT_BUCKET = 50


def _families():
    """(source, family, builder) in deterministic order."""
    out = [("nav", fam, lambda f, v: sr.build_nav(f, v, 7)) for fam in sr.nav_families()]
    out += [("train", fam, lambda f, v: sr.build_train(f, v, 7)) for fam in sr.train_families()]
    return out


def scan_family(source, family, builder, max_variants, bucket):
    seen = {}
    built = 0
    errors = []
    first_dup = None
    first_dup_name = None
    # bucket -> {"built": n, "new": n, "repeats": n}
    buckets = OrderedDict()
    for start in range(0, max_variants, bucket):
        buckets[start] = {"range": [start, min(start + bucket, max_variants)],
                          "built": 0, "new_unique": 0, "repeats": 0}
    new_variants = {}  # key -> first variant

    for v in range(max_variants):
        b = buckets[(v // bucket) * bucket]
        try:
            name, raw, _params = builder(family, v)
        except Exception as exc:  # noqa: BLE001 - report every failure verbatim
            errors.append({"variant": v, "type": type(exc).__name__, "message": str(exc)})
            continue
        built += 1
        b["built"] += 1
        key = geometry_key(raw)
        if key in seen:
            b["repeats"] += 1
            if first_dup is None:
                first_dup = (v, seen[key])
                first_dup_name = name
            continue
        seen[key] = v
        new_variants[key] = v
        b["new_unique"] += 1

    # distribution of unique keys by the bucket where they first appear
    return {
        "source": source,
        "family": family,
        "variant_range": [0, max_variants],
        "built": built,
        "unique_geometry_hashes": len(seen),
        "repeats": built - len(seen),
        "first_dup": None if first_dup is None else {
            "variant": first_dup[0], "repeats_variant": first_dup[1],
            "name": first_dup_name},
        "errors": errors,
        "error_count": len(errors),
        "buckets": list(buckets.values()),
        "first_appearance": sorted(new_variants.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-variants", type=int, default=DEFAULT_MAX)
    ap.add_argument("--bucket", type=int, default=DEFAULT_BUCKET)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = []
    for source, family, builder in _families():
        rows.append(scan_family(source, family, builder, args.max_variants, args.bucket))

    total_built = sum(r["built"] for r in rows)
    total_unique = sum(r["unique_geometry_hashes"] for r in rows)

    report = {
        "spec": {
            "geometry_key": "dagger_route.geometry_key: sha1 of width,height,grid,"
                            "sorted wall endpoints, sorted token (id,cell,disposition)",
            "seed": 7,
            "max_variants_per_family": args.max_variants,
            "bucket_size": args.bucket,
            "counting": "unique = |{geometry_key}|; repeats = built - unique; "
                        "first_dup = first v whose key was already seen",
        },
        "totals": {"built": total_built, "unique": total_unique,
                   "repeats": total_built - total_unique},
        "families": rows,
    }

    print("=" * 100)
    print("V4.4A LEGACY CAPACITY (seed=7, variants 0..%d)" % (args.max_variants - 1))
    print("=" * 100)
    print("%-12s %-26s %6s %6s %7s %9s %s" % (
        "source", "family", "built", "uniq", "repeats", "first_dup", "errors"))
    for r in rows:
        fd = "-" if not r["first_dup"] else "v%d->v%d" % (
            r["first_dup"]["variant"], r["first_dup"]["repeats_variant"])
        print("%-12s %-26s %6d %6d %7d %9s %d" % (
            r["source"], r["family"], r["built"], r["unique_geometry_hashes"],
            r["repeats"], fd, r["error_count"]))
    print("-" * 100)
    print("%-12s %-26s %6d %6d %7d" % (
        "TOTAL", "", total_built, total_unique, total_built - total_unique))

    for r in rows:
        print("\n%s / %s: unique keys first appearing per %d-variant bucket" % (
            r["source"], r["family"], args.bucket))
        for b in r["buckets"]:
            if b["built"] or b["new_unique"] or b["repeats"]:
                print("  v[%3d,%3d): built=%3d new_unique=%3d repeats=%3d" % (
                    b["range"][0], b["range"][1], b["built"],
                    b["new_unique"], b["repeats"]))
        for e in r["errors"][:5]:
            print("  ERROR v%d %s: %s" % (e["variant"], e["type"], e["message"]))
        if r["error_count"] > 5:
            print("  ... %d more errors" % (r["error_count"] - 5))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print("\nJSON: %s" % args.out)


if __name__ == "__main__":
    main()
