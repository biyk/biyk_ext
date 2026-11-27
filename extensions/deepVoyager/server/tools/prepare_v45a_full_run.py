"""Фиксация preflight для полного прогона s6_combo3d_v45a_full.

Пишет в каталог прогона:
  run_config.json      — все параметры, пути и SHA256 манифеста/конфига/исходников;
  preflight_hashes.json — те же хеши в формате, ожидаемом audit_v45a_on_head.py;
  preflight_result.json — ожидаемый config_hash, pool_digest, свободное место.

Ничего не генерирует и не запускает Ray.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

from arent.gen_stream_v6 import _canon, _config_of  # noqa: E402

DS_NAME = "s6_gen_10k_v45a_full"
SOURCE_FILES = (
    "arent/dataset.py",
    "arent/encode_v6.py",
    "arent/gen_s6_v44a.py",
    "arent/gen_stream_v6.py",
    "arent/net.py",
    "arent/pure_net.py",
    "arent/spec6.py",
    "arent/teacher_combo.py",
    "arent/torch_net.py",
    "arent/scenario_route.py",
    "arent/dagger_route.py",
    "arent/scenario_pool_v44.py",
    ".ray/ray_gen_s6_10k.py",
    "tools/build_v45a_extended_pool.py",
    "tools/import_v44b_pool_for_v45a.py",
    "tools/audit_v45a_full.py",
    "tools/verify_gen_stream.py",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=DS_NAME)
    ap.add_argument("--disk", default="C:\\",
                    help="локальный диск для справки; head D: проверяется head_sysinfo.py")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    config_path = Path(args.config).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    source_hashes = {}
    for rel in SOURCE_FILES:
        p = SERVER / rel
        if p.is_file():
            source_hashes[rel] = sha256(p)

    pool = [(e["name"], None) for e in manifest.get("scenes", [])]
    generation_config = _config_of(
        args.name, 10000, int(manifest.get("seed", 7)),
        int(cfg.get("per_src", 6)), int(cfg.get("rounds_max", 5)),
        int(cfg.get("schema", 6)), pool, manifest)
    config_hash = hashlib.sha1(_canon(generation_config).encode("utf-8")).hexdigest()[:16]

    run_config = {
        "dataset_name": args.name,
        "generator_version": generation_config["generator_version"],
        "combo_rank": generation_config["combo_rank"],
        "schema": generation_config["schema"],
        "seed": generation_config["seed"],
        "per_src": generation_config["per_src"],
        "rounds_max": generation_config["rounds_max"],
        "target_unique_pairs": generation_config["target_pairs"],
        "build_route": True,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "pool_digest": manifest.get("pool_digest"),
        "config_hash": config_hash,
        "generation_config": generation_config,
        "source_sha256": source_hashes,
        "note": "Extended 3190-scene pool; seed/per_src/rounds_max/schema/"
                "combo_rank/uniqueness unchanged. Fresh run, no resume.",
    }
    preflight_hashes = {
        "manifest": {"path": str(manifest_path), "sha256": run_config["manifest_sha256"]},
        "config": {"path": str(config_path), "sha256": run_config["config_sha256"]},
        "sources": {k: {"path": str(SERVER / k), "sha256": v}
                    for k, v in source_hashes.items()},
    }

    usage = shutil.disk_usage(args.disk)
    preflight_result = {
        "pool_digest": manifest.get("pool_digest"),
        "config_hash": config_hash,
        "scenes": len(pool),
        "disk": {"path": args.disk,
                 "total_gb": round(usage.total / 1024 ** 3, 2),
                 "free_gb": round(usage.free / 1024 ** 3, 2),
                 "used_pct": round(100.0 * usage.used / usage.total, 2)},
        "resume_policy": "fresh directory; no resume from 8131-pair v45a run",
        "status": "READY",
    }

    for name, payload in (("run_config.json", run_config),
                          ("preflight_hashes.json", preflight_hashes),
                          ("preflight_result.json", preflight_result)):
        p = out_dir / name
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
        print("[preflight] %s sha256=%s" % (p, sha256(p)))

    print(json.dumps(preflight_result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
