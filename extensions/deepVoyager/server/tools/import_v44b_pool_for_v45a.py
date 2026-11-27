"""Импорт подготовленного расширенного пула v44b в прогон s6_combo3d_v45a.

Источник (не датасет, только геометрии):
  C:\\Users\\b5\\AppData\\Local\\Temp\\opencode\\v44b_full\\v44b_manifest.json
  C:\\Users\\b5\\AppData\\Local\\Temp\\opencode\\v44b_full\\v44b_config.json

Назначение:
  arent/data/samples/s6_gen_10k_v45a_full/v45a_manifest.json
  arent/data/samples/s6_gen_10k_v45a_full/v45a_config.json

Все сцены, их порядок, geometry_hash и pool_digest сохраняются без изменений.
Меняются только идентификаторы целевого генератора и метаданные происхождения.
Ничего не генерируется и не запускается Ray.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

from tools.build_v45a_extended_pool import (  # noqa: E402
    OLD_MANIFEST, check_manifest, sha256_files,
)

SOURCE_MANIFEST = Path(r"C:\Users\b5\AppData\Local\Temp\opencode\v44b_full\v44b_manifest.json")
SOURCE_CONFIG = Path(r"C:\Users\b5\AppData\Local\Temp\opencode\v44b_full\v44b_config.json")
OUT_DIR = SERVER / "arent" / "data" / "samples" / "s6_gen_10k_v45a_full"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-manifest", default=str(SOURCE_MANIFEST))
    ap.add_argument("--source-config", default=str(SOURCE_CONFIG))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    sm_path = Path(args.source_manifest).resolve()
    sc_path = Path(args.source_config).resolve()
    out_dir = Path(args.out).resolve()
    src = _load(sm_path)
    src_cfg = _load(sc_path)

    # Верификация исходного пула (включая strict prefix 2300 и оба guard'а).
    old = _load(Path(OLD_MANIFEST))
    check_manifest(src, old, verbose=True)

    manifest = dict(src)
    manifest["version"] = "v4.5a-full-extended"
    manifest["generator_target"] = "s6_combo3d_v45a"
    manifest["source_pool"] = {
        "manifest": str(sm_path),
        "manifest_sha256": hashlib.sha256(sm_path.read_bytes()).hexdigest(),
        "config": str(sc_path),
        "config_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest(),
        "version": src.get("version"),
        "base_scenes": src.get("base_scenes"),
        "added_scenes": src.get("added_scenes"),
        "usage": "geometry pool only; v44b dataset is NOT used",
    }
    manifest["note"] = ("Actor geometries from prepared v44b pool; generation params, "
                        "labeling and RouteTeacher unchanged; fresh s6_combo3d_v45a run.")

    cfg = dict(src_cfg)
    cfg["version"] = "v4.5a-full-extended"
    cfg["generator_target"] = "s6_combo3d_v45a"
    cfg["generator_version"] = "s6_combo3d_v45a"
    cfg["combo_rank"] = 3
    cfg["schema"] = 6
    cfg["seed"] = 7
    cfg["per_src"] = 6
    cfg["rounds_max"] = 5
    cfg["target_unique_pairs"] = 10000
    cfg["params_locked"] = True
    cfg["scenario_count"] = len(src.get("scenes") or [])
    cfg["source_pool_sha256"] = manifest["source_pool"]["manifest_sha256"]
    cfg["note"] = ("seed/per_src/rounds_max/schema/combo_rank/uniqueness unchanged; "
                   "only the scene pool is the prepared 3190-scene v44b geometry pool.")

    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "v45a_manifest.json"
    c_path = out_dir / "v45a_config.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    c_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Повторная верификация уже записанного файла.
    check_manifest(_load(m_path), old, verbose=True)
    hashes = sha256_files([str(m_path), str(c_path)])
    print("[import] manifest=%s" % m_path)
    print("[import] config=%s" % c_path)
    print("[import] sha256=%s" % json.dumps(hashes, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
