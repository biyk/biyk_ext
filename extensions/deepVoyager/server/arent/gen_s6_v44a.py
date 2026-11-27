# arent/gen_s6_v44a.py — helpers для generation-only launcher schema 6 / v4.4a.
#
# Экспортирует функции, используемые ray_gen_s6_10k.py и тестами:
#   - compute_geometry_keys_from_manifest
#   - build_pool_from_manifest
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SERVER = str(Path(__file__).resolve().parent.parent)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import scenario_route as sr
from arent.dagger_route import geometry_key
from playground import arena


def compute_geometry_keys_from_manifest(manifest: dict) -> Tuple[List[str], str]:
    """Извлечь канонические geometry_hash из manifest и посчитать SHA256."""
    keys = sorted(s["geometry_hash"] for s in manifest.get("scenes", []))
    digest = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    return keys, digest


def build_pool_from_manifest(manifest_path: str) -> Tuple[List[Tuple[str, Dict]], Dict, Dict]:
    """Загрузить пул сцен из готового манифеста v4.4a.
    
    Returns: (pool [(name, payload)], manifest_dict, family_counts)
    """
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    
    # Проверка digest
    keys, computed_digest = compute_geometry_keys_from_manifest(manifest)
    expected_digest = manifest.get("pool_digest", "")
    if computed_digest != expected_digest:
        raise RuntimeError(
            "pool_digest mismatch! expected=%s computed=%s" % (
                expected_digest[:16], computed_digest[:16]))
    
    pool = []
    family_counts: Dict[str, int] = {}
    for entry in manifest.get("scenes", []):
        family = entry["family"]
        variant = int(entry["variant"])
        seed = int(manifest.get("seed", 7))
        name, raw, params = sr.build_v44(family, variant, seed)
        
        # Verify geometry hash matches
        rekey = geometry_key(raw)
        if rekey != entry["geometry_hash"]:
            print("WARN: geometry hash mismatch for %s: %s != %s" % (
                name, rekey, entry["geometry_hash"]))
            continue
        
        payload = arena.build_payload(raw, name)
        pool.append((name, payload))
        family_counts[family] = family_counts.get(family, 0) + 1
    
    return pool, manifest, family_counts
