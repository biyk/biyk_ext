# tests/test_arent_gen_s6_v44a.py — generation-only launcher для v4.4a manifest.
#
# Тесты: загрузка манифеста, проверка digest, build_pool_from_manifest,
# smoke-генерация локально, атомарность пар obs0/obs1.

import json
import os
import sys
from pathlib import Path

import pytest

SERVER = str(Path(__file__).resolve().parent.parent)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)


@pytest.fixture(scope="module")
def v44a_manifest():
    """Путь к реальному v44a_manifest.json."""
    base = Path(SERVER) / "arent" / "data" / "samples" / "v44a_full"
    mf = base / "v44a_manifest.json"
    if not mf.exists():
        pytest.skip("v44a_manifest.json not found at %s" % mf)
    return str(mf)


@pytest.fixture(scope="module")
def v44a_config():
    base = Path(SERVER) / "arent" / "data" / "samples" / "v44a_full"
    cfg = base / "v44a_config.json"
    if not cfg.exists():
        pytest.skip("v44a_config.json not found")
    return str(cfg)


class TestManifestLoading:
    """Загрузка и валидация v44a_manifest.json."""

    def test_manifest_loads(self, v44a_manifest):
        with open(v44a_manifest, encoding="utf-8") as f:
            m = json.load(f)
        assert m["version"] == "v4.4a-full"
        assert m["total_scenes"] == 2300
        assert len(m["scenes"]) == 2300

    def test_manifest_digest_matches(self, v44a_manifest):
        from arent.gen_s6_v44a import compute_geometry_keys_from_manifest
        with open(v44a_manifest, encoding="utf-8") as f:
            m = json.load(f)
        keys, computed = compute_geometry_keys_from_manifest(m)
        expected = m.get("pool_digest", "")
        assert computed == expected, f"digest mismatch: {computed[:16]} != {expected[:16]}"
        assert len(keys) == 2300
        assert len(set(keys)) == 2300, "geometry hashes must be unique"

    def test_manifest_no_holdout_leak(self, v44a_manifest):
        with open(v44a_manifest, encoding="utf-8") as f:
            m = json.load(f)
        ho_names = [s["name"] for s in m["scenes"]
                    if s.get("name", "").startswith("ho_route_")]
        assert len(ho_names) == 0, "holdout scenes leaked into training pool"

    def test_all_families_present(self, v44a_manifest):
        """Все 11 семейств из ALLOCATION присутствуют."""
        with open(v44a_manifest, encoding="utf-8") as f:
            m = json.load(f)
        fam_counts = {}
        for s in m["scenes"]:
            fam = s.get("family", "unknown")
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        expected_families = {
            "nav_long_corridor": 230, "nav_obstacle_avoid": 230,
            "nav_s_curve": 230, "nav_multi_alternative": 230,
            "nav_dead_end_return": 230, "nav_long_approach": 280,
            "nav_chokepoint_oa_train": 230, "nav_unreachable_train": 80,
            "duel_distance": 240, "duel_tiers": 140, "duo_mixed": 180,
        }
        assert fam_counts == expected_families, \
            f"families mismatch: {fam_counts} != {expected_families}"


class TestBuildPoolFromManifest:
    """Восстановление пула сцен из манифеста."""

    def test_build_pool_scene_count(self, v44a_manifest):
        from arent.gen_s6_v44a import build_pool_from_manifest
        pool, manifest, fam_counts = build_pool_from_manifest(v44a_manifest)
        assert len(pool) == 2300
        assert sum(fam_counts.values()) == 2300

    def test_build_pool_geometry_hash_preserved(self, v44a_manifest):
        """Каждая восстановленная сцена имеет тот же geometry_hash."""
        from arent.dagger_route import geometry_key
        from arent.gen_s6_v44a import build_pool_from_manifest
        from arent import scenario_route as sr
        
        pool, manifest, _ = build_pool_from_manifest(v44a_manifest)
        manifest_scenes = manifest.get("scenes", [])
        # Store full entry for lookup
        manifest_by_name = {s["name"]: s for s in manifest_scenes}
        
        mismatches = []
        checked = 0
        for name, payload in pool[:100]:  # sample 100 for speed
            entry = manifest_by_name.get(name)
            if not entry:
                mismatches.append(f"{name}: missing from manifest")
                continue
            
            family = entry["family"]
            variant = int(entry["variant"])
            _, raw, _ = sr.build_v44(family, variant, 7)
            actual_hash = geometry_key(raw)
            expected_hash = entry["geometry_hash"]
            
            if actual_hash != expected_hash:
                mismatches.append(f"{name}: {actual_hash} != {expected_hash}")
            checked += 1
        
        assert not mismatches, f"geometry hash mismatches ({checked} checked): {mismatches[:5]}"


class TestSmokeGeneration:
    """Локальная smoke-генерация на малом subset v4.4a."""

    def test_smoke_generate_small_subset(self, v44a_manifest):
        """Генерируем 20 пар из v4.4a — проверяем что конвейер работает."""
        from arent import dataset
        from arent.gen_s6_v44a import build_pool_from_manifest
        
        pool, manifest, _ = build_pool_from_manifest(v44a_manifest)
        small_pool = pool[:10]  # 10 сцен для быстрого smoke
        
        samples, stats = dataset.generate(
            count=30,  # ~15 пар
            seed=7,
            schema=6,
            per_src=3,
            rounds_max=2,
            scenario_pool=small_pool,
            include_arenas=False,
            use_live=False,
            build_route=True,
        )
        
        assert len(samples) > 0, "generation returned empty"
        pairs = len(samples) // 2
        
        # Проверяем что хотя бы некоторые samples имеют combo_label (schema 6).
        with_combo = sum(1 for s in samples if "combo_label" in s)
        print("\n[smoke] pairs=%d samples=%d groups=%d combo_samples=%d/%d" % (
            pairs, len(samples), stats.get("groups", "?"), with_combo, len(samples)))
        print("[smoke] skip stats:", json.dumps(stats.get("skip", {}), sort_keys=True))
        
        # combo_label не обязателен для всех samples (mask может быть пустой),
        # но хотя бы часть должна иметь.
        assert with_combo > 0, "no samples with combo_label found"


class TestPairAtomicity:
    """Проверка атомарности пар obs0/obs1 при генерации."""

    def test_pairs_not_separated_in_output(self, v44a_manifest):
        """obs0 и obs1 одной пары всегда идут вместе или оба пропущены."""
        from arent import dataset
        from arent.gen_s6_v44a import build_pool_from_manifest
        
        pool, manifest, _ = build_pool_from_manifest(v44a_manifest)
        small_pool = pool[:5]  # 5 сцен для быстрого теста
        
        samples, stats = dataset.generate(
            count=20, seed=7, schema=6,
            per_src=2, rounds_max=2,
            scenario_pool=small_pool,
            include_arenas=False, use_live=False, build_route=True,
        )
        
        # Группируем по meta.pair.
        by_pair = {}
        for s in samples:
            pair_id = s.get("meta", {}).get("pair", "unknown")
            by_pair.setdefault(pair_id, []).append(s)
        
        # Каждая группа должна иметь size 0 или 2 (оба или ничего).
        violations = [pid for pid, ss in by_pair.items() if len(ss) not in (0, 2)]
        assert not violations, f"violations (separated pairs): {violations[:5]}"


class TestDedupKey:
    """Проверка ключа дедупликации пар."""

    def test_state_key_does_not_include_meta_pair(self):
        """state_key должен быть детерминированным по содержанию state, не по meta.pair."""
        from arent.dataset import state_key
        
        # Два sample с одинаковым state но разными meta.pair должны давать одинаковый key.
        s1 = {"state": [1, 2, 3], "y": {"plan": 0, "target": 0, "weapon": 0},
              "meta": {"pair": "arena1:v1:r0"}}
        s2 = {"state": [1, 2, 3], "y": {"plan": 0, "target": 0, "weapon": 0},
              "meta": {"pair": "arena2:v3:r7"}}
        
        k1 = state_key(s1)
        k2 = state_key(s2)
        assert k1 == k2, "state_key differs when only meta.pair differs"


class TestNoTrainingAuto:
    """Подтверждение что generation-only launcher не запускает обучение."""

    def test_launcher_no_train_import(self):
        """ray_gen_s6_10k.py не импортирует train напрямую."""
        gen_script = Path(SERVER) / ".ray" / "ray_gen_s6_10k.py"
        assert gen_script.exists(), "script not found"
        
        source = gen_script.read_text(encoding="utf-8")
        # Должен быть импорт dataset, но НЕ train.
        assert "from arent import dataset" in source or "import dataset" in source
        # Если есть import train — это нарушение контракта generation-only.
        lines = [l.strip() for l in source.split('\n') if 'import' in l and 'train' in l.lower()]
        assert not lines, f"training imports found in generation-only script: {lines}"

    def test_gpu_task_no_train_call(self, v44a_manifest):
        """gpu_generate_task не вызывает train.run()."""
        gen_script = Path(SERVER) / ".ray" / "ray_gen_s6_10k.py"
        source = gen_script.read_text(encoding="utf-8")
        
        # Внутри gpu_generate_task не должно быть вызова train.run.
        in_gpu_task = False
        for line in source.split('\n'):
            if 'def gpu_generate_task' in line:
                in_gpu_task = True
                continue
            if in_gpu_task and line.strip().startswith('def ') and 'gpu_generate_task' not in line:
                break
            if in_gpu_task and 'train.run' in line:
                pytest.fail("train.run() called inside gpu_generate_task — violates generation-only contract")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
