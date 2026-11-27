"""Fast subset tests for v4.4a pool.

Full build (~400s with PathModule correction) runs ONCE via @pytest.fixture
and is shared across all fast tests. Slow phase-2 audit is still skipped by default
(-m "not slow").
"""
import json

import pytest

from arent import scenario_pool_v44 as pm
from arent import scenario_route as sr
from arent.dagger_route import geometry_key


@pytest.fixture(scope="module")
def full_pool():
    """Build the complete 2300-scene pool once and cache for the module."""
    scenes, manifest = pm.build_pool(seed=7, progress=False)
    return scenes, manifest


@pytest.fixture(scope="module")
def small_pool():
    """Quick sub-pool for fast determinism checks."""
    alloc = {"nav_long_corridor": 6, "nav_chokepoint_oa_train": 4,
             "duel_distance": 4, sr.V44_UNREACHABLE: 3}
    scenes, manifest = pm.build_pool(seed=7, allocation=alloc, progress=False)
    return scenes, manifest


# ─── Core guarantees ────────────────────────────────────────────────────────

def test_total_scenes(full_pool):
    scenes, manifest = full_pool
    assert len(scenes) == 2300
    assert manifest["total_scenes"] == 2300
    assert sum(manifest["allocation"].values()) == 2300


def test_all_geometry_hashes_unique(full_pool):
    scenes, manifest = full_pool
    keys = pm.pool_keys(scenes)
    assert len(keys) == 2300
    assert len(set(keys)) == 2300
    assert len({e["geometry_hash"] for e in manifest["scenes"]}) == 2300


def test_holdout_guard_meaningful_and_no_overlap(full_pool):
    _, manifest = full_pool
    hold = pm.holdout_keys()
    assert len(hold) >= 50
    assert set(pm.pool_keys(full_pool[0])) & set(hold) == set()


def test_old_train_guard_meaningful_and_no_overlap(full_pool):
    _, manifest = full_pool
    old = pm.old_train_keys()
    assert len(old) >= 40
    assert set(pm.pool_keys(full_pool[0])) & set(old) == set()


# ─── Legacy IndexErrors fixed ──────────────────────────────────────────────

def test_no_index_errors_extended_ranges():
    for v in range(5, 30):
        name, raw, _params = sr.build_nav("nav_chokepoint_oa_train", v, 7)
        assert name.startswith(sr.NAV_PREFIX)
        assert isinstance(raw.get("walls"), list)
    for v in range(6, 30):
        name, raw, _params = sr.build_train("duel_tiers", v, 7)
        assert name.startswith(sr.TRAIN_PREFIX)
        assert isinstance(raw.get("walls"), list) or raw.get("walls") == []
    for family in sr.v44_families():
        for v in range(0, 12):
            name, raw, params = sr.build_v44(family, v, 7)
            assert name.startswith(sr.V44_PREFIX)
            assert params["family"] == family


# ─── Structural validity (no extra PathModule BFS beyond what build_pool already did)
def test_structural_validity_all_scenes(full_pool):
    scenes, _ = full_pool
    failures = []
    for name, raw, params in scenes:
        st = pm._struct_audit(name, raw, params)
        if not st["ok"]:
            failures.append((name, params["family"], st["reason"]))
    assert not failures, "\n".join("%s %s" % f for f in failures[:20])


# ─── Determinism ────────────────────────────────────────────────────────────

def test_build_v44_is_deterministic():
    """build_v44 reconstructs identically; no PathModule inside it."""
    for family in sr.v44_families():
        first = sr.build_v44(family, 0, 7)
        second = sr.build_v44(family, 0, 7)
        assert first[0] == second[0]
        assert geometry_key(first[1]) == geometry_key(second[1])
        assert first[2]["family"] == family


def test_small_subpool_is_deterministic(small_pool):
    scenes, m1 = small_pool
    s2, m2 = pm.build_pool(seed=7, allocation=m1["allocation"], progress=False)
    assert pm.pool_keys(scenes) == pm.pool_keys(s2)
    assert [e["name"] for e in m1["scenes"]] == [e["name"] for e in m2["scenes"]]
    assert m1["pool_digest"] == m2["pool_digest"]


# ─── Phase-2 sample (slow, marked @pytest.mark.slow) ────────────────────────

@pytest.mark.slow
def test_pathmodule_status_matches_expect(full_pool):
    """Phase-2 sample: declared `expect` in params matches PathModule result."""
    scenes = full_pool[0]
    sample_by_family: dict = {}
    for _, raw, params in scenes:
        fam = params["family"]
        if fam not in sample_by_family and len(sample_by_family) < 8:
            sample_by_family[fam] = []
        if fam in sample_by_family and len(sample_by_family[fam]) < 8:
            sample_by_family[fam].append((_, raw, params))
    sampled = [s for group in sample_by_family.values() for s in group]
    failed = []
    statuses = []
    for name, raw, params in sampled:
        r = pm.audit_scene(name, raw, params)
        statuses.append(r.get("status"))
        if not r["ok"]:
            failed.append((name, params["family"], r.get("reason")))
        else:
            assert r["status"] == params["expect"], (name, r["status"], params["expect"])
    print("\n[phase2 sample] statuses: %s" % str(statuses))
    assert not failed, "\n".join(str(f) for f in failed)


def test_unreachable_family_stays_blocked(full_pool):
    scenes = full_pool[0]
    unreachable = [s for s in scenes if s[2]["family"] == sr.V44_UNREACHABLE]
    assert len(unreachable) == 80
    for name, raw, params in unreachable:
        r = pm.audit_scene(name, raw, params)
        assert r["ok"], (name, r.get("reason"))
        assert r["status"] in ("route_blocked", "no_goal_cells"), \
            "%s unexpected %s" % (name, r["status"])


def test_manifest_is_json_serializable(full_pool):
    _, manifest = full_pool
    blob = json.dumps(manifest, ensure_ascii=False)
    assert json.loads(blob)["total_scenes"] == 2300
