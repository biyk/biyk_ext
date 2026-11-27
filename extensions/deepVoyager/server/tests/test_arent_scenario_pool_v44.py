"""v4.4a full pool — preparatory-stage tests (2300 unique training geometries).

These tests cover the contract requested before any GPU generation:
  * 2300 scenes build;
  * all 2300 canonical geometry hashes are unique;
  * no overlap with holdout and with old v4.3/v4.4a train geometries;
  * no IndexError for the extended variant ranges;
  * valid start cells/targets, PathModule status matches expect;
  * declared-unreachable scenes are really unreachable;
  * generation is deterministic.
"""
import json

import pytest

from arent import scenario_pool_v44 as poolmod
from arent import scenario_route as sr
from arent.dagger_route import geometry_key
from arent.pathmodule import RouteStatus


@pytest.fixture(scope="module")
def pool():
    return poolmod.build_pool(seed=7, progress=False)


@pytest.fixture(scope="module")
def audited(pool):
    scenes, _manifest = pool
    rows = []
    for name, raw, params in scenes:
        rows.append((name, raw, params, poolmod.audit_scene(name, raw, params)))
    return rows


def test_total_scenes_and_unique_names(pool):
    scenes, manifest = pool
    assert len(scenes) == poolmod.TOTAL_SCENES == 2300
    assert manifest["total_scenes"] == 2300
    assert sum(manifest["allocation"].values()) == 2300
    names = [name for name, _raw, _params in scenes]
    assert len(set(names)) == 2300


def test_all_geometry_hashes_unique(pool):
    scenes, manifest = pool
    keys = poolmod.pool_keys(scenes)
    assert len(keys) == 2300
    assert len(set(keys)) == 2300
    assert len({entry["geometry_hash"] for entry in manifest["scenes"]}) == 2300


def test_holdout_guard_is_meaningful_and_has_no_overlap(pool):
    scenes, _manifest = pool
    hold = poolmod.holdout_keys()
    assert len(hold) >= 50, "holdout guard must contain real geometry"
    assert set(poolmod.pool_keys(scenes)) & set(hold) == set()


def test_old_train_guard_is_meaningful_and_has_no_overlap(pool):
    scenes, _manifest = pool
    old = poolmod.old_train_keys()
    assert len(old) >= 40, "v4.3/v4.4a guard must contain real geometry"
    assert set(poolmod.pool_keys(scenes)) & set(old) == set()


def test_no_index_errors_on_extended_ranges():
    # The two legacy builders used to crash at variant 5 / 6.
    for v in range(5, 21):
        name, raw, _params = sr.build_nav("nav_chokepoint_oa_train", v, 7)
        assert name.startswith(sr.NAV_PREFIX)
        assert raw["walls"]
    for v in range(6, 21):
        name, raw, _params = sr.build_train("duel_tiers", v, 7)
        assert name.startswith(sr.TRAIN_PREFIX)
        assert raw["walls"] == [] or isinstance(raw["walls"], list)
    # Every accepted pool variant must rebuild without errors.
    for family in sr.v44_families():
        for v in range(0, 12):
            name, raw, params = sr.build_v44(family, v, 7)
            assert name.startswith(sr.V44_PREFIX)
            assert params["family"] == family


def test_all_start_positions_and_targets_valid(audited):
    for name, raw, params, audit in audited:
        assert audit["ok"], "%s: %s" % (name, audit.get("reason"))
        rows, cols = params["field"]
        cells = [tuple(int(x) for x in t["cell"]) for t in raw["tokens"]]
        assert len(cells) == len(set(cells)), name
        for r, c in cells:
            assert 0 <= r < rows and 0 <= c < cols, name
        assert params["target"] in {t["id"] for t in raw["tokens"]}, name


def test_pathmodule_status_matches_expectation(audited):
    for name, _raw, params, audit in audited:
        expect = params["expect"]
        status = audit["status"]
        if expect == "route_found":
            assert status in ("route_found", "no_budget"), (name, status)
        elif expect == "already_in_goal":
            assert status == "already_in_goal", (name, status)
        elif expect in ("route_blocked", "unreachable"):
            assert status in ("route_blocked", "no_goal_cells"), (name, status)
        else:  # pragma: no cover - future families must declare expectation
            pytest.fail("unexpected expect %r in %s" % (expect, name))


def test_declared_unreachable_scenes_are_blocked(audited):
    rows = [(name, params, audit) for name, _raw, params, audit in audited
            if params["expect"] in ("route_blocked", "unreachable")]
    assert len(rows) == poolmod.ALLOCATION[sr.V44_UNREACHABLE] == 80
    for name, _params, audit in rows:
        assert audit["status"] in ("route_blocked", "no_goal_cells"), name


def test_generation_is_deterministic(pool):
    scenes, manifest = pool
    # 1) Every manifest entry rebuilds to the same name and geometry hash.
    for entry in manifest["scenes"]:
        name, raw, params = sr.build_v44(entry["family"], entry["variant"], manifest["seed"])
        assert name == entry["name"]
        assert geometry_key(raw) == entry["geometry_hash"]
        assert params["family"] == entry["family"]
    # 2) A small sub-pool built twice gives identical names/hashes/variants.
    small = {"nav_long_corridor": 6, "nav_chokepoint_oa_train": 4,
             "duel_distance": 4, sr.V44_UNREACHABLE: 3}
    first_scenes, first_manifest = poolmod.build_pool(seed=7, allocation=small,
                                                     progress=False)
    second_scenes, second_manifest = poolmod.build_pool(seed=7, allocation=small,
                                                       progress=False)
    assert poolmod.pool_keys(first_scenes) == poolmod.pool_keys(second_scenes)
    assert [s["name"] for s in first_manifest["scenes"]] == \
           [s["name"] for s in second_manifest["scenes"]]
    assert first_manifest["pool_digest"] == second_manifest["pool_digest"]


def test_manifest_is_json_serializable(pool):
    _scenes, manifest = pool
    blob = json.dumps(manifest, ensure_ascii=False)
    assert json.loads(blob)["total_scenes"] == 2300
