# tests/test_arent_dagger_route.py — малая DAgger-итерация маршрутного скилла (schema 5).
#
# Контрольные точки:
#   • резерв (BC 7..46, holdout 100/200) не принимается как seed DAgger;
#   • геометрия DAgger-сцен доказуемо не пересекается с резервом (по отпечатку, не по имени);
#   • эксперт RouteTeacher размечает посещённое состояние в пример схемы 5 с roundtrip;
#   • collect сохраняет происхождение (сцена/семейство/вариант/seed/geometry_key) и согласие;
#   • save_dagger пишет сайдкар .meta.json; merge_with_bc дедуплицирует и отдаёт приоритет DAgger.
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from arent import backend, dagger_route, dataset, encode_v5, net, observe, slots_v3  # noqa: E402
from arent import spec5  # noqa: E402
from planner.context import BattleContext  # noqa: E402
from planner.sim import Simulation  # noqa: E402

SEED = 300


@pytest.fixture(scope="module")
def scenes():
    return dagger_route.route_scenes(seed=SEED, limit=2)


@pytest.fixture(scope="module")
def pure_policy():
    cfg = net.default_config()
    cfg.schema = spec5.SCHEMA
    policy = backend.build(cfg, kind="pure")
    policy.name = "pure_schema5"
    return policy


def _state(scene):
    from playground import arena

    name, raw, _params = scene
    payload = arena.build_payload(raw, name)
    return Simulation.of(BattleContext.from_payload(payload), env_seed=dagger_route._env_seed(name))


class TestReservedGuard:
    @pytest.mark.parametrize("seed", [7, 46, 100, 200])
    def test_reserved_seed_raises(self, seed):
        with pytest.raises(ValueError):
            dagger_route.route_scenes(seed=seed, limit=1)

    def test_reserved_geometry_is_seed_independent(self):
        """Геометрия не зависит от seed: у всех резервных seed один и тот же набор карт."""
        keys = {s: set(dagger_route.reserved_keys_for(s)) for s in (7, 46, 100, 200)}
        assert keys[7] and keys[7] == keys[46] == keys[100] == keys[200]

    def test_route_scenes_have_new_geometries(self, scenes):
        reserved = dagger_route.reserved_geometry()
        keys = [dagger_route.geometry_key(raw) for _n, raw, _p in scenes]
        assert len(set(keys)) == len(keys)          # внутри DAgger-набора карты разные
        assert not (set(keys) & set(reserved))      # и ни одна не повторяет резерв

    def test_route_scenes_provenance(self, scenes):
        for name, _raw, params in scenes:
            assert name.startswith("dg_route_")
            assert name.endswith(f"_s{SEED}")
            assert params["family"] in name
            prov = dagger_route.scene_provenance(SEED, _raw, params)
            assert prov["seed"] == SEED
            assert prov["geometry_key"] == dagger_route.geometry_key(_raw)
            assert prov["geometry"]["walls"]


class TestExpertLabel:
    def test_expert_label_roundtrips_to_sample(self, scenes):
        name, raw, params = scenes[0]
        state = _state(scenes[0])
        labeled = dagger_route.expert_label(state)
        assert labeled is not None and labeled.actions
        sample, reason = dataset.sample_from_labeled_v5(
            name, labeled, {"dagger": True}, state.initiative_order, resources=state.units)
        assert reason == "ok"
        assert sample["schema"] == spec5.SCHEMA
        assert sample["meta"]["actions"] == [a.to_dict() for a in labeled.actions]
        dataset.assert_compatible(sample)

    def test_label_decode_matches_expert_actions(self, scenes):
        """Независимая проверка roundtrip: label_of_v5 -> decode_v5 == действия эксперта."""
        state = _state(scenes[0])
        labeled = dagger_route.expert_label(state)
        ctx = labeled.ctx
        obs = observe.observe(ctx)
        slots = slots_v3.build(ctx, obs)
        slots.maneuvers = list(ctx.maneuver_items)
        slots_v3.ensure_plan(slots, ctx, labeled.actions)
        label = slots_v3.label_of_v5(ctx, slots, labeled.actions)
        assert label is not None
        assert [a.to_dict() for a in slots_v3.decode_v5(slots, label)] == \
               [a.to_dict() for a in labeled.actions]

    def test_learner_actions_are_decodable(self, scenes, pure_policy):
        state = _state(scenes[0])
        actions = dagger_route.learner_actions(state, pure_policy)
        assert isinstance(actions, list)
        for action in actions:
            assert action.action in ("move", "target", "use")


class TestCollect:
    def test_collect_records_provenance_and_agreement(self, scenes, pure_policy):
        samples, stats = dagger_route.collect(pure_policy, scenes[:1], rounds_max=2, seed=SEED)
        assert stats["visited"] == 2
        assert stats["kept"] >= 1
        assert stats["kept"] == len(samples)
        assert stats["agreement"]["steps"] == 2
        assert 0.0 <= stats["agreement"]["rate"] <= 1.0
        assert stats["agreement"]["mean_dest_gap"] is not None
        scene_row = stats["scenes"][0]
        assert scene_row["visited"] == 2
        assert len(scene_row["trace"]) == 2
        assert scene_row["trace"][0]["expert_dest"]
        assert scene_row["trace"][0]["dest_gap"] is not None
        assert scene_row["geometry"]["walls"]
        for sample in samples:
            meta = sample["meta"]
            assert meta["dagger"] is True
            assert meta["scene"] == scene_row["scene"]
            assert meta["family"] == scene_row["family"]
            assert meta["seed"] == SEED
            assert meta["geometry_key"] == scene_row["geometry_key"]
            dataset.assert_compatible(sample)
            assert sample["meta"]["actions"]

    def test_save_dagger_writes_sidecar(self, tmp_path, scenes, pure_policy):
        samples, stats = dagger_route.collect(pure_policy, scenes[:1], rounds_max=1, seed=SEED)
        path = dagger_route.save_dagger(samples, stats, str(tmp_path / "dagger.jsonl"))
        assert os.path.exists(path)
        side = json.load(open(path + ".meta.json", encoding="utf-8"))
        assert side["dagger"] is True and side["teacher"] == "routeteacher"
        assert side["geometry_guard"]["reserved_fingerprints"] >= 1
        assert side["geometry_guard"]["reserved_scenes"] >= 8


class TestMerge:
    def test_merge_dedups_and_prefers_dagger(self):
        base = {"schema": 5, "state": [0.1, 0.2], "cells": [[0.0]], "targets": [[0.0]],
                "weapons": [[0.0]], "mask": {}, "y": {"plan": 0}}
        dagger = copy.deepcopy(base)
        dagger["value"] = 0.9
        bc = copy.deepcopy(base)
        bc["value"] = 0.1
        other = copy.deepcopy(base)
        other["state"] = [0.3, 0.4]
        merged, info = dagger_route.merge_with_bc([bc, other], [dagger])
        assert info == {"bc": 2, "bc_unique": 2, "dagger": 1, "dagger_unique": 1,
                        "overlap": 1, "merged": 2}
        assert merged[0] is dagger and merged[0]["value"] == 0.9
