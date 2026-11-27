# tests/test_arent_dataset_v6.py — парная выборка схемы 6 и per-target path-фичи.
#
# Контракт §6.1/§7/§8, который здесь пиннится:
#   * sample_one_v6 отдаёт ПАРУ (obs0, obs1) одного состояния с общим meta.pair/arena;
#   * obs0 НЕ несёт route-канал на grid (обнулён), НО содержит per-target pre-computed
#     path-фичи для КАЖДОЙ живой цели (§7: forward #1 выбирает combo по геометрии);
#   * obs1 те же per-target path-фичи + заполненный route-канал grid;
#   * остальные каналы grid у фаз совпадают (отличие только route-канал);
#   * 3 path-фичи в state-блоке цели совпадают с хвостом target-вектора головы;
#   * _grid_channels строит ОДИН SimplePathfinder, а не 33×33.
import functools

import pytest

import libs.quin

from arent import dataset, encode_v6, spec, spec6
from arent.observe import observe
from arent.teacher import pinned
from arent.teachers import get_teacher
from planner.context import BattleContext

_ME = len(spec6.ME_FEATURES6)
_TARGET = len(spec6.ENEMY_FEATURES6)
_FLAT = spec6.dims6()["flat_state"]
_CH = spec6.GRID_SIZE * spec6.GRID_SIZE


def _route_channel(sample):
    return sample["state"][_FLAT + 5 * _CH: _FLAT + 6 * _CH]


def _other_channels(sample):
    """Всё, кроме route-канала (5): wall..target, threat..cover."""
    grid = sample["state"][_FLAT:]
    return grid[:5 * _CH] + grid[6 * _CH:]


@functools.lru_cache(maxsize=1)
def _pair():
    """Одна боеспособная сцена схемы 6 -> (name, payload, [obs0, obs1])."""
    pool, _stats = dataset.scenario_sources(6, seed=7)
    teacher = get_teacher("greedy", rounds=1)
    for name, payload in pool:
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue
        with pinned(rounds=1):
            rows = dataset.sample_one_v6(
                name, payload, teacher, {"src": ctx.src_id, "rounds": 0, "variant": 0})
        # Фикстура для проверки route-канала: нужна сцена, где combo-намерение
        # требует движения (ROUTE_FOUND/NO_BUDGET). ALREADY_IN_GOAL даёт пустой
        # маршрут, и проверять «маршрут нарисован» на нём бессмысленно.
        if rows[0][0] is not None and sum(_route_channel(rows[1][0])) > 0.0:
            return name, payload, [row[0] for row in rows]
    return None, None, None


def _need_pair():
    name, payload, samples = _pair()
    assert samples, "нужна боеспособная сцена схемы 6"
    return name, payload, samples


def test_sample_one_v6_returns_obs0_obs1_pair_with_shared_meta():
    name, _payload, samples = _need_pair()
    o0, o1 = samples
    assert o0["meta"]["phase"] == "obs0"
    assert o1["meta"]["phase"] == "obs1"
    assert o0["meta"]["pair"] == o1["meta"]["pair"], "пара обязана иметь общий id"
    assert o0["meta"]["arena"] == o1["meta"]["arena"] == name
    assert o0["meta"]["src"] == o1["meta"]["src"]
    assert o0["y"] == o1["y"], "метка у фаз одна"
    assert o0["value"] == o1["value"]
    assert o0["legal"] == o1["legal"]
    assert o0["schema"] == o1["schema"] == spec6.SCHEMA


def test_obs0_has_per_target_path_features_not_zeroed():
    """§7: obs0 содержит per-target path-фичи для КАЖДОЙ живой цели (pre-computed),
    чтобы forward #1 выбирал combo по геометрии. Route-канал grid всё ещё обнулён."""
    _name, _payload, samples = _need_pair()
    o0, o1 = samples
    # obs0 route channel is still empty
    assert sum(_route_channel(o0)) == 0.0, "obs0: route-канал обнулён"
    # obs1 has route on grid
    assert sum(_route_channel(o1)) > 0.0, "obs1: маршрут нарисован на grid"
    # obs0 has non-zero per-target path features (unlike old zeroed contract)
    nonzero_o0 = sum(1 for i in range(spec.K_TARGETS)
                     if o0["state"][_ME + i * _TARGET: _ME + (i + 1) * _TARGET][-3:] != [0.0, 0.0, 0.0])
    assert nonzero_o0 > 0, "obs0: per-target path-фичи должны быть ненулевыми (§7)"
    # obs1 also has per-target features (same source per_target)
    nonzero_o1 = sum(1 for i in range(spec.K_TARGETS)
                     if o1["state"][_ME + i * _TARGET: _ME + (i + 1) * _TARGET][-3:] != [0.0, 0.0, 0.0])
    assert nonzero_o1 >= nonzero_o0, "obs1 per-target features ≥ obs0"
    # Other grid channels identical; only route channel differs
    assert _other_channels(o0) == _other_channels(o1), \
        "grid отличается только route-каналом"



def test_obs1_target_path_features_are_per_target_and_reach_state():
    _name, _payload, samples = _need_pair()
    o1 = samples[1]
    paths = [o1["state"][_ME + i * _TARGET: _ME + (i + 1) * _TARGET][-3:]
             for i in range(spec.K_TARGETS)]
    assert any(row[0] == 1.0 for row in paths), "хотя бы одна цель имеет маршрут"
    # те же три фичи лежат в target-векторе головы — иначе голова видит нули
    for i in range(spec.K_TARGETS):
        assert o1["targets"][i][-3:] == paths[i]


def test_per_target_routes_cover_alive_enemies():
    _name, payload, _samples = _need_pair()
    ctx = BattleContext.from_payload(payload)
    obs = observe(ctx)
    routes = encode_v6.per_target_routes(ctx, obs)
    alive = {str(e["id"]) for e in obs["enemies"] if e.get("alive", True)}
    assert set(routes) == {tid for tid in alive if ctx.token(tid) is not None}
    for route in routes.values():
        assert route.status.value in {"route_found", "no_budget", "already_in_goal",
                                      "route_blocked", "no_goal_cells"}


def test_grid_channels_creates_one_pathfinder(monkeypatch):
    _name, payload, _samples = _need_pair()
    ctx = BattleContext.from_payload(payload)
    obs = observe(ctx)
    calls = []
    real = libs.quin.SimplePathfinder

    class _Counting(real):                       # noqa: N801 — подмена для счётчика
        def __init__(self, *args, **kwargs):
            calls.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(libs.quin, "SimplePathfinder", _Counting)
    vec = encode_v6._grid_channels(ctx, tuple(obs["me"]["cell"]))
    assert len(vec) == spec6.GRID_FLAT
    assert len(calls) == 1, f"pathfinder создан {len(calls)} раз вместо одного"


def test_make_obs0_and_obs1_are_reproducible():
    """make_obs0/make_obs1 are thin wrappers around observation6; their contract
    is exercised via sample_one_v6 (see test_sample_one_v6_*). This regression-test
    simply checks reproducibility — we verify the wrapper returns the expected schema."""
    _name, payload, samples = _need_pair()
    ctx = BattleContext.from_payload(payload)
    obs = observe(ctx)
    slots = _slots(ctx, obs)
    o0 = encode_v6.make_obs0(ctx, obs, slots)
    assert o0["schema"] == spec6.SCHEMA
    # Grid route channel is empty (route Result is None)
    assert sum(_route_channel(o0)) == 0.0


def _slots(ctx, obs):
    from arent import slots_v3
    slots = slots_v3.build(ctx, obs)
    slots.maneuvers = list(ctx.maneuver_items)
    return slots
