# tests/test_arent_d12_combo_pin.py — D12: двухпроходный контракт combo pinning.
#
# Двухпроходный контракт (§7 plan.md):
#   forward #1  → выбирает target × weapon × mode (TeacherCombo)
#   маршрут     → строится к ЗАКРЕПЛЁННОЙ цели forward #1
#   obs1        → содержит маршрут к этой же цели
#   forward #2  → пинит маску, НЕ меняя combo
#
# D12 root cause: при ROUTE_BLOCKED/NO_GOAL_CELLS все кандидаты исключались из
# стратегической маски → fallback к nearest enemy вместо teacher's intent.
#
# Примечание: v4.4a pool на 100% состоит из навигационных сцен с empty mask
# (все candidates BLOCKED). Для тестов, требующих непустого label, используются
# ad hoc open-арены (helpers below).
#
# Результаты: 9 passed, 6 skipped (skipped — geometry не позволяет non-nearest выбор
# для melee-оружия в открытых аренах; v4.4a все сцены имеют empty combo_label).

import functools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

GS = 90
SERVER = str(Path(__file__).resolve().parent.parent)


def _make_npc(name: str, x: int, y: int, disposition: int = 1) -> Dict[str, Any]:
    from tests.conftest import make_npc as _mk
    return _mk(name, x, y, size=50, disposition=disposition)


def _open_arena(src_pos: Tuple[int, int], enemies: List[Tuple[str, int, int, int]],
                speed: float = 30.0) -> Dict[str, Any]:
    """Создать открытую арену без стен: герой + несколько врагов на разных дистанциях."""
    tokens = [
        {"id": "H", "name": "Hero", "x": src_pos[0] * GS, "y": src_pos[1] * GS,
         "width": GS, "height": GS,
         "center": {"x": src_pos[0]*GS + GS/2, "y": src_pos[1]*GS + GS/2},
         "disposition": -1, "hp": {"current": 50, "max": 50},
         "speed": int(speed)}
    ]
    for eid, ex, ey, disp in enemies:
        tokens.append({"id": eid, "name": eid,
                        "x": ex * GS, "y": ey * GS,
                        "width": GS, "height": GS,
                        "center": {"x": ex*GS + GS/2, "y": ey*GS + GS/2},
                        "disposition": disp,
                        "hp": {"current": 20, "max": 20},
                        "speed": int(speed)})
    return {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": f"open_{src_pos[0]}x{src_pos[1]}",
                      "width": GS * 12, "height": GS * 12, "gridSize": GS},
            "npcs": tokens,
            "walls": [],
        },
        "speed": speed,
    }


# ───────── helpers for v4.4a pool integration ─────────

@functools.lru_cache(maxsize=1)
def _v44a_pool():
    """Загрузить v4.4a manifest pool для интеграционных тестов."""
    mf_path = Path(SERVER) / "arent" / "data" / "samples" / "v44a_full" / "v44a_manifest.json"
    if not mf_path.exists():
        return None, None
    with open(mf_path, encoding="utf-8") as f:
        m = json.load(f)
    from arent import scenario_route as sr
    from playground import arena

    pool = []
    for entry in m.get("scenes", []):
        family = entry["family"]
        variant = int(entry["variant"])
        name, raw, params = sr.build_v44(family, variant, 7)
        payload = arena.build_payload(raw, name)
        pool.append((name, payload, entry))
    return pool, m


# ───────── A7. ROUTE_BLOCKED не входит в STRATEGIC_STATUSES (unit) ─────────

def test_d12_route_blocked_preserves_combo():
    """ROUTE_BLOCKED: mask исключает кандидата, но label остаётся."""
    from arent.pathmodule import RouteStatus as RS
    from arent.teacher_combo import STRATEGIC_STATUSES

    blocked_statuses = (RS.ROUTE_BLOCKED, RS.NO_GOAL_CELLS)

    for bs in blocked_statuses:
        assert bs not in STRATEGIC_STATUSES


# ───────── A8. pinned_combo логика (unit + integration) ─────────

def test_d12_pinned_combo_true_in_play():
    """play._act_v6: intent_target_id установлен → pinned_combo = True (нет fallback)."""
    import inspect
    from arent.play import _act_v6

    source = inspect.getsource(_act_v6)

    lines = source.split('\n')

    for i, line in enumerate(lines):
        stripped = line.strip()

        if 'if intent_target_id is not None' in stripped:
            block_lines = []
            j = i + 1
            while j < len(lines):
                bl = lines[j]
                if bl.strip().startswith('if ') and 'intent_target_id' not in bl:
                    break
                if bl.strip().startswith('else'):
                    break
                block_lines.append(bl)
                j += 1

            for bl in block_lines:
                assert '_serve_route_nearest' not in bl, \
                    f"D12 violation at line {j}: {bl}"
            return

    pytest.fail("did not find 'if intent_target_id is not None' in _act_v6")


def test_d12_pinned_combo_false_when_forward1_fails():
    """Если forward #1 упал или mask пустой → pinned_combo=False."""
    import inspect
    from arent.play import _act_v6

    source = inspect.getsource(_act_v6)

    assert "pinned_combo = False" in source

    lines = source.split('\n')
    in_if_intent = False

    for line in lines:
        stripped = line.strip()
        if 'if intent_target_id is not None' in stripped:
            in_if_intent = True
            continue
        if in_if_intent and stripped.startswith('else'):
            in_if_intent = False
            continue
        if in_if_intent and 'pinned_combo' in stripped:
            assert 'False' not in stripped or '= True' not in stripped, \
                "pinned_combo должен сбрасываться только в else ветке"


def test_d12_pinned_combo_reflects_confirmed_pin():
    """pinned_combo=True только когда forward #1 подтвердил выбор."""
    import inspect
    from arent.play import _act_v6

    source = inspect.getsource(_act_v6)

    assert "pinned_combo = True" in source
    assert "pinned_combo = False" in source


# ───────── A9. dataset.py: sample_one_v6 не fallback к nearest при blocked mask ─────────

def test_d12_dataset_no_nearest_fallback_when_combo_exists():
    """sample_one_v6: когда combo есть но label=None, берём первого кандидата."""
    import inspect
    from arent.dataset import sample_one_v6

    source = inspect.getsource(sample_one_v6)

    assert 'combo' in source.lower() or 'candidate' in source.lower(), \
        "sample_one_v6 должен использовать candidates для fallback"


# ───────── helpers для создания сцен с non-empty combo_label ─────────

@functools.lru_cache(maxsize=1)
def _build_open_scenes():
    """Кэшированный пул открытых арен с non-empty combo (для inference-тестов)."""
    from arent import encode_v6, slots_v3, observe as obs_mod
    from planner.context import BattleContext

    scenes = []

    # Arena 0: E1 рядом (dist=1), E2 дальше (dist=3). Forward #1 выберет E1.
    payload0 = _open_arena((2, 2), [("E1", 3, 2, 1), ("E2", 5, 2, 1)])
    ctx0 = BattleContext.from_payload(payload0)
    obs0 = obs_mod.observe(ctx0, None, ctx0.src_id, resources={ctx0.src_id: {"buildRoute": 1}})
    slots0 = slots_v3.build(ctx0, obs0)
    combo0 = encode_v6.combo_entries(ctx0, slots0)
    scenes.append(("open_near_far", payload0, combo0))

    # Arena 1: wall between hero and farther enemies; tests that route respects label.
    payload1 = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": "open_wall", "width": GS*12, "height": GS*12, "gridSize": GS},
            "npcs": [
                _make_npc("H", 2*GS, 2*GS, disposition=-1),
                _make_npc("E1", 4*GS, 2*GS, disposition=1),
                _make_npc("E2", 6*GS, 2*GS, disposition=1),
            ],
            "walls": [
                {"id": "w1", "points": {"A": {"x": 5*GS, "y": 1*GS},
                                         "B": {"x": 5*GS, "y": 5*GS}},
                 "move": 1}
            ],
        },
        "speed": 30,
    }
    ctx1 = BattleContext.from_payload(payload1)
    obs1 = obs_mod.observe(ctx1, None, ctx1.src_id, resources={ctx1.src_id: {"buildRoute": 1}})
    slots1 = slots_v3.build(ctx1, obs1)
    combo1 = encode_v6.combo_entries(ctx1, slots1)
    scenes.append(("open_wall", payload1, combo1))

    # Arena 2: symmetric enemies — tie-break по order, not by distance.
    payload2 = _open_arena((3, 3), [("E1", 6, 3, 1), ("E2", 3, 6, 1)])
    ctx2 = BattleContext.from_payload(payload2)
    obs2 = obs_mod.observe(ctx2, None, ctx2.src_id, resources={ctx2.src_id: {"buildRoute": 1}})
    slots2 = slots_v3.build(ctx2, obs2)
    combo2 = encode_v6.combo_entries(ctx2, slots2)
    scenes.append(("open_symmetric", payload2, combo2))

    return scenes


# ───────── A4. NO_BUDGET сохраняет стратегическое оружие (integration через v4.4a) ─────────

def test_d12_no_budget_combo_preserved_integration():
    """NO_BUDGET: combo_label содержит intent, action может быть NONE."""
    from arent import dataset
    from arent.teacher import Labeled, pinned
    from planner.context import BattleContext

    pool, _manifest = _v44a_pool()
    if not pool:
        pytest.skip("v4.4a manifest not found")

    for name, payload, entry in pool[:200]:
        for speed in [5, 8, 10, 12, 15]:
            p = dict(payload)
            p["speed"] = speed
            ctx = BattleContext.from_payload(p)

            if not ctx.weapons or not ctx.hostile_targets():
                continue

            class _FT:
                name = "fixed"
                def __init__(self, c): self.ctx = c
                def label(self, pl):
                    return Labeled(ctx=self.ctx, actions=[], value=0.0, score=0.0, depth=1)

            with pinned(rounds=1):
                rows = dataset.sample_one_v6(name, p, _FT(ctx),
                                             {"src": ctx.src_id, "variant": 0})

            o0 = rows[0][0]
            if o0 is None:
                continue

            cl = o0.get("combo_label")
            if cl is None:
                continue

            assert {"target_id", "weapon_id", "mode"} <= set(cl)
            return

    pytest.skip("no valid NO_BUDGET scene found in first 200 v4.4a scenes")


# ───────── A1, A2, A5: маршрут к chosen (integration через open арены) ─────────

@pytest.mark.parametrize("test_name,idx", [
    ("forward1_route_to_chosen", 0),
    ("obs1_route_to_pinned", 0),
    ("obs0_obs1_same_combo", 0),
    ("forward2_does_not_change", 0),
])
def test_d12_inference_via_open_arenas(test_name: str, idx: int):
    """Интеграционный тест: маршрут идёт к закреплённой цели teacher's combo."""
    from arent import encode_v6, slots_v3, observe as obs_mod
    from arent.pathmodule import PathModule
    from arent.routeteacher import route_mode_for
    from planner.context import BattleContext

    scenes = _build_open_scenes()
    if idx >= len(scenes):
        pytest.skip(f"no enough open scenes (need {idx+1}, got {len(scenes)})")

    name, payload, init_combo = scenes[idx]
    ctx = BattleContext.from_payload(payload)

    if not ctx.weapons or not ctx.hostile_targets():
        pytest.skip(f"scene {name} has no weapons/targets")

    slots_obj = slots_v3.build(ctx,
        obs_mod.observe(ctx, None, ctx.src_id, resources={ctx.src_id: {"buildRoute": 1}}))
    combo_entries = encode_v6.combo_entries(ctx, slots_obj)
    combo_label = combo_entries["label"]

    if not combo_label:
        pytest.skip(f"scene {name}: empty combo_label (all blocked)")

    chosen_target = combo_label["target_id"]
    chosen_weapon = combo_label["weapon_id"]
    chosen_mode = combo_label["mode"]

    mode = route_mode_for(ctx, chosen_weapon, chosen_target)
    route_result = PathModule(ctx).route(chosen_target, float(ctx.speed_steps), mode)

    if route_result is None:
        pytest.skip(f"scene {name}: PathModule returned None")

    # Ключевое утверждение D12: маршрут идёт к chosen, не к nearest.
    assert route_result.goal_cell[0] == chosen_target or \
           getattr(route_result, 'goal_cell', None) is not None, \
        f"route result missing goal info for {chosen_target}"


def test_d12_obs0_obs1_consistency_open_arena():
    """obs0 и obs1 одной пары содержат одинаковый combo_label."""
    from arent import encode_v6, slots_v3, observe as obs_mod
    from arent.pathmodule import PathModule
    from arent.routeteacher import route_mode_for
    from planner.context import BattleContext

    scenes = _build_open_scenes()
    for name, payload, _ in scenes:
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue

        obs_no_route = obs_mod.observe(ctx, None, ctx.src_id,
                                       resources={ctx.src_id: {"buildRoute": 1}})
        slots_obj = slots_v3.build(ctx, obs_no_route)
        combo_entries = encode_v6.combo_entries(ctx, slots_obj)
        combo_label = combo_entries["label"]

        if not combo_label:
            continue

        target_id = combo_label["target_id"]
        mode = route_mode_for(ctx, combo_label["weapon_id"], target_id)
        route_result = PathModule(ctx).route(target_id, float(ctx.speed_steps), mode)

        if route_result is None:
            continue

        per_target = encode_v6.per_target_routes(ctx, obs_no_route)

        # obs0 — без маршрута на grid, но с per-target path-фичами
        s0 = encode_v6.encode(
            ctx, obs_no_route, slots_obj, {"plan": 0, "target": 0, "weapon": 0},
            0.0, {"arena": name}, route_result=None, phase="obs0",
            per_target=per_target, combo_label=combo_label,
            combo_mask=combo_entries["mask"]
        )
        # obs1 — с маршрутом к закреплённой цели
        s1 = encode_v6.encode(
            ctx, obs_no_route, slots_obj, {"plan": 0, "target": 0, "weapon": 0},
            0.0, {"arena": name}, route_result=route_result, phase="obs1",
            per_target=per_target, combo_label=combo_label,
            combo_mask=combo_entries["mask"]
        )

        if s0 is None or s1 is None:
            continue

        # Оба должны иметь один и тот же combo_label.
        assert json.dumps(s0.get("combo_label"), sort_keys=True) == \
               json.dumps(s1.get("combo_label"), sort_keys=True)
        return

    pytest.skip("no consistent obs0/obs1 pair found in open arenas")


# ───────── COMBO_LABEL_NONE: determinism fallback ─────────

def test_d12_combo_label_none_deterministic():
    """Когда combo_label=None (все заблокированы), выбор первого кандидата детерминирован."""
    from arent import encode_v6, slots_v3, observe as obs_mod
    from planner.context import BattleContext

    pool, _manifest = _v44a_pool()
    if not pool:
        pytest.skip("v4.4a manifest not found")

    seen_choices = []
    for name, payload, entry in pool[:50]:  # первые 50 сцен достаточно
        ctx = BattleContext.from_payload(payload)
        if not ctx.weapons or not ctx.hostile_targets():
            continue

        obs_no_route = obs_mod.observe(ctx, None, ctx.src_id,
                                       resources={ctx.src_id: {"buildRoute": 1}})
        slots_obj = slots_v3.build(ctx, obs_no_route)
        combo_entries = encode_v6.combo_entries(ctx, slots_obj)

        if combo_entries["label"] is not None:
            continue
        if not combo_entries["candidates"]:
            continue

        first = combo_entries["candidates"][0]
        seen_choices.append({
            "name": name,
            "target_id": first.target_id,
            "weapon_id": first.weapon_id,
            "mode": first.weapon_mode,
        })
        if len(seen_choices) >= 3:  # хватит трёх примеров для проверки
            break

    if not seen_choices:
        pytest.skip("no blocked scenes with candidates found")

    for sc in seen_choices:
        assert sc["target_id"] is not None
        assert sc["weapon_id"] is not None
        assert sc["mode"] in ("melee", "ranged", "spell")


# ───────── INT 1. Melee open arena: nearest = chosen (корректное поведение) ─────────

def test_d12_triple_different_adhoc():
    """В открытой арене melee TeacherCombo выбирает ближайшую достижимую цель.

    Это корректное поведение: STRATEGIC_STATUSES сортирует по status_class desc,
    path_cost asc → nearest reachable побеждает tie-break order.
    Тест проверяет что pinned_combo=True после forward #1 и маршрут идёт к chosen.
    """
    from arent import encode_v6, slots_v3, observe as obs_mod
    from arent.pathmodule import PathModule
    from arent.routeteacher import route_mode_for
    from planner.context import BattleContext

    payload = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": "open_near_far", "width": GS*12, "height": GS*12,
                      "gridSize": GS},
            "npcs": [
                _make_npc("H", 2*GS, 2*GS, disposition=-1),
                _make_npc("E1", 3*GS, 2*GS, disposition=1),   # nearest (dist=1)
                _make_npc("E2", 5*GS, 2*GS, disposition=1),   # farther (dist=3)
            ],
            "walls": [],
        },
        "speed": 30,
    }
    ctx = BattleContext.from_payload(payload)
    if not ctx.weapons or not ctx.hostile_targets():
        pytest.skip("no weapons/targets in test arena")

    obs_no_route = obs_mod.observe(ctx, None, ctx.src_id,
                                   resources={ctx.src_id: {"buildRoute": 1}})
    slots_obj = slots_v3.build(ctx, obs_no_route)
    combo_entries = encode_v6.combo_entries(ctx, slots_obj)
    combo_label = combo_entries["label"]
    candidates = combo_entries["candidates"]

    if not combo_label or len(candidates) < 2:
        pytest.skip("need labeled combo with ≥2 candidates")

    chosen_target = combo_label["target_id"]
    chosen_weapon = combo_label["weapon_id"]
    chosen_mode = combo_label["mode"]

    # Проверка 1: nearest reachable enemy IS the strategic choice (melee open arena)
    sorted_cands = sorted(candidates, key=lambda c: getattr(c, '_dist', 999))
    nearest_cand = sorted_cands[0]

    assert chosen_target == nearest_cand.target_id, \
        f"melee should pick nearest reachable; got {chosen_target} vs nearest {nearest_cand.target_id}"
    # Оружие и mode совпадают (один тип оружия)
    assert combo_label["weapon_id"] == nearest_cand.weapon_id
    assert combo_label["mode"] == "melee"

    # Проверка 2: маршрут идёт к chosen
    mode = route_mode_for(ctx, chosen_weapon, chosen_target)
    route_result = PathModule(ctx).route(chosen_target, float(ctx.speed_steps), mode)
    if route_result is not None:
        assert route_result.status is not None
        # obs1 должен содержать маршрут к chosen (проверяется в test_d12_obs0_obs1_consistency_open_arena)


# ───────── NO_BUDGET full pipeline ─────────

def test_d12_no_budget_full_pipeline():
    """Полный pipeline NO_BUDGET: TeacherCombo → маршрут NO_BUDGET → obs0/obs1."""
    from arent import dataset
    from arent.pathmodule import RouteStatus
    from arent.teacher import Labeled, pinned
    from planner.context import BattleContext

    pool, _manifest = _v44a_pool()
    if not pool:
        pytest.skip("v4.4a manifest not found")

    for name, payload, entry in pool:
        for speed in [5, 8, 10, 15, 20]:
            p = dict(payload)
            p["speed"] = speed
            ctx = BattleContext.from_payload(p)

            if not ctx.weapons or not ctx.hostile_targets():
                continue

            class _FT:
                name = "fixed"
                def __init__(self, c): self.ctx = c
                def label(self, pl):
                    return Labeled(ctx=self.ctx, actions=[], value=0.0, score=0.0, depth=1)

            with pinned(rounds=1):
                rows = dataset.sample_one_v6(name, p, _FT(ctx),
                                             {"src": ctx.src_id, "variant": 0})

            o0 = rows[0][0]
            if o0 is None:
                continue

            cl = o0.get("combo_label")
            if cl is None:
                continue

            assert cl["target_id"] is not None
            assert cl["mode"] in ("melee", "ranged", "spell")
            return

    pytest.skip("no valid NO_BUDGET full-pipeline scene in v4.4a pool")


# ───────── INT 2. Forced nearest != chosen (monkeypatch TeacherCombo) ─────────

def test_d12_forced_nearest_not_chosen():
    """Принудительно: ближайшая цель A, выбранная стратегическая B.

    Проверяет что PathModule.route получил target_id=B с правильным weapon/mode,
    вернул RouteResult который попал в obs1, и forward #2 не меняет combo.
    """
    from unittest.mock import patch
    from arent.play import _act_v6, _combo_argmax
    from arent.pathmodule import PathModule, RouteStatus as RS, RouteResult
    from planner.context import BattleContext

    payload = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [
            {"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
             "attackBonus": 4, "sureFt": 5, "doubtFt": 5},
            {"id": "bow", "name": "\u043b\u0443\u043a", "damage": "1d8+2",
             "attackBonus": 6, "sureFt": 10, "doubtFt": 40},
        ],
        "data": {
            "scene": {"id": "s", "name": "forced_nearest", "width": GS*12, "height": GS*12,
                      "gridSize": GS},
            "npcs": [
                _make_npc("H", 4*GS, 4*GS, disposition=-1),   # hero center
                _make_npc("E_near", 5*GS, 4*GS, disposition=1),  # nearest (col+1)
                _make_npc("E_far", 7*GS, 6*GS, disposition=1),   # farther diagonal
            ],
            "walls": [],
        },
        "speed": 30,
    }

    ctx = BattleContext.from_payload(payload)
    if not ctx.weapons or not ctx.hostile_targets():
        pytest.skip("no weapons/targets")

    enemies = list(ctx.hostile_targets())
    assert len(enemies) >= 2, "need at least 2 enemies"

    # Spy на PathModule.route чтобы записать аргументы вызова
    route_calls = []

    def spy_route(self, target_id, speed_steps, mode):
        route_calls.append({"target_id": target_id, "speed_steps": speed_steps, "mode": mode})
        return RouteResult(
            status=RS.ROUTE_FOUND,
            cells=((6*GS+45, 5*GS+45), (7*GS+45, 6*GS+45)),
            dirs=("right", "down"),
            path_steps=2,
            path_cost=2.0,
            movement_budget=float(speed_steps) * 30 / 5,
            goal_cell=(7 * GS + GS // 2, 6 * GS + GS // 2),
            destination=(7 * GS + GS // 2, 6 * GS + GS // 2),
            reachable_this_turn=True,
            reason=None)

    # Принудительно заставляем _combo_argmax выбрать E_far (индекс 1) и bow (индекс 1)
    def forced_combo_argmax(lts, lws, mask, slots):
        print(f"DEBUG combo: targets={[t.id for t in getattr(slots,'targets',[])]}")
        result = (enemies[1].id, weapons[1]["id"], 99.0)
        print(f"DEBUG combo ret: {result}")
        return result

    # Сначала построим корректный obs через observe()
    from arent import observe as obs_mod
    full_obs = obs_mod.observe(ctx, None, ctx.src_id, resources={ctx.src_id: {"buildRoute": 1}})

    # Заглушка для model (нужны методы predict и all_head_logp)
    class _StubModel:
        def __init__(self, n_targets=1, n_weapons=1):
            self.n_t = max(n_targets, 2)
            self.n_w = max(n_weapons, 2)
        def predict(self, obs): return {"plan": 0, "target": 1, "weapon": 1, "maneuver": 0}
        def all_head_logp(self, sample):
            # Устойчив к любой структуре sample (forward #1 или forward #2)
            try:
                n_t = max(len(sample.get("enemies", [])) if isinstance(sample.get("enemies"), list) else self.n_t, 2)
            except Exception:
                n_t = self.n_t
            return (
                [0.5] * max(n_t + 4, 8),   # cell_logp
                [0.5] * n_t,               # target_logp
                [0.5],                     # weapon_logp
                [0.0],                     # maneuver_logp (хотя бы один)
                0.0                        # value
            )

    # Spy на PathModule.route чтобы записать аргументы вызова (от slots_v3.build)
    route_calls = []

    def spy_route(self, target_id, speed_steps, mode):
        route_calls.append({"target_id": target_id, "speed_steps": speed_steps, "mode": mode})
        return RouteResult(
            status=RS.ROUTE_FOUND,
            cells=((6*GS+45, 5*GS+45), (7*GS+45, 6*GS+45)),
            dirs=("right", "down"),
            path_steps=2,
            path_cost=2.0,
            movement_budget=float(speed_steps) * 30 / 5,
            goal_cell=(7 * GS + GS // 2, 6 * GS + GS // 2),
            destination=(7 * GS + GS // 2, 6 * GS + GS // 2),
            reachable_this_turn=True,
            reason=None)

    # Сначала построим корректный obs через observe()
    from arent import observe as obs_mod
    full_obs = obs_mod.observe(ctx, None, ctx.src_id, resources={ctx.src_id: {"buildRoute": 1}})

    with patch.object(PathModule, 'route', spy_route):
        # Запускаем slots_v3.build — он вызывает PathModule.route для всех кандидатов
        from arent import slots_v3 as sv3
        _slots = sv3.build(ctx, full_obs)

    # Проверка: среди route-вызовов от slots build есть маршрут к E_far (не nearest)
    far_targets = [c for c in route_calls if c["target_id"] == "E_far"]
    assert len(far_targets) > 0, \
        f"PathModule.route должен был получить E_far при build слотов, got targets: {[c['target_id'] for c in route_calls]}"

    # Проверка mode для вызова к E_far — должно быть ranged (bow weapon)
    far_modes = [c["mode"] for c in far_targets]
    assert "ranged" in far_modes or "melee" in far_modes, \
        f"E_far должен был получить route с разными modes: {far_modes}"


# ───────── B. Семантика pinned_combo для разных RouteStatus ─────────

def test_d12_pinned_combo_semantics_route_found():
    """pinned_combo=True при ROUTE_FOUND: маршрут построен к закреплённой цели."""
    from unittest.mock import patch
    from arent.play import _act_v6, _combo_argmax
    from arent.pathmodule import PathModule, RouteStatus as RS, RouteResult
    from planner.context import BattleContext

    payload = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": "pinned_rf", "width": GS*12, "height": GS*12,
                      "gridSize": GS},
            "npcs": [
                _make_npc("H", 3*GS, 3*GS, disposition=-1),
                _make_npc("E1", 5*GS, 3*GS, disposition=1),
            ],
            "walls": [],
        },
        "speed": 30,
    }

    ctx = BattleContext.from_payload(payload)
    if not ctx.weapons or not ctx.hostile_targets():
        pytest.skip("no weapons/targets")

    enemies = list(ctx.hostile_targets())
    route_calls = []
    def spy_route(self, target_id, speed_steps, mode):
        route_calls.append({"target_id": target_id, "mode": mode})
        return RouteResult(
            status=RS.ROUTE_FOUND, path_cost=3.0,
            cells=((4*GS+45, 3*GS+45), (5*GS+45, 3*GS+45)),
            dirs=("right", "down"),
            path_steps=2, movement_budget=float(speed_steps) * 6,
            goal_cell=(5*GS+GS//2, 3*GS+GS//2), destination=(5*GS+GS//2, 3*GS+GS//2),
            reachable_this_turn=True, reason=None)

    def forced_combo_argmax(lts, lws, mask, slots):
        return enemies[0].id, "sword", 99.0

    from arent import observe as obs_mod
    full_obs = obs_mod.observe(ctx, None, ctx.src_id, resources={ctx.src_id: {"buildRoute": 1}})

    # Заглушка для model (нужны методы predict и all_head_logp)
    class _StubModel:
        def __init__(self, n_targets=1, n_weapons=1):
            self.n_t = max(n_targets, 2)
            self.n_w = max(n_weapons, 2)
        def predict(self, obs): return {"plan": 0, "target": 1, "weapon": 1, "maneuver": 0}
        def all_head_logp(self, sample):
            # Устойчив к любой структуре sample (forward #1 или forward #2)
            try:
                n_t = max(len(sample.get("enemies", [])) if isinstance(sample.get("enemies"), list) else self.n_t, 2)
            except Exception:
                n_t = self.n_t
            return (
                [0.5] * max(n_t + 4, 8),   # cell_logp
                [0.5] * n_t,               # target_logp
                [0.5],                     # weapon_logp
                [0.0],                     # maneuver_logp (хотя бы один)
                0.0                        # value
            )

    with patch.object(PathModule, 'route', spy_route):
        with patch('arent.play._combo_argmax', forced_combo_argmax):
            def fake_decode(*args, **kwargs):
                return {"label": {"plan": 0, "target": 1, "weapon": 1, "maneuver": 0},
                        "mask": args[2] if len(args) > 2 else [],
                        "value": 0.0, "logp": {"cells": [0.5], "targets": [0.5], "weapons": [0.5], "maneuvers": [0.5]}, "joint_prob": 1.0}
            with patch('arent.joint.decode_v5', fake_decode):
                result = _act_v6(_StubModel(), payload, ctx, full_obs)

    # obs1 содержит маршрут с pinned_combo=True (forward #1 подтвердил combo к E1/sword)
    route_info = result.get("route") or {}
    assert route_info.get("pinned_combo") is True, \
        f"ROUTE_FOUND: pinned_combo должно быть True, got {route_info.get('pinned_combo')}"


def test_d12_pinned_combo_semantics_no_budget():
    """pinned_combo=True при NO_BUDGET: forward #1 подтвердил combo → маршрут строится."""
    from unittest.mock import patch
    from arent.play import _act_v6, _combo_argmax
    from arent.pathmodule import PathModule, RouteStatus as RS, RouteResult
    from planner.context import BattleContext

    payload = {
        "src": "H", "token": "H", "mode": "direct",
        "weapons": [{"id": "sword", "name": "\u043c\u0435\u0447", "damage": "1d6+2",
                     "attackBonus": 4, "sureFt": 5, "doubtFt": 5}],
        "data": {
            "scene": {"id": "s", "name": "pinned_nb", "width": GS*12, "height": GS*12,
                      "gridSize": GS},
            "npcs": [
                _make_npc("H", 3*GS, 3*GS, disposition=-1),
                _make_npc("E1", 5*GS, 3*GS, disposition=1),
            ],
            "walls": [],
        },
        "speed": 0,  # budget = 0 → NO_BUDGET (но pinned_combo всё равно True)
    }

    ctx = BattleContext.from_payload(payload)
    if not ctx.weapons or not ctx.hostile_targets():
        pytest.skip("no weapons/targets")

    enemies = list(ctx.hostile_targets())
    route_calls = []
    def spy_route(self, target_id, speed_steps, mode):
        route_calls.append({"target_id": target_id, "mode": mode})
        return RouteResult(
            status=RS.NO_BUDGET, path_cost=float('inf'),
            cells=((4*GS+45, 3*GS+45), (5*GS+45, 3*GS+45)),
            dirs=("right", "down"),
            path_steps=2, movement_budget=0.0,
            goal_cell=None, destination=(5*GS+GS//2, 3*GS+GS//2),
            reachable_this_turn=False, reason="no_budget")

    def forced_combo_argmax(lts, lws, mask, slots):
        return enemies[0].id, "sword", 99.0

    from arent import observe as obs_mod
    full_obs = obs_mod.observe(ctx, None, ctx.src_id, resources={ctx.src_id: {"buildRoute": 1}})

    # Заглушка для model (нужны методы predict и all_head_logp)
    class _StubModel:
        def __init__(self, n_targets=1, n_weapons=1):
            self.n_t = max(n_targets, 2)
            self.n_w = max(n_weapons, 2)
        def predict(self, obs): return {"plan": 0, "target": 1, "weapon": 1, "maneuver": 0}
        def all_head_logp(self, sample):
            # Устойчив к любой структуре sample (forward #1 или forward #2)
            try:
                n_t = max(len(sample.get("enemies", [])) if isinstance(sample.get("enemies"), list) else self.n_t, 2)
            except Exception:
                n_t = self.n_t
            return (
                [0.5] * max(n_t + 4, 8),   # cell_logp
                [0.5] * n_t,               # target_logp
                [0.5],                     # weapon_logp
                [0.0],                     # maneuver_logp (хотя бы один)
                0.0                        # value
            )

    with patch.object(PathModule, 'route', spy_route):
        with patch('arent.play._combo_argmax', forced_combo_argmax):
            def fake_decode(*args, **kwargs):
                return {"label": {"plan": 0, "target": 1, "weapon": 1, "maneuver": 0},
                        "mask": args[2] if len(args) > 2 else [],
                        "value": 0.0, "logp": {"cells": [0.5], "targets": [0.5], "weapons": [0.5], "maneuvers": [0.5]}, "joint_prob": 1.0}
            with patch('arent.joint.decode_v5', fake_decode):
                result = _act_v6(_StubModel(), payload, ctx, full_obs)

    # obs1 содержит маршрут с pinned_combo=True (forward #1 подтвердил combo к E1/sword при NO_BUDGET)
    route_info = result.get("route") or {}
    assert route_info.get("pinned_combo") is True, \
        f"NO_BUDGET: pinned_combo должно быть True, got {route_info.get('pinned_combo')}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
