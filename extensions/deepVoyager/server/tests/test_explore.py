# tests/test_explore.py — пошаговый перебор достижимых клеток и случайные прогулки.
import itertools

import pytest

from conftest import make_maneuver, make_npc, make_scene_payload, make_weapon
from planner.action import ACTION_MOVE, ACTION_TARGET, ACTION_USE
from planner.context import BattleContext
from planner.explore import BruteForceExplorer, RandomExplorer, _dash_candidate
from planner.geometry import DIR_VECTORS, apply_moves, cell_distance
from planner.points import tuning
from planner.scoring import Scorer


def adjacent_target_ctx():
    # B в клетке (4,4) по диагонали от A(0,0)
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 200, 200, disposition=1)]
    payload = {**make_scene_payload(npcs=npcs, weapons=[make_weapon("sword")]), "speed": 30}
    return BattleContext.from_payload(payload)


def maneuver_ctx(kind="disengage", foe_x=50):
    """A в (0,0) с фичей-маневром kind; B на foe_x (по умолчанию вплотную)."""
    npcs = [make_npc("A", 0, 0, disposition=-1, maneuvers=[make_maneuver(kind)]),
            make_npc("B", foe_x, 0, disposition=1)]
    payload = {**make_scene_payload(npcs=npcs, weapons=[make_weapon("sword")]), "speed": 30}
    return BattleContext.from_payload(payload)


def use_actions(cand):
    return [a for a in cand.actions if a.action == ACTION_USE]



def test_brute_prefers_orthogonal_adjacent_over_truncated_diagonal():
    # С Chebyshev distance: до цели (4,4) от (0,0) = 4 клетки;
    # путь 3×downright → (3,3), остаток 1 клетка до цели
    # approach = (4-1)*1 = 3 очка, атака sure = 30, итого ~33.0
    ctx = adjacent_target_ctx()
    best = max(BruteForceExplorer(ctx).enumerate(), key=lambda c: c.score)
    assert best.score > 32.0
    assert best.score == pytest.approx(30.0 + 3.0, abs=0.1)


def test_brute_moves_bounded_and_never_on_enemy_cell():
    ctx = adjacent_target_ctx()
    enemy = ctx.cell_of(ctx.hostile_targets()[0])
    for cand in BruteForceExplorer(ctx).enumerate():
        dirs = [a.conf["direction"] for a in cand.actions if a.action == ACTION_MOVE]
        assert len(dirs) <= ctx.speed_steps          # скорость хода не превышена
        end = apply_moves(ctx.src_cell, dirs)
        assert end != enemy                          # вставать на существо нельзя
        assert cand.actions[0].action == ACTION_TARGET
        last = cand.actions[-1]
        if last.action == ACTION_USE:                # атака только из досягаемости
            weapon = ctx.weapon(last.conf["itemId"])
            assert weapon is not None
            assert weapon.mode_at(cell_distance(end, enemy)) is not None


def test_brute_stop_and_attack_when_already_in_reach():
    # враг ортогонально сосед (50px): лучший ход — не двигаясь, сразу атаковать
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 50, 0, disposition=1)]
    payload = {**make_scene_payload(npcs=npcs, weapons=[make_weapon("sword")]), "speed": 30}
    ctx = BattleContext.from_payload(payload)
    candidates = list(BruteForceExplorer(ctx).enumerate())
    stationary = [c for c in candidates
                  if not any(a.action == ACTION_MOVE for a in c.actions)]
    assert stationary and stationary[0].actions[-1].action == ACTION_USE
    assert max(c.score for c in candidates) == pytest.approx(30.0)


def test_maneuver_is_not_mixed_with_attack_in_one_plan():
    # Отступление — действие хода, а не бонус: план либо бьёт, либо уходит.
    # Смешанный план исполнитель не может выполнить (use один за ход).
    ctx = maneuver_ctx()
    for cand in BruteForceExplorer(ctx).enumerate():
        maneuvers = [a for a in use_actions(cand) if a.conf.get("maneuver")]
        attacks = [a for a in use_actions(cand) if not a.conf.get("maneuver")]
        assert not (maneuvers and attacks)


def test_maneuver_does_not_beat_adjacent_attack():
    # Главный баг «тянет время»: при доступном Отступлении любой план с шагом
    # получал фантомные +30 и побеждал честный удар (30). Должен побеждать удар.
    ctx = maneuver_ctx()                    # враг вплотную, Отступление в инвентаре
    best = max(BruteForceExplorer(ctx).enumerate(), key=lambda c: c.score)
    assert best.score == pytest.approx(30.0)
    assert not any(a.conf.get("maneuver") for a in use_actions(best))


def test_dash_candidate_scores_only_approach():
    # Рывок — не удар: очки только за сближение с целью (раньше сверху висели
    # фантомные +30 и ручные бонусы за длину пути).
    ctx = maneuver_ctx(kind="dash", foe_x=400)
    cand = _dash_candidate(ctx, Scorer())
    enemy = ctx.hostile_targets()[0]
    dirs = [a.conf["direction"] for a in cand.actions if a.action == ACTION_MOVE]
    end = apply_moves(ctx.src_cell, dirs)
    approach = (cell_distance(ctx.src_cell, ctx.cell_of(enemy))
                - cell_distance(end, ctx.cell_of(enemy))) * tuning().move_per_cell
    assert cand.score == pytest.approx(approach)
    assert cand.score > 0                     # к дальней цели рывок действительно приближает


def test_dash_candidate_marks_maneuver():
    ctx = maneuver_ctx(kind="dash", foe_x=400)
    kinds = [a.conf.get("maneuver") for a in use_actions(_dash_candidate(ctx, Scorer()))]
    assert kinds == ["dash"]



def test_random_yields_legal_bounded_walks():
    import random

    ctx = adjacent_target_ctx()
    enemy = ctx.cell_of(ctx.hostile_targets()[0])
    explorer = RandomExplorer(ctx, rng=random.Random(42))
    seen = list(itertools.islice(explorer.enumerate(), 40))
    assert len(seen) == 40                           # источник бесконечный
    for cand in seen:
        dirs = [a.conf["direction"] for a in cand.actions if a.action == ACTION_MOVE]
        assert len(dirs) <= ctx.speed_steps
        assert set(dirs) <= set(DIR_VECTORS)
        end = apply_moves(ctx.src_cell, dirs)
        assert end != enemy
        if cand.actions[-1].action == ACTION_USE:
            weapon = ctx.weapon(cand.actions[-1].conf["itemId"])
            assert weapon.mode_at(cell_distance(end, enemy)) is not None


def test_explore_sources_empty_without_hostiles():
    """Без врагов генерируем fallback-кандидаты к ближайшему живому токену (баг #2)."""
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("N", 450, 0, disposition=0)]
    ctx = BattleContext.from_payload({**make_scene_payload(npcs=npcs), "token": None})

    # Fallback: нет врагов → двигаемся к ближайшему живому (нейтралу N)
    brute = list(BruteForceExplorer(ctx).enumerate())
    assert len(brute) > 0
    for c in brute:
        assert any(a.action == ACTION_TARGET for a in c.actions)
        # атаки нет — врагов нет, только move+target к нейтралу
        use_actions = [a for a in c.actions if a.action == ACTION_USE]
        assert len(use_actions) == 0

    random_candidates = list(itertools.islice(RandomExplorer(ctx).enumerate(), 1))
    assert len(random_candidates) > 0
