# tests/test_scoring.py — очки сближения и атаки (пункт 4 todo.md).
import pytest

from planner import points
from planner.action import Action, move_action, target_action, use_action
from planner.scoring import Scorer
from conftest import make_maneuver, make_npc, make_scene_payload, make_weapon
from planner.context import BattleContext

TUNE = points.default_tuning()      # коэффициенты зафиксированы фикстурой conftest


def maneuver_ctx(kind="disengage", hp=10):
    """Герой A вплотную к B и с фичей-маневром kind (Рывок/Уворот/Отступление)."""
    npcs = [make_npc("A", 0, 0, disposition=-1, maneuvers=[make_maneuver(kind)]),
            make_npc("B", 50, 0, disposition=1, hp=hp)]
    return BattleContext.from_payload(
        make_scene_payload(npcs=npcs, weapons=[make_weapon("sword")]))



def test_todo_point4_constants():
    assert TUNE.feet_per_cell == 5
    assert TUNE.move_per_cell == 1       # 1 очко за каждые 5 футов сближения
    assert TUNE.attack_sure == 30        # 30 очков за уверенную атаку
    assert TUNE.attack_doubt == 15       # 15 очков за сомнительную (дальняя дистанция)
    assert TUNE.plan_time_limit_sec == 5.0   # лимит расчёта — 5 секунд


def test_todo_point5_damage_penalty_constant():
    assert TUNE.damage_penalty == -30    # штраф за получение урона


def test_empty_plan_scores_zero():
    ctx = BattleContext.from_payload(make_scene_payload())
    assert Scorer().score(ctx, []) == 0.0


def test_approach_scores_one_point_per_cell():
    # A(0,0) -> B(0,9): шесть шагов вправо сокращают прямую с 9 до 3
    ctx = BattleContext.from_payload(make_scene_payload())
    actions = [target_action("B")] + [move_action("right")] * 6
    assert Scorer().score(ctx, actions) == 6.0


def test_attack_adds_thirty():
    ctx = BattleContext.from_payload(make_scene_payload())
    actions = [target_action("B")] + [move_action("right")] * 6 + [use_action("sword")]
    assert Scorer().score(ctx, actions) == 6.0 + TUNE.attack_sure


def test_moving_away_scores_negative():
    ctx = BattleContext.from_payload(make_scene_payload())
    assert Scorer().score(ctx, [move_action("left")]) == -1.0


def test_unknown_direction_ignored():
    # защита от мусора в плане: direction вне таблицы не смещает токен
    ctx = BattleContext.from_payload(make_scene_payload())
    bogus = Action("move", {"direction": "nope"})
    assert Scorer().score(ctx, [target_action("B"), bogus]) == 0.0


def test_scene_without_enemies_scores_zero():
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("N", 450, 0, disposition=0)]
    ctx = BattleContext.from_payload({**make_scene_payload(npcs=npcs), "token": None})
    assert Scorer().score(ctx, [move_action("right")] * 6 + [use_action("sword")]) == 0.0


def test_explain_reports_distance_and_attacks():
    # мини-отчёт: футы до/после сближения (кл×5) + число атак
    ctx = BattleContext.from_payload(make_scene_payload())
    actions = [target_action("B")] + [move_action("right")] * 6 + [use_action("sword")]
    text = Scorer().explain(ctx, actions)
    assert "45→15" in text               # было 45 футов (9 кл), стало 15 (3 кл)
    assert "футов" in text
    assert "+6" in text                  # очки за сближение
    assert "атак: 1" in text and "+30" in text


def test_doubt_attack_scores_fifteen():
    # лук 30/120 футов, цель в 8 клетках (40 футов) — вне уверенной зоны
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 400, 0, disposition=1)]
    ctx = BattleContext.from_payload(
        make_scene_payload(npcs=npcs, weapons=[make_weapon("bow", sure_ft=30, doubt_ft=120)]))
    actions = [target_action("B"), use_action("bow")]
    assert Scorer().score(ctx, actions) == float(TUNE.attack_doubt)
    assert "сомнительная" in Scorer().explain(ctx, actions) and "+15" in Scorer().explain(ctx, actions)


def test_sure_attack_in_close_range_scores_thirty():
    # тот же лук, но цель в 4 клетках (20 футов) — уверенная зона (30 футов)
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 200, 0, disposition=1)]
    ctx = BattleContext.from_payload(
        make_scene_payload(npcs=npcs, weapons=[make_weapon("bow", sure_ft=30, doubt_ft=120)]))
    actions = [target_action("B"), use_action("bow")]
    assert Scorer().score(ctx, actions) == float(TUNE.attack_sure)
    assert "уверенная" in Scorer().explain(ctx, actions)


def test_ranged_attack_at_point_blank_scores_doubt():
    # лук 30/120, но враг вплотную (5 футов) — выстрел в упор, только сомнительно
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 50, 0, disposition=1)]
    ctx = BattleContext.from_payload(
        make_scene_payload(npcs=npcs, weapons=[make_weapon("bow", sure_ft=30, doubt_ft=120)]))
    actions = [target_action("B"), use_action("bow")]
    assert Scorer().score(ctx, actions) == float(TUNE.attack_doubt)
    assert "сомнительная" in Scorer().explain(ctx, actions)


def test_thrown_attack_at_point_blank_scores_sure():
    # метательный нож 20/60 вплотную — бросок без помехи, уверенная атака (30)
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 50, 0, disposition=1)]
    ctx = BattleContext.from_payload(make_scene_payload(
        npcs=npcs, weapons=[make_weapon("knife", sure_ft=20, doubt_ft=60,
                                        ranged=True, properties=["thr"])]))
    actions = [target_action("B"), use_action("knife")]
    assert Scorer().score(ctx, actions) == float(TUNE.attack_sure)
    assert "уверенная" in Scorer().explain(ctx, actions)


def test_attack_out_of_every_range_scores_nothing():
    # ближний бой против цели в 8 клетках: атака не засчитывается совсем
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("B", 400, 0, disposition=1)]
    ctx = BattleContext.from_payload(make_scene_payload(npcs=npcs, weapons=[make_weapon("club")]))
    actions = [target_action("B"), move_action("left"), use_action("club")]
    assert Scorer().score(ctx, actions) == -1.0


def test_explain_empty_without_hostiles():
    npcs = [make_npc("A", 0, 0, disposition=-1), make_npc("N", 450, 0, disposition=0)]
    ctx = BattleContext.from_payload({**make_scene_payload(npcs=npcs), "token": None})
    assert Scorer().explain(ctx, [move_action("right")]) == ""


def test_breakdown_approach_counts_to_attacked_target():
    # Вплотную стоит NEAR, цель выстрела — FAR в 6 клетках: очки за сближение
    # считаются до того, на кого указывает target-действие, а не до ближайшего.
    npcs = [make_npc("A", 0, 0, disposition=-1),
            make_npc("NEAR", 50, 0, disposition=1),
            make_npc("FAR", 300, 0, disposition=1)]
    ctx = BattleContext.from_payload(make_scene_payload(
        npcs=npcs, token="NEAR",
        weapons=[make_weapon("bow", sure_ft=30, doubt_ft=120, ranged=True)]))
    b = Scorer().breakdown(ctx, [target_action("FAR"), use_action("bow")])
    assert b["ref_kind"] == "target" and b["ref_id"] == "FAR"
    assert (b["before"], b["after"]) == (6.0, 6.0)
    assert b["approach"] == 0.0
    assert b["sure"] == 1


def test_breakdown_without_attack_uses_nearest_enemy():
    # План без атаки (только движение) — прежнее измерение до ближайшего врага.
    npcs = [make_npc("A", 0, 0, disposition=-1),
            make_npc("NEAR", 300, 0, disposition=1),
            make_npc("FAR", 400, 0, disposition=1)]
    ctx = BattleContext.from_payload(make_scene_payload(npcs=npcs))
    b = Scorer().breakdown(ctx, [target_action("FAR")] + [move_action("right")] * 2)
    assert b["ref_kind"] == "nearest" and b["ref_id"] == "NEAR"
    assert (b["before"], b["after"]) == (6.0, 4.0)
    assert b["approach"] == 2.0


def test_explain_mentions_weapon_and_target_name():
    # Мини-отчёт называет оружие и цель атаки — иначе «1 уверенная (+30)»
    # невозможно объяснить, не глядя в запрос.
    npcs = [make_npc("A", 0, 0, disposition=-1),
            make_npc("B", 200, 0, disposition=1, name="Стражник (1)")]
    ctx = BattleContext.from_payload(make_scene_payload(
        npcs=npcs, weapons=[make_weapon("knife", name="Кинжал", sure_ft=20,
                                        properties=["thr"])]))
    text = Scorer().explain(ctx, [target_action("B"), use_action("knife")])
    assert "Кинжал" in text and "Стражник (1)" in text
    assert "→ «Стражник (1)» B" in text      # имена повторяются, поэтому нужен id
    assert "к цели" in text


def test_maneuver_is_not_counted_as_attack():
    # В плане два use, но удар один: Отступление — не оружие, фантомных +30 за него
    # быть не должно. Иначе «маневр + удар» (60) всегда побеждал честный удар (30),
    # а исполнитель тратил единственный use на маневр и удар терялся.
    ctx = maneuver_ctx()
    actions = [target_action("B"), use_action("disengage"), use_action("sword")]
    b = Scorer().breakdown(ctx, actions)
    assert (b["sure"], b["attacks"]) == (1, 1)
    assert b["weapon_name"] == "sword"       # подпись — по настоящему удару
    assert Scorer().score(ctx, actions) == pytest.approx(float(TUNE.attack_sure))


def test_maneuver_alone_scores_no_attack():
    # Рывок без удара: только сближение, атаки нет даже в отчёте.
    ctx = maneuver_ctx(kind="dash")
    b = Scorer().breakdown(ctx, [use_action("dash")])
    assert (b["attacks"], b["attack_points"]) == (0, 0.0)
    assert "атак: 0" in Scorer().explain(ctx, [use_action("dash")])


def test_kill_bonus_for_finishing_weak_target():
    # Добивание — отдельная награда: hp цели не больше среднего урона оружия.
    ctx = maneuver_ctx(hp=2)
    actions = [target_action("B"), use_action("sword")]
    b = Scorer().breakdown(ctx, actions)
    assert (b["kills"], b["kill_points"]) == (1, float(TUNE.attack_kill))
    assert Scorer().score(ctx, actions) == pytest.approx(TUNE.attack_sure + TUNE.attack_kill)
    assert "добивание" in Scorer().explain(ctx, actions)


def test_no_kill_bonus_for_fresh_target():
    ctx = maneuver_ctx(hp=10)                # меч 1d6+2 = 5.5 в среднем, не добивает
    b = Scorer().breakdown(ctx, [target_action("B"), use_action("sword")])
    assert (b["kills"], b["kill_points"]) == (0, 0.0)
    assert "добивание" not in Scorer().explain(ctx, [target_action("B"), use_action("sword")])


def test_kill_bonus_makes_finishing_beat_scratching():
    # Лошадь с 2 hp рядом и свежая крыса рядом: добить лошадь выгоднее, чем
    # поскрести крысу — иначе модель «тянет время» вместо конца боя.
    npcs = [make_npc("A", 0, 0, disposition=-1),
            make_npc("HORSE", 50, 0, disposition=1, hp=2),
            make_npc("RAT", 0, 50, disposition=1, hp=7)]
    ctx = BattleContext.from_payload(
        make_scene_payload(npcs=npcs, weapons=[make_weapon("sword")]))
    finish = Scorer().score(ctx, [target_action("HORSE"), use_action("sword")])
    scratch = Scorer().score(ctx, [target_action("RAT"), use_action("sword")])
    assert finish > scratch
    assert finish - scratch == pytest.approx(float(TUNE.attack_kill))

