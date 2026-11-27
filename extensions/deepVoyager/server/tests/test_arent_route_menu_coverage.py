# tests/test_arent_route_menu_coverage.py — маршрут обязан присутствовать в меню планов.
#
# Диагноз гейта route_s6_10k_v2 (ho_route_u_shape_00/01, ho_route_spiral_corridor_00):
# slots_v3.build ранжирует планы по близости attack_cell к врагу и режет до K_MOVEPLAN.
# На U-образном коридоре маршрут PathModule начинается В СТОРОНУ от врага, поэтому все
# 48 слотов занимали планы «вниз», а плана «по маршруту» в A(s) не было вообще; модель
# физически не могла его выбрать. Учитель обходил это ensure_plan (вставлял план при
# обучении), на инференсе ensure_plan не вызывается — train/serve mismatch.
#
# Контракт, который здесь закрепляется:
#   1) u_shape_00/01: в меню есть план, ведущий на клетку маршрута (иначе действие
#      отсутствует, и обучение/DAgger бессмысленны);
#   2) spiral_corridor: покрытие маршрута сохранено (регресс-инвариант);
#   3) дубли одной end_cell не вытесняют остальные направления (_coverage_keep);
#   4) маршрутный план декодируется ровно в свои ходы, без атакующих артефактов;
#   5) для NO_BUDGET назначение = RouteTeacher.dest_cell, в бюджете, шаги легальны;
#   6) паритет train/serve: план находится plan_index БЕЗ ensure_plan, а ensure_plan его
#      не двигает и не вставляет (раньше — только он и добавлял план);
#   7) размер меню не превышает K_MOVEPLAN;
#   8) тактические планы сохранены, маршрутный план — кандидат, а не принудительный выбор;
#   9) меню детерминировано: одинаковый вход -> одинаковые индексы и содержимое.
import pytest

from arent import scenario_route
from arent import slots_v3, spec3, spec5
from arent.observe import observe
from arent.pathmodule import PathModule, RouteStatus
from arent.routeteacher import RouteTeacher, reactions_of, route_mode_for
from playground import arena
from planner.action import move_action, target_action, use_action
from planner.context import BattleContext
from planner.geometry import apply_moves

SEED = 7


def _scene(family, variant):
    """(имя, ctx, id цели) из route-сцены — тот же путь, что у генератора/гейта."""
    name, raw, params = scenario_route.build(family, variant, SEED)
    payload = arena.build_payload(raw, name)
    return name, BattleContext.from_payload(payload), str(params["target"])


def _menu_and_route(family, variant):
    name, ctx, target_id = _scene(family, variant)
    obs = observe(ctx)
    slots = slots_v3.build(ctx, obs)
    route = PathModule(ctx).route(target_id, float(ctx.speed_steps),
                                  route_mode_for(ctx, None, target_id))
    return name, ctx, slots, route


def _route_plan_index(slots):
    """Индекс плана, помеченного как маршрутный (строится внутри build, не ensure_plan)."""
    return next((i for i, p in enumerate(slots.plans) if p.get("_route")), -1)


def _teacher_decision(ctx, route):
    return RouteTeacher().decide(ctx, route, float(ctx.speed_steps),
                                 {"action": 1, "bonus": 1}, reactions_of(ctx))


#--- 1/2. u_shape: в меню обязан быть план на клетку маршрута -----------------
@pytest.mark.parametrize("variant", [0, 1])
def test_u_shape_menu_contains_route_cell(variant):
    name, ctx, slots, route = _menu_and_route("u_shape", variant)
    route_cells = set(route.cells)
    assert route_cells, f"{name}: PathModule не построил маршрут"
    covered = [p for p in slots.plans if tuple(p["end_cell"]) in route_cells]
    assert covered, (f"{name}: ни один из {len(slots.plans)} планов не ведёт на клетку "
                     f"маршрута {sorted(route_cells)[:4]}…; первые шаги меню: "
                     f"{[p['dirs_in'][0] if p['dirs_in'] else 'stay' for p in slots.plans[:8]]}")


#--- 3. spiral: покрытие маршрута не должно регрессировать --------------------
def test_spiral_corridor_menu_keeps_route_coverage():
    name, ctx, slots, route = _menu_and_route("spiral_corridor", 0)
    route_cells = set(route.cells)
    assert any(tuple(p["end_cell"]) in route_cells for p in slots.plans), \
        f"{name}: маршрут перестал быть представлен в меню"
    assert _route_plan_index(slots) >= 0, f"{name}: маршрутный план не помечен в build"


#--- 4. дубли одной end_cell не вытесняют остальные направления --------------
def test_duplicate_end_cells_do_not_flood_menu():
    # Импорт внутри теста: исходная реализация (без покрытия меню) не содержит этих имён.
    from arent.slots_v3 import MAX_PLANS_PER_END_CELL, _coverage_keep

    def plan(end_cell, route=False):
        return {"attack_cell": end_cell, "end_cell": end_cell, "dirs_in": [], "dirs_out": [],
                "_route": route}

    # 12 дублей одной клетки + 2 зарезервированных маршрутных плана.
    plans = [plan((9, 9)) for _ in range(12)] + [plan((1, 1), True), plan((2, 2), True)]
    kept = _coverage_keep(plans, 8)
    same_cell = [p for p in kept if p["end_cell"] == (9, 9)]
    assert len(same_cell) <= MAX_PLANS_PER_END_CELL, \
        f"одна end_cell заняла {len(same_cell)} слотов из {len(kept)}"
    assert len(kept) <= 8
    # маршрутные кандидаты зарезервированы и не могут быть вытеснены дублями
    assert sum(1 for p in kept if p.get("_route")) == 2
    # порядок сохранён: результат — подпоследовательность входа
    assert [id(p) for p in kept] == [id(p) for p in plans if any(p is q for q in kept)]


#--- 5. декод маршрутного плана: ровно свои ходы, без атаки -------------------
@pytest.mark.parametrize("family,variant", [("u_shape", 0), ("u_shape", 1),
                                            ("spiral_corridor", 0)])
def test_route_plan_decodes_to_its_own_moves(family, variant):
    name, ctx, slots, route = _menu_and_route(family, variant)
    idx = _route_plan_index(slots)
    assert idx >= 0, f"{name}: в меню нет маршрутного плана"
    plan = slots.plans[idx]
    # target/weapon вне диапазона = NONE-слоты: план обязан быть чистым движением.
    label = {"plan": idx, "target": 10 ** 6, "weapon": 10 ** 6,
             "maneuver": spec5.MANEUVER_NONE}
    actions = slots_v3.decode_v5(slots, label)
    assert actions and all(a.action == "move" for a in actions), \
        f"{name}: маршрутный план декодируется не только в move: {[a.action for a in actions]}"
    dirs = [a.conf.get("direction") for a in actions]
    assert dirs == plan["dirs_in"]
    assert apply_moves(ctx.src_cell, dirs) == tuple(plan["end_cell"])


#--- 6. NO_BUDGET: назначение = RouteTeacher.dest_cell, бюджет и легальность --
@pytest.mark.parametrize("family,variant", [("u_shape", 0), ("u_shape", 1),
                                            ("spiral_corridor", 0)])
def test_route_plan_matches_teacher_dest_within_budget(family, variant):
    name, ctx, slots, route = _menu_and_route(family, variant)
    assert route.status in (RouteStatus.NO_BUDGET, RouteStatus.ROUTE_FOUND), \
        f"{name}: неожиданный статус маршрута {route.status}"
    decision = _teacher_decision(ctx, route)
    idx = _route_plan_index(slots)
    assert idx >= 0, f"{name}: в меню нет маршрутного плана"
    plan = slots.plans[idx]

    # бюджет движения
    assert plan["costTotal"] <= ctx.speed_steps, \
        f"{name}: план выходит за бюджет {plan['costTotal']} > {ctx.speed_steps}"
    assert plan["costIn"] == len(plan["dirs_in"]) and plan["costOut"] == len(plan["dirs_out"])
    # шаги действительно ведут в end_cell (легальность переходов даёт PathModule)
    assert apply_moves(ctx.src_cell, plan["dirs_in"]) == tuple(plan["end_cell"])
    # для NO_BUDGET назначение — решение RouteTeacher (учитывает OA/бюджет), а не
    # произвольная клетка на маршруте
    if route.status == RouteStatus.NO_BUDGET and decision.dirs:
        assert tuple(plan["end_cell"]) == decision.dest_cell, (
            f"{name}: план ведёт в {plan['end_cell']}, RouteTeacher.dest_cell="
            f"{decision.dest_cell} (dirs={decision.dirs}, maneuver={decision.maneuver})")


#--- 7. паритет train/serve: план есть без ensure_plan ------------------------
@pytest.mark.parametrize("family,variant", [("u_shape", 0), ("u_shape", 1),
                                            ("spiral_corridor", 0)])
def test_route_plan_indexable_without_ensure_plan(family, variant):
    name, ctx, slots, route = _menu_and_route(family, variant)
    decision = _teacher_decision(ctx, route)
    assert decision.dirs, f"{name}: учитель не выбрал движение"
    attack = end = decision.dest_cell
    before = slots_v3.plan_index(slots, attack, end, list(decision.dirs), [])
    assert before >= 0, (f"{name}: plan_index({end}) = -1 без ensure_plan — маршрутного "
                         f"плана нет в A(s), значит serve и train снова расходятся")

    # ensure_plan не должен ничего вставлять/двигать: план уже в меню.
    count_before = len(slots.plans)
    actions = [move_action(d) for d in decision.dirs]
    actions += [target_action(slots.targets[0]["id"]), use_action(slots.weapons[0]["id"])]
    after = slots_v3.ensure_plan(slots, ctx, actions)
    assert after == before, f"{name}: ensure_plan сдвинул план {before} -> {after}"
    assert len(slots.plans) == count_before, f"{name}: ensure_plan вставил лишний план"


#--- 8. размер меню не превышает K_MOVEPLAN -----------------------------------
@pytest.mark.parametrize("family,variant", [("u_shape", 0), ("u_shape", 1),
                                            ("spiral_corridor", 0)])
def test_menu_size_respects_moveplan_cap(family, variant):
    name, ctx, slots, route = _menu_and_route(family, variant)
    assert 0 < len(slots.plans) <= spec3.K_MOVEPLAN, \
        f"{name}: меню {len(slots.plans)} планов при K_MOVEPLAN={spec3.K_MOVEPLAN}"


#--- 9. тактические планы сохранены; маршрут — кандидат, а не принуждение -----
def test_tactical_plans_preserved_and_route_is_candidate_only():
    name, ctx, slots, route = _menu_and_route("u_shape", 0)
    idx = _route_plan_index(slots)
    assert idx >= 0
    assert idx > 0, f"{name}: маршрутный план форсирован в позицию 0"

    tactical = [p for p in slots.plans if not p.get("_route")]
    assert len(tactical) >= spec3.K_MOVEPLAN - 2, \
        f"{name}: маршрутный план вытеснил тактические ({len(tactical)} осталось)"
    # первый план по-прежнему тактический подход к врагу (порядок не перевёрнут)
    assert slots.plans[0]["dirs_in"] and slots.plans[0]["dirs_in"][0] == "down"
    assert any(p["pureMove"] for p in tactical)


#--- 10. детерминизм меню: одинаковый вход -> одинаковые индексы --------------
@pytest.mark.parametrize("family,variant", [("u_shape", 0), ("u_shape", 1),
                                            ("spiral_corridor", 0)])
def test_menu_is_deterministic(family, variant):
    name, ctx, slots, route = _menu_and_route(family, variant)

    def signature(s):
        return [(p["attack_cell"], p["end_cell"], tuple(p["dirs_in"]),
                 tuple(p["dirs_out"]), bool(p.get("_route"))) for p in s.plans]

    again = slots_v3.build(ctx, observe(ctx))
    assert signature(slots) == signature(again), f"{name}: меню недетерминировано"
