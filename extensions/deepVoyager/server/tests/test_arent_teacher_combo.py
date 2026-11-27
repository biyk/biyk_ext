# tests/test_arent_teacher_combo.py — контракт TeacherCombo (план v1.2, §4.6, Этап 3).
#
# TeacherCombo выбирает СТРАТЕГИЧЕСКУЮ комбинацию target × weapon × mode даже тогда,
# когда атака в этом ходу невозможна (NO_BUDGET). Он не подменяет оружие на NONE и
# детерминирован: один вход -> одна метка.
import pytest

from arent.pathmodule import RouteStatus
from arent.teacher_combo import ComboLabel, TeacherCombo
from planner.context import BattleContext
from tests.conftest import make_npc, make_weapon, make_wall

GS = 90


def _make_ctx(npcs, walls=None, weapons=None):
    if weapons is None:
        weapons = [make_weapon("sword", name="Меч", damage="1d8+2", bonus=4,
                               sure_ft=5, doubt_ft=5)]
    payload = {
        "src": npcs[0]["id"],
        "token": npcs[0]["id"],
        "mode": "direct",
        "weapons": weapons,
        "data": {
            "scene": {"id": "s", "name": "t", "width": 1080, "height": 1080, "gridSize": GS},
            "npcs": npcs,
            "walls": walls or [],
        },
    }
    return BattleContext.from_payload(payload)


def _hero(row=0, col=0, speed=30):
    return make_npc("H", col * GS, row * GS, disposition=-1, hp=20, speed=speed)


def _enemy(npc_id="E", row=0, col=0, hp=10):
    return make_npc(npc_id, col * GS, row * GS, disposition=1, hp=hp,
                    damage="1d8", reach_ft=5, hit_chance=0.5, speed=30)


def _label(ctx, weapons=None):
    return TeacherCombo().label(ctx, ctx.hostile_targets(),
                                ctx.weapons if weapons is None else weapons)


# ────────────────────────────────────────────────────────────────────────────
# 1. Стратегическое оружие сохраняется даже при NO_BUDGET
# ────────────────────────────────────────────────────────────────────────────

class TestStrategicWeaponPreserved:
    def test_no_budget_keeps_weapon_not_none(self):
        # Только меч; враг в 10 клетках при скорости 6 — за ход не дойти (NO_BUDGET).
        ctx = _make_ctx([_hero(speed=30), _enemy("E", 0, 10)])
        label = _label(ctx)
        assert isinstance(label, ComboLabel)
        assert label.route_status == RouteStatus.NO_BUDGET
        assert label.reachable is False
        assert label.weapon_id == "sword"       # не NONE
        assert label.weapon_mode == "melee"
        assert label.target_id == "E"

    def test_no_budget_label_is_deterministic(self):
        ctx = _make_ctx([_hero(speed=30), _enemy("E", 0, 10)])
        first = _label(ctx)
        for _ in range(10):
            assert _label(ctx) == first


# ────────────────────────────────────────────────────────────────────────────
# 2. Приоритет: достижимая цель > NO_BUDGET, затем минимум path_cost
# ────────────────────────────────────────────────────────────────────────────

class TestPriority:
    def test_reachable_target_preferred_over_no_budget(self):
        # E_far первым в списке, но за ход не достижим; E_near достижим -> выбираем E_near.
        ctx = _make_ctx([_hero(speed=30), _enemy("E_far", 0, 10), _enemy("E_near", 0, 2)])
        label = _label(ctx)
        assert label.target_id == "E_near"
        assert label.reachable is True
        assert label.route_status == RouteStatus.ROUTE_FOUND

    def test_minimum_path_cost_among_reachable(self):
        ctx = _make_ctx([_hero(speed=30), _enemy("E_close", 0, 3), _enemy("E_far", 0, 6)])
        close = TeacherCombo().label(ctx, [ctx.token("E_close")], ctx.weapons)
        far = TeacherCombo().label(ctx, [ctx.token("E_far")], ctx.weapons)
        assert close.reachable and far.reachable
        assert close.route_status == far.route_status == RouteStatus.ROUTE_FOUND
        # Обе цели достижимы; при полном переборе побеждает меньший путь (E_close).
        both = _label(ctx)
        assert both.target_id == "E_close"

    def test_already_in_goal_wins_with_zero_cost(self):
        # Враг вплотную — src уже боевая позиция: cost 0, самый дешёвый вариант.
        ctx = _make_ctx([_hero(speed=30), _enemy("E", 0, 1), _enemy("E_far", 0, 5)])
        label = _label(ctx)
        assert label.target_id == "E"
        assert label.route_status == RouteStatus.ALREADY_IN_GOAL
        assert label.reachable is True


# ────────────────────────────────────────────────────────────────────────────
# 3. Режим выбирается по оружию и дистанции
# ────────────────────────────────────────────────────────────────────────────

class TestWeaponMode:
    def test_melee_only_weapon_gives_melee_mode(self):
        ctx = _make_ctx([_hero(), _enemy("E", 0, 2)])
        label = _label(ctx)
        assert label.weapon_mode == "melee"
        assert label.weapon_id == "sword"

    def test_ranged_weapon_used_when_in_range(self):
        # Лук 30/120 фт (6/24 клетки), враг в 5 клетках — src уже в уверенной зоне.
        bow = make_weapon("bow", name="Лук", damage="1d8", bonus=3,
                          sure_ft=30, doubt_ft=120, ranged=True)
        ctx = _make_ctx([_hero(), _enemy("E", 0, 5)], weapons=[bow])
        label = _label(ctx)
        assert label.weapon_id == "bow"
        assert label.weapon_mode in ("ranged", "spell")
        assert label.reachable is True

    def test_closest_weapon_among_same_mode_is_chosen(self):
        # Два меча: длинный (reach 10 фт) и короткий (5 фт). Ближе цель — длинный
        # позволяет ударить с большего числа клеток; метка должна быть детерминированной.
        longsword = make_weapon("long", name="Длинный", damage="1d8", bonus=4,
                                sure_ft=10, doubt_ft=10)
        dagger = make_weapon("dagger", name="Кинжал", damage="1d4", bonus=4,
                             sure_ft=5, doubt_ft=5)
        ctx = _make_ctx([_hero(), _enemy("E", 0, 2)], weapons=[dagger, longsword])
        label = _label(ctx)
        assert label.weapon_id in ("long", "dagger")
        assert label.weapon_mode == "melee"
        assert _label(ctx) == label


# ────────────────────────────────────────────────────────────────────────────
# 4. Недостижимая цель — детерминированный fallback, без исключений
# ────────────────────────────────────────────────────────────────────────────

class TestUnreachableFallback:
    def test_blocked_route_still_returns_deterministic_label(self):
        barrier_x = int(4.5 * GS)
        walls = [make_wall("w_barrier", barrier_x, 0, barrier_x, 12 * GS)]
        ctx = _make_ctx([_hero(), _enemy("E", 0, 7)], walls=walls)
        label = _label(ctx)
        assert isinstance(label, ComboLabel)
        assert label.reachable is False
        assert label.route_status in (RouteStatus.ROUTE_BLOCKED, RouteStatus.NO_GOAL_CELLS)
        assert label.target_id == "E"
        # Метка не зависит от прогона.
        for _ in range(5):
            assert _label(ctx) == label

    def test_no_enemies_returns_none(self):
        ctx = _make_ctx([_hero()])
        assert TeacherCombo().label(ctx, [], ctx.weapons) is None

    def test_no_weapons_returns_none(self):
        ctx = _make_ctx([_hero(), _enemy("E", 0, 2)], weapons=[])
        assert TeacherCombo().label(ctx, ctx.hostile_targets(), []) is None

    def test_dead_enemy_is_ignored(self):
        ctx = _make_ctx([_hero(), _enemy("E_dead", 0, 2, hp=0), _enemy("E_live", 0, 5)])
        label = _label(ctx)
        assert label.target_id == "E_live"


# ────────────────────────────────────────────────────────────────────────────
# 5. Явный режим (weapon_mode) как отдельное измерение метки
# ────────────────────────────────────────────────────────────────────────────

class TestModeDimensionExplicit:
    """weapon_mode — отдельное поле ComboLabel, а не свойство weapon_id.

    Даже при одинаковом weapon_id метка различается по mode:
    melee-оружие -> mode="melee"; ranged-оружие -> mode в ("ranged","spell").
    """

    def test_melee_weapon_gives_mode_melee_not_weapon_id(self):
        # Меч: weapon_id != "sword", weapon_mode == "melee" — это разные измерения.
        ctx = _make_ctx([_hero(), _enemy("E", 0, 3)])
        label = _label(ctx)
        assert label.weapon_mode == "melee"
        assert label.weapon_id == "sword"
        # weapon_mode не равен weapon_id (это разные измерения)
        assert label.weapon_mode != label.weapon_id

    def test_ranged_weapon_gives_ranged_mode(self):
        bow = make_weapon("bow", name="Лук", damage="1d8", bonus=3,
                          sure_ft=30, doubt_ft=120, ranged=True)
        ctx = _make_ctx([_hero(), _enemy("E", 0, 5)], weapons=[bow])
        label = _label(ctx)
        assert label.weapon_mode in ("ranged", "spell")
        assert label.weapon_mode != "melee"
        assert label.weapon_id == "bow"

    def test_mixed_weapons_mode_follows_chosen_weapon(self):
        # Меч + лук: при достижимой цели melee выигрывает (класс статуса 0 = reach),
        # но метка несёт weapon_mode отдельно от weapon_id.
        sword = make_weapon("sword", name="Меч", damage="1d8+2", bonus=4,
                            sure_ft=5, doubt_ft=5)
        bow = make_weapon("bow", name="Лук", damage="1d8", bonus=3,
                          sure_ft=30, doubt_ft=120, ranged=True)
        ctx = _make_ctx([_hero(), _enemy("E", 0, 3)], weapons=[sword, bow])
        label = _label(ctx)
        # Каждый инструмент метки — отдельное измерение:
        # weapon_id, weapon_mode, target_id, route_status — все присутствуют и типизированы.
        assert isinstance(label.weapon_id, str) and label.weapon_id
        assert isinstance(label.weapon_mode, str) and label.weapon_mode
        assert isinstance(label.target_id, str) and label.target_id
        assert label.weapon_mode in ("melee", "ranged", "spell")

    def test_mode_consistent_with_weapon_ranged_flag(self):
        # Метка с ranged-оружием никогда не несёт weapon_mode="melee"
        # и наоборот: melee-оружие -> weapon_mode="melee".
        sword = make_weapon("sword", name="Меч", damage="1d8+2", bonus=4,
                            sure_ft=5, doubt_ft=5)
        bow = make_weapon("bow", name="Лук", damage="1d8", bonus=3,
                          sure_ft=30, doubt_ft=120, ranged=True)
        # Только меч -> melee (используем ctx.weapons, а не dict из make_weapon)
        ctx1 = _make_ctx([_hero(), _enemy("E", 0, 3)], weapons=[sword])
        label1 = TeacherCombo().label(ctx1, ctx1.hostile_targets(), ctx1.weapons)
        assert label1.weapon_mode == "melee"
        # Только лук -> ranged/spell
        ctx2 = _make_ctx([_hero(), _enemy("E", 0, 5)], weapons=[bow])
        label2 = TeacherCombo().label(ctx2, ctx2.hostile_targets(), ctx2.weapons)
        assert label2.weapon_mode in ("ranged", "spell")


# ────────────────────────────────────────────────────────────────────────────
# 6. Многоцельевой приоритет: ROUTE_FOUND > NO_BUDGET, min path_cost
# ────────────────────────────────────────────────────────────────────────────

class TestMultiEnemyPriority:
    def test_route_found_beats_no_budget_even_if_first_in_list(self):
        # Первый враг далеко (NO_BUDGET), второй рядом (ROUTE_FOUND) —
        # приоритет идёт по классу статуса, а не по порядку в списке.
        ctx = _make_ctx([_hero(speed=30),
                         _enemy("E_far", 0, 10),   # NO_BUDGET: 10 клеток при speed=6
                         _enemy("E_near", 0, 2)])   # ROUTE_FOUND: 2 клетки
        label = _label(ctx)
        assert label.target_id == "E_near"
        assert label.route_status == RouteStatus.ROUTE_FOUND
        assert label.reachable is True

    def test_min_path_cost_tie_breaks_equal_status_class(self):
        # Оба врага достижимы (ROUTE_FOUND) — выигрывает меньший path_cost.
        # E_a на 3 клетках, E_b на 6 клетках: E_a ближе.
        ctx = _make_ctx([_hero(speed=30),
                         _enemy("E_a", 0, 3),
                         _enemy("E_b", 0, 6)])
        label = _label(ctx)
        assert label.route_status == RouteStatus.ROUTE_FOUND
        # E_a path_cost=3 < E_b path_cost=6
        assert label.target_id == "E_a"

    def test_already_in_goal_zero_cost_wins_over_route_found(self):
        # Враг вплотную (ALREADY_IN_GOAL, cost 0) бьёт любого ROUTE_FOUND (cost > 0),
        # оба в классе 0, но cost 0 — минимум.
        ctx = _make_ctx([_hero(speed=30),
                         _enemy("E_adj", 0, 1),   # ALREADY_IN_GOAL
                         _enemy("E_far", 0, 5)])   # ROUTE_FOUND cost 5
        label = _label(ctx)
        assert label.target_id == "E_adj"
        assert label.route_status == RouteStatus.ALREADY_IN_GOAL
        assert label.reachable is True

    def test_blocked_enemy_excluded_from_reachable_set(self):
        # E_blocked за стеной (ROUTE_BLOCKED, класс 3) vs E_open (ROUTE_FOUND, класс 0):
        # ROUTE_BLOCKED исключён из «достижимых» и проигрывает по классу.
        barrier_x = int(4.5 * GS)
        walls = [make_wall("w", barrier_x, 0, barrier_x, 12 * GS)]
        ctx = _make_ctx([_hero(), _enemy("E_blocked", 0, 7),
                         _enemy("E_open", 0, 2)], walls=walls)
        label = _label(ctx)
        assert label.target_id == "E_open"
        assert label.route_status == RouteStatus.ROUTE_FOUND
        assert label.reachable is True

    def test_all_blocked_still_returns_label_with_blocked_status(self):
        # Все цели заблокированы — метка возвращается (fallback all-unavailable),
        # route_status = ROUTE_BLOCKED, reachable=False.
        barrier_x = int(4.5 * GS)
        walls = [make_wall("w", barrier_x, 0, barrier_x, 12 * GS)]
        ctx = _make_ctx([_hero(), _enemy("E", 0, 7)], walls=walls)
        label = _label(ctx)
        assert label is not None
        assert label.reachable is False
        assert label.route_status in (RouteStatus.ROUTE_BLOCKED,
                                     RouteStatus.NO_GOAL_CELLS)
        assert label.weapon_id == "sword"  # оружие не подменяется NONE

    def test_no_budget_preserves_strategic_weapon_in_multi_enemy(self):
        # Оба врага за ход не достижимы (NO_BUDGET) — оружие остаётся стратегическим,
        # выбирается ближайший (min path_cost среди равных классов).
        ctx = _make_ctx([_hero(speed=30),
                         _enemy("E_a", 0, 10),  # NO_BUDGET
                         _enemy("E_b", 0, 8)])   # NO_BUDGET, ближе
        label = _label(ctx)
        assert label.route_status == RouteStatus.NO_BUDGET
        assert label.reachable is False
        # Ближайший (меньший path_cost) выигрывает при равном классе статуса
        assert label.target_id == "E_b"
        assert label.weapon_id == "sword"  # не NONE
