# arent/dataset.py — выборка: состояния -> наблюдение -> векторы + разметка учителя.
#
# Источники состояний: символьные арены playground (5 сцен с проверенным поведением) и
# живые снимки сцены в arent/data/payloads (их кладёт temp/js_arena.js через CDP). И то,
# и другое проходит один конвейер: states.variants -> Teacher.label -> encode.
# Формат хранения — .jsonl (одна строка = один пример): читается потоком, дописывается
# без перезаписи, diff в git остаётся читаемым.
import glob
import hashlib
import json
import os
import random
import zlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

from arent import encode, encode_v3, encode_v4, encode_v5, encode_v6, paths, provenance, \
    slots as slots_mod, slots_v3, spec, spec3, spec4, spec5, spec6
from arent.encode_v6 import per_target_routes
from arent.observe import observe
from arent.pathmodule import PathModule
from arent.routeteacher import RouteTeacher, actions_for_route, reactions_of, route_mode_for
from arent.teacher_combo import STRATEGIC_STATUSES
from arent.states import variants
from arent.teacher import pinned
from arent.teachers import DEFAULT_TEACHER, TeacherPolicy, get_teacher
from planner.action import ACTION_TARGET, ACTION_USE
from planner.context import BattleContext
from planner.sim import Simulation


# build_route передаётся явно параметром generate() -> sample_one_* (не глобальный флаг).


def payload_of(record: Dict[str, Any]) -> Dict[str, Any]:
    """Снимок он же и запрос /plan: файл capture обёрнут, файлы js_arena.js — нет."""
    payload = record.get("payload") if isinstance(record, dict) else None
    return payload if isinstance(payload, dict) else record


def payload_files() -> List[Tuple[str, Dict[str, Any]]]:
    """Живые снимки сцен: data/payloads/*.json и снятые с /plan data/payloads/captures/*."""
    out = []
    patterns = [os.path.join(paths.payload_dir(), "*.json"),
                os.path.join(paths.capture_dir(), "*.json")]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as f:
                out.append((os.path.splitext(os.path.basename(path))[0], payload_of(json.load(f))))
    return out


def arena_names(want: Optional[List[str]] = None) -> List[str]:
    """Имена арен playground; без want — все, что лежат в playground/arenas."""
    from playground import arena
    names = arena.list_arenas()
    return [n for n in names if not want or n in want]


# Зарезервированный независимый набор (пункт 1 консультанта): арены с этими префиксами
# Никогда не попадают ни в генерацию BC-выборки, ни в PPO train/val/reward/отбор
# чекпойнта — они существуют ТОЛЬКО для финальной оценки bc_v2/bc2 и PPO на одинаковых,
# физически отделённых сценариях. ho_ — прежний замороженный holdout (одиночный герой),
# ho2_ — командный holdout v2 (1..6 на 1..6, у каждого токена явная инициатива),
# ho3_ — независимый командный holdout схемы 3 (свой seed, не пересекается с ho_/ho2_);
# старые holdout считай уже использованными — сравнение v3 идёт только на ho3_.
# Префиксы вместо списка-константы: арена добавляется одним файлом, а резерв держится
# centrally (cap_* свежих снимков тем же механизмом).
# ho_route_* — route-critical геометрии §10.2 (scenario_route): в обучение не попадают никогда.
INDEPENDENT_PREFIXES = ("ho_", "ho2_", "ho3_", "ho_route_")
INDEPENDENT_PREFIX = INDEPENDENT_PREFIXES[0]      # обратная совместимость старых ссылок


def is_independent(name: str) -> bool:
    """Имя принадлежит зарезервированному независимому (holdout) набору ho_/ho2_/ho3_?"""
    return str(name).startswith(INDEPENDENT_PREFIXES)


def scenario_sources(count: int, seed: int
                     ) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[Dict[str, Any]]]:
    """F-A: независимые КОМАНДные сцены из генератора scenarios.generate.

    Возвращает (pool, manifest): pool — [(name, payload)] для обучающей разметки/PPO, где
    каждая сцена уже бой 1..6 на 1..6 (своих актёров больше одного, в отличие от 15 рукописных
    арен «герой против N»); manifest — params каждой сцены (seed/архетип/состав/роли), чтобы
    зафиксировать происхождение. Имена gen_* не зарезервированы, поэтому ho_/ho2_ сюда не
    попадают по построению; валидность (есть кого бить, лидер жив, есть оружие) проверяем
    ровно как abset.build_set, но НЕ пишем арены на диск — обучение ест пул напрямую.
    """
    from playground import arena
    from arent import scenarios
    pool: List[Tuple[str, Dict[str, Any]]] = []
    manifest: List[Dict[str, Any]] = []
    for name, raw, params in scenarios.generate(count, seed):
        if is_independent(name):
            continue
        payload = arena.build_payload(raw, name)
        ctx = BattleContext.from_payload(payload)
        if not ctx.hostile_targets() or not ctx.src.is_alive or not payload.get("weapons"):
            continue
        pool.append((name, payload))
        manifest.append(dict(params, group_id=params.get("group_id") or name))
    return pool, manifest


def sources(want_arenas: Optional[List[str]] = None, use_live: bool = True,
            exclude_independent: bool = False, scenario_pool: Optional[List] = None,
            include_arenas: bool = True) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """(имя, payload) по всем источникам состояний: сценарии + арены + живые снимки.

    exclude_independent=True убирает зарезервированный набор (ho_*) — так обучению
    (gen/rl) не достаются сцены, зарезервированные под честную оценку bc2↔PPO.
    scenario_pool — независимые командные сцены F-A; отдаём их ПЕРВЫМИ, чтобы при ограничении
    --count тренировочная выборка состояла из боёв с союзниками, а не из старых 1-на-N арен.
    include_arenas=False — пропустить рукописные арены (режим «только сгенерированные сцены»)."""
    from playground import arena
    if scenario_pool:
        for item in scenario_pool:
            name, payload = item[0], item[1]
            if exclude_independent and is_independent(name):
                continue
            yield name, payload
    if include_arenas:
        for name in arena_names(want_arenas):
            if exclude_independent and is_independent(name):
                continue
            yield name, arena.load_arena(name)
    if use_live:
        for name, payload in payload_files():
            if exclude_independent and is_independent(name):
                continue
            yield name, payload


def independent_sources(want_arenas: Optional[List[str]] = None, use_live: bool = True,
                        prefixes: Optional[Tuple[str, ...]] = None
                        ) -> List[Tuple[str, Dict[str, Any]]]:
    """Ровно зарезервированный независимый набор — тот же для bc2 и для PPO.

    prefixes — необязательное сужение резерва (напр. ("ho3_",) — только независимый набор
    схемы 3): сравнение v3 обязано идти ровно на ho3_, а не вперемешку с ho_/ho2_."""
    rows = [(n, p) for n, p in sources(want_arenas, use_live) if is_independent(n)]
    if prefixes:
        rows = [(n, p) for n, p in rows if str(n).startswith(tuple(prefixes))]
    return rows


def sample_one(name: str, payload: Dict[str, Any], teacher: TeacherPolicy, meta: Dict[str, Any],
               initiative: Optional[Tuple[str, ...]] = None,
               build_route: bool = False
               ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Одно состояние (один микро-шаг нашего актёра) -> пример; причина пропуска, если не вышло."""
    labeled = teacher.label(payload)
    ctx = labeled.ctx
    if not ctx.weapons or not ctx.hostile_targets():
        return None, "no_attack"
    # схема v2 (клетка+атака) не выражает уход ПОСЛЕ удара: размечаем базовый ход
    # учителя (подход-затем-удар), иначе хвостовые MOVE после USE не соберёт roundtrip.
    plan = labeled.base_actions
    # build_route — явный параметр (не глобальный флаг). При True — observe вызывается
    # с buildRoute=1 для src токена, на grid рисуется '~' и me.pathMarked=1.0.
    resources = {ctx.src_id: {"buildRoute": 1}} if build_route else None
    obs = observe(ctx, initiative, ctx.src_id, resources=resources)
    slots = slots_mod.build(ctx, obs)
    if not slots.cells or not slots.targets:
        return None, "no_slots"
    # клетка учителя может не влезть в K_CELLS — вставляем её с его же маршрутом,
    # иначе декодированный план ушёл бы в другую клетку (учим ровно тому, что делает /plan)
    slots_mod.ensure_cell(slots, ctx.src_cell, slots_mod.final_cell(ctx, plan),
                          slots_mod.dirs_of(plan))
    label = slots_mod.label_of(ctx, slots, plan)
    if label is None:
        return None, "label_out_of_slots"      # клетка учителя не влезла в K_CELLS
    if [a.to_dict() for a in slots_mod.decode(slots, label)] != \
            [a.to_dict() for a in plan]:
        return None, "roundtrip_mismatch"       # три индекса не собирают план учителя обратно
    sample = encode.encode(ctx, obs, slots, label, value=labeled.value,
                           meta=dict(meta, arena=name, score=labeled.score,
                                     depth=labeled.depth))
    sample["meta"]["actions"] = [a.to_dict() for a in plan]
    return sample, "ok"


def sample_one_v3(name: str, payload: Dict[str, Any], teacher: TeacherPolicy,
                  meta: Dict[str, Any], initiative: Optional[Tuple[str, ...]] = None,
                  build_route: bool = False
                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 3: тот же микро-шаг, но слот клеток = move-plan (атака+финиш), метка plan/target/weapon.

    зеркалит sample_one, меняя только пространство действий: slots_v3.build -> ensure_plan ->
    label_of -> decode-roundtrip -> encode_v3.encode. Учитель остаётся прежним (v2-план «все
    move перед use" отображается в v3: attack_cell==end_cell). Округлость: финальная клетка
    должна совпасть с декодом, иначе пример отбрасываем (учим ровно тому, что исполнит sim).
    """
    labeled = teacher.label(payload)
    return sample_from_labeled_v3(name, labeled, meta, initiative, build_route=build_route)


def sample_from_labeled_v3(name: str, labeled, meta: Dict[str, Any],
                           initiative: Optional[Tuple[str, ...]] = None,
                           build_route: bool = False
                           ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 3: готовый Labeled (из payload ИЛИ из живого ctx) -> пример BC.

    Единый core разметки для двух дорожек: генерации стартовых сцен (teacher.label(payload)) и
    DAgger-агрегации (teacher.label_ctx(ctx) на посещённом состоянии). Оба входа обязаны давать
    идентичный пример, иначе политика училась бы на разметке разного качества.
    """
    ctx = labeled.ctx
    resources = {ctx.src_id: {"buildRoute": 1}} if build_route else None
    return _sample_from_labeled_moveplan(name, labeled, meta, initiative, spec3.SCHEMA,
                                         resources=resources)


def sample_from_labeled_v4(name: str, labeled, meta: Dict[str, Any],
                           initiative: Optional[Tuple[str, ...]] = None,
                           resources: Optional[Dict[str, Any]] = None
                           ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 4: тот же move-plan core, но энкодер encode_v4 и живые ресурсы актёров.

    resources (карта uid->Unit из Simulation/PolyFightEnv) прокидывается в observe, чтобы хвост
    state (action/bonus/reaction) и Ao-признаки отражали реальное состояние экномики на посещённом
    политикой ходу (DAgger). При resources=None (стартовые сцены) — всё доступно по умолчанию.
    """
    return _sample_from_labeled_moveplan(name, labeled, meta, initiative, spec4.SCHEMA, resources)


def _sample_from_labeled_moveplan(name: str, labeled, meta: Dict[str, Any],
                                  initiative: Optional[Tuple[str, ...]],
                                  schema: int,
                                  resources: Optional[Dict[str, Any]] = None
                                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Общее ядро move-plan-разметки (схемы 3 и 4): Labeled -> пример BC.

    Схема 4 = схема 3 по пространству действий (те же slots_v3/roundtrip), отличается только
    энкодер (encode_v4: хвост ресурсов + Ao-фичи) и прокидка ресурсов в observe. Держим один
    core, чтобы v3 и v4 размечали идентично на общих колонках (гейт побитового префикса).
    """
    ctx = labeled.ctx
    if schema == spec5.SCHEMA:
        # v5: манёвр (Dash/Disengage/Dodge) не требует оружия — достаточно живой цели,
        # иначе пример не о чём размечать. Оружие при этом не обязательно (отключённый боец
        # может Уклоняться/Отступать), поэтому не повторяем v3/v4-условие про ctx.weapons.
        if not ctx.hostile_targets():
            return None, "no_attack"
    elif not ctx.weapons or not ctx.hostile_targets():
        return None, "no_attack"
    obs = observe(ctx, initiative, ctx.src_id, resources=resources)
    slots = slots_v3.build(ctx, obs)
    if schema == spec5.SCHEMA:
        # serving==train: слоты манёвров зеркала play.act (top-level payload["maneuvers"]).
        slots.maneuvers = list(ctx.maneuver_items)
    if not slots.plans or not slots.targets:
        return None, "no_slots"
    # план учителя может не влезть в K_MOVEPLAN (дальняя клетка) — вставляем его же маршрутом
    slots_v3.ensure_plan(slots, ctx, labeled.actions)
    label = (slots_v3.label_of_v5(ctx, slots, labeled.actions) if schema == spec5.SCHEMA
             else slots_v3.label_of(ctx, slots, labeled.actions))
    if label is None:
        return None, "label_out_of_slots"        # (attack,end) учителя не собрался в слотах
    decode_fn = slots_v3.decode_v5 if schema == spec5.SCHEMA else slots_v3.decode
    if [a.to_dict() for a in decode_fn(slots, label)] != \
            [a.to_dict() for a in labeled.actions]:
        return None, "roundtrip_mismatch"         # индексы не собирают ход учителя обратно
    enc = (encode_v5 if schema == spec5.SCHEMA
           else encode_v4 if schema == spec4.SCHEMA else encode_v3)
    sample = enc.encode(ctx, obs, slots, label, value=labeled.value,
                        meta=dict(meta, arena=name, score=labeled.score,
                                  depth=labeled.depth))
    sample["meta"]["actions"] = [a.to_dict() for a in labeled.actions]
    return sample, "ok"


def sample_one_v4(name: str, payload: Dict[str, Any], teacher: TeacherPolicy,
                  meta: Dict[str, Any], initiative: Optional[Tuple[str, ...]] = None,
                  build_route: bool = False
                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 4 из payload: тонкая обёртка teacher.label -> sample_from_labeled_v4 (старт хода)."""
    labeled = teacher.label(payload)
    ctx = labeled.ctx
    resources = {ctx.src_id: {"buildRoute": 1}} if build_route else None
    return sample_from_labeled_v4(name, labeled, meta, initiative, resources)


def sample_from_labeled_v5(name: str, labeled, meta: Dict[str, Any],
                           initiative: Optional[Tuple[str, ...]] = None,
                           resources: Optional[Dict[str, Any]] = None
                           ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 5: тот же move-plan core + maneuver-голова (Dash/Disengage/Dodge).

    Отличие от v4 (в общем ядре _sample_from_labeled_moveplan по schema==5): слоты манёвров
    берём из ctx.maneuver_items (голова 4-я), метка label_of_v5/roundtrip decode_v5, энкодер
    encode_v5. resources (uid->Unit) — живая экономика для DAgger, как в v4. При пустом
    ctx.maneuver_items maneuver==NONE и пример побитово совпадает с v4 (обратная совместимость).
    """
    return _sample_from_labeled_moveplan(name, labeled, meta, initiative, spec5.SCHEMA, resources)


def sample_one_v5(name: str, payload: Dict[str, Any], teacher: TeacherPolicy,
                  meta: Dict[str, Any], initiative: Optional[Tuple[str, ...]] = None,
                  build_route: bool = False
                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Схема 5 из payload: тонкая обёртка teacher.label -> sample_from_labeled_v5 (старт хода)."""
    labeled = teacher.label(payload)
    ctx = labeled.ctx
    # build_route — явный параметр (не глобальный флаг).
    resources = {ctx.src_id: {"buildRoute": 1}} if build_route else None
    return sample_from_labeled_v5(name, labeled, meta, initiative, resources)


def _nearest_enemy_id(obs: Dict[str, Any]) -> Optional[str]:
    """Ближайший живой враг — маршрут нужен и тогда, когда учитель не атакует."""
    alive = [e for e in obs.get("enemies", []) if e.get("alive", True) and e.get("id")]
    if not alive:
        return None
    return str(min(alive, key=lambda e: (e.get("dist", 0.0), str(e.get("id"))))["id"])


def _pinned_target(slots: slots_v3, label: Dict[str, int], obs: Dict[str, Any]):
    """Цель для маршрута obs1: цель метки учителя, иначе ближайший живой враг.

    §8: стратегическое намерение задаёт учитель. Если он в этом ходу не атакует
    (target=NONE — манёвр/бездействие), маршрут всё равно нужен route-каналу, поэтому
    берём ближайшего живого врага детерминированно.
    """
    index = int(label.get("target", spec.NONE_SLOT))
    if 0 <= index < len(slots.targets):
        target = slots.targets[index]
        if target.get("id"):
            return str(target["id"])
    alive = [e for e in obs.get("enemies", []) if e.get("alive", True) and e.get("id")]
    if not alive:
        return None
    return str(min(alive, key=lambda e: (e.get("dist", 0.0), str(e.get("id"))))["id"])


def _pinned_weapon(slots: slots_v3, label: Dict[str, int]):
    """Оружие метки (для выбора melee/ranged маршрута); NONE -> None."""
    index = int(label.get("weapon", spec.NONE_SLOT))
    if 0 <= index < len(slots.weapons):
        return slots.weapons[index].get("id")
    return None


def sample_one_v6(name: str, payload: Dict[str, Any], teacher: TeacherPolicy,
                   meta: Dict[str, Any], initiative: Optional[Tuple[str, ...]] = None,
                   build_route: bool = False,
                   diag: Optional[Dict[str, Any]] = None
                   ) -> List[Tuple[Optional[Dict[str, Any]], str]]:
    """Схема 6: spatial encoder 33x33×9 + path-фичи. Возвращает ПАРУ (obs0, obs1).

    obs0 — без маршрута на grid (route-канал пуст), но с пер-таргетными path-фичами для
    КАЖДОЙ живой цели (§7): модель видит path_exists/path_cost/reachable_this_turn по
    каждой кандидатуре и выбирает целевую комбинацию target × weapon × mode.
    obs1 — с маршрутом PathModule к цели учителя и теми же per-target path-фичами;
    полный joint-план (§8).

    `build_route` здесь НЕ управляет наличием маршрута (он нужен obs1 всегда) — флаг
    сохраняет смысл схемы 5: прокинуть buildRoute в observe (me.pathMarked в flat-части).
    Обе фазы несут один `meta.pair`, чтобы обучение резало батчи по парам, а не по строкам.

    `diag` — необязательный out-параметр для потокового генератора: сюда пишутся
    route_status/типы действий и т.п. Содержимое самого сэмпла НЕ меняется.
    """
    if diag is not None:
        diag.clear()
        diag.update({"route_status": None, "combo_status": None, "mode": None,
                     "action_types": [], "maneuver": None})
    labeled = teacher.label(payload)
    ctx = labeled.ctx
    if not ctx.weapons or not ctx.hostile_targets():
        return [(None, "no_attack"), (None, "no_attack")]
    resources = {ctx.src_id: {"buildRoute": 1}} if build_route else None
    obs = observe(ctx, initiative, ctx.src_id, resources=resources)
    obs["action_space"] = "actions"  # schema 6: unified action catalog
    slots = slots_v3.build(ctx, obs, action_space="actions")
    slots.maneuvers = list(ctx.maneuver_items)
    if not slots.plans or not slots.targets:
        return [(None, "no_slots"), (None, "no_slots")]

    # §8 шаг 2: стратегическое намерение target × weapon × mode — отдельно от действия хода.
    # Маска §4.4 включает NO_BUDGET и исключает ROUTE_BLOCKED/NO_GOAL_CELLS.
    combo = encode_v6.combo_entries(ctx, slots)
    combo_label = combo["label"]
    combo_mask = combo["mask"]
    if diag is not None:
        diag["combo_status"] = combo_label["route_status"] if combo_label else None
        diag["mode"] = combo_label["mode"] if combo_label else None
    intent_target_id = combo_label["target_id"] if combo_label else None
    intent_action_id = combo_label["action_id"] if combo_label else None
    # D12 fix: когда все кандидаты заблокированы (mask пуст), берём первого кандидата —
    # это стратегическая цель forward #1, а не ближайший враг. RouteTeacher обработает
    # ROUTE_BLOCKED корректно (§4.5).
    if intent_target_id is None and combo["candidates"]:
        first = next((c for c in combo["candidates"] if c.route is not None),
                     combo["candidates"][0])
        intent_target_id = first.target_id
        intent_action_id = first.action_id
    target_id = intent_target_id or _nearest_enemy_id(obs)
    if target_id is None:
        return [(None, "no_target"), (None, "no_target")]
    mode = combo_label["mode"] if combo_label else route_mode_for(ctx, intent_action_id, target_id)
    # Teacher-pinned intent: маршрут УЖЕ посчитан при переборе кандидатов (Stage B) —
    # переиспользуем его, без повторного route_mode_for / PathModule.route.
    route_result = combo.get("route")
    if route_result is None:
        route_result = PathModule(ctx).route(target_id, float(ctx.speed_steps), mode)
    if diag is not None:
        diag["route_status"] = getattr(route_result.status, "value", str(route_result.status))

    # §8 шаг 4: при наличии маршрута клетку/манёвр ставит только RouteTeacher.
    actions = list(labeled.actions)
    if route_result.status in STRATEGIC_STATUSES:
        decision = RouteTeacher().decide(ctx, route_result, float(ctx.speed_steps),
                                         {"action": 1, "bonus": 1},
                                         reactions_of(ctx, resources))
        actions = actions_for_route(ctx, decision, intent_target_id, intent_action_id)

    slots_v3.ensure_plan(slots, ctx, actions)
    label = slots_v3.label_of_v5(ctx, slots, actions)
    if diag is not None:
        diag["action_types"] = [a["action"] for a in (act.to_dict() for act in actions)]
        diag["maneuver"] = label.get("maneuver") if label else None
    if label is None:
        return [(None, "label_out_of_slots"), (None, "label_out_of_slots")]
    if [a.to_dict() for a in slots_v3.decode_v5(slots, label)] != \
            [a.to_dict() for a in actions]:
        return [(None, "roundtrip_mismatch"), (None, "roundtrip_mismatch")]
    value = float(labeled.value)
    base_meta = dict(meta or {}, arena=name, score=labeled.score, depth=labeled.depth)
    base_meta["pair"] = f"{name}:{base_meta.get('src')}:{base_meta.get('variant')}"

    per_target = per_target_routes(ctx, obs)

    s0 = encode_v6.encode(ctx, obs, slots, label, value, dict(base_meta),
                          route_result=None, phase="obs0", per_target=per_target,
                          combo_label=combo_label, combo_mask=combo_mask,
                          candidates=combo.get("candidates"),
                          target_ids=[str(t.get("id")) for t in slots.targets],
                          action_ids=[str(a.get("id")) for a in slots.weapons])

    s1 = encode_v6.encode(ctx, obs, slots, label, value, dict(base_meta),
                          route_result=route_result, phase="obs1",
                          per_target=per_target,
                          combo_label=combo_label, combo_mask=combo_mask)
    return [(s0, ""), (s1, "")]


SAMPLERS = {spec.SCHEMA: sample_one, spec3.SCHEMA: sample_one_v3, spec4.SCHEMA: sample_one_v4,
            spec5.SCHEMA: sample_one_v5, spec6.SCHEMA: sample_one_v6}


def generate(count: int = 200, seed: int = 7, per_src: int = 4, rounds_max: int = 3,
             teacher_rounds: int = 1, teacher_limit: Optional[float] = 1.0,
             want_arenas: Optional[List[str]] = None, use_live: bool = True,
             shallow_k: Optional[int] = None, top_k: Optional[int] = None,
             teacher: str = DEFAULT_TEACHER, scenario_pool: Optional[List] = None,
             scenario_manifest: Optional[List[Dict[str, Any]]] = None,
             include_arenas: bool = True, schema: int = spec.SCHEMA,
             build_route: bool = False
             ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Сгенерировать не более count примеров; статистика — почему остальные не вышли.

    teacher — имя политики из реестра (arent.teachers); по умолчанию greedy — прежний
    планировщик, поэтому без явного выбора конвейер размечает ровно как до реестра.
    shallow_k/top_k режут ширину симуляции в playout и в lookahead учителя: без них
    состояние стоит доли секунды, с ними — единицы секунд (замер 0.2 шт/с на 8 токенах).
    """
    rng = random.Random(seed)
    teacher_impl = get_teacher(teacher, rounds=teacher_rounds, time_limit_sec=teacher_limit)
    sampler = SAMPLERS[schema]                       # 2 -> sample_one, 3 -> sample_one_v3
    samples: List[Dict[str, Any]] = []
    stats = {"skip": {}, "sources": {}, "schema": schema, "seed": seed,
             "teacher": teacher_impl.name, "teacher_rounds": teacher_rounds,
             "shallow_k": shallow_k, "top_k": top_k,
             "count": count, "per_src": per_src, "rounds_max": rounds_max,
             "scenario_pool": len(scenario_pool or []), "include_arenas": include_arenas}
    if scenario_manifest is not None:
        stats["scenarios"] = scenario_manifest      # фиксация id/seed/состава каждой сцены
    with pinned(rounds=teacher_rounds, time_limit_sec=teacher_limit,
                shallow_k=shallow_k, top_k=top_k):
        for name, payload in sources(want_arenas, use_live, exclude_independent=True,
                                     scenario_pool=scenario_pool, include_arenas=include_arenas):
            scene_seed = seed ^ zlib.crc32(name.encode("utf-8"))
            for state_payload, meta in variants(payload, rng, count=per_src,
                                                rounds_max=rounds_max):
                order = Simulation.of(BattleContext.from_payload(state_payload),
                                      env_seed=scene_seed).initiative_order
                result = sampler(name, state_payload, teacher_impl, meta, order,
                                 build_route=build_route)
                # v6 sampler returns list of (sample, reason) pairs; others return single pair
                if isinstance(result, list):
                    # ПАРА (obs0, obs1) добавляется целиком: обрезать выборку между
                    # фазами нельзя — обучение режет батчи по парам (scores.pair_batches).
                    batch_rows = []
                    for sample, reason in result:
                        if sample is None:
                            stats["skip"][reason or "none"] = stats["skip"].get(reason or "none", 0) + 1
                            continue
                        batch_rows.append(sample)
                    if batch_rows:
                        stats["sources"][name] = stats["sources"].get(name, 0) + len(batch_rows)
                        samples.extend(batch_rows)
                    if len(samples) >= count:
                        stats["groups"] = len({s["meta"].get("arena") for s in samples})
                        return samples, stats
                else:
                    sample, reason = result
                    if sample is None:
                        stats["skip"][reason] = stats["skip"].get(reason, 0) + 1
                        continue
                    stats["sources"][name] = stats["sources"].get(name, 0) + 1
                    samples.append(sample)
                if len(samples) >= count:
                    stats["groups"] = len({s["meta"].get("arena") for s in samples})
                    return samples, stats
    stats["groups"] = len({s["meta"].get("arena") for s in samples})
    return samples, stats


def samples_file(name: str) -> str:
    """Путь выборки: имя внутри data/samples или абсолютный path на готовый .jsonl."""
    return name if os.path.isabs(name) or name.endswith(".jsonl") \
        else os.path.join(paths.samples_dir(), f"{name}.jsonl")


def latest_samples() -> Optional[str]:
    """Самая свежая выборка в data/samples — чтобы train работал без --dataset."""
    directory = paths.samples_dir()
    if not os.path.isdir(directory):
        return None
    files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".jsonl")]
    return max(files, key=os.path.getmtime) if files else None


def save(samples: List[Dict[str, Any]], name: str, stats: Dict[str, Any] = None) -> str:
    """Выборка в .jsonl + соседний .meta.json (семя, схемы, причины пропусков)."""
    path = samples_file(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
    if stats:
        with open(path + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


class SchemaMismatch(ValueError):
    """Пример схемы 3 несовместим с текущими признаками (старый cell_feat=22 / нет feat_version)."""


def assert_compatible(sample: Dict[str, Any]) -> None:
    """Впускаем в конвейер только совместные примеры (ЭТАП 6, часть 1.2).

    Если схема 4: сверяем feat_version/ширины по spec4 (cell_feat, weapon_feat, state).
    Старая v4-выборка с иными ширинами/версией признаков отвергается, а не примешивается.
    Схема 2 проходит без изменений (её признаки не тронуты)."""
    got_schema = int(sample.get("schema", spec.SCHEMA))
    if got_schema == spec5.SCHEMA:
        want = spec5.FEATURES_VERSION
        got = sample.get("feat_version")
        d5 = spec5.dims5()
        cells = sample.get("cells") or [[]]
        weapons = sample.get("weapons") or [[]]
        maneuvers = sample.get("maneuvers") or [[]]
        c_width, w_width = len(cells[0]), len(weapons[0])
        s_width = len(sample.get("state") or [])
        m_count, m_width = len(maneuvers), len(maneuvers[0])
        if (got != want or c_width != d5["cell_feat"] or w_width != d5["weapon_feat"]
                or s_width != d5["state"] or m_count != d5["maneuvers"]
                or m_width != d5["maneuver_feat"]):
            raise SchemaMismatch(
                f"пример схемы 5 несовместим: feat_version={got}/cell_feat={c_width}/"
                f"weapon_feat={w_width}/state={s_width}/maneuvers={m_count}x{m_width}, ждём "
                f"{want}/{d5['cell_feat']}/{d5['weapon_feat']}/{d5['state']}/"
                f"{d5['maneuvers']}x{d5['maneuver_feat']}. "
                f"Старая v5-выборка не примешивается к новой — перегенерируйте её.")
        return
    if got_schema == spec6.SCHEMA:
        want = spec6.FEATURES_VERSION
        got = sample.get("feat_version")
        d6 = spec6.dims6()
        cells = sample.get("cells") or [[]]
        weapons = sample.get("weapons") or [[]]
        maneuvers = sample.get("maneuvers") or [[]]
        c_width, w_width = len(cells[0]), len(weapons[0])
        s_width = len(sample.get("state") or [])
        m_count, m_width = len(maneuvers), len(maneuvers[0])
        if (got != want or c_width != d6["cell_feat"] or w_width != d6["weapon_feat"]
                or s_width != d6["state"] or m_count != d6["maneuvers"]
                or m_width != d6["maneuver_feat"]):
            raise SchemaMismatch(
                f"пример схемы 6 несовместим: feat_version={got}/cell_feat={c_width}/"
                f"weapon_feat={w_width}/state={s_width}/maneuvers={m_count}x{m_width}, ждём "
                f"{want}/{d6['cell_feat']}/{d6['weapon_feat']}/{d6['state']}/"
                f"{d6['maneuvers']}x{d6['maneuver_feat']}. "
                f"Старая v6-выборка не примешивается к новой — перегенерируйте её.")
        # Stage 6: combo rank 3 — маска [T][A][M], ось M фиксирована spec6.MODES.
        # Старая 2D-выборка (s6_gen_10k_v44b) физически несовместима и должна
        # отвергаться здесь, а не молча доучивать трёхмерный objective.
        combo_mask = sample.get("combo_mask")
        if (not isinstance(combo_mask, list) or not combo_mask
                or not isinstance(combo_mask[0], list)
                or not combo_mask[0] or not isinstance(combo_mask[0][0], list)):
            raise SchemaMismatch(
                f"пример схемы 6: combo_mask должен быть 3D [T][A][M] (combo rank "
                f"{spec6.COMBO_RANK}), получен ранг 2. Старая 2D-выборка не "
                f"примешивается к новой — перегенерируйте её.")
        m_axis = len(combo_mask[0][0])
        if m_axis != len(spec6.MODES):
            raise SchemaMismatch(
                f"пример схемы 6: combo_mask ось M={m_axis}, ждём {len(spec6.MODES)} "
                f"({','.join(spec6.MODES)}). Перегенерируйте выборку по контракту rank 3.")
        combo_label = sample.get("combo_label")
        if combo_label is not None and "mode_index" not in combo_label:
            raise SchemaMismatch(
                "пример схемы 6: combo_label без mode_index — старая 2D-разметка; "
                "перегенерируйте выборку по контракту combo rank 3.")
        return
    if got_schema == spec4.SCHEMA:
        want = spec4.FEATURES_VERSION
        got = sample.get("feat_version")
        d4 = spec4.dims4()
        cells = sample.get("cells") or [[]]
        weapons = sample.get("weapons") or [[]]
        c_width, w_width = len(cells[0]), len(weapons[0])
        s_width = len(sample.get("state") or [])
        if (got != want or c_width != d4["cell_feat"] or w_width != d4["weapon_feat"]
                or s_width != d4["state"]):
            raise SchemaMismatch(
                f"пример схемы 4 несовместим: feat_version={got}/cell_feat={c_width}/"
                f"weapon_feat={w_width}/state={s_width}, ждём "
                f"{want}/{d4['cell_feat']}/{d4['weapon_feat']}/{d4['state']}. "
                f"Старая v4-выборка не примешивается к новой — перегенерируйте её.")
        return
    if got_schema != spec3.SCHEMA:
        return
    want = spec3.FEATURES_VERSION
    got = sample.get("feat_version")
    cells = sample.get("cells") or [[]]
    width = len(cells[0])
    if got != want or width != spec3.dims3()["cell_feat"]:
        raise SchemaMismatch(
            f"пример схемы 3 несовместим: feat_version={got}/cell_feat={width}, ждём "
            f"{want}/{spec3.dims3()['cell_feat']} (ЭТАП 5: slotIndex убран, 22->21). "
            f"Старая v3-выборка не примешивается к новой — перегенерируйте её.")


def load(name: str) -> List[Dict[str, Any]]:
    """Чтение .jsonl по имени выборки или абсолютному пути; несовместимые v3-примеры — стоп."""
    path = samples_file(name)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                assert_compatible(row)
                out.append(row)
    return out


def state_key(sample: Dict[str, Any]) -> str:
    """Ключ примера: состояние + слоты + разметка. meta и value не в счёт — это то же состояние.

    Нужен, чтобы повторный gen поверх накопленного датасета не размечал вторично тот же
    ход планировщика: разметка живым учителем — самое дорогое место всего конвейера.
    """
    parts = {k: sample.get(k) for k in ("schema", "state", "cells", "targets", "weapons",
                                        "mask", "y")}
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def append(samples: List[Dict[str, Any]], name: str,
           stats: Optional[Dict[str, Any]] = None) -> Tuple[str, int, int]:
    """Дописать новые примеры поверх старых, отбросив повторно размеченные состояния.

    Параметры генерации (stats) сливаются в сайдкар .meta.json: накопленный датасет не
    теряет происхождение, а каждый append виден в gen_log (сколько добавлено, чем размечено).
    """
    path = samples_file(name)
    old = load(path) if os.path.exists(path) else []
    seen = {state_key(sample) for sample in old}
    added: List[Dict[str, Any]] = []
    for sample in samples:
        key = state_key(sample)
        if key in seen:
            continue
        seen.add(key)
        added.append(sample)
    save(old + added, name)
    provenance.merge_stats(path, stats, len(added), len(old) + len(added))
    return path, len(added), len(old) + len(added)


def split(samples: List[Dict[str, Any]], frac: float = 0.85, seed: int = 7
          ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """train/val перемешиванием по семени: валидация не видит хвост той же выборки."""
    order = list(samples)
    random.Random(seed).shuffle(order)
    cut = int(len(order) * frac)
    return order[:cut], order[cut:]
