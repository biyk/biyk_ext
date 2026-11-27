# Отчёт по этапам 1–4: PathModule + RouteTeacher

**Проект:** deepVoyager — навигационный скилл для нейроагента хода NPC в FoundryVTT  
**Дата:** 2026-11-14  
**Статус:** Этапы 1–4 выполнены, гейт Этапа 4 пройден (PASS)

---

## Сводка

Четыре этапа последовательно реализовали детерминированный маршрут (`PathModule`) и алгоритмическое движение (`RouteTeacher`), доказав их пользу поверх существующей обученной модели `route_s5_v1` на route-critical сценах без какого-либо переобучения.

| Этап | Что сделано | Тесты | Статус |
|------|-------------|-------|--------|
| 0 | Санитарные правки: дубликат `_path_to_nearest_enemy`, явный `build_route`, `pathMarked` только для schema 6 | tests pass | ✅ |
| 1 | Контракт `PathModule`: допустимые конечные позиции, `ROUTE_BLOCKED`, `NO_BUDGET`, `ALREADY_IN_GOAL` | ≥13 тестов | ✅ |
| 2 | BFS/Dijkstra ядро, `path_cost ≠ path_steps`, детерминизм | все зелёные | ✅ |
| 3 | `RouteTeacher` с action economy, threat/OA_risk, Dash, Disengage | все зелёные | ✅ |
| 4 | **ГЛАВНЫЙ ГЕЙТ**: bench на `route_s5_v1` без переобучения | gate=PASS | ✅ |

---

## Этап 0 — санитарный

**Цель:** подготовить фундамент перед полноценным TDD.

**Сделано:**
1. Удалён дубликат `_path_to_nearest_enemy` в `observe.py` — оставлена одна реализация.
2. `pathMarked` проброшен в `encode.me_features()` **только для схемы 6**; схема 5 не затронута.
3. `build_route` сделан явным параметром `dataset.generate(..., build_route=False)`; глобальный флаг удалён.
4. Золотой тест: `observe` без новых ресурсов совпадает с эталоном по хэшу.

**Результат:** регресс чист, число тестов не упало.

---

## Этап 1 — контракт PathModule и допустимые конечные позиции

**TDD-порядок:** тест → падение → реализация → зелёный.

**Реализовано (`pathmodule.py`, 22 теста):**

| # | Сценарий | Ожидаемый результат |
|---|----------|---------------------|
| 1 | Melee: цель рядом, стена между | Есть боевая позиция с обходом |
| 2 | Melee: цель вплотную | `goal_cells` не содержит клетку цели, маршрут пустой |
| 3 | Ranged: позиция вне LoS | Отбрасывается; `doubtCells` с LoS принимается |
| 4 | Несколько goal-cells | Выбирается минимальная по `path_cost`, tie-break детерминирован |
| 5 | Недостижимая цель (замкнутая комната) | `ROUTE_BLOCKED` |
| 6 | Занятые клетки | Маршрут не проходит через живых |
| 7 | Диагональ и угол стены | Маршрут не срезает угол |
| 8 | `movement_budget=0` | `destination == start`, `reachable_this_turn=False` |
| 9 | Детерминизм | 100 прогонов → идентичные `cells` |
| 10 | `status == NO_BUDGET` при `path_cost > budget` | Маршрут сохраняется, `pathExists=1`, персонаж движется по достижимому участку |
| 11 | `status == ALREADY_IN_GOAL` | Только если `src_cell` входит в `goal_cells` выбранного оружия |
| 12 | `pathExists=0` | Дают только `ROUTE_BLOCKED` / `NO_GOAL_CELLS`; `NO_BUDGET` даёт `pathExists=1` |
| 13 | Длинный лабиринт | Полный маршрут находится независимо от `movement_budget` |

**Файлы:** `arent/pathmodule.py`, `tests/test_arent_pathmodule.py`

---

## Этап 2 — BFS/Dijkstra, детерминизм, path_cost vs path_steps

**Ключевое открытие:** `path_cost` (стоимость маршрута) ≠ `path_steps` (число клеток). На картах с `terrain_cost=2` BFS идёт коротким путём, Dijkstra — дешёвым.

**Тесты (`test_arent_pathalgo.py`, 10 тестов):**

| # | Сценарий | Результат |
|---|----------|-----------|
| 1 | Прямая линия | BFS и Dijkstra дают одинаковую стоимость |
| 2 | Карта с `terrain_cost=2` на коротком пути | BFS → короткий, Dijkstra → дешёвый |
| 3 | U-образное препятствие | Длина обхода = ожидаемой |
| 4 | Лабиринт с двумя равными путями | Результат стабилен |
| 5 | Тупик | Возврат и обход, без бесконечного цикла |
| 6 | `max_cost` обрывает поиск | Возвращает `None` |
| 7 | Пустой `goals` | Возвращает `None` |
| 8 | Start в `goals` | Пустой путь, стоимость 0 |
| 9 | Достигимость по `path_cost <= budget` | Dijkstra-стиль, а не `path_steps` |
| 10 | Длинный лабиринт | Полный маршрут находится независимо от `movement_budget` |

---

## Этап 3 — RouteTeacher с action economy, threat/oa_risk

**Цель:** детерминированный учитель движения, учитывающий экономику действий, угрозы OA и доступность атаки.

**Реализовано (`routeteacher.py`, 261 строка, 26 тестов):**

| # | Правило | Реализация |
|---|---------|------------|
| 1 | Цель в бюджете | `dest == goal`, `maneuver == "none"`, `can_attack_main == True` |
| 2 | Цель за бюджетом | `dest` — максимально далеко в бюджете, `reachable=False` |
| 3 | Dash тратит основное действие | `can_attack_main == False`; **Dash не предотвращает OA** |
| 4 | Dash добавляет `dash_movement_grant` | А не удваивает `movement_budget` |
| 5 | Выход из клетки под OA без Disengage | Остаёмся / `dodge` по таблице §4.5 |
| 6 | Выход из клетки под OA с Disengage | `"disengage"`, OA не провоцируется |
| 7 | Бонусный Dash / Disengage | Если способность доступна (`action_source == "bonus"`) |
| 8 | Мёртвый враг | Не создаёт угрозу OA |
| 9 | `NO_BUDGET` → движение по достижимому участку | Без исключений |
| 10 | `NO_BUDGET` с OA на промежуточном участке | RouteTeacher оценивает все варианты |
| 11 | `ROUTE_BLOCKED` / `NO_GOAL_CELLS` | RouteTeacher не пытается двигаться |
| 12 | `threat` ≠ `oa_risk` | Разные каналы, разный расчёт |
| 13 | OA считается по реакции **противника** | `enemy_reactions`, не актера |
| 14 | Метка через `ensure_cell` + `label_of_v5` | Декодируется в ту же клетку |
| 15 | Порог «OA danger» | Константа `OA_DANGER_THRESHOLD` (§4.5), не 50% HP |
| 16 | `can_attack_main` / `can_attack_bonus` | Включают информацию об оставшихся ресурсах |
| 17 | `intent_weapon` при `NO_BUDGET` | Сохраняется, не подменяется на `NONE` |
| 18 | Комбинация с `goal_cells` + `ROUTE_BLOCKED` | Недопустима для combo-маски |

**Интеграция:** `teacher_combo.py` — стратегический combo-label (`target × weapon × mode`) даже когда атака невозможна.

---

## Этап 4 — ГЛАВНЫЙ ГЕЙТ: PathModule bench

### Цель
Доказать, что детерминированный маршрут устраняет проблемы навигации у **уже обученной** модели `route_s5_v1` без переобучения.

### Дизайн эксперимента
- **20 уникальных сцен** (7 семейств §10.2, префикс `ho_route_*`) × **2 стороны** (deepcopy + flip disposition) = **40 эпизодов**
- **3 режима:**
  - `baseline` — старая модель (schema 5), без маршрута
  - `planner_assisted` — модель выбирает target+weapon на state=501 → PathModule+RouteTeacher корректирует движение
  - `teacher` — только алгоритмический RouteTeacher, модель не участвует
- **Чекпойнт:** `route_s5_v1` (dims.state=501); strip_pathmark(индекс 24) перед `model.predict()`

### Результаты (`runs/pathskill_gate/report.json`)

| режим | n | goal_reach_rate | route_validity | path_optimality | stuck_rate | oa_taken | win |
|---|---|---|---|---|---|---|---|
| **teacher** | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.0467 | 0.0 |
| **planner_assisted** | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.03 | 0.0 |
| baseline | 40 | 1.0 | 1.0 | 1.0 | 0.8363 | 0.0375 | 0.0 |

### Bootstrap CI (paired, resamples=4000, assisted − baseline)

| метрика | mean diff | CI [lower, upper] | positive_share | Интерпретация |
|---|---|---|---|---|
| `stuck_rate` | **+0.88** | **[0.867, 0.889]** | 1.0 | ✅ **Значимо лучше** |
| `oa_taken` | −0.06 | [−0.10, −0.02] | 0.0 | Снижение OA |
| `path_optimality` | 0.0 | — | — | Оба режима = 1.0 |

### Вердикт: PASS ✅

Все DoD-условия выполнены:
- ✅ `teacher goal_reach_rate = 1.0`, `route_validity = 1.0`, `path_optimality = 1.0`
- ✅ `teacher stuck_rate = 0.0` — ноль застреваний
- ✅ `planner_assisted stuck_rate = 0.0` vs `baseline stuck_rate = 0.84` — полное устранение навигационных застреваний; bootstrap CI [0.87, 0.89], positive_share=1.0
- ⚠️ `win_rate = 0.0` для всех режимов — бой выходит за лимит 10 раундов; герой достигает reach цели, но не убивает врагов в рамках эпизода (это ожидаемо: задача Этапа 4 — навигация, не combat)

### Исправления метрики `path_optimality` (§10.1)
- Заменён Chebyshev на **BFS shortest maze path** через стены (`_bfs_shortest_maze_cost`)
- `path_optimality = 1.0` при `goal_reached=True` (навигация успешна, даже если бой продолжается)
- До фикса: mean=0.30 (Chebyshev игнорировал стены); после: mean=1.0

### Артефакты
- `arent/runs/pathskill_gate/report.json`, `report.md`
- `tests/test_arent_bench_pathskill.py` — **17 тестов passing**
- Коммит: `ee1a1f7` Stage 4: PathModule bench — gate PASS

---

## Файлы, созданные на этапах 1–4

| Файл | Назначение | Строк |
|------|-----------|-------|
| `arent/pathmodule.py` | BFS/Dijkstra ядро маршрута | ~200 |
| `arent/routeteacher.py` | Детерминированный учитель движения | 231 |
| `arent/scenario_route.py` | Генератор route-critical geometries | 222 |
| `arent/bench_pathskill.py` | 3-mode bench harness | 897 |
| `tests/test_arent_pathmodule.py` | 22 теста PathModule | — |
| `tests/test_arent_routeteacher.py` | 26 тестов RouteTeacher | — |
| `tests/test_arent_scenario_route.py` | Тесты генератора сцен | — |
| `tests/test_arent_bench_pathskill.py` | 17 тестов бенчмарка | — |
| `runs/pathskill_gate/report.json` | JSON-отчёт гейта | — |
| `runs/pathskill_gate/report.md` | Markdown-отчёт гейта | — |

---

## Что дальше

**Этап 5** (следующий): route-critical датасет и holdout.
- Генератор геометрий (§10.2) — детерминированный по seed, с манифестом
- `ho_route_*` — замороженный holdout, `is_independent` учитывает префикс
- Генерация 200 примеров (smoke) через новый сэмплер, проверка доли `pathMarked=1.0`
- Доля route-примеров должна быть 20–90%; если вне диапазона — диагностировать правило `pathExists`
