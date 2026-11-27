# Этап 6 — Частичный отчёт (исправления + перегенерация)
## Дата: 2026-03-18
## Статус: FAIL → Исправления → Перегенерация в процессе

---

## 1. Исправление PathModule.goal_cells (melee + LOS) ✅

**Фикс:** `PathModule.goal_cells()` для melee теперь проверяет LOS через `striking_distance(ctx, cell, target_cell, reach_cells, segments)` вместо чистого `within_reach`.

**Тесты:** `tests/test_arent_pathmodule_melee_los.py` — 8 RED/GREEN тестов пройдены.

**Регресс:** 1488 passed, 5 failed (те же pre-existing: `test_arent_teacher_focus`, `test_service`, `test_tactics_config` ×3). Новых поломок нет.

---

## 2. Четыре геометрически недостижимые сцены holdout ✅

| сцена | hero_cell | enemy_cell | connected? | expect |
|-------|-----------|------------|------------|--------|
| ho_route_fork_00 | (5,10) | (2,3) | ❌ False | route_found |
| ho_route_crossroads_00 | (1,1) | (12,12) | ❌ False | route_found |
| ho_route_fork_bridge_00 | (1,1) | (10,12) | ❌ False | route_found |
| ho_route_labyrinth_choke_00 | (2,2) | (7,11) | ❌ False | route_found |

**Подтверждено:** все 4 сцены — герой и цель в разных связных компонентах, maze_cost = inf. `expect="route_found"` — декларация семейства, не проверка геометрии.

**Влияние на метрики:** `make_scenes` фильтрует по `expect=="route_found"`, эти сцены проходят фильтр. `_has_reference(row)` исключает их из знаменателя `path_optimality` (optimal_reachable=False). Но они занижают `goal_reach_rate`.

**Решение:** Не менять frozen holdout. Добавить проверку согласованности `expect` с геометрией при генерации новых сцен в `scenario_route.generate`.

---

## 3. Исследование range_los_00 ✅

**Наблюдение:** модель прошла cost=6 вместо оптимального cost=4.

**Анализ PathModule:** работает корректно — находит cheapest goal `(8,7)` с cost=4, маршрут построен.

**Проблема:** модель игнорирует route-канал и выбирает субоптимальную клетку. Route-канал передаёт информацию через grid-патч (`~`) и `pathMarked`/`pathLen`, но модель не следует маршруту.

**Результаты прогона:**
| режим | first_reach_efficiency | move_steps | route_status |
|-------|----------------------|------------|--------------|
| teacher | 1.0 | 13 | ALREADY_IN_GOAL |
| s6_guided | 0.6667 | 11 | already_in_goal |
| s6_baseline | 0.6667 | 11 | no_route |

**Вывод:** route-канал не влияет на поведение модели. Требуется дополнительная диагностика (задача 4).

---

## 4. Текущий статус

- Генерация 10k датасета + обучение запущены (фоновый процесс PID 4276, timeout=7200s)
- Предыдущая попытка (fix2) оборвалась на epoch 11/20 из-за разрыва Ray client
- Новая попытка (fix3) использует увеличенный таймаут
- После завершения обучения: run bench на frozen holdout и повторный гейт

## 5. Следующие шаги после завершения генерации

1. Проверить best_epoch и val metrics нового чекпойнта
2. Запустить bench_s6_route на frozen holdout (teacher / guided / baseline)
3. Сравнить с предыдущим чекпойнтом route_s6_10k
4. Прогонить full gate verdict
5. Если PASS → закрытие Stage 6; если FAIL → анализ слабых сцен

---

## Заметки

- `PathModule.goal_cells` fix применён до генерации нового датасета
- Тесты: 53 passed (включая новые 14: 8 melee_los + 6 ranged_optimal)
- Pre-existing failures unchanged (5)