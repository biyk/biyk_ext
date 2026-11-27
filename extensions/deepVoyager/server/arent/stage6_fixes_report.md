# Этап 6 — Результаты исправлений (Частичный отчёт)
## Дата: 2026-03-18

---

## Выполнено

### Задача 1: Исправление melee goal_cells ✅

**Фикс:** `PathModule.goal_cells()` для режима `melee` теперь проверяет LOS через `striking_distance(ctx, cell, target_cell, reach_cells, segments)` вместо чистого `within_reach`.

**Тесты:** `tests/test_arent_pathmodule_melee_los.py` — 8 RED/GREEN тестов:
- Стена между героем и целью → клетка за стеной НЕ включается в goal_cells
- ALREADY_IN_GOAL только когда фактическая атака возможна
- goal_cells ⊆ strike_cells (согласованность с bench_pathskill)
- U-shape сценарий: hero(1,2), enemy(0,2), стена между ними → NO false ALREADY_IN_GOAL

**Регресс:** 1488 passed, 5 failed (те же pre-existing). Новых поломок нет.

---

### Задача 2: Проверка 4 недопустимых сцен holdout ✅

**Найдено:** Все 4 сцены имеют конфликт `expect` vs геометрия:

| сцена | hero_cell | enemy_cell | connected? | expect |
|-------|-----------|------------|------------|--------|
| ho_route_fork_00 | (5,10) | (2,3) | ❌ False | route_found |
| ho_route_crossroads_00 | (1,1) | (12,12) | ❌ False | route_found |
| ho_route_fork_bridge_00 | (1,1) | (10,12) | ❌ False | route_found |
| ho_route_labyrinth_choke_00 | (2,2) | (7,11) | ❌ False | route_found |

**Подтверждено:**
- Герой и цель в разных связных компонентах (`enemy_in_same_component=False`)
- Нет LOS ни от одной достижимой клетки до цели
- Все 8 соседей цели недоступны от героя (maze_cost = inf)

**Влияние на метрики:**
- `make_scenes` фильтрует по `expect=="route_found"` → сцены проходят фильтр
- `_has_reference(row)` → `optimal_reachable=False` → исключаются из знаменателя `path_optimality`
- Но влияют на `goal_reach_rate` (знаменатель = все эпизоды) → занижают метрику

**Решение:** Не менять frozen holdout. Добавить автоматическую проверку согласованности `expect` с геометрией при генерации новых сцен в `scenario_route.generate`.

---

### Задача 3: Исследование range_los_00 ✅

**Результаты прогона:**

| режим | first_reach_efficiency | move_steps | route_status |
|-------|----------------------|------------|--------------|
| teacher | **1.0** (cost=4) | 13 | ALREADY_IN_GOAL |
| s6_guided | 0.6667 (cost=6) | 11 | already_in_goal |
| s6_baseline | 0.6667 (cost=6) | 11 | no_route |

**Анализ PathModule:**
- PathModule работает корректно: находит optimal path cost=4, dest=(8,7)
- Cheapest goal: `(8,7)` maze_cost=4, has_los=True ✓
- Путь: `(11,11)→(11,10)→(10,9)→(9,8)→(8,7)` — диагональ через проход

**Проблема:** Модель выбрала cost=6 вместо оптимальных 4 → efficiency=0.6667 < gate 0.95.

**Вывод:** Проблема НЕ в PathModule, а в том что модель игнорирует route-канал.

**Тесты:** `tests/test_arent_ranged_optimal_goal.py` — 6 тестов (все прошли):
- goal_cells ⊆ strike_cells
- cheapest goal имеет минимальный maze_cost
- Стена блокирует ranged attack
- route() находит optimal path
- RangeLOS сцена: optimal_maze_cost ≤ 4
- PathModule route на range_los_00 оптимален

---

### Задача 4: Влияние route-канала (диагностика) 🔄

**Наблюдение:**
- guided и baseline дают **идентичные** результаты на range_los_00:
  - `efficiency=0.6667`, `stuck=0.8`, `oscillation=0.7`
- Разница только в `used_pathmodule_rate`: guided=1.0, baseline=0.0
- `route_status`: guided=`already_in_goal`, baseline=`no_route`

**Вывод:** Route-канал НЕ влияет на фактическое поведение модели на этой сцене. PathModule вызывается, но его рекомендация игнорируется.

**Требуется additional диагностика:** Сравнение grid-патчей guided vs baseline для одного состояния, анализ logits головы `cell`.

---

## Последующие шаги

1. ✅ Перегенерировать датасет с исправленным PathModule
2. 🔲 Прогон teacher/guided/baseline на замороженном holdout
3. 🔲 Повторный гейт
4. 🔄 Диагностикa route-канала (grid-патчи, logits)

**Статус Stage 6:** FAIL (гейт не пройден, path_optimality=0.9241 < 0.95)
