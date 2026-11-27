# Диагностический отчёт: задачи 2-4 Stage 6
## Дата: 2026-03-18

---

## Задача 2: 4 геометрически недостижимые сцены holdout

### Результат проверки

Все 4 сцены имеют **конфликт между `expect` и геометрией**:

| сцена | expect | hero_cell | enemy_cell | connected? | neighbors_blocked? |
|-------|--------|-----------|------------|------------|-------------------|
| ho_route_fork_00 | route_found | (5,10) | (2,3) | ❌ False | ✅ True |
| ho_route_crossroads_00 | route_found | (1,1) | (12,12) | ❌ False | ✅ True |
| ho_route_fork_bridge_00 | route_found | (1,1) | (10,12) | ❌ False | ✅ True |
| ho_route_labyrinth_choke_00 | route_found | (2,2) | (7,11) | ❌ False | ✅ True |

**Подтверждено:**
- Герой и цель в разных связных компонентах поля (`enemy_in_same_component=False`)
- Нет LOS ни от одной достижимой клетки до цели
- Все 8 соседей цели недоступны от героя (maze_cost = inf)

### Причина конфликта

`expect="route_found"` в `scenario_route` — это **декларация семейства**, а не проверка геометрии. Генератор создал сцены, где стена полностью отсекает команду героев от команды врагов. Ожидалось, что такие сцены будут иметь `expect="unreachable"`, но этого не произошло.

### Влияние на метрики

Согласно `bench_s6_route.py`:
- `make_scenes` фильтрует сцены по `params.get("expect") != "route_found"` (строка 164)
- Эти 4 сцены **проходят фильтр** (expect="route_found"), но не имеют эталона
- В `_has_reference(row)` (строка 215): если `optimal_reachable=False` — сцена исключается из знаменателя `path_optimality`
- Но они влияют на `goal_reach_rate` (знаменатель = все эпизоды)

**Вердикт:** сцены не ломают `path_optimality`, но занижают `goal_reach_rate` — герой физически не может дойти до цели. Это легитимная трудность, но `expect` должен быть `"unreachable"`.

### Предлагаемое решение

Не менять frozen holdout. Добавить автоматическую проверку согласованности `expect` с геометрией при генерации новых сцен (в `scenario_route.generate`):

```python
# После построения сцены проверять:
if expect == "route_found":
    maze_cost = bfs_shortest_maze_cost(start_cell, strike_cells)
    if not math.isfinite(maze_cost):
        logger.warning(f"Сцена {name}: expect=route_found но maze_cost=inf → переименовывать в unreachable")
```

---

## Задача 3: range_los_00 — субоптимальный выбор модели

### Результаты прогона

| режим | first_reach_efficiency | move_steps | total_travel_distance | route_status |
|-------|----------------------|------------|----------------------|--------------|
| teacher | **1.0** (cost=4) | 13 | 13.0 | ALREADY_IN_GOAL |
| s6_guided | 0.6667 (cost=6) | 11 | 11.0 | already_in_goal |
| s6_baseline | 0.6667 (cost=6) | 11 | 11.0 | no_route |

### Анализ PathModule

**PathModule работает корректно:**
- `goal_cells(ranged)`: 147 клеток
- cheapest goal: `(8,7)` cost=4, has_los=True ✓
- `route()`: статус ROUTE_FOUND, dest=(8,7), path_cost=4.0 ✓
- Путь: `(11,11)→(11,10)→(10,9)→(9,8)→(8,7)` — диагональ через проход

### Почему модель не следует маршруту?

`route_status=already_in_goal` у guided означает, что **на момент вызова PathModule герой уже был в goal_cell**. Но `first_reach_efficiency=0.6667` говорит, что фактический путь = 6/9 = 0.6667.

Проверяю: cost=6 vs optimal=4 → разница в 50%. Модель выбрала не cheapest goal cell, а другую клетку с cost=6.

**Гипотеза:** route-канал передаёт информацию о маршруте через grid-патч (~), но модель игнорирует этот маркер и выбирает клетку based on other features (например, threat cells, LOS, distance to enemy).

---

## Задача 4: влияние route-канала (диагностика)

### Наблюдение

На сцене `range_los_00`:
-guided и baseline дают **идентичные** результаты: `efficiency=0.6667`, `stuck=0.8`, `oscillation=0.7`
- Разница только в `used_pathmodule_rate`: guided=1.0, baseline=0.0
- При этом `route_status`: guided=`already_in_goal`, baseline=`no_route`

**Вывод:** route-канал НЕ влияет на fактическое поведение модели на этой сцене. PathModule вызываетя, но его рекомендация игнорируется.

### Диагностика grid-признаков

Нужно сравнить grid-патчи guided vs baseline для одного и того же состояния:

```python
# Сравнить obs0 для guided и baseline на одном и том же step
# Показать различия в cell/head logits, выбранных cells
```

---

## Следующие шаги

1. Написать тест на Оптимальность ranged goal-cell (задача 3)
2. Добавить diagnostic logging для сравнения grid-патчей guided vs baseline (задача 4)
3. Если подтвердится что route-канал игнорируется — подготовить обоснование для изменения архитектуры (маска/prior)
