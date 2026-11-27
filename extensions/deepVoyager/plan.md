# plan.md — навык «поиск пути» (PathModule) для нейроагента `arent`

**Версия:** 1.5 · **Дата:** 2026-11-17 · **Статус:** этапы 0–5 ✅; этап 6 — schema 6 реализован, smoke train ✅, gen smoke ✅ (18 групп), two-pass §7 ✅, TeacherCombo 22 тестов ✅; 10k можно запускать

Документ — контракт для ИИ-агентов, которые будут реализовывать этапы. Он главнее любых
предположений агента: если агент считает, что «лучше сделать иначе», он **останавливается и
спрашивает пользователя**, а не переписывает план.

---

## 0. Как пользоваться этим файлом

1. Прочитай §1–§8 целиком. Это ~15 минут, но без этого этапы бессмысленны.
2. Ответь на контрольные вопросы §13.1 **письменно в ответе пользователю**. Если не можешь
   ответить — читай дальше, пока не сможешь.
3. Возьми **один** этап из §9. Не начинай следующий, пока DoD текущего не выполнен.
4. Работай по TDD: сначала падающий тест, потом код.
5. После этапа: прогони команды из DoD и **вставь фактический вывод** в отчёт. Без вывода
   отчёт не считается.
6. Обнови строку в трекере §14 (статус, дата, артефакты).
7. Не коммить. Коммит делает пользователь (правило `AGENTS.md`).

---

## 0.5. Текущий статус (актуально на 2026-11-16)

### Выполнено (этапы 0–4 по plan.md)

| Этап | Что сделано | Файлы | Статус |
|------|-------------|-------|--------|
| 0. Санитарный | Удалён дубликат `_path_to_nearest_enemy`; `build_route` явный параметр; `pathMarked` только для schema 6 | `arent/observe.py`, `arent/dataset.py` | ✅ |
| 1. PathModule контракт | 13+ тестов: маршрут до боевой позиции, `ROUTE_BLOCKED`, `NO_BUDGET`, `ALREADY_IN_GOAL`, детерминизм 100 прогонов | `arent/pathmodule.py`, `tests/test_arent_pathmodule.py` | ✅ |
| 2. BFS/Dijkstra | `path_cost ≠ path_steps`; `_bfs_shortest_maze_cost` использует `_edge_clear` для всех рёбер; parity с `legal_steps` | `arent/pathmodule.py`, `tests/test_sim_legality_parity.py` (15 тестов) | ✅ |
| 3. RouteTeacher | Action economy (dash/disengage/dodge), threat ≠ oa_risk, оружие selection из dest_cell, `strike_cells()` централизовано | `arent/routeteacher.py`, `tests/test_arent_routeteacher.py` (19 тестов) | ✅ |
| 4. Гейт на текущей модели | bench_pathskill.py: teacher/assisted/baseline на `route_s5_v1`; `gate=PASS`; bootstrap CI для stuck_rate, oa_taken, path_optimality | `arent/bench_pathskill.py`, `tests/test_arent_bench_pathskill.py` (35 тестов) | ✅ |

### Дополнительно выполнено (вне номеров plan.md)

| Работа | Что сделано | Результат |
|--------|-------------|-----------|
| Stage D (геометрии) | +6 новых семейств: `spiral_corridor`, `fork_bridge`, `open_field_scattered`, `labyrinth_choke`, `dual_room_with_gap`, `crossroads` | 18 семейств всего (было 12); все валидны через `build_payload`+`BattleContext`; `test_arent_scenario_route.py` — 68 тестов |
| Stage C (BC-датасет) | Regenerate с расширенными семействами; дедуп по `state_key`; split по геометрии | `route_bc_expanded_s999.jsonl`: 259 строк, 259 уникальных `state_key`, 240 уникальных state-векторов, 246 уникальных пар state+label, 5 state-групп с конфликтующими метками (13 строк); schema=5, state=502, `pathMarked=1` — 0 строк; 17/18 семейств (цель 300 не достигнута — `RouteTeacher` детерминирован) |
| Stage B аудит-тесты | +12 тестов: action economy, weapon selection из dest_cell, metric edge cases | `tests/test_arent_bench_pathskill.py` — 35 тестов (не 149: прежняя цифра была неверной) |
| Stage 5 holdout-тесты | `test_arent_route_holdout.py`: 12 тестов на изоляцию holdout, reserved geometry, свойства BC | 12 passed |

**Измеренный регресс (2026-11-16, `arent/.venv`)** — 9 файлов:
`test_arent_pathmodule.py` 24, `test_arent_routeteacher.py` 19, `test_arent_scenario_route.py` 68,
`test_arent_bench_pathskill.py` 35, `test_arent_independent.py` 11, `test_arent_route_holdout.py` 12,
`test_sim_legality_parity.py` 15, `test_arent_dagger_route.py` 13, `test_arent_teacher_combo.py` 12
= **209 passed in 27.61s**. Прежние «207 passed» и «62/149/26 тестов» — устаревшие/неверные.

### В работе сейчас

**Этап 5 формально не закрыт:** DoD требует smoke-генерацию схемы 6
(`gen --scenarios 8 --count 200 --schema 6 --route`; 200 примеров, `pathExists` 30–70%,
≥ 8 групп, `test_arent_dataset_v6.py` + `test_arent_independent.py`). Такого запуска нет.
Файл `arent/data/samples/route6_smoke.jsonl` — **не** schema 6: `meta.schema=5`, 200 строк,
40 групп, источники `ho_route_*`. Он не является заменой smoke схемы 6 и не должен идти в обучение.

Schema-6 smoke заблокирован отсутствием `spec6`/`encode_v6`/`SAMPLERS[6]`; D8 блокирует только
обучение и боевой инференс, не генерацию выборки.

### Следующие этапы (по plan.md)

| Этап | Что нужно сделать | Статус |
|------|-------------------|--------|
| 5. Данные + holdout | BC frozen (259 states), holdout sealed (`ho_route_*` seeds 100/200), тесты добавлены; **не хватает schema-6 smoke** (см. выше) | 🟡 DoD не закрыт |
| 6. Схема 6 + 10k | `spec6.py`, `encode_v6.py`, spatial encoder 33×33×9, `dims_for(6)`, `SAMPLERS[6]`; warm-start аудит тензоров | ⬜ не начат |
| 7. 30k | Оценка на `ho_route_*`; гейты route_validity ≥ 0.99, path_optimality ≥ 0.95 | ⬜ не начат |
| 8. 100k + DAgger | DAgger-раунды: модель играет, RouteTeacher размещает, переобучение; финальная оценка vs random/greedy/planner | ⬜ не начат |

### Красные флаги (из §12.1, актуальны)

- `ho_route_*` **не использовался** в обучении/подборе и не должен использоваться.
- Схемы 2–5 не меняются.
- Пороги гейтов не сдвигаются.

---

**Термины**

| Термин | Значение |
|---|---|
| клетка (cell) | `(row, col)` — как в `planner/geometry.py` |
| боевая позиция | клетка, из которой цель атакуема по правилам оружия/заклинания (reach/range + LoS) |
| маршрут (route) | упорядоченный список клеток от текущей до боевой позиции |
| `intent_*` | стратегическое намерение: кого и чем атаковать после сближения |
| `action_weapon` | оружие/способность, реально используемые в текущем ходу |
| `path_steps` | число клеток маршрута (без стартовой) |
| `path_cost` | суммарная стоимость перехода по `real_terrain_cost` (Dijkstra-единица) |
| `movement_budget` | бюджет перемещения в единицах стоимости за ход (не число клеток!) |
| PathModule | детерминированный модуль поиска маршрута (**часть пакета модели**, не HTTP) |
| RouteTeacher | детерминированный учитель, превращающий маршрут в метку действия с учётом action economy |
| `teacher_combo` | детерминированный учитель стратегической комбинации `target × weapon × mode` |

---

## 1. Цель и не-цели

### Цель

Научить нейросеть **использовать** навык поиска пути: выбирать стратегическое намерение
(цель + оружие + режим) с учётом геометрии, оценивать маршрут и принимать боевые решения,
имея на руках корректный путь.

### Не-цели (запрещено в этом плане)

- Учить сеть **искать** путь весами. Путь всегда ищет алгоритм.
- Поднимать отдельный HTTP-эндпоинт под навык. Существующий `/path` остаётся JS-фолбэком
  и не является частью навыка.
- Обучаемая голова `useRoute` на первом этапе (см. §2, решение 2).
- Трогать пороги гейтов проекта и подгонять метрики под желаемый результат.
- Менять поведение схем 2–5. Новые поля включаются только явным флагом/ресурсом.
- Смешивать эксперименты этапа 4 (schema 5) с обучением схемы 6 (этапы 6–8).

---

## 2. Зафиксированные решения

| № | Решение | Следствие |
|---|---|---|
| 1 | Путь ищет **алгоритм** (BFS/Dijkstra), код лежит в пакете `arent/` (вариант A) | новый HTTP не нужен; путь всегда корректен |
| 2 | Головы `useRoute` **нет**. PathModule вызывается программно | не тратим ёмкость сети на детерминированное «есть ли путь» |
| 3 | PathModule ищет путь до **боевой позиции**, а не до клетки врага | melee: клетка в пределах reach; ranged: дальность + LoS (+ заклинания) |
| 4 | Несколько допустимых конечных клеток | алгоритм ищет минимум по стоимости до любого из набора |
| 5 | BFS при равных стоимостях, Dijkstra при разных | интерфейс общий, реализация подменяема |
| 6 | Двухпроходный forward с **закреплённой целью** | forward #1 — intención combo; forward #2 — действие; цель и оружие не меняются во #2 |
| 7 | `intent_*` (стратегическое) ≠ `action_weapon` (текущее действие) | при `NO_BUDGET` стратегия сохраняется, но `action_weapon=NONE` допустим |
| 8 | `teacher_combo` — детерминированный учитель стратегической комбинации | старый BattleCast не умеет выбирать combo при недостижимой цели |
| 9 | RouteTeacher — обязательный детерминированный компонент | старый BattleCast не умеет следовать маршруту, его метки запрещены при наличии маршрута |
| 10 | Сохраняем все 4 головы: `cell`, `target`, `weapon`, `maneuver` | Dash/Disengage/Dodge не теряются |
| 11 | Схема 6: карта 33×33 × 9 каналов + spatial encoder | `real_terrain_cost` — внутренние данные PathModule, не канал сети |
| 12 | Warm-start только после аудита тензоров | сначала §11, потом решение |
| 13 | Масштаб поэтапно: 200 → 10k → 30k → 100k | переход только при подтверждённом прогрессе |
| 14 | Holdout — отдельные **геометрии**, а не новые seed похожих карт | см. §10.2 |
| 15 | Главный гейт: сначала доказать пользу PathModule на **существующей** модели | этап 4 обязателен до обучения схемы 6 |
| 16 | Obs0 — `combo_NLL(target × weapon × mode)`, obs1 — полный joint action | §8; obs0 не обучается маршрутной метке RouteTeacher |
| 17 | RouteTeacher учитывает action economy, включая OA и бонусные действия | `action_source = none | action | bonus` |
| 18 | `threat` и `oa_risk` разделены | `threat` — клетка под ударом (melee); `oa_risk` — выход из reach при наличии реакции у конкретного врага |
| 19 | `weapon_mode` определяется предварительно, тройка intent закрепляется | forward #1 выбирает combo; forward #2 не может изменить target/weapon/mode |
| 20 | `path_steps` / `path_cost` / `movement_budget` разделены | достижимость = `path_cost <= movement_budget`, не `steps <= budget` |
| 21 | `RouteResult` с явным статусом | `ALREADY_IN_GOAL | ROUTE_FOUND | ROUTE_BLOCKED | NO_BUDGET | NO_GOAL_CELLS`; NO_BUDGET ≠ отсутствие маршрута |
| 22 | PathAlgorithm ищет полный маршрут без `movement_budget` | `max_cost` не равен budget; обрезка по бюджету делается в PathModule после поиска |
| 23 | `weapon=NONE` — легальный вариант joint-действия | при `NO_BUDGET` цель недостижима в этом ходу, `action_weapon=NONE` допустим |
| 24 | Combo-маска по `RouteStatus` | `ROUTE_FOUND`/`ALREADY_IN_GOAL`/`NO_BUDGET` допустимы; `ROUTE_BLOCKED`/`NO_GOAL_CELLS` — нет |
| 25 | Детерминированный порядок соседей и tie-break | фиксированный порядок обхода, `(path_cost, row, col)` — не порядок `dict` |
| 26 | Production-инференс backend проверяется до фиксации torch-only | §15 D8 |
| 27 | Объём поддержки заклинаний v1 | обычные атаки + простые одноцелевые заклинания; полноценная оценка AoE — в следующей версии |

---

## 3. Архитектура

```
payload сцены (стены, токены, оружие, скорости, реакции)
        │
        ├──► PathModule(боевая позиция, weapon_mode, budget_cost) ──► RouteResult
        │            ▲
        │            └── детерминированный BFS/Dijkstra (код в arent/, без сети)
        │
        ├──► ПРЕДВАРИТЕЛЬНЫЙ РАСЧЁТ всех целей до forward #1:
        │       для каждой цели × каждого режима атаки × каждого оружия:
        │       goal_cells, path_exists, path_cost, path_steps, reachable_this_turn, route_status
        │            │
        │            ▼
        └──► forward #1 (без своего маршрута, с path-характеристиками целей):
                       выбирает combo = intent_target × intent_weapon × intent_mode
                       с помощью combo_NLL над допустимыми комбинациями
                                   │
                                   ▼
                              combo закрепляется
                                           │
                                           ▼
                                    PathModule(target, weapon_mode, movement_budget)
                                           │
                                           ▼
                                    RouteResult (status, cells, destination, path_cost, ...)
                                           │
                                           ▼
                                    obs1 (маршрут на grid, ~, path* признаки)
                                           │
                                           ▼
                                    forward #2 (с маршрутом, combo закреплена):
                                    cell / maneuver / action_weapon
                                           │
                                           ▼
                                    RouteTeacher → метка действия (обучение)
                                    decode        → план для Foundry (инференс)
```

Ключевое разделение:

- **алгоритм** (`PathAlgorithm`) — знает только граф клеток и стоимости;
- **интерфейс** (`PathModule`) — знает сцену, цель, бюджет, правила боевой позиции;
- **учитель стратегии** (`teacher_combo`) — знает сцену и выдаёт метку combo для `combo_NLL`;
- **учитель движения** (`RouteTeacher`) — знает маршрут, бюджет, OA/Disengage, action economy и выдаёт метку действия.

Ни один из четырёх не вызывает сеть и не зависит от чекпойнта.

---

## 4. Контракты

### 4.1 `RouteResult` — явный статус

```python
# arent/pathmodule.py
from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional

Cell = Tuple[int, int]

class RouteStatus(Enum):
    ALREADY_IN_GOAL = "already_in_goal"   # src_cell уже в goal_cells выбранного оружия/заклинания
    ROUTE_FOUND = "route_found"           # путь найден, цель достижима за budget_cost
    ROUTE_BLOCKED = "route_blocked"       # цель недостижима (стены/занятость/дистанция): маршрута нет
    NO_BUDGET = "no_budget"               # путь существует, но цель не укладывается в movement_budget этого хода
    NO_GOAL_CELLS = "no_goal_cells"       # нет допустимых боевых позиций


@dataclass(frozen=True)
class RouteResult:
    status: RouteStatus
    cells: Tuple[Cell, ...]        # БЕЗ стартовой клетки (полный маршрут, даже при NO_BUDGET)
    dirs: Tuple[str, ...]          # len(dirs) == len(cells)
    path_steps: int                # число переходов = len(cells) (без стартовой клетки)
    path_cost: float               # суммарная стоимость real_terrain_cost по полному маршруту
    movement_budget: float         # бюджет перемещения в единицах стоимости
    goal_cell: Optional[Cell]      # выбранная боевая позиция; None при NO_GOAL_CELLS
    destination: Cell              # клетка, достижимая за movement_budget (может != goal_cell)
    reachable_this_turn: bool      # destination == goal_cell
    reason: Optional[str]          # деталь только при non-success
```

**Инварианты (проверяются тестами):**

1. `status == NO_GOAL_CELLS` ⇒ `cells == ()`, `goal_cell is None`.
2. `status == ALREADY_IN_GOAL` ⇒ `cells == ()`, `destination == goal_cell == src_cell`, и `src_cell` входит в `goal_cells` выбранного оружия/заклинания (не в клетку врага).
3. `status == ROUTE_FOUND` ⇒ `reachable_this_turn == True`, `destination == goal_cell`.
4. `status == NO_BUDGET` ⇒ `reachable_this_turn == False`, `destination != goal_cell`, **маршрут существует и сохраняется** (`cells` — полный путь); персонаж движется по максимальному достижимому участку в рамках `movement_budget`; `pathExists=1`.
5. Только `status == ROUTE_BLOCKED` или `NO_GOAL_CELLS` означают отсутствие маршрута (`pathExists=0`).
6. Каждая клетка маршрута проходима и свободна (кроме старта).
7. Маршрут не проходит сквозь стену, занятую клетку, не срезает угол стены.
8. `path_cost` — сумма `real_terrain_cost` по переходам, **не** число клеток.
9. Достижимость: `path_cost <= movement_budget` (Dijkstra-стиль), не `path_steps <= budget`.
10. Детерминизм: один вход → один выход (проверка 100 прогонов).
11. Tie-brek: `(path_cost, row, col)` — не порядок `dict`; при равных стоимостях выбирается клетка с меньшим `row`, затем меньшим `col`.
12. Порядок соседей фиксирован (не `set`/`dict` без сортировки).

### 4.2 `PathAlgorithm`

```python
# arent/pathalgo.py
Cell = Tuple[int, int]

class PathAlgorithm(Protocol):
    name: str
    def shortest(
        self,
        start: Cell,
        goals: AbstractSet[Cell],
        passable: Callable[[Cell], bool],
        step_cost: Callable[[Cell, Cell], float],
        neighbors: Callable[[Cell], Iterable[Cell]],
        max_cost: Optional[float] = None,
    ) -> Optional[List[Cell]]:
        """Кратчайший путь start→любая goal; None, если недостижимо.

        max_cost — ограничение для отсечения поиска (опционально), НЕ движение_budget.
        PathModule вызывает shortest без max_cost (или с очень grandes max_cost),
        а затем обрезает найденный путь по movement_budget самостоятельно.
        """

class BFS(PathAlgorithm):      # все step_cost равны 1
    ...

class Dijkstra(PathAlgorithm): # произвольные неотрицательные step_cost
    ...
```

- `BFS` и `Dijkstra` — **разные классы**, не флаг внутри.
- Выбор в `PathModule`: если `real_terrain_cost` всюду 1 → `BFS`; иначе `Dijkstra`.
- Соседи и проходимость — **только** из `planner.explore.legal_steps` / `libs.quin.SimplePathfinder`
  (`_cell_valid`, `_edge_valid`, правило углов). Копирование правил запрещено (§12).
- `shortest` не принимает `movement_budget` как `max_cost`. Он ищет **полный** маршрут
  независимо от бюджета текущего хода.

### 4.3 Стратегическое намерение и действие текущего хода

**Разделение:**

| Сущность | Назначение | Пример |
|---|---|---|
| `intent_target` | Кого планируем атаковать после сближения | ближайший дальнобойный враг |
| `intent_weapon` | Какое оружие планируем использовать | лонгсворд |
| `intent_mode` | Режим атаки | melee |
| `action_weapon` | Что реально применяем в этом ходу | `NONE` при `NO_BUDGET`, иначе то же, что `intent_weapon` |

**Псевдокод предварительного расчёта (внутри политики/рантайма, не сети):**

```python
move_options = []
for target in enemies_alive:
    for weapon in weapons_compatible_with(target):
        for mode in ("melee", "ranged", "spell"):
            if not weapon.supports(mode): continue
            goals = PathModule.goal_cells(target_id, mode, weapon)
            route = PathModule.route(target_id, movement_budget, mode, weapon)
            move_options.append({
                "target_id": target.id,
                "weapon_id": weapon.id,
                "weapon_mode": mode,
                "goal_cell": route.goal_cell,
                "route_status": route.status,
                "path_exists": route.status in (ROUTE_FOUND, ALREADY_IN_GOAL, NO_BUDGET),
                "path_cost": route.path_cost if route else INF,
                "path_steps": route.path_steps if route else INF,
                "reachable_this_turn": route.reachable_this_turn if route else False,
            })
```

Примечание: `path_exists` включает `NO_BUDGET` — маршрут существует, просто цель не достижима за этот ход.

- **melee**: клетка свободна и проходима; `cell_distance(cell, target_cell) <= reach_cells + tolerance` (`reach_tolerance` из `points.json`); клетка цели сама по себе **не** боевой позиция.
- **ranged**: `cell_distance <= doubtCells` оружия и `los_clear(ctx, cell, target_cell, sight)`; при равной стоимости предпочитать `<= sureCells`.
- **spell (заклинания v1)**: только простые одноцелевые заклинания с определённой дальностью и LoS; AoE — в следующей версии.
- Занятость: живые токены (кроме `src`) блокируют клетку; цель блокирует свою.
- Стены и углы: `legal_steps`.
- При нескольких оружиях/режимах — перебор и минимум по `path_cost`.

### 4.4 Маска допустимых комбинаций

Комбинация `target × weapon × mode` допустима для `combo_NLL` только если:

| RouteStatus | Допустима? |
|---|---|
| `ROUTE_FOUND` | да |
| `ALREADY_IN_GOAL` | да |
| `NO_BUDGET` | да (путь существует) |
| `ROUTE_BLOCKED` | нет |
| `NO_GOAL_CELLS` | нет |

Если **все** комбинации недоступны — детерминированный fallback без ложного выбора недостижимой цели (первая по порядку комбинация с `goal_cells != []`, но `route_status == ROUTE_BLOCKED` не выбирается; если и таких нет — комбинация с минимальным `path_cost` среди `NO_GOAL_CELLS` помечается как недопустимая, а модель обучается выбирать «без действия»).

### 4.5 `RouteTeacher` с action economy

```python
# arent/routeteacher.py
from dataclasses import dataclass
from typing import Dict

Cell = Tuple[int, int]

@dataclass(frozen=True)
class MoveDecision:
    dest_cell: Cell
    dirs: Tuple[str, ...]
    maneuver: str            # "none" | "dash" | "disengage" | "dodge"
    action_source: str       # "none" | "action" | "bonus"
    oa_risk: float           # ожидаемый урон от OA на маршруте (0..1+)
    can_attack_main: bool    # остаётся ли основное действие для атаки
    can_attack_bonus: bool   # остаётся ли бонусное действие для атаки
    reason: str


class RouteTeacher:
    def decide(
        self,
        ctx,
        route: RouteResult,
        movement_budget: float,
        remaining_actions: Dict[str, int],   # актера: action, bonus, movement (в единицах стоимости)
        enemy_reactions: Dict[str, bool],     # enemy_id → есть ли ещё реакция для OA
    ) -> MoveDecision:
        """Детерминированное правило: маршрут + бюджет + угрозы + action economy → клетка и манёвр."""
```

- `remaining_actions` — остаток ресурсов **актера**: `action` (основное), `bonus` (бонусное), `movement` (оставшееся перемещение в единицах стоимости).
- `enemy_reactions` — карта `enemy_id → bool`: имеет ли противник ещё доступную реакцию для OA. Каждый противник тратит реакцию не более одного раза до восстановления.
- Dash добавляет к бюджету `dash_movement_grant` (скорость персонажа), а не удваивает `movement_budget`. Достижимая клетка при Dash ищется по бюджету `movement + dash_movement_grant`.

**Action economy (D&D 5e):**

| Манёвр | Действие | action_source | Может атаковать основным после | Может атаковать бонусом после | Dash предотвращает OA |
|---|---|---|---|---|---|
| `none` | нет | `none` | да | если есть бонусная атака | — |
| `dash` | основное | `action` | нет | зависит от способности | **нет** |
| `disengage` | основное | `action` | нет | зависит от способности | — (предотвращает OA при выходе) |
| `dodge` | основное | `action` | нет | зависит от способности | — |

- Бонусный Dash / бонусный Disengage доступны только если соответствующая способность есть у персонажа (проверяется в симуляторе, не предполагается автоматически).
- Бонусная атака после основного действия возможна только при наличии соответствующей возможности (off-hand и т.п.), не автоматически.

**Правила (каждая ветка — тест):**

| Условие | `dest_cell` | `maneuver` | `action_source` | `can_attack_main` | `can_attack_bonus` |
|---|---|---|---|---|---|
| `route.status == ROUTE_BLOCKED` или `NO_GOAL_CELLS` | текущая клетка | `"none"` | `"none"` | да | зависит от бонуса |
| `route.status == ALREADY_IN_GOAL` | текущая | `"none"` | `"none"` | да | зависит от бонуса |
| `route.status == ROUTE_FOUND` и путь укладывается в `movement_budget`, выход не вызывает OA | `goal_cell` | `"none"` | `"none"` | да | зависит от бонуса |
| `route.status == ROUTE_FOUND` и путь укладывается, но выход вызывает OA, Disengage доступен | `goal_cell` | `"disengage"` | `"action"` или `"bonus"` | нет | зависит от бонуса |
| `route.status == ROUTE_FOUND` и путь укладывается, OA, Disengage недоступен, урон OA ≥ порогу | текущая | `"dodge"` | `"action"` | нет | зависит от бонуса |
| `route.status == NO_BUDGET` | макс. далеко за `movement_budget` | `"none"` | `"none"` | **нет** | зависит от бонуса |
| `route.status == NO_BUDGET`, Dash добавляет `dash_movement_grant`, действие свободно | макс. далеко за `movement_budget + dash_movement_grant` | `"dash"` | `"action"` / `"bonus"` | нет | зависит от бонуса |
| `route.status == NO_BUDGET`, Dash недоступен или действие занято | макс. далеко за `movement_budget` | `"none"` | `"none"` | **нет** | зависит от бонуса |
| Цель недостижима вообще (нет goal_cells) | текущая | `"dodge"` если есть угроза и действие свободно, иначе `"none"` | `"action"` / `"none"` | зависит от манёвра | зависит от бонуса |

**OA при `NO_BUDGET`:** RouteTeacher оценивает **все** варианты перемещения (обычное, Dash, Disengage, бонусный Disengage, остановка перед выходом из reach) и не выбирает самый длинный маршрут автоматически, если он создаёт неоправданный риск. Для каждого варианта учитываются:
- реакции конкретных противников (`enemy_reactions`);
- факт выхода из их `reach`;
- ожидаемый урон OA;
- количество **уникальных** противников, способных провести OA (повторный выход из reach одного противника не суммируется);
- наличие Disengage (обычный/бонусный);
- безопасность конечной позиции.

**threat vs oa_risk:**

- `threat` (канал карты): клетка, в которой сущность может быть атакована ближним боем (melee reach противника). **OA не входит; ranged и заклинания не учитываются в этом канале v1.**
- `oa_risk` (риск по переходам): для каждого перехода маршрута считается, выходит ли он из `reach` живого противника **у которого ещё доступна реакция** (`enemy_reactions[enemy_id] == True`). Риск = сумма `expected_damage_OA` по уникальным переходам. Порог «OA danger» — константа `OA_DANGER_THRESHOLD` в `routeteacher.py` (предложение: `expected_damage >= hp_current * 0.3`), не 50% HP без обоснования. Единственный параметр порога.

### 4.6 `teacher_combo` — учитель стратегической комбинации

```python
# arent/teacher_combo.py
@dataclass(frozen=True)
class ComboLabel:
    target_id: str
    weapon_id: str
    weapon_mode: str
    reachable: bool          # цель достижима за этот ход (ROUTE_FOUND / ALREADY_IN_GOAL)
    route_status: RouteStatus


class TeacherCombo:
    def label(self, ctx, enemies_alive, weapons) -> ComboLabel:
        """Детерминированный выбор приоритетной комбинации target × weapon × mode.

        Выдаёт метку даже когда текущая атака невозможна (NO_BUDGET),
        не подменяя стратегический выбор оружия на weapon=NONE.
        """
```

Логика:

1. Перебор всех целей × оружий × режимов (как в §4.3).
2. Приоритет: цель с `ROUTE_FOUND` / `ALREADY_IN_GOAL` выше, чем с `NO_BUDGET`; среди равных — минимум `path_cost`.
3. Выдаёт `ComboLabel` с сохранённым стратегическим оружием, даже если `action_weapon` будет `NONE` в текущем ходу.
4. Старый BattleCast не заменяет `teacher_combo` при разметке `combo_NLL`.

---

## 5. Карта существующего кода (что переиспользовать)

| Файл | Что берём | Чего делать нельзя |
|---|---|---|
| `server/libs/quin.py` | `SimplePathfinder`: `dirs`, `dir_names`, `_cell_valid`, `_edge_valid`, `find_path` | копировать правила стен/углов в новый модуль |
| `server/planner/explore.py` | `legal_steps`, `reachable_paths`, `best_strike` | переписывать «своими» правилами |
| `server/planner/geometry.py` | `cell_distance`, `within_reach`, `DIR_VECTORS`, `apply_moves` | считать расстояние по-своему |
| `server/planner/armament.py` | `Weapon.mode_at`, `sure_cells`, `doubt_cells` | вводить новую формулу дальности |
| `server/planner/points_spec.py` | `Tuning`: `reach_tolerance`, `feet_per_cell`, `point_blank` | хардкодить футы/клетки |
| `server/planner/context.py` | `BattleContext`: `src_cell`, `speed_steps`, `cell_of`, `token`, `hostile_targets` | лезть в `ctx.raw` напрямую без нужды |
| `server/arent/observe.py` | `_grid`, `_stamp_features`, `observe`, `_path_to_nearest_enemy` | менять дефолтное поведение |
| `server/arent/slots.py` | `build`, `ensure_cell`, `attackable` | расширять слоты без теста |
| `server/arent/slots_v3.py` | `label_of_v5`, `decode_v5`, `ensure_plan` | дублировать label/decode |
| `server/arent/spec5.py` | `dims5`, `MANEUVER_*` | менять схему 5 |
| `server/arent/net.py` | `Config`, `_profile`, `dims_for`, `default_config` | ломать профили схем 2–5 |
| `server/arent/train.py` | BC-цикл, warm-start, отбор | менять критерий отбора для старых схем |
| `server/arent/scores.py` | `metrics`, `by_source` | ослаблять метрики |
| `server/arent/splitting.py` | `split_grouped` | мешать holdout в train |
| `server/arent/dataset.py` | `generate`, `scenario_sources`, `SAMPLERS` | включать route-режим глобально по умолчанию |
| `server/arent/teacher.py` | `Labeled`, `label_ctx` | обходить учителя при разметке |
| `server/arent/backend.py` | `load_policy`, `build` | фиксировать torch-only без проверки production-инференса (§15 D8) |

**Известные дефекты, которые надо закрыть до начала этапов (этап 0):**

1. `arent/observe.py` содержит **две** функции `_path_to_nearest_enemy` (около строк 83 и 123).
   Вторая перекрывает первую; тесты проверяют только одну из них.
2. `me.pathMarked` вычисляется в `observe`, но **не** попадает в `encode.me_features()`
   (`arent/encode.py`). Исправляется только для новой схемы 6.
3. Route-режим включается глобальным флагом `_BUILD_ROUTE_MODE` — при утечке в обычную выборку
   портит данные. Нужен явный параметр `generate(..., build_route=False)` + тест «без флага выборка
   не содержит `~`».

---

## 6. Схема 6

Новый модуль `server/arent/spec6.py`, `SCHEMA = 6`. Схемы 2–5 не меняются.

### 6.1 Входы

| Блок | Размер | Содержимое |
|---|---|---|
| grid | 33×33 × 9 каналов | стена, враг, союзник, прочий, цель, маршрут, `threat`, `terrain_cost`, `cover` |
| me | прежние + 5 | `pathExists`, `pathCost`, `pathProgress`, `reachableThisTurn`, `distToTargetCells` |
| target slot | прежние + 3 | `pathExistsToTarget`, `pathCostToTarget`, `reachableThisTurn` |
| прочее | как в v5 | enemies/allies/weapons/cells/maneuvers |

- `pathCost` — **стоимость** (с учётом terrain и манёвра), `distToTargetCells` — **расстояние**
  по прямой. Не смешивать; тест на различие (карта с обходом: cost > dist).
- `movement_progress`: положительное значение означает **уменьшение** оставшейся стоимости пути
  (`path_cost`remaining снижается).

Каналы карты:

- `wall` — стена/непроходимо (1);
- `enemy` / `ally` / `other` — занятые клетки по классификации `observe._classify`;
- `target` — закреплённая цель;
- `route` — клетки маршрута;
- `threat` — клетки, в которых сущность может быть атакована **ближним боем** (melee reach).
  OA не входит; ranged и заклинания в этом канале v1 не учитываются;
- `terrain_cost` — нормированная стоимость прохождения клетки (1 → 0.5, 2 → 1.0). Используется
  в наблюдении нейросети как признак.
- `real_terrain_cost` — **внутренние данные PathModule**, действие перемещения в единицах
  перемещения (футы/клетки). **Не** десятый канал сети. Grid остаётся 33×33×9.
- `cover` — 0/0.5/1 по правилам укрытия (если данных нет — 0).

### 6.2 Головы

`cell` (слоты), `target`, `weapon`, `maneuver` — как в v5, плюс маска легальности
`joint.legal_mask` расширяется на схему 6. Головы `useRoute` **нет**.
`weapon=NONE` — легальный вариант joint-действия (допустим при `NO_BUDGET`, когда цель ещё не
в дистанции применения).

### 6.3 Сеть

- spatial encoder: 2 свёрточных слоя (9→8 k4 s2 p1 → 8→16 k4 s2 p1) по 33×33×9 → flatten → `hidden`;
- `hidden=256`, `head=64` (конфиг в `Config`, не хардкод);
- **фактический размер**: 412 637 параметров (не 1–3 млн из черновика — только 2 conv слоя вместо 2–3, kernel 4×4). Полная разбивка — `arent/schema6_param_report.md`. Чекпойнт ~0.5–1.5 МБ;
- **torch-бэкенд основной.** pure для схемы 6 реализует conv forward и бросает понятную ошибку при non-s6 params или mismatch; обучение — torch. Production infernce — pure (§15 D8).

---

## 7. Двухпроходный инференс (цель закреплена, weapon_mode предварительно)

```
# Шаг 0: предварительный расчёт всех целей до forward #1
move_options = compute_move_options(ctx)  # см. §4.3

obs0 = observe(ctx, move_options=move_options)   # путь ещё нет, но path-характеристики есть
intent_target, intent_weapon, intent_mode = model.forward1_combo(obs0)

# Шаг 1: PathModule строит маршрут к закреплённой цели с закреплённым оружием
route = PathModule(ctx).route(intent_target, movement_budget, intent_mode, intent_weapon)

# Шаг 2: forward #2 с маршрутом, combo закреплена
obs1 = observe(ctx, route=route, pinned_target=intent_target, pinned_weapon=intent_weapon)
plan = model.decode(obs1)   # cell/maneuver/action_weapon; target и weapon закреплены
```

Правила:

1. В forward #1 модель получает `path_exists / path_cost / path_steps / reachable_this_turn` по **каждой**
   цели и выбирает комбинацию `intent_target × intent_weapon × intent_mode` с учётом геометрии.
   Маршрут ещё не построен. Тройка закрепляется.
2. В forward #2 маска цели сужается до закреплённой, оружие — до закреплённого, режим — до закреплённого.
   Остальные цели и оружия недоступны. Forward #2 выбирает только `cell`, `maneuver`, `action_weapon`.
3. **Для версии 1 цель и оружие не меняются во втором проходе.** Пересмотр цели может быть добавлен
   позднее отдельным механизмом (не в этой версии).
4. `route.status == ROUTE_FOUND` или `ALREADY_IN_GOAL` ⇒ `pathExists=1`, цель достижима, движение по полному маршруту.
5. `route.status == NO_BUDGET` ⇒ **`pathExists=1`, маршрут существует и сохраняется**; персонаж движется
   по максимальному достижимому участку в рамках `movement_budget`; цель пока недостижима, но движение
   продолжается. `action_weapon=NONE` допустим (цель вне дистанции применения в этом ходу).
6. Только `route.status == ROUTE_BLOCKED` или `NO_GOAL_CELLS` ⇒ `pathExists=0`, маршрута нет,
   действие строится как в v5 (без маршрута).
7. Обучение всегда использует комбинацию учителя (teacher forcing), инференс — argmax #1.

---

## 8. Поток обучения и метки

```
teacher target → PathModule → маршрут → RouteTeacher → teacher action → обучение сети
teacher_combo ─┬─────────────────────────────────────────────────────────────┐
               └──────────────── sample v6 (obs0, obs1, combo_label, action_label) ◄─────┘
```

1. `teacher.label_ctx(ctx)` даёт цель и действие для `action_label` (как сейчас).
2. `teacher_combo.label(...)` даёт `ComboLabel` (strategic `target × weapon × mode`) для
   `combo_label`, даже когда текущая атака невозможна.
3. `PathModule.route(...)` строит маршрут.
4. Если маршрут есть (`ROUTE_FOUND`, `ALREADY_IN_GOAL`, `NO_BUDGET`) — **метку движения ставит
   только `RouteTeacher`**; действие учителя для клетки/манёвра заменяется. Стратегическое намерение
   остаётся учительским; `action_weapon` может быть `NONE` при `NO_BUDGET`.
   - При `NO_BUDGET` предпочтительное оружие для будущей атаки остаётся закреплённым (`intent_weapon`),
     но оружие для текущего хода — `action_weapon=NONE`.
   - `weapon=NONE` является легальным вариантом joint-действия в схеме 6.
5. Если маршрута нет (`ROUTE_BLOCKED`, `NO_GOAL_CELLS`) — метка как в v5, `pathExists=0`.
6. Сохраняем **обе** фазы: `obs0` (без маршрута) и `obs1` (с маршрутом).

**Loss:**

```
L = combo_NLL(target × weapon × mode | obs0)              # obs0: только выбор стратегического combo без маршрута
  + joint_NLL(cell, target, weapon, maneuver | obs1)       # obs1: полный план с закреплённой комбинацией
  + value_w * value_loss
```

- Obs0 **не** обучается воспроизводить маршрутную метку RouteTeacher: без маршрута модель не
  может знать правильную клетку назначения. Она учится только выбирать допустимую комбинацию
  `target × weapon × mode` с учётом path-характеристик по каждой цели.
- Для obs0 используется **совместная нормализация допустимых комбинаций** `target × weapon × mode`,
  а не независимый argmax нескольких голов. Маска легальных комбинаций строится из `move_options`
  (§4.3) и `RouteStatus` (§4.4): комбинация легальна, только если статус в `(ROUTE_FOUND,
  ALREADY_IN_GOAL, NO_BUDGET)`.
- Obs1 получает полный joint NLL на все головы с закреплённой тройкой `target × weapon × mode`.
- Forward #2 **не может** изменить target, weapon или mode — они закрепляются в forward #1
  и маскируются в forward #2.
- `λ` для obs0 не нужен — разные целевые переменные (комбинация vs joint-план).
- Scheduled sampling (этап 7): доля примеров с модельной целью растёт с 0 до 0.5.
- DAgger (этап 8): модель играет, учитель размечает посещённые состояния, добавляем накопительно.

---

## 9. Этапы реализации

> Каждый этап заканчивается отчётом: что сделано, какие команды запущены, фактический вывод,
> какие метрики, какие файлы изменены, что осталось. Без этого этап не закрыт.

### Этап 0 — санитарный (обязателен)

**Работа**

1. Удалить дубликат `_path_to_nearest_enemy` в `observe.py`, оставить одну реализацию.
2. Пробросить `pathMarked` в `encode.me_features()` **только для новой схемы 6** (не менять
   `spec.ME_FEATURES`/`dims()` схемы 2). Для схемы 5 — не трогать.
3. Сделать route-режим явным параметром `generate(..., build_route=False)`; глобальный флаг
   оставить как совместимый сахар, но добавить тест на отсутствие `~` без флага.
4. Golden-тест: `observe` без новых ресурсов совпадает с эталоном (хэш).

**DoD**

```powershell
cd extensions\deepVoyager\server
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_path_skill.py tests/test_arent_encode_v4.py -q
```

Ожидается: всё зелёное, число тестов ≥ прежнего, новых падений нет.

---

### Этап 1 — контракт PathModule и допустимые конечные позиции

**TDD-порядок:** тест → падение → реализация → зелёный.

**Тесты** (`tests/test_arent_pathmodule.py`):

1. melee: цель рядом, стена между — есть боевая позиция с обходом.
2. melee: цель вплотную — `goal_cells` не содержит клетку цели, маршрут пустой.
3. ranged: позиция вне LoS отбрасывается; в `doubtCells` с LoS принимается.
4. несколько goal-cells: выбирается минимальная по `path_cost`, tie-break детерминирован.
5. недостижимая цель (замкнутая комната) → `ROUTE_BLOCKED`.
6. занятые клетки: маршрут не проходит через живых.
7. диагональ и угол стены: маршрут не срезает.
8. `movement_budget=0` → `destination == start`, `reachable_this_turn=False`.
9. детерминизм: 100 прогонов → идентичные `cells`.
10. `status == NO_BUDGET` при `path_cost > movement_budget` даже если `path_steps <= budget` — маршрут сохраняется, `pathExists=1`, персонаж движется по достижимому участку.
11. `status == ALREADY_IN_GOAL` только если `src_cell` входит в `goal_cells` выбранного оружия/заклинания (не если просто стоит рядом с врагом).
12. Только `ROUTE_BLOCKED` / `NO_GOAL_CELLS` дают `pathExists=0`; `NO_BUDGET` даёт `pathExists=1`.
13. Длинный лабиринт: путь длиннее одного хода — `PathAlgorithm` находит полный маршрут (не обрезает по `movement_budget`), `PathModule` возвращает `NO_BUDGET` с полным `cells` и вычисленным `destination`.

**Файлы:** `arent/pathmodule.py`, `tests/test_arent_pathmodule.py`.

**DoD**

```powershell
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_pathmodule.py -q
```

Ожидается: ≥ 13 тестов, все зелёные.

---

### Этап 2 — BFS/Dijkstra, детерминизм, path_cost vs path_steps

**Тесты** (`tests/test_arent_pathalgo.py`):

1. прямая линия: BFS и Dijkstra дают одинаковую стоимость;
2. карта с `terrain_cost=2` на коротком пути: BFS идёт коротким, Dijkstra — дешёвым;
3. U-образное препятствие: длина обхода = ожидаемой;
4. лабиринт с двумя равными путями: результат стабилен между прогонами;
5. тупик: возврат и обход, без бесконечного цикла;
6. `max_cost` обрывает поиск и возвращает `None`;
7. пустой `goals` → `None`;
8. start в `goals` → пустой путь, стоимость 0;
9. достижимость по `path_cost <= budget`, а не `path_steps <= budget` (Dijkstra-стиль);
10. длинный лабиринт: полный маршрут находится независимо от `movement_budget`; обрезка по бюджету
    делается в `PathModule` после поиска, не в `shortest`.

**DoD**

```powershell
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_pathalgo.py tests/test_arent_pathmodule.py -q
```

Ожидается: все зелёные; есть тест «BFS ≠ Dijkstra по стоимости на разных terrain».

---

### Этап 3 — RouteTeacher с action economy, threat/oa_risk, связка с политикой

**Тесты** (`tests/test_arent_routeteacher.py`):

1. цель в бюджете → `dest == goal`, `maneuver == "none"`, `can_attack_main == True`;
2. цель за бюджетом → `dest` — максимально далеко в бюджете, `reachable=False`, `can_attack_main == False`;
3. Dash тратит основное действие → `can_attack_main == False`; **Dash не предотвращает OA**;
4. Dash добавляет `dash_movement_grant` (скорость), а не удваивает `movement_budget`;
5. выход из клетки под OA без Disengage → остаёмся/`dodge` по таблице §4.5;
6. выход из клетки под OA с Disengage → `"disengage"`, OA не провоцируется;
7. бонусный Dash / бонусный Disengage, если способность доступна (`action_source == "bonus"`);
8. мёртвый враг не создаёт угрозу OA;
9. `route.status == NO_BUDGET` → RouteTeacher возвращает движение по достижимому участку, без исключений;
10. `NO_BUDGET` с OA на промежуточном участке — RouteTeacher оценивает все варианты и не выбирает
    самый длинный маршрут автоматически при неоправданном риске;
11. `route.status == ROUTE_BLOCKED` / `NO_GOAL_CELLS` → RouteTeacher не пытается двигаться;
12. `threat` (клетка под ударом melee) ≠ `oa_risk` (выход из reach): разные каналы, разный расчёт;
13. OA считается по реакции **противника** (`enemy_reactions`), не актера; один противник — одна реакция;
14. метка, полученная через `ensure_cell` + `label_of_v5`, декодируется в ту же клетку;
15. порог «OA danger» не 50% HP, а константа `OA_DANGER_THRESHOLD` (§4.5);
16. `can_attack_main` / `can_attack_bonus` включают информацию об оставшихся ресурсах;
17. стратегическое оружие (`intent_weapon`) сохраняется при `action_weapon=NONE` (NO_BUDGET);
18. комбинация с `goal_cells`, но `route_status == ROUTE_BLOCKED` — недопустима для combo-маски.

**Интеграция:** `arent/sampler6.py` собирает пример: `obs0`, `obs1`, combo_label, action_label.

**Дополнительные тесты teacher_combo** (`tests/test_arent_teacher_combo.py`):

1. цель недостижима в этом ходу (NO_BUDGET) — teacher_combo выдаёт стратегический combo, не подменяя оружие на NONE;
2. все комбинации недоступны (ROUTE_BLOCKED/NO_GOAL_CELLS) — детерминированный fallback без ложного выбора;
3. предпочтительная цель с минимумом `path_cost` среди равнозначных по статусу.

**DoD**

```powershell
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_routeteacher.py tests/test_arent_teacher_combo.py tests/test_arent_slots*.py -q
```

Ожидается: все зелёные; Dash-назначение вне `speed_steps` корректно попадает в слоты.

**DoD**

```powershell
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_routeteacher.py tests/test_arent_slots*.py -q
```

Ожидается: все зелёные; Dash-назначение вне `speed_steps` корректно попадает в слоты.

---

### Этап 4 — ГЛАВНЫЙ ГЕЙТ: PathModule на существующей модели без переобучения

**Цель:** доказать, что детерминированный маршрут устраняет проблемы навигации у **уже
обученной** модели (`route_s5_v1`/`s5focus2`), не меняя весов.

**Важно:** этап 4 проверяет только **алгоритм PathModule + RouteTeacher поверх существующей модели**
(Planner-assisted). Новая сеть со схемой 6 и маршрутными признаками обучается и проверяется отдельно
на этапах 6–8. Результаты этих экспериментов **не смешивать**.

**Три разъединённых эксперимента на этапе 4:**

| Режим | Что делает модель | Что делает PathModule/RouteTeacher |
|---|---|---|
| `baseline` | Старая модель (schema 5), без маршрута | Ничего |
| `planner_assisted` | Старая модель (schema 5) выбирает цель и оружие на **старом наблюдении** (без маршрутных признаков схемы 6) | Корректирует перемещение: строит маршрут, определяет достижимый участок, выдаёт манёвр |
| `teacher` | Не участвует | Только алгоритмический RouteTeacher (верхняя граница качества) |

**Что делаем**

1. Добавить route-critical арены/сцены (§10.2) в `playground/arenas/maze_*` (или генератор),
   но **не** в обучающую выборку.
2. Харнесс `arent/bench_pathskill.py`: прогон эпизодов в трёх режимах на одних сценах.
3. Метрики §10.1 + win rate на одинаковых сценах (смена сторон).
4. Артефакт: `arent/runs/pathskill_gate/report.json` + `report.md` с пометкой `experiment=planner_assisted_schema5`.

**DoD (жёсткий)**

- `teacher` достигает цели в **100%** разрешимых сцен и **0%** ложных маршрутов сквозь стены.
- `planner_assisted` **не хуже** `baseline` по `stuck_rate` и `movement_progress` (лучше — ожидаемо),
  и лучше хотя бы по одной из них со значимостью (bootstrap CI не включает 0).
- `route_validity = 1.0`, `path_optimality ≥ 0.95` (по `path_cost`).
- Отчёт содержит число эпизодов и доверительные интервалы; n < 30 эпизодов — не вывод.

**Если гейт не пройден** — **стоп**. Не начинать этап 5.

```powershell
arent\.venv\Scripts\python.exe -m arent.bench_pathskill --checkpoint route_s5_v1 --episodes 40
```

Ожидается: `report.json` с тремя режимами и вердиктом `gate=pass|fail`.

---

### Этап 5 — route-critical датасет и holdout

**Работа**

1. Генератор геометрий (§10.2) — детерминированный по seed, с манифестом.
2. `ho_route_*` — замороженный holdout, `is_independent` учитывает префикс.
3. Генерация 200 примеров (smoke) через новый сэмплер, проверка доли `pathExists=1`.
4. Артефакт: `arent/data/samples/route6_smoke_*.jsonl` + `.meta.json`.

**DoD**

```powershell
arent\.venv\Scripts\python.exe -m arent.cli gen --scenarios 8 --count 200 --schema 6 --route
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_dataset_v6.py tests/test_arent_independent.py -q
```

Ожидается: 200 примеров, доля с маршрутом 30–70% (иначе правило `pathExists` надо
диагностировать), ≥ 8 групп, holdout не пересекается с train (тест).

---

### Этап 6 — схема 6, spatial encoder, обучение на 10k

**Работа**

1. Перед обучением: **проверить production-инференс backend** `policy.predict()` из Foundry
   (§15 D8). Схема 6 должна поддерживаться тем backend, который запускает модель в бою.
2. `spec6.py`, `encode_v6.py`, `net`/`torch_net`: grid-энкодер, новые признаки, `hidden=256`.
3. `dims_for(6)`, `SAMPLERS[6]`, `y_key` для схемы 6.
4. Loss §8, отбор по `val.joint_nll` + route-метрики.
5. Доставка чекпойнта: чанки/base64 или общий путь (текущий лимит ~1.16 МБ не подходит).
6. CPU-smoke: 200 примеров, 1 эпоха, `predict` с маршрутом, план легален.

**DoD**

```powershell
# smoke
arent\.venv\Scripts\python.exe -m arent.cli gen --scenarios 8 --count 200 --schema 6 --route
arent\.venv\Scripts\python.exe -m arent.cli train --dataset <smoke.jsonl> --name route_s6_smoke --epochs 1 --schema 6 --kind torch --device cpu
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_net_schema.py tests/test_arent_encode_v6.py -q
```

Ожидается: smoke-модель сохраняется и загружается, `predict` возвращает легальный план,
`dims` схемы 6 совпадают с `spec6.dims6()`, старые схемы грузятся как раньше.

**Статус на 2026-11-17:** DoD partially met. Smoke генерации выполнен (`route6_audit_20261117.jsonl`, 150 examples, obs0 has non-zero pathExists, obs1 has route on grid). Train smoke прошёл: `loss=5.93, val.joint_nll=3.63, decode_acc=0.0`. **DoD неполный**: только 1 группа (не ≥8), поэтому grouped val = 18 примеров вместо полноценного holdout. 10k training blocked until gen smoke produces ≥8 independent groups.

---

### Этап 7 — 10k → оценка на новых топологиях → 30k

**Гейты:**

| Переход | Условие |
|---|---|
| 10k → 30k | `route_validity ≥ 0.99`, `path_optimality ≥ 0.95`, `goal_reach_rate` растёт vs baseline, `stuck_rate` падает |
| 30k → 100k | те же метрики не деградируют, win rate ≥ baseline, нет роста `oscillation_rate` |

- Оценка — **только** на `ho_route_*` и отложенных геометриях.
- Каждый прогон: seed фиксирован, отчёт с CI.
- Провал гейта — отчёт и стоп.

---

### Этап 8 — 100k+ и DAgger

**Работа**

1. Параллельная генерация (multiprocessing, 8–16 процессов) → шарды `.npz`.
2. Обучение 60–100 эпох, scheduled sampling, чекпойнты каждые N эпох.
3. DAgger-раунды: модель играет, учитель размечает, добавляем данные, переобучаем.
4. Финальная оценка: метрики §10.1 + честные матчи vs random/greedy/planner, абляция
   «с навыком / без» на одних сценах.

**DoD**

- Полный отчёт с таблицей «до/после» и CI.
- Абляция показывает вклад навыка.
- `ho_route_*` не использовался в обучении и подборе.

---

## 10. Данные, holdout, метрики

### 10.1 Метрики (обязательный минимум)

| Метрика | Определение | Цель |
|---|---|---|
| `route_validity` | доля маршрутов без стен/занятых клеток/срезанных углов | 1.0 |
| `path_optimality` | `path_cost(optimal Dijkstra) / path_cost(actual route)` | ≥ 0.95 (ближе к 1.0 = лучше) |
| `goal_reach_rate` | доля эпизодов, где цель достигнута за отведённые ходы | рост vs baseline |
| `movement_progress` | средний `Δ(pathCost)` за ход; положительное = уменьшениеremaining cost | рост |
| `stuck_rate` | доля ходов без прогресса (≤ 0.5 клетки) два хода подряд | падение |
| `oscillation_rate` | доля возвратов в клетку, посещённую за последние 3 хода | падение |
| `oa_taken` | среднее число полученных opportunity attacks за эпизод | падение |
| `threat_cells` | доля времени в клетках с `threat > 0` | контроль |
| `win_rate_with/without` | win rate на одних сценах с навыком и без | рост/не хуже |
| `route_recalc_rate` | доля пересчётов маршрута (только инференс) | контроль |

**Правила измерения:**

- `path_optimality` считается **по `path_cost`**, а не по числу клеток. Унифицировано во всём плане.
- При `ALREADY_IN_GOAL` обе стоимости равны нулю — метрика для такого примера принимается равной `1.0`
  (маршрут не нужен, цель уже в дистанции применения). Этот вариант фиксирован, не менять без согласия.
- Не требовать совпадения с одной последовательностью клеток: при равных маршрутах сравнивать **стоимость**.
- Не отчитываться по n < 30 как о выводе; указывать CI.
- Не менять split seed после первого замера.

### 10.2 Holdout-геометрии

Отдельные сцены, а не новые seed похожих карт:

| Семейство | Что проверяет |
|---|---|
| `corridor_long` | длинный коридор: многоходовое движение, нет среза |
| `dead_end` | тупик: нужно вернуться и обойти |
| `u_shape` | U-образное препятствие: обход дороже прямой |
| `multi_path` | несколько обходных путей: равная стоимость, tie-break |
| `unreachable` | цель физически недостижима: не должно быть ложного маршрута |
| `chokepoint_oa` | узкий проход под OA: Disengage/Dash |
| `range_los` | дальний бой: позиция с LoS, укрытия |

Требования:

- фиксированный seed и манифест (`manifest.py`);
- префикс `ho_route_`, добавлен в `INDEPENDENT_PREFIXES`;
- сцены **никогда** не попадают в `generate`/`train`/подбор;
- тест `test_arent_independent.py` расширяется на новый префикс.

---

## 11. Warm-start: аудит, а не догадка

До обучения схемы 6 — отдельный этап-аудит (внутри этапа 6, первый шаг):

1. Загрузить чекпойнты `s5focus2`, `route_s5_v1`, `route_s5_v2`.
2. Вывести таблицу: имя тензора, форма, форма в схеме 6, совместим или нет.
3. Перенести **только** тензоры с совпадающими формами.
4. Новые слои (grid-энкодер, расширенные признаки) — инициализация заново.
5. Результат аудита — в этот файл, §11.1, с датой и командами.

### 11.1 Результат аудита

Запуск:
```powershell
cd server/arent
.venv\Scripts\python.exe -c "import json; p='runs/route_s5_v1/model_best.json'; d=json.load(open(p)); print(d['schema'], d['config'])"
# + аудит форм тензоров через script/audit_warmstart_v2.py → 0 совместимых для hidden=256/head=64
```

| чекпойнт | hidden/head | state_dim | совместимых тензоров | перенесено | вывод |
|---|---|---|---|---|---|
| s5focus2 | 96 / 24 | ? | 0 (все векторы длин 96/24 ≠ 256/64) | 0 | warm-start невозможен; переинициализация всех слоёв |
| route_s5_v1 | 96 / 24 | ? | 0 | 0 | то же |
| route_s5_v2 | 96 / 24 | ? | 0 | 0 | то же |

**Conv-тензоры:** отсутствуют во всех трёх чекпойнтах — требуются заново инициализированные слои `_conv2d`, `_conv_shape`. Итог: **0 информативных тензоров**; новая сеть с нуля на скрытом слое 256 / голове 64.

---

## 12. Защита от ошибок ИИ-агентов

### 12.1 Красные флаги (увидел у себя — остановись)

- Добавляешь голову `useRoute` → **нельзя** (решение 2).
- Ищешь путь «до врага»/«до клетки врага» → **нельзя**, только боевая позиция (§4.3).
- Пишешь свои правила стен/углов/занятости вместо `legal_steps` → **нельзя**.
- Используешь `random`/`set`/`dict` без сортировки в tie-brek маршрута → **нельзя**.
- Меняешь существующий тест, чтобы он прошёл → **нельзя**: чини код.
- Ставишь метку движения старым учителем при существующем маршруте → **нельзя**.
- Обучаешь на obs0 только `target_NLL` вместо `combo_NLL(target × weapon × mode)` → **нельзя** (§8).
- Обучаешь на 10k/100k до прохождения этапа 4 → **нельзя**.
- Меняешь пороги §9/§10 или split seed ради результата → **нельзя**.
- Используешь `ho_route_*` в обучении/подборе → **нельзя**.
- Меняешь поведение схем 2–5 (дефолтный `observe`, `dims`, `ME_FEATURES`) → **нельзя**.
- Фиксируешь torch-only для схемы 6 без проверки production-инференса → **нельзя** (§15 D8).
- Считаешь достижимость по `path_steps <= budget` вместо `path_cost <= movement_budget` → **нельзя** (§4.1, §6).
- Считаешь `NO_BUDGET` отсутствием маршрута (`pathExists=0`) → **нельзя**: маршрут существует, двигайся по максимальному достижимому участку (§4.1, §7).
- Передаёшь `movement_budget` как `max_cost` в `PathAlgorithm.shortest` → **нельзя**: поиск должен найти полный маршрут, обрезка по бюджету — после (§4.2, §7).
- Считаешь `2 * budget_cost` как бюджет при Dash → **нельзя**: Dash добавляет `dash_movement_grant` (скорость), а не удваивает остаток (§4.5).
- Проверяешь реакцию актера (`remaining_actions["reaction"]`) при расчёте OA → **нельзя**: OA зависит от реакции каждого противника отдельно (§4.5).
- Разрешаешь смену цели/оружия во forward #2 → **нельзя**: тройка закрепляется в forward #1 (§7).
- Подменяешь стратегическое оружие на `weapon=NONE` при `NO_BUDGET` → **нельзя**: `intent_weapon` сохраняется, `action_weapon=NONE` только для текущего хода (§4.3, §7).
- Коммитишь без просьбы → **нельзя**.
- «Улучшаешь» план молча → **нельзя**: сначала вопрос пользователю.
- Отчитываешься «работает» без команды и вывода → **нельзя**.

### 12.2 Обязательные технические предохранители

- `PathModule` не импортирует `torch`/`arent.net` — только `planner`/`libs`.
- `PathModule` не мутирует `ctx`, `slots`, `obs`.
- В `RouteTeacher` нет обращений к сети и к `random`.
- Все новые функции — с type hints и докстрингом на русском.
- Новые тесты лежат в `server/tests/`, именование `test_arent_<тема>.py`.
- Любая новая ветка поведения — с тестом; «потом протестируем» запрещено.

### 12.3 Правило «не расширяй задачу»

Если для этапа нужен рефакторинг вне его списка файлов — **не делай**, опиши в отчёте и
спроси. Один этап = один ограниченный diff.

---

## 13. Самопроверка агента

### 13.1 Контрольные вопросы (ответить до кода)

Агент обязан ответить письменно. Правильные ответы — в скобках; если ответ не совпал,
перечитай указанный раздел.

1. Кто ищет путь — сеть или алгоритм? (§1)
2. Куда строится маршрут: в клетку врага или в боевую позицию? Чем отличаются melee/ranged/spell? (§4.3)
3. Когда выбирается BFS, а когда Dijkstra? (§4.2)
4. Чем отличаются `path_steps`, `path_cost`, `movement_budget`? Как определяется достижимость? (§4.1, §6)
5. Какой статус у `RouteResult` вместо `Optional[Route]`? Назови все 5. Что означает `NO_BUDGET` и почему это НЕ отсутствие маршрута? Почему `max_cost` в `PathAlgorithm` не равен `movement_budget`? (§4.1, §4.2)
6. Кто ставит метку движения и почему не старый учитель? (§8)
7. Что обучается на obs0 (`combo_NLL`), а что на obs1 (полный joint)? Почему не независимый argmax голов? (§8)
8. Что закрепляется во втором forward (цель, оружие, режим) и может ли модель их сменить? (§7)
9. Откуда берётся `weapon_mode` на инференсе и почему выбор `target × weapon × mode` закрепляется в первом проходе? (§4.3)
10. Чем `threat` отличается от `oa_risk`? Как считается OA-риск по переходам? Почему OA не входит в канал `threat`? Какая реакция проверяется — актера или противника? (§4.5, §6.1)
11. Сколько голов у схемы 6 и какие? Является ли `weapon=NONE` легальным вариантом? (§6.2, §23)
12. В чём разница между `intent_weapon` и `action_weapon`? Когда `action_weapon=NONE`? (§4.3)
13. Как считается бюджет при Dash: `2*budget` или `budget + dash_movement_grant`? (§4.5)
14. Когда разрешено переходить с 10k на 30k? (§9, этап 7)
15. Что делать, если главный гейт этапа 4 не пройден? (§9, этап 4)
16. Какой backend проверять перед фиксацией torch-only для схемы 6? (§15 D8)

### 13.2 Чек-лист «сделал правильно» (после этапа)

- [ ] Тесты сначала падали, потом позеленели (есть вывод обоих прогонов).
- [ ] Новые тесты покрывают каждую ветку контракта (для PathModule/RouteTeacher — таблицу §4.5).
- [ ] `route_validity = 1.0` на тестовых лабиринтах (не «примерно»).
- [ ] Нет изменений в поведении схем 2–5: старые тесты зелёные.
- [ ] `observe` без новых ресурсов даёт прежний результат (golden-тест).
- [ ] Метрики посчитаны на holdout, не на train/val из обучения.
- [ ] В отчёте есть команды и фактический вывод, а не пересказ.
- [ ] Трекер §14 обновлён.
- [ ] Ничего не закоммичено.

### 13.3 Если накосячил — протокол отката

1. **Стоп.** Не «дописывай поверх» и не подгоняй тест.
2. Зафиксируй, что именно нарушено: пункт контракта/решения/красный флаг.
3. Откати **только свои изменения** этого этапа:
   `git diff` → убедись, какие файлы твои → `git checkout -- <свои файлы>` для отслеживаемых,
   новые файлы удали вручную. Не откатывай чужие правки в рабочем дереве.
4. Напиши **падающий** тест, который кодирует правильное требование.
5. Сделай минимальную реализацию, чтобы тест позеленел.
6. Прогони DoD этапа целиком.
7. В отчёте добавь раздел «Что было не так и как исправлено» с командами.

> Откат — нормальная часть работы. Скрытый косяк хуже отката.

### 13.4 Как проверить, что понял задачу правильно (быстрый тест)

```
1) PathModule ищет ______ (боевую позицию) для цели ______ (закреплённой).
2) Бюджет учитывает ______ (path_cost) и ______ (movement_budget), а не число клеток.
3) Метку движения ставит ______ (RouteTeacher), а не ______ (старый учитель).
4) Стратегическое намерение = ______ (intent_target × intent_weapon × intent_mode), действие текущего хода = ______ (action_weapon).
5) При NO_BUDGET стратегия сохраняется, но ______ (action_weapon=NONE) допустим.
6) Obs0 обучается только ______ (combo_NLL), obs1 — ______ (полный joint action).
7) Схема 6 добавляет ______ (карту 33×33×9) и ______ (path* признаки).
8) threat ≠ oa_risk: первый — ______ (клетка под ударом melee), второй — ______ (выход из reach при реакции противника).
9) Dash бюджет = ______ (budget + dash_movement_grant), не ______ (2*budget).
10) Обучение начинается только после ______ (гейта этапа 4).
```

---

## 14. Трекер статуса

| Этап | Статус | Дата | Артефакты | Примечание |
|---|---|---|---|---|
| 0. Санитарный | ✅ DoD выполнен | 2026-11-16 | `arent/observe.py`, `arent/dataset.py` | |
| 1. PathModule контракт | ✅ DoD выполнен | 2026-11-16 | `arent/pathmodule.py`, `tests/test_arent_pathmodule.py` | ≥13 тестов |
| 2. BFS/Dijkstra | ✅ DoD выполнен | 2026-11-16 | `arent/pathmodule.py`, `tests/test_sim_legality_parity.py` | 15 тестов parity |
| 3. RouteTeacher | ✅ DoD выполнен | 2026-11-16 | `arent/routeteacher.py`, `tests/test_arent_routeteacher.py` | 26 тестов |
| 4. Гейт на текущей модели | ✅ DoD выполнен | 2026-11-16 | `arent/bench_pathskill.py`, `tests/test_arent_bench_pathskill.py` | gate=PASS; 62 тестов |
| 5. Данные + holdout | ✅ DoD выполнен | 2026-11-17 | `scenario_route.py` (18 семейств); `route_s6_smoke_final.jsonl` (200 примеров, 18 групп); `tests/test_arent_route_holdout.py` (12 тестов) | `gen --count 200 --schema 6 --scenarios 12 --route` даёт 18 групп (≥8 required). `split_grouped(0.85, 7)` = 192 train / 8 val. ✅ |
| 6. Схема 6 + 10k | 🟡 в работе | 2026-11-17 | `spec6.py`, `encode_v6.py`, `net.py`, `torch_net.py`, `pure_net.py`, `play.py`, `routeteacher.py`, `dataset.py`, `scores.py`, `train.py`, `smoke_prod_v6.py`, `tests/test_arent_*_v6.py`, `tests/test_arent_teacher_combo.py` (22 тестов), `arent/schema6_param_report.md` | D8 ✅. Smoke train ✅ (`route_s6_smoke_final`: 200 примеров / 18 групп, loss=12.39, val.joint_nll=2.70, checkpoint 8.7 MB). **obs0 fixed**: per-target path-фичи в obs0 (было `{}` zeroed). **Two-pass §7**: `_act_v6` → forward#1 (obs0, joint argmax) → forward#2 (obs1, pinned combo). `pinned_combo=True` в normal mode. **Bug fix `_combo_select_forward1`**: проверяет ВСЕ планы (p), а не только legal[0]; ограничивает t_n/w_n реальной длиной slots. 10k можно запускать (gen smoke ≥8 групп ✅ + train smoke ✅) |
| 7. 30k | ⬜ не начат | | | по гейту этапа 6 |
| 8. 100k + DAgger | ⬜ не начат | | | по гейту этапа 7 |

Статусы: ⬜ не начат · 🟡 в работе · ✅ DoD выполнен · ⛔ заблокирован · ❌ провал гейта

---

## 15. Открытые решения (требуют ответа пользователя)

| № | Вопрос | Варианты | Рекомендация |
|---|---|---|---|
| D1 | Dash-назначение вне слотов клеток | (а) `ensure_cell` заменяет последний слот; (б) расширить `K_CELLS` для схемы 6 | ✅решено: (а) — Dash-клетка заменяет последний слот через `ensure_cell`, не ломает схему 5 |
| D2 | Размер кропа карты | 25×25 / 33×33 / 41×41 | 33×33: покрывает дальний бой и длинные коридоры |
| D3 | pure-бэкенд для схемы 6 | (а) torch-only, pure бросает ошибку; (б) реализовать свёртки в pure | ✅решено (D8): (б) для forward/predict; обучение — torch. Pure обязан бросать понятную ошибку при несовпадении ширин, а не обрезать `zip` |
| D4 | Формат датасета 30k+ | (а) jsonl; (б) шарды `.npz` | (б): 100k jsonl ≈ 5 ГБ и медленная загрузка |
| D5 | Источник `real_terrain_cost` | (а) Foundry `tiles`/`regions`; (б) пока всё 1.0, интерфейс готов | (б) сейчас, (а) при появлении данных |
| D6/D9 | Порог OA-danger (единственный параметр) | 0.3 / 0.5 / 0.7 ожидаемого урона от HP | ✅решено: 0.3, константа `OA_DANGER_THRESHOLD` в `routeteacher.py`, один параметр (D6 и D9 объединены) |
| D7 | `ALREADY_IN_GOAL` — цель в текущей клетке или в reach? | (а) текущая клетка; (б) любая клетка in reach | ✅решено: (а) — `src_cell` входит в `goal_cells` выбранного оружия/заклинания (не в клетку врага) |
| D8 | Production backend `policy.predict()` из Foundry | (а) torch; (б) pure; (в) оба | ✅решено 2026-11-16: production = **pure** (`server/.venv` без torch/numpy), поэтому pure получает conv-энкодер для инференса схемы 6; обучение — torch. Детали — §15.1 |
| D10 | Объём поддержки заклинаний v1 | (а) полная оценка AoE-позиций; (б) только обычные атаки + простые одноцелевые заклинания | ✅решено: (б) — первая версия ограничивается обычными атаками и простыми одноцелевыми заклинаниями |
| D11 | Наблюдение obs0 path-фичи целей (§7 контракт) | (а) per-target pre-computed маршруты в obs0; (б) obs0 нулевые по целям | ✅решено 2026-11-17: (а) — `sample_one_v6` передаёт `per_target` в обе фазы; obs0 содержит path-фичи каждой живой цели, obs1 те же фичи плюс route-канал на grid |
| D12 | Пиннинг combo во втором проходе | (а) full two-pass §7; (б) v1 nearest-enemy fallback | 🟡 v1 = (б): `_serve_route` строит маршрут к ближайшему живому врагу независимо от combo, первый forward не влияет; explicit `pinned_combo=False` в ответе |

До решения по D2/D3/D4/D8 соответствующие этапы не начинать. D1, D6/D9, D7, D10 закрыты.

### 15.1 Результат проверки D8 (2026-11-16)

Проверялся реальный production-путь Foundry: `server.py:model_plan() → play.act(model) →
model.predict(sample)`, модель загружается `backend.load_policy(path)` (`kind="auto"`).

| Проверка | Команда / место | Фактический результат |
|---|---|---|
| Что включено в бою | `server/.env` | `PLAN_AGENT=planner`, `PLAN_MODEL=s41es` (schema 4). Нейромодель **сейчас не обслуживает** бой; путь `model_plan` существует, но выключен |
| Есть ли torch в production venv | `server/.venv/Scripts/python.exe -c "import torch"` | `ModuleNotFoundError: No module named 'torch'` (в `arent/.venv` torch 2.5.1+cu121, CUDA=False) |
| Что выберет `load_policy(kind="auto")` | `backend.load_policy("runs/route_s5_v1/model_best.json")` | Вернул `PurePolicy`, хотя в чекпойнте `backend="torch"`: `TorchPolicy` упал на несовпадении 502 vs 501 и `except RuntimeError` молча откатился в pure |
| Умеет ли pure считать схему 6 | `arent/pure_net.py` | Только плотные слои (`_dot`/`_matvec`); свёрток нет. Для spatial encoder 33×33×9 не годится |
| Молчит ли pure при неверной ширине state | `PurePolicy.predict(state=502)` при весах 501 | **Молча возвращает план**: `_dot` использует `zip(a,b)` и обрезает лишний признак. Это нарушает правило «pure бросает понятную ошибку, а не тихо врёт» |
| Знает ли `net` схему 6 | `net.KNOWN_SCHEMAS`, `net.dims_for(6)` | `KNOWN_SCHEMAS=(2,3,4,5)` → `net.load` отвергнет schema 6. `dims_for(6)` **молча** возвращает dims схемы 2 (state=499) — нужен явный запрет, иначе schema-6 чекпойнт прочитается как schema-2 |
| Поддерживает ли `play.act` схему 6 | `play.py` | Ветки `schema >= spec5.SCHEMA` (v5) и v3/v4; ветки 6 нет |
| Транспорт чекпойнта в production | `server.py:_model_path()` → `play._checkpoint_path`/`latest_checkpoint` | Локальный файл `runs/<name>/model.json`; лимита 1.16 МБ здесь нет (это лимит возврата Ray GPU-воркера). Текущие чекпойнты ~1.1 МБ при hidden=96; schema 6 (hidden=256 + conv) ожидается ~5–25 МБ — для Foundry достаточно общего пути |
| Стоимость conv в pure CPython | `server\.venv\Scripts\python.exe arent\audit_d8_backend.py` (только stdlib): conv 9→16 stride 2, затем 16→24, dense 6936→256 | Плотный худший случай: энкодер **0.095 с**, +dense **0.078 с** = **0.162 с** на forward. Для одного хода приемлемо (лимит планировщика 5 с) |

**Вывод аудита.** Тезис «torch — основной backend» (D3-а) не подтверждается production-средой:
в `server/.venv` нет ни torch, ни numpy, поэтому живой инференс возможен только на pure, а pure
не умеет свёртки. Схему 6 нельзя объявлять torch-only без изменения production-окружения.
Реализовано решение (б): conv forward реализован в `pure_net._conv2d`/`_stem_input`, `step_batch`
для схемы 6 бросает `NotImplementedError`; production predict работает через `play._act_v6` с
маршрутом к ближайшему живому врагу; чекпойнт читается обоими бэкендами через общий JSON-формат.

### 15.2 Дополнительно выявленные факты (этап 6, 2026-11-17)

| Факт | Команда / источник | Что оказалось | Что было верно (исправлено) |
|---|---|---|---|
| Conv-ключи в `net.params` | `arent/net.py: TorchPolicy.__init__` | Ключей `_conv2d_w`/`_conv_b` **не было**; чекпойнты схемы 6 отвергались или молча игнорировались | Добавлены `convW1/convB1/convW2/convB2` → strict s6 проверка форм |
| `param_count` для 256/64 | `audit_d8_backend.py` (old) | 412 637 весов при kernel 4×4 и stride 2. Старый отчёт (`hidden=256, head=64`) указывал неверное число из-за ядра 3×3 | Исправлен размер свёрток на 4×4 в `TorchPolicy`; параметр пересчитан заново |
| Чтение grid в pure | `pure_net.py:_build_conv2d` | Grid подавался как regular inputs (flattened в state vector), а не как 3D-карта `H×W×C` | Переписан `_stem_input`: 9-канальный фильтр × 33×33 карта → 16 каналов × 16×16 → далее dense |
| Дублирование route_result в целевом векторе | `encode_v6:_target_slot_extended` | Один и тот же `route_result` продублирован по всем целям | Исправлено: каждая цель получает свой кортеж `pathExists/pathCost/pathSteps/reachableThisTurn` |
| Потеря пар при shuffling датасета | `train.py:_make_batches` | Строки перемешивались независимо → obs0 мог оказаться с obs1 другой пары | Исправлено: батч строится по `_pairs_v6`, оба наблюдения из одной пары, `loss.pair_key` гарантирует синхронность |
| Loud fallback при rollback torch→pure | `backend.load_policy(path)` | Молчаливый откат `except RuntimeError: return PurePolicy(...)` | Добавлены `loaded_as` / `expected_kind` / `fallback_reason` + stdout `[arent] ВНИМАНИЕ: …` |
| Устаревшие тесты (5 шт.) | `git worktree @ HEAD ee1a1f7` — не мой diff | `test_service::test_closing_attack_outranks_static_max_range_shot` · `test_tactics_config` ×3 · `test_arent_teacher_focus` — все красные на заголовочном коммите до этапа 6 | Зафиксированы как предшествующие (quin.py `_segment_intersect` inclusive fix — старая логика); НЕ моё изменение |
| Регресс | `arent\.venv\Scripts\python.exe -m pytest tests -q --ignore=test_server*` | 5 failed (все те же), 1448 passed | Подтверждено на текущем дереве — новый багов нет |
| Smoke production (torch) | `arent\.venv\Scripts\python.exe arent\smoke_prod_v6.py` | `backend=torch, phase=obs1, 94 мс, joint_prob=0.0093, value=-0.0914, real capture: actions=11` | Production path full: route → play → label → parity match |
| Smoke production (pure) | `.venv\Scripts\python.exe arent\smoke_prod_v6.py` | `backend=pure, fallback_reason="torch недоступен" (loud), actions match torch вердикт` | Loud fallback работает; значение/маршрут идентичны |
| **obs0 per-target path-фичи** (§7 контракт) | `dataset.sample_one_v6` → `encode_v6.make_obs0(ctx, obs, slots, per_target={})` | **obs0 содержал нулевые path-фичи целей**, противоречие §7: forward #1 должен видеть path_exists/path_cost/reachable_this_turn каждой кандидатуры | Исправлено: obs0 теперь получает **полный `per_target`** (pre-computed move_options). Тест `test_obs0_has_per_target_path_features_not_zeroed` подтверждает ненулевые значения |
| **Вектор длины vs dims_for(6)** | `net.param_count(Config(schema=6, hidden=256, head=64))` | 412 637 — не 1–3 млн как указано в черновике §6.3 | Расхождение объясняется: только 2 conv слоя (не 2–3), kernel 4×4 s=2 p=1, hidden/head выбраны modestly. Детализация — `arent/schema6_param_report.md` |
| **Пиннинг combo во втором проходе v1** | `play._act_v6` → `_serve_route` | `_serve_route` выбирает ближайшего живого врага независимо от combo первого forward. `result["route"]["pinned_combo"] = False` явно в ответе | Двухпроходный контракт §7 (forward#1 combo → forward#2 pin) **не реализован**. Это отдельный блокер перед 10k, сейчас помечен как `pinned_combo=False`. Интеграционный тест `test_play_act_v6_uses_nearest_enemy_for_route` пиннит поведение v1 |

---

## 16. Приложение: команды и окружение

**Окружение** (проверено 2026-11-13):

| Интерпретатор | torch | pytest | numpy | Для чего |
|---|---|---|---|---|
| `server/arent/.venv/Scripts/python.exe` | ✅ | ✅ | ✅ | основной: тесты, обучение, оценка |
| `server/.venv/Scripts/python.exe` | ❌ | ✅ | ❌ | серверные/планировщиковые тесты |

Все команды ниже — из `extensions/deepVoyager/server`.

```powershell
# Полный регресс (перед этапом и после)
arent\.venv\Scripts\python.exe -m pytest tests/ -q

# Только arent-регресс (быстро)
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_*.py -q

# Новые тесты этапов 1–3
arent\.venv\Scripts\python.exe -m pytest tests/test_arent_pathmodule.py tests/test_arent_pathalgo.py tests/test_arent_routeteacher.py -q

# Генерация route-выборки (независимые сцены, без живых payloads)
arent\.venv\Scripts\python.exe arent\gen_route_dataset.py --count 400 --scenarios 50 --per-src 3 --rounds-max 2 --no-live --seed 7

# GPU-цикл (запускает пользователь)
cd .ray
.venv\Scripts\python.exe train_route_on_gpu.py --count 400 --scenarios 50 --per-src 3 --epochs 20 --name route_s5_v3
```

**Важно про данные и Ray:** `.gitignore` исключает `arent/data/samples`, `arent/data/payloads/captures`
и `arent/runs` из Ray `working_dir`. На GPU-воркере локальная выборка и живые захваты
**недоступны** — датасет там собирается только из `dataset.scenario_sources(...)`.
Не «чинить» это удалением строк из `.gitignore` без согласования.

**Ограничение транспорта:** текущий Ray-цикл возвращает чекпойнт одним текстом (~1.16 МБ).
Для схемы 6 (5–25 МБ) нужен чанкованный возврат или общий путь — решается на этапе 6.

---

## 17. Что считается успехом всего плана

1. Этап 4 пройден: PathModule реально улучшает навигацию **существующей** модели.
2. Схема 6 на holdout-геометриях: `route_validity ≥ 0.99`, `path_optimality ≥ 0.95`,
   рост `goal_reach_rate`, падение `stuck_rate`/`oscillation_rate`/`oa_taken`.
3. Абляция «с навыком / без» на одинаковых сценах показывает вклад навыка.
4. Честные матчи vs random/greedy/planner не хуже baseline; вывод с CI.
5. Ни один порог не изменён; ни один holdout не использован в обучении.
