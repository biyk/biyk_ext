# Отчёт: Этап B — исправление бенч-харнесса и контракт метрик

**Дата:** 2026-11-15
**Файл:** `arent/bench_pathskill.py`
**Тесты:** `tests/test_arent_bench_pathskill.py`, `tests/test_sim_legality_parity.py`
**Итог:** ✅ Все 38 тестов green (дополнительно 15 тестов легальности)

---

## Что было сломано (диагноз)

Предыдущий отчёт holdout-оценки показал `goal_reach=0.0` для planner_assisted и baseline. Это оказался **артефакт харнесса**, а не реальное поведение модели. Вот что ломало измерения:

### 1. Swap сторон давал вырожденные эпизоды
При инверсии сторон новым героем становился бывший враг, но в параметрах оставался старый `target`. Получалось: новый герой стоит на клетке врага → цель уже в досягаемости с первого хода → `goal_reach=1.0` за счёт баģа, а не умения.

**Фикс:** `_make_episode_payloads` теперь ставит `swapped["target"] = payload.get("src")` — бывшего героя. Добавлен тест `test_swap_target_is_former_hero_not_current_src`.

### 2. Учителя и ассистированный режим НЕ атаковали
`_build_route_actions` собирал только MOVE и манёвры — USE с оружием никогда не emitтился. Герой подходил к цели, но не бил. В результате `target_defeated=0` во всех эпизодах, `oa_taken` измерял только ответные удары врагов.

**Фикс:** `_build_route_actions` теперь принимает `target_id` и `weapon_item_id`. После движения проверяет, достаёт ли герой цель из конечной клетки (LOS + reach). Если да — добавляет USE с лучшим доступным оружием. То же для `_fallback_actions`.

### 3. Проверка достижения цели использовала устаревшее определение
Раньше `goal_reached` ставился при 8-соседней близости к цели (просто расстояние ≤ 1). Это игнорировало LOS и дальнее оружие — герой мог «достичь» цели, стоя за стеной в двух клетках, или пропустить возможность выстрела издалека.

**Фикс:** Введён `strike_cells(ctx, target_id)` — множество всех клеток, откуда герой достает цель ХОТЯ БЫ одним оружием (проверка LOS + reach для каждого оружия). `_is_in_strike_range` теперь вызывает его. Maze-cost оптимум тоже считается до этого множества.

### 4. State-dim не совпадал с чекпойнтом
Модель `route_s5_v4` обучена на state=502 (с pathMarked), но харнесс всегда резал последний признак, полагая что все чекпойнты 501-мерные. Для новых моделей это ломало предсказание.

**Фикс:** `_adapt_state_dim` читает `dims.state` из самого чекпойнта и режет pathMarked ТОЛЬКО если checkpoint ждёт 501.

### 5. `joint.decode_v5` вызывался неправильно
В `_model_step_baseline` делался ручной вызов `model.predict(sample)`, а затем `decode_v5`. Но `predict` внутри уже возвращает готовый результат — повторный decode мог дать другой label. Теперь единая функция `_model_label` делает всё через контракт `decode_v5`.

---

## Что такое новая система метрик

Каждая метрика имеет формулу, знаменатель и направление улучшения. Записано в docstring `_compute_metrics`:

| Метка | Формула | Знаменатель | ↑ лучше / ↓ лучше |
|---|---|---|---|
| `goal_reach` | 1 если герой побывал в strike_cells, иначе 0 | — | ↑ |
| `target_defeated` | 1 если hp цели ≤ 0 к концу эпизода | — | ↑ |
| `route_validity` | 1 − illegal_moves / move_steps (夹紧 [0,1]) | исполненные MOVE-шаги | ↑ |
| `first_reach_efficiency` | optimal_cost / distance_to_first_reach (夹紧 [0,1]) | путь до первойreachable клетки | ↑ |
| `total_travel_distance` | Σ дистанций между концами ходов | — | ↓ |
| `stuck_rate` | zero_move_turns / steps | все ходы героя | ↓ |
| `oscillation_rate` | oscillation_turns / steps | все ходы героя | ↓ |
| `oscillation_episodes` | 1 если был хотя бы один oscillation_turn | — | ↓ |
| `oa_taken` | полученные OA / steps | все ходы героя | ↓ |
| `used_pathmodule_rate` | доля ходов с PathModule | все ходы героя | диагностика |
| `used_routeteacher_rate` | доля ходов с RouteTeacher | все ходы героя | диагностика |

**Что исчезло:**
- `path_optimality` — старая метрика, основанная на Chebyshev-расстоянии, которая давала 1.0 везде где путь был хоть каким-то. Заменена на `first_reach_efficiency` с честным BFS по стенам.
- `movement_progress` — бессмысленная производная от старой формулы.
- `goal_reached` (raw boolean) — заменён на `goal_reach` (int 0/1).

---

## Архитектурные изменения

### Единый цикл эпизода
```
_run_episode_custom(payload, hero_turn_fn, mode, ...)
    └─ для каждого раунда:
         new_state, info = hero_turn_fn(state)   # baseline/assisted/teacher
         check illegal moves from info["actions"]
         check oscillation (cell == cell_two_turns_ago)
         check goal_reach via _is_in_strike_range
         foes_act()
    └─ _compute_metrics(tracker, params)
```

`_run_episode(payload, mode, model, ...)` — просто обёртка, выбирает нужную `hero_turn_fn` и передаёт в `_run_episode_custom`. Оба пути дают идентичные измерения.

### Диагностика использования модулей
Каждый ход теперь пишет в трекер:
- `used_pathmodule`: 1 если PathModule реально строил маршрут
- `used_routeteacher`: 1 если RouteTeacher реально принимал решение

Это позволяет проверить: baseline → rate=0, assisted/teacher → rate≈1. Если baseline показывает ненулевое значение — баģ в маршрутизации.

---

## Тесты

### Новые тесты (`tests/test_arent_bench_pathskill.py`)

| Класс | Что проверяет |
|---|---|
| `TestSideSwap.test_swap_target_is_former_hero_not_current_src` | swap ставит target = former hero, а не current src |
| `TestAssistedRouteCalls` | assisted режим вызывает PathModule и RouteTeacher (rate ≥ 0.9) |
| `TestRouteValidity` | injected illegal move снижает route_validity до 0.0 |
| `TestFirstReachEfficiency` | границы 0 и 1, unreachable=0, optimal=1.0, длинный путь < 1.0 |
| `TestOscillationMetrics` | rate и episodes согласованы: rate>0 ↔ episodes=1 |

### Существующие тесты (`tests/test_sim_legality_parity.py`) — 15 штук

| Что проверяет |
|---|
| Диагональ между двумя заблокированными ортогональными клетками запрещена |
| Reference BFS согласован с sim legal_steps на таких диагоналях |
| Движение вдоль стены легально, пересечение — нет |
| Полная стенка по границе ряда.disconnects поле |
| Border-walls не делают внутренние клетки непроходимыми |
| maze_cost = ∞ для sealed goal |
| Сцена `unreachable` действительно blocked |
| maze_cost vs legal_steps BFS совпадают на ВСЕХ 12 семействах × variant=0 |
| PathModule Never короче reference BFS |
| illegal_move_steps detect single bad move |
| illegal_move_steps пропускает legal move |
| illegal_move_steps на multi-step sequence находит второй шаг как illegal |

**Итого:green** 38 + 15 + 28 (pathmodule + routeteacher) = **81 passed**.

---

## Что будет дальше (Stage C)

1. **Аудит BC dataset**: проверить, почему 1280 строк дают 40 уникальных state. Смотреть полный ключ дедупа, конфликты labels на одном state, распределение по сценам.
2. **Расширить геометрию**: добавить новые семейства сцен (коридоры, развилки, chokepoints, multi-room). Сейчас 12 семейств, нужно больше.
3. **DAgger iteration 2**: собрать несколько сотен уникальных learner-states на новых geometriaх, размечать RouteTeacher, merge с BC без потери разнообразных labels, train от `route_s5_v4`.
4. **Holdout evaluation**: один честный финальный прогон на frozen `ho_route_*` seeds 100/200 + disjoint geometry set.
