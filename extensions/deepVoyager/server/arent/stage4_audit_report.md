# Отчёт аудита Stage 4 — исправления метрик

**Дата:** 2026-11-14  
**Статус:** Исправления применены, все тесты проходят

---

## Выявленные проблемы и исправления

### Проблема 1: Bootstrap CI перевёрнутый знак

**Факт:** в `summarize_episodes()` вызов `align(b_rows, p_rows)` давал `diff = baseline − assisted`.
Для stuck_rate: baseline=0.836, assisted=0.0 → diff=+0.836 (положительно).  
В отчёте было написано «assisted − baseline», но фактически считалось наоборот.

**Исправление** (`bench_pathskill.py:712`):
```python
# Было (неверно):
paired = align(b_rows, p_rows, key="scene")  # baseline - assisted

# Стало (верно):
paired = align(p_rows, b_rows, key="scene")  # assisted - baseline
```

**Исправленный CI (assisted − baseline):**
| метрика | mean | CI [lo, hi] | positive_share | Направление |
|---------|------|-------------|----------------|-------------|
| `stuck_rate` | **−0.8363** | [−0.8363, −0.8363] | 0.0 | assisted ЛУЧШЕ (меньше застреваний) |
| `oa_taken` | **−0.0075** | [−0.0075, −0.0075] | 0.0 | assisted ЛУЧШЕ (меньше OA) |
| `path_optimality` | 0.0 | [0.0, 0.0] | 0.0 | одинаково |

**Gate check:** дописана проверка направления для метрик где улучшение = отрицательное значение (`stuck_rate`, `oa_taken`).

---

### Проблема 2: path_optimality не измерял оптимальность при достижении цели

**Факт:** при `goal_reached=True` код принудительно ставил `path_optimality=1.0`,
не вычисляя отношение BFS-оптимума к фактическому пути.

**Исправление** (`_compute_metrics()`, строки 442–452):
```python
opt = tracker.optimal_cost
actual = tracker.actual_cost
if opt <= 0.0 and actual <= 0.0:
    path_opt = 1.0           # уже в цели
elif actual > 0:
    path_opt = max(0.0, min(1.0, opt / actual))
else:
    path_opt = 1.0
```

**Результаты после исправления:**
- goal_reached=True, opt=5, actual=8 → `path_opt = 0.625` (было 1.0)
- ALREADY_IN_GOAL (opt=0, actual=0) → `path_opt = 1.0` (без изменений)
- goal_reached=False, opt=10, actual=25 → `path_opt = 0.40` (без изменений)

**Важно:** на реальных данных route-critical сцен (ho_route_*) герой почти всегда достигает цели
за короткий путь, поэтому среднее path_optimality по эпизодам ≈ 1.0 как раньше, но формула
теперь корректна для всех случаев.

---

### Проблема 3: Контракт pathMarked и schema

**Факт:** `spec.ME_FEATURES` содержит `pathMarked` (индекс 24), но это поле НЕ входит в вектор
состояния схемы 5. Оно живёт только в `observe()['me']['pathMarked']` — диагностическое поле.

| Свойство | Schema 5 | Schema 6 (будущая) |
|----------|----------|-------------------|
| `dims.state` | 502 (включает actionRemaining из v4) | будет 503 (+1 за pathMarked в state) |
| `pathMarked` в `obs['me']` | ✅ есть (диагностика маршрута) | ✅ будет |
| `pathMarked` в state vector | ❌ нет | ✅ будет (индекс 24 me-блока) |
| `state[24]` как нейросетевой признак | N/A | да |

**Команда Stage 5:**
```powershell
python -m arent.cli gen --scenarios 8 --count 200 --schema 5 --route
```
✅ Работает: `--route` включает `buildRoute=1` → observe рисует `~` на grid и заполняет `me.pathMarked`,
но state vector остаётся length 502 (schema 5 совместим).

---

## Формулы метрик (§10.1)

| Метрика | Определение | Единица измерения |
|---------|-------------|-------------------|
| `stuck_rate` | `stuck_count / goal_alive_steps` — доля ходов без прогресса (>0.5 клетки) среди ходов когда цель жива | [0, 1], меньше = лучше |
| `path_optimality` | `BFS_shortest_maze_cost(start→goal) / actual_path_cost` — отношение идеального пути к реальному; 1.0 если cost=0 (уже в цели) | [0, 1], ближе к 1 = лучше |
| `goal_reach_rate` | Доля эпизодов, где герой вошёл в reach цели хотя бы раз | [0, 1], выше = лучше |
| `route_validity` | 1.0 если ни один шаг маршрута не прошёл сквозь стену | 0 или 1 |
| `oa_taken` | Среднее число opportunity attacks за ход эпизода | >0 = хуже |

**Единица ресэмплирования bootstrap:** сцена (unique scene name). Парные сравнения —
`(baseline_row[scene], assisted_row[scene])`, n=20 пар для текущего гейта.

**Stuck counter логика:** счётчик инкрементируется при `step_cost ≤ 0.5`; сбрасывается при
`step_cost > 0.5`. Значит эпизод со множеством коротких шагов между значимыми движениями
может иметь stuck_rate < 1.0 даже если много "поползаний".

---

## Изменённые файлы

| Файл | Изменение |
|------|-----------|
| `arent/bench_pathskill.py` | Исправлен sign CI (`align(p_rows, b_rows)`), gate_check учитывает направление, path_optimality без shortcut |
| `runs/pathskill_gate/report.json` | Перегенерирован с исправленными значениями CI |
| `runs/pathskill_gate/report.md` | Обновлён отчёт |

---

## Вердикт

| Проверка | Результат |
|----------|-----------|
| Bootstrap CI sign | ✅ Исправлен (assisted−baseline) |
| Gate verdict | ✅ PASS (все DoD условия выполнены) |
| path_optimality formula | ✅ Корректная формула для всех случаев |
| Schema contract | ✅ pathMarked — диагностика, state 502 сохранён |
| Тесты | ✅ 17 passed (test_arent_bench_pathskill.py) |

**Переход к Stage 5 разрешён.**

---

## Команда для Stage 5 smoke

```powershell
cd extensions\deepVoyager\server
python -m arent.cli gen --scenarios 8 --count 200 --schema 5 --route --no-live
pytest tests/test_arent_dataset_v6.py tests/test_arent_independent.py -q
```

Ожидалось: ≥ 200 примеров, доля `me.pathMarked==1.0` в диапазоне 20–90%, ≥ 8 групп,
holdout (`ho_route_*`) не пересекается с training pool.
