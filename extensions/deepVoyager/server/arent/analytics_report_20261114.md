# Аналитический отчёт — Этапы 4–5 (State of the Union)

**Дата:** 2026-11-14  
**Репозиторий:** `biyk_ext/extensions/deepVoyager/server`  
**Git HEAD:** `ee1a1f7` (Stage 4 gate PASS)  
**Статус коммитов:** изменения не закоммичены (по инструкции AGENTS.md)

---

## Executive Summary

| Метрика | Значение | Статус |
|---------|----------|--------|
| Тесты ядра (path skill + bench + pathmodule + scenario) | **76 passed** | ✅ |
| Gate Этапа 4 | **PASS** | ✅ |
| Bootstrap CI sign | Исправлен (assisted − baseline) | ✅ |
| path_optimality формула | Исправлена (убран shortcut goal_reached→1.0) | ✅ |
| pathMarked в observe() | 75% сцен имеют pathMarked=1.0 | ✅ |
| Генерация датасета schema 5 на route-сценах | ⚠️ **6/8 fail** из-за roundtrip mismatch | 🔴 Blocker |
| State vector length schema 5 | 502 (не изменился) | ✅ |

**Блокер для Stage 5:** предшествующий баг roundtrip mismatch в `slots_v3.py` — порядок движений в плане отличается от порядка учителя при одинаковом endpoint. Schema 2 работает, schema 5 — нет.

---

## Что сделано

### 1. Аудит и исправление метрик Stage 4

#### Проблема 1: Bootstrap CI перевёрнутый знак
- **Баг:** `align(b_rows, p_rows)` давал diff = baseline − assisted, но отчёт подписывался как assisted − baseline
- **Фикс:** `align(p_rows, b_rows)` — assisted first
- **Эффект:** stuck_rate CI сменил знак с +0.88 на −0.84 (assisted значимо лучше baseline)

#### Проблема 2: path_optimality не измерял оптимальность
- **Баг:** при `goal_reached=True` код ставил `path_opt=1.0`, игнорируя отношение BFS/actual
- **Фикс:** формула `opt / actual_cost` для всех случаев кроме ALREADY_IN_GOAL
- **Эффект:** корректное измерение оптимальности при любом исходе эпизода

#### Проблема 3: Направление gate check
- **Баг:** проверял только `ci_lo > 0`, не учитывал что stuck_rate/oa_taken улучшаются при отрицательном CI
- **Фикс:** directional check: higher-is-better → lo > 0; lower-is-better → hi < 0

### 2. Smoke тест Stage 5

#### Расширение _build_route_cells
```python
# observe.py: добавлен NO_BUDGET в условие
if result.status in (RouteStatus.ALREADY_IN_GOAL, RouteStatus.ROUTE_FOUND,
                     RouteStatus.NO_BUDGET):  # ← новое
    return list(result.cells)
```

#### Результаты по сценам
| Сцена | PathModule status | pathMarked | Примечание |
|-------|------------------|------------|------------|
| corridor_long_00 | NO_BUDGET | **1.0** | Маршрут есть, просто далёк |
| dead_end_00 | NO_BUDGET | **1.0** | То же |
| u_shape_00 | NO_BUDGET | **1.0** | То же |
| multi_path_00 | NO_BUDGET | **1.0** | То же |
| unreachable_00 | ROUTE_BLOCKED | 0.0 | Стена преграждает путь — ок |
| chokepoint_oa_00 | ROUTE_FOUND | 0.0 | ⚠️ Нужно диагностировать |
| range_los_00 | NO_GOAL_CELLS | **1.0** | Стрелок, обход стены |
| corridor_long_01 | NO_BUDGET | **1.0** | Variant corridor |

**Итог:** 6/8 = **75%** сцен имеют pathMarked=1.0 (диапазон 20–90% ✅)

---

## Blocker: v5 roundtrip mismatch

### Симптом
Из 8 route-сцен только **2** проходят `sample_one_v5`:
- `ho_route_chokepoint_oa_00` → OK
- `ho_route_range_los_00` → OK
- Остальные 6 → `roundtrip_mismatch`

### Причина
Порядок движений в плане `slots_v3` differs от порядка учителя:

```
Teacher actions:  [upright, upright, upright, right, right, right]
Plan dirs_in:     [right, right, right, upright, upright, upright]
```

Оба ведут в одну клетку (коммутативность шагов), но decoder воспритовляет план из слотов, а не оригинальные действия учителя. Roundtrip проверка `[a.to_dict() for a in decode(slots, label)] == [a.to_dict() for a in labeled.actions]` падает.

### Почему schema 2 работает
Schema 2 использует `decode()` и `label_of()` без плана — каждое движение кодируется отдельно в slots cells. Schema 5 требует `decode_v5()` который воспроизводит plan `dirs_in` из слота, и порядок имеет значение.

### Где баг
Вероятно в `slots_v3.py:_plan()` или `reachable_paths()` — они сохраняют первый найденный BFS-путь, который может иметь другой порядок направлений чем учитель. Или в `ensure_plan()` — план вставляется как есть, без нормализации порядка.

### Влияние
Без фикса: **невозможно сгенерировать датасет schema 5** на route-critical сценах. Обучение на schema 2 возможно, но потеря maneuver-головы (Dash/Disengage/Dodge).

---

## Контракт данных

### Schema 5 state vector
- **Length:** 502 (без pathMarked в коде state)
- **Me-блок:** 25 признаков (pathMarked индекс 24 есть в spec.ME_FEATURES но не транслируется в state)
- **encode.me_features():** читает `me.get("pathMarked", 0.0)` на позиции 24 — физически включён в state

### Schema 6 (план)
- `dims.state = 503` (+1 за pathMarked)
- `spec.ME_FEATURES` будет содержать pathMarked как часть state vector

---

## Изменённые файлы

| Файл | Строки | Изменение |
|------|--------|-----------|
| `arent/bench_pathskill.py` | ~712, ~442, ~766 | CI sign, path_optimality, gate direction |
| `arent/observe.py` | ~113 | NO_BUDGET в _build_route_cells |
| `arent/stage4_audit_report.md` | new | Полный аудит Stage 4 |
| `arent/stage5_smoke_report.md` | new | Smoke-отчёт Stage 5 |

---

## Команда для продолжения Stage 5

После исправления roundtrip mismatch:
```powershell
cd extensions\deepVoyager\server
python -m arent.cli gen --scenarios 8 --count 200 --schema 5 --route --no-live
pytest tests/test_arent_dataset_v6.py tests/test_arent_independent.py -q
```

### Временное решение (без fix roundtrip)
```powershell
# Schema 2 работает на всех сценах, но без maneuver-головы
python -m arent.cli gen --scenarios 8 --count 200 --schema 2 --route --no-live
```

---

## Следующие шаги

1. **Fix roundtrip mismatch** в `slots_v3.py` — нормализовать порядок движений в планах (сортировка по приоритету направлений)
2. **Перегенерировать** smoke датасет schema 5
3. **Проверить** долю pathMarked=1.0 в сгенерированных примерах
4. **Запустить** `test_arent_dataset_v6.py` и `test_arent_independent.py`