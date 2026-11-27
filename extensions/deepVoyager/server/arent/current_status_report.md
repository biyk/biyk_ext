# Отчёт по текущей ситуации — 2024-11-14

## ✅ Завершено: исправление roundtrip mismatch

### Причина
`plan_index()` искал план только по `(attack_cell, end_cell)`, игнорируя `dirs_in`/`dirs_out`. 
Когда BFS строил тот же endpoint другим порядком направлений, `ensure_plan` находил чужой план и не вставлял план учителя.

### Исправление
1. **`slots_v3.py:plan_index`** — добавлены опциональные параметры `dirs_in`/`dirs_out`
2. **`slots_v3.py:ensure_plan`** — передаёт точные dirs в `plan_index`
3. **`slots_v3.py:label_of`** — передаёт точные dirs в `plan_index`

## 📊 Результаты тестов

### Unit-тесты
```
tests/test_arent_path_skill.py     → 9 passed
tests/test_arent_bench_pathskill.py → 17 passed
Всего: 26 passed ✅
```

### Roundtrip проверка (все 8 route-сцен)
| Сцена | Статус |
|-------|--------|
| ho_route_corridor_long_00 | OK |
| ho_route_dead_end_00 | OK |
| ho_route_u_shape_00 | OK |
| ho_route_multi_path_00 | OK |
| ho_route_unreachable_00 | OK |
| ho_route_chokepoint_oa_00 | OK |
| ho_route_range_los_00 | OK |
| ho_route_corridor_long_01 | OK |

**Итог: 8/8 проходят roundtrip, 0 mismatch** ✅

### Schema 5 state dimension
- Длина state vector: **502** (ожидалось)
- pathMarked индекс: **24** (в ME_FEATURES)

## ⚠️ Observations

### pathMarked=0 для всех сцен
Текущий результат: `pathMarked=1.0` встречается в **0/8** примерах.

Это может быть нормальным для некоторых сцен (например, unreachable), но требует проверки:
- Проверить статус PathModule для каждой сцены
- Убедиться, что `_build_route_cells` возвращает клетки маршрута для достижимых сцен

## 📝 Изменённые файлы

| Файл | Изменения |
|------|-----------|
| `arent/slots_v3.py` | plan_index с dirs_in/dirs_out; ensure_plan, label_of передают dirs |

## 🔄 Следующие шаги

1. **Генерация smoke датасета**: `python -m arent.cli gen --scenarios 8 --count 200 --schema 5 --route --no-live`
2. **Проверка доли pathMarked=1.0** среди 200 примеров (должна быть 20–90%)
3. **Запуск полного теста**: `pytest tests/test_arent_dataset_v6.py tests/test_arent_independent.py -q`
4. **Обновить** `stage5_smoke_report.md`