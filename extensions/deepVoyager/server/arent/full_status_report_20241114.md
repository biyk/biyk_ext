# Полный отчёт по статусу — Stage 5 & 6

**Дата:** 2024-11-14  
**Статус:** ✅ STAGE 5 PASS, ✅ STAGE 6 SMOKE PASS

---

## Executive Summary

| Этап | Статус | Ключевой результат |
|------|--------|-------------------|
| Stage 5 | ✅ PASS | roundtrip fix, 200 examples, pathMarked=53.5% |
| Stage 6 | ✅ SMOKE PASS | gate PASS, partial-transfer verified, BC smoke OK |

---

## Stage 5 Details

### Проблема и исправление
- **Причина roundtrip mismatch:** `plan_index()` сравнивал только `(attack_cell, end_cell)`, игнорируя порядок направлений
- **Исправление:** добавлены параметры `dirs_in`/`dirs_out` в `plan_index()`, вызовы обновлены в `ensure_plan()` и `label_of()`
- **Файл:** `arent/slots_v3.py`

### Smoke датасет
- **Примеров:** 200
- **pathMarked=1.0:** 107/200 (53.5%)
- **State length:** 502
- **Roundtrip:** 200/200 (100%)

### Тесты
```
105 passed (path_skill + bench_pathskill + pathmodule + routeteacher + holdout + independent + dataset_v5)
```

---

## Stage 6 Details

### Gate Results (route_s5_v3 vs route_s5_v1)

**Val split:** 350 train / 50 val (35 групп), 26 маршрутных примеров в val

| Метрика | v1 (state=501) | v3 (state=502) | Δ |
|---------|----------------|----------------|---|
| joint_nll | 7.6514 | **6.7711** | −0.8803 |
| decode_acc | 0.1200 | **0.2400** | +0.1200 |
| cell_acc | 0.4000 | **0.5800** | +0.1800 |
| target_acc | 0.4000 | **0.4800** | +0.0800 |
| weapon_acc | 0.5200 | **0.7000** | +0.1800 |

**Маршрутные примеры (n=26):**
| Метрика | v1 | v3 | Δ |
|---------|-----|-----|---|
| joint_nll | 10.4458 | **10.0642** | −0.3816 |
| decode_acc | 0.038 | **0.115** | +0.077 |

### Partial-transfer Audit

| Параметр | v1 | v3 | transferred | Статус |
|----------|-----|-----|-------------|--------|
| state | 501 | 502 | 502 | ✅ |
| trunk1 | 48,096 | 48,192 | 48,192 | ✅ (+96 = 1 колонка) |
| TOTAL params | 50,401 | 50,497 | 50,497 | ✅ |

**Тесты transfer:** 7 passed ✅

### BC Warm-Start Smoke

- **Backend:** torch CPU
- **Epochs:** 2
- **Dataset:** 32 примера (8 сцен × 4 варианта)
- **Train/Val:** 28 / 4
- **Результат:** joint_nll 6.52 → 3.89, decode_acc 0.0 → 0.25
- **Сохранённый чекпойнт:** state=502 ✅

---

## Изменённые файлы

| Файл | Изменения |
|------|-----------|
| `arent/slots_v3.py` | `plan_index()` с dirs_in/dirs_out; `ensure_plan()`, `label_of()` передают dirs |

---

## Артефакты

| Файл | Описание |
|------|----------|
| `arent/data/samples/route5_smoke_200.jsonl` | Smoke датасет Stage 5 (200 примеров) |
| `arent/stage5_smoke_report.md` | Отчёт Stage 5 |
| `arent/stage6_gate_report.md` | Отчёт gate Stage 6 |
| `arent/stage6_smoke_report.md` | Итоговый отчёт Stage 6 |
| `arent/runs/route_s5_smoke_test/model_best.json` | Чекпойнт после BC smoke |

---

## Verdict

### Stage 5: PASS ✅
### Stage 6 Smoke: PASS ✅

**Готово к полному обучению Stage 6.**

---

*Отчёт сформирован автоматически агентом.*
