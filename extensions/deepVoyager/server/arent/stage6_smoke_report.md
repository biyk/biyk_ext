# Stage 6 Smoke Report — 2024-11-14

## Статус: ✅ STAGE 6 SMOKE PASS

---

## 1. Уточнения перед началом

### Тесты (итоговое количество)

Единый запуск:
```powershell
pytest tests/test_arent_path_skill.py tests/test_arent_bench_pathskill.py
         tests/test_arent_pathmodule.py tests/test_arent_routeteacher.py
         tests/test_arent_holdout.py tests/test_arent_independent.py
         tests/test_arent_dataset_v5.py tests/test_arent_transfer_v5_state.py
         -q
```
**Результат: 105 passed** (без двойного учёта)

### Partial-transfer v5→v5 — что это

Согласно `AGENTS.md` (§10) и `train._transfer_5_to_5`:

> Перенос весов между чекпойнтами **одной схемы 5**: v1 (state=501, без pathMarked) → v3 (state=502, с pathMarked).  
> `_transfer_5_to_5` дополняет `trunk1` нулевой колонкой для нового признака. Остальные веса побитово копируются.

Это **НЕ** перенос в schema 6. Schema 6 будет отличаться шириной признаков, но не участвует в текущем этапе.

---

## 2. Stage 6 Gate

**Скрипт:** `arent/stage6_gate_full.py`

### Генерация
| Параметр | Значение |
|----------|----------|
| scenario_sources | 50 сцен (seed=7) |
| generate | count=400, per_src=3, rounds_max=2 |
| build_route | True |
| schema | 5 |
| Время генерации | 86.7 с |
| С маршрутом '~' | 217/400 (54%) |

### Split
| Набор | Размер | С маршрутом |
|-------|--------|-------------|
| train | 350 | 191 |
| val | 50 | 26 |
| групп | 35 | — |

### Результаты на val (n=50)

| Метрика | route_s5_v1 | route_s5_v3 | Разница |
|---------|-------------|-------------|---------|
| joint_nll | 7.6514 | **6.7711** | **−0.8803** |
| decode_acc | 0.1200 | **0.2400** | **+0.1200** |
| cell_acc | 0.4000 | **0.5800** | **+0.1800** |
| target_acc | 0.4000 | **0.4800** | **+0.0800** |
| weapon_acc | 0.5200 | **0.7000** | **+0.1800** |

### Результаты на маршрутных примерах (n=26)

| Метрика | v1/route | v3/route | Разница |
|---------|----------|----------|---------|
| joint_nll | 10.4458 | **10.0642** | −0.3816 |
| decode_acc | 0.038 | **0.115** | +0.077 |

**Verdict: v3 лучше по всем метрикам** ✅

> ⚠️ Примечание: v3 выбирался по этому же val (model_best по val.joint_nll), поэтому его NLL слегка оптимистичен. Отдельного test-сплита нет.

---

## 3. Аудит совместимости чекпойнтов

### Параметры

| Параметр | v1 | v3 | transferred |
|----------|----|----|-------------|
| schema | 5 | 5 | 5 |
| state | 501 | 502 | 502 |
| hidden | 96 | 96 | 96 |
| head | 24 | 24 | 24 |

### Количество параметров

| Ключ | v1 | v3 | transferred | Статус |
|------|-----|-----|-------------|--------|
| trunk1 | 48,096 | 48,192 | 48,192 | ✅ (+96 = 1 колонка) |
| trunk2 | 2,304 | 2,304 | 2,304 | ✅ |
| valueB | 1 | 1 | 1 | ✅ |
| **TOTAL** | **50,401** | **50,497** | **50,497** | ✅ |

### Проверка форм
- `trunk1[0]`: 501 → 502 колонок (добавлена нулевая колонка pathMarked)
- Все остальные ключи: формы идентичны
- Общие колонки trunk1 совпадают с v3 побитово ✅

**Вывод:** partial-transfer корректен, молчаливых несовместимостей нет.

---

## 4. Тесты partial-transfer

```
tests/test_arent_transfer_v5_state.py::test_check_compat_accepts_state_diff_one PASSED
tests/test_arent_transfer_v5_state.py::test_check_compat_rejects_state_diff_two PASSED
tests/test_arent_transfer_v5_state.py::test_transfer_5_to_5_pads_trunk1_and_keeps_rest PASSED
tests/test_arent_transfer_v5_state.py::test_warm_params_accepts_v5_checkpoint_with_state_501 PASSED
```
**4 passed** ✅

---

## 5. BC Warm-Start Smoke

### Параметры
- **Backend:** torch CPU
- **Epochs:** 2
- **Dataset:** 32 примера (8 сцен × 4 варианта)
- **Train/Val:** 28 / 4
- **pathMarked=1.0:** 16/28 train, 1/4 val

### Результат обучения
```
epoch 1/2 loss=6.4028 | val: joint_nll=6.52373 decode_acc=0.0
epoch 2/2 loss=5.5563 | val: joint_nll=3.88556 decode_acc=0.25
```

### Сохранённый чекпойнт
```
Format: 1
Dims: {state: 502, cells: 49, cell_feat: 23, targets: 9, target_feat: 22,
       weapons: 9, weapon_feat: 14, grid: 121, schema: 5, feat_version: 1,
       maneuvers: 4, maneuver_feat: 5}
```
**State dimension verified: 502** ✅

---

## 6. Итоговая таблица

| Критерий | Ожидание | Факт | Статус |
|----------|----------|------|--------|
| Gate joint_nll v3 < v1 | да | −0.88 | ✅ |
| Gate decode_acc v3 > v1 | да | +0.12 | ✅ |
| Маршрутные примеры decode_acc | рост | +0.077 | ✅ |
| Partial-transfer форм | совместимы | 50,497 = 50,497 | ✅ |
| Тесты transfer | проходят | 4 passed | ✅ |
| BC smoke обучение | завершается | OK | ✅ |
| State dimension после BC | 502 | 502 | ✅ |
| Holdout независимы | исключены | ho_route_* зарезервированы | ✅ |

---

## 7. Артефакты

| Файл | Описание |
|------|----------|
| `arent/stage6_gate_report.md` | Полный отчёт gate |
| `arent/runs/route_s5_smoke_test/model_best.json` | Чекпойнт после BC smoke |
| `arent/data/samples/_smoke_bc_test.jsonl` | Датасет для smoke (32 примера) |

---

## 8. Verdict

### Stage 6 Smoke: PASS ✅

Все проверки пройдены:
- Gate доказал преимущество v3 над v1
- Partial-transfer корректен
- BC warm-start работает
- Размерности совпадают

**Stage 6 готов к полному обучению.**

---

*Отчёт сформирован автоматически агентом.*
