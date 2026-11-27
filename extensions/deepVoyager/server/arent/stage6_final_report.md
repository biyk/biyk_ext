# Этап 6 — Финальный отчёт (перегенерация + bench + gate)
## Дата: 2026-03-18
## Статус: FAIL (гейт не пройден)

---

## 1. Исправление PathModule.goal_cells (melee + LOS) ✅

**Фикс:** `PathModule.goal_cells()` для melee теперь проверяет LOS через
`striking_distance(ctx, cell, target_cell, reach_cells, segments)` вместо чистого
`within_reach`.

**Тесты:** `tests/test_arent_pathmodule_melee_los.py` — 8 тестов.
**Регресс:** 1488 passed, 5 failed (те же pre-existing). Новых поломок нет.

---

## 2. Перегенерация датасета 10k ✅

**Причина:** предыдущий датасет содержал ошибочные goal_cells для melee без LOS,
что порождало ложные ALREADY_IN_GOAL в u-shape сценах.

**Результаты генерации:**
- 10000 samples, 367 групп, 850 MB, gen 1905.7s
- Holdout check: 0 ho_* сцен утекли в датасет ✓
- Dataset сохранён на воркере (`route_s6_route_s6_10k_<timestamp>.jsonl`)

**Обучение:** 20 epochs, warm-start от smoke_final (hidden=256/head=64)
- Epoch 9: val_joint_nll=**0.88633** (best), decode_acc=0.48
- Epoch 20: val_joint_nll=0.92251
- Общий процессор: train_sec=3300.7 (55 мин), wall=89.8 мин
- Чекпойнт: `runs/route_s6_10k/model_best.json` (9.37 MB)

---

## 3. Bench на frozen holdout ✅

**Сцены:** 20 уникальных × 2 стороны = 40 эпизодов × 3 режима = 120 строк

| режим | n | goal_reach_rate | route_validity | path_optimality | stuck_rate |
|-------|---|----------------|----------------|----------------|------------|
| **teacher** | 40 | **0.9000** | 1.0000 | **1.0000** | **0.0000** |
| s6_guided | 40 | 0.8500 | 1.0000 | **0.9352** ❌ | 0.5535 |
| s6_baseline | 40 | 0.8500 | 1.0000 | 0.9352 | 0.5556 |

**Ключевые наблюдения:**
1. **guided == baseline по всем метрикам** — route-канал полностью игнорируется моделью
2. Teacher решает u-shape и range_los (reach=0.90 vs guided/baseline=0.85)
3. range_los_00: guided/baseline=0.6667 (cost=6 vs optimal=4), teacher=1.0 (cost=4)
4. 4 geometrically unreachable scenes (`fork`, `crossroads`, `fork_bridge`, `labyrinth_choke`)
   дают ROUTE_BLOCKED у всех трёх режимов — они исключены из знаменателя path_optimality

**Улучшения:**
- ✅ u-shape: teacher теперь доходит (был 0.85 у старого чекпойнта → 0.90)
- ❌ range_los: model всё ещё suboptimal (efficiency=0.6667 при optimal=4)

---

## 4. Gate verdict ❌

Пороги гейта §9 (не двигаются):
- `route_validity ≥ 0.99` → **PASS** (1.0000)
- `path_optimality ≥ 0.95` → **FAIL** (0.9352 < 0.95)
- `goal_reach_rate grows vs baseline` → **FAIL** (guided=baseline=0.85, не растёт)
- `stuck_rate drops vs baseline` → **FAIL** (guided=0.5535 ≈ baseline=0.5556, не падает)

**Verdict: FAIL**

---

## 5. Корневая причина

**Route-канал схемы 6 не влияет на поведение модели.** PathModule работает корректно
(учитель даёт оптимальный путь), но нейросеть выбирает действия так, как будто
маршрута нет — guided и baseline дают идентичные результаты.

**Гипотеза:** маркер `~` в grid-патче и бинарный признак `pathMarked` недостаточны
для того чтобы модель стала следовать маршруту. Модель принимает решение на основе
других признаков (threat, distance, LOS к цели) и игнорирует route-signal.

---

## 6. Следующие шаги

### Вариант A: Усилить route-сигнал (архитектурное изменение)
- Добавить route-cell как приоритетный приоритет в logits головы `cell`
- Или использовать attention mechanism, который выделяет путь
- Это требует изменения схемы наблюдения/действия, что выходит за рамки текущего этапа

### Вариант B: Data augmentation для optimal paths
- Увеличить долю примеров где модель выбрала НЕ оптимальный путь
- Сделать harder negatives в тренировочном сете
- Риск: модель может начать "слишком агрессивно" следовать маршруту даже когда нужно отступить

### Вариант C: Accept current result and document
- Route-канал работает как "представление", но не управляет ходом напрямую
- Может быть полезен в комбинации с DAgger (iterative refinement)
- Требуется документировать как known limitation

---

## 7. Файлы артефактов

| файл | содержание |
|------|-----------|
| `arent/runs/route_s6_10k/model_best.json` | Чекпойнт epoch 9 (val joint_nll=0.886) |
| `arent/runs/s6_route_gate_new/report.json` | Полные метрики 120 эпизодов |
| `tests/test_arent_pathmodule_melee_los.py` | 8 тестов на фикс melee LOS |
| `tests/test_arent_ranged_optimal_goal.py` | 6 тестов на оптимальность ranged goals |
| `extensions/deepVoyager/server/arent/pathmodule.py` | Исправленный code |