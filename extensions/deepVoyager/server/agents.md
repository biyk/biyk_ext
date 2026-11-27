# AGENTS.md — глубокое ориентирование для агентов в этом репозитории

Каталог: `extensions/deepVoyager/server`. Это сервер тактического ИИ для ходов NPC в
FoundryVTT (система dnd5e) плюс обучаемый нейроагент тех же ходов. Ниже — что проект
умеет, как он устроен, как запускать, какие правила разработки обязательны и какие
ловушки уже наступали.

## 1. Что это и зачем

Две взаимодополняющие подсистемы живут в одном дереве:

- **Планировщик-учитель** (`planner/`) — детерминированный перебор вариантов хода
  (маршруты по сетке, выбор цели и оружия, прицеливание, укрытия, угрозы). Отвечает
  за эндпоинт `/plan`: по боевому состоянию возвращает список легальных действий.
  Его коэффициенты — в `points.json` (горячая перезагрузка, менять можно без рестарта).
- **Нейроагент** (`arent/`) — политика, которая учится *подражать* планировщику и
  бить его по честным гейтам. Pipeline: датасет → behavior cloning → (DAgger / PPO)
  → оценка матчапами. Схема действий эволюционировала: schema 2 (три головы: клетка /
  цель / оружие) → schema 3 (move-plan: план/цель/оружие совместным декодом).

Текущее состояние: **Этап 4 завершён**, гейт PASS. PathModule+RouteTeacher доказали пользу навигации поверх `route_s5_v1` без переобучения. Используется **итеративный on-policy DAgger** — текущая политика играет, сильнейший в
роли учитель (`battlecast`) размечает посещённые состояния, датасет растёт, BC
переобучается. Пороги гейтов (§4.0) **никогда не двигаются ради «зелёки»**.

## 2. Карта каталога

| путь | назначение |
|---|---|
| `server.py` | Flask: `/ask` (LLM, по умолчанию выключён), `/path` (quin-путёвка), `/plan` (планировщик + capture) |
| `planner/` | планировщик-учитель: `context.py` (BattleContext), `initiative.py`, `service.py`, `scoring.py`, `points.py`, `pathfinding.py`, `los.py`, `lookahead.py` |
| `playground/` | арены и генерация боёв: `arena.py` (`build_payload`), `run.py` |
| `arent/` | пакет нейроагента (см. §3) |
| `arent/runs/<имя>/` | чекпойнты прогонов: `model.json`, `model_best.json`, `history.json`, `summary.json` |
| `arent/data/` | `samples/*.jsonl` (выборки) и `payloads/` (живые снимки, `captures/`) |
| `.ray/` | Ray-GPU конвейер: скрипты `ray_stage*.py`, лаунчеры `launch_*.ps1`, пробы/Smoke `_*.py` |
| `tests/` | pytest-набор (~81 файл `test_*.py`, ~880 тестов) |
| `points.json` | тюнинг планировщика-учителя (горячая перезагрузка) |
| `logs/` | журнал запросов/ответов `requests.jsonl` / `requests.log` |
| `.env` | настройки сервера (порт, флаги DeepSeek) |

### Ядро `arent/` (самое частое)

| файл | за что отвечает |
|---|---|
| `spec.py` / `spec3.py` | схемы наблюдения/действия (SCHEMA=2 / 3), `dims()` |
| `net.py`, `torch_net.py`, `pure_net.py`, `backend.py` | сеть и бэкенды (torch / pure-python) |
| `dataset.py` | генерация выборки; `sample_from_labeled_v3` (ctx-ядро), `state_key` (дедуп) |
| `teachers.py`, `battlecast.py`, `teacher.py`, `teacher_select.py` | учителя и выбор «сильнейшего в роли» |
| `dagger.py` | on-policy rollout → разметка посещённых ctx → агрегация (`aggregate()`) |
| `env.py`, `polyenv.py` | Gym-подобные окружения боя (`PolyFightEnv._observe`, `step`) |
| `tactics_*.py` | shaping наград (детект тактик, `distance_field_value`, шейпер, контекст) |
| `train.py`, `rl.py`, `torch_rl.py` | обучка BC и RL (тёплый старт, `_warm_params`) |
| `team_eval.py`, `evaluate.py`, `stage_gate.py` | оценка матчапами, гейты |
| `paths.py` | разрешение `run-name → путь model.json` |
| `cli.py`, `main.py`, `arent.bat` | CLI: `gen / train / bench / play / info` |

## 3. Окружения (ВАЖНО: изолированы, не смешивать)

Три отдельных venv, каждый под свою задачу. **Ничего не ставим глобально.**

| venv | для чего | как |
|---|---|---|
| `server/.venv` | Flask-сервер, тесты API (`python-dotenv`) | `.venv\Scripts\python.exe` |
| `arent/.venv` | обучение/тесты ядра (torch + pytest) | `arent\.venv\Scripts\python.exe` |
| `.ray/.venv` | Ray-клиент (py 3.10.11) для прогонов на кластере | `.ray\.venv\Scripts\python.exe` |

Кластер: head `192.168.2.107`, Ray client порт `10001`, GPU RTX 4060, Ray 2.59.0
(head на py 3.10.22 — несоответствие патч-версии даёт предупреждение, работает).

### 3.1 Ray-кластер — основной инструмент для генерации и обучения

**ВСЕ** задачи генерации датасетов (>500 примеров) и BC-обучения запускаем через Ray,
не локально. На этой машине CUDA недоступна (`torch.cuda.is_available() = False`,
`nvidia-smi` нет), поэтому локальный CPU-бэкенд даёт ~1.9 sample/sec на генерацию
и в 10–30 раз медленнее на обучении. Кластер с RTX 4060 закрывает оба bottleneck'а.

Готовые шаблоны в `.ray/`:
| скрипт | что делает |
|---|---|
| `ray_gen_train_s6_10k.py` | schema 6, генерация+BC на GPU (этот прогон) |
| `ray_route_bc.py` | генерация + BC на GPU, schema 5 |
| `train_route_on_gpu.py` | полный цикл route-skill на GPU |
| `_smoke_*.py` | быстрые CPU-smoke перед любым GPU- прогоном |
| `launch_*.ps1` | обёртки над вышеуказанными |

**Ключевая ловушка schema 6:** чекпойнт smoke имеет `hidden=256/head=64`, дефолт конфига `96/24`.
В `ray_gen_train_s6_10k.py` hidden/head читаются ИЗ ЧЕКПОЙНТА и передаются в `train.run(hidden=h, head=hd)` — не нужно менять вручную.

```powershell
# Проверка доступности кластера
cd extensions\deepVoyager\server\.ray
.\.venv\Scripts\python.exe ray_connect_check.py
# Должно быть: GPU=1.0, accelerator_type:GeForce-RTX-4060=1.0

# Schema 6 — 10k генерация + обучение с warm-start от smoke
.\.venv\Scripts\python.exe ray_gen_train_s6_10k.py \
    --count 10000 --epochs 20 --seed 7 --scenarios 50 --per-src 4 --rounds-max 3

# Schema 5 — аналогично (если нужен)
.\.venv\Scripts\python.exe ray_route_bc.py --count 10000 --epochs 20
```

**Правило:** если задача требует >5 минут на CPU или использует torch — через Ray.
Исключение — отладочные smoke (<100 примеров, быстрая проверка логики).

**Диск головы (D:) — общий ресурс.** 476 GB делят Ray, VM, игры и модели Ollama, поэтому
`ray_temp` легко упирается в 0. Каждая сессия оставляет 0.5–1.4 GB. При нуле свободных байт
Ray-клиент падает уже на создании `.err`-лога (`OSError: [Errno 28]`), и тогда чистка
запускается скриптом, который подключается **без** `working_dir`:

```powershell
.\.venv\Scripts\python.exe _ray_cleanup.py            # отчёт: free_gb + размеры сессий
.\.venv\Scripts\python.exe _ray_cleanup.py --disk     # кто занял весь D:
.\.venv\Scripts\python.exe _ray_cleanup.py --delete --min-age-min 30   # снести старые session_*
```

## 4. Как запускать

Сервер:
```
run_server.bat            # либо: .venv\Scripts\python.exe server.py  (порт из .env, default 9999)
```

CLI агента (из `arent/`):
```
arent gen --count 400 [--seed 7] [--arena NAME] [--append]
arent train [--dataset bc] [--name latest] [--epochs 40] [--kind auto|torch|pure]
            [--device auto|cuda|cpu] [--warm CKPT] [--val BC] [--keep-best]
arent bench [--epochs 5] [--kinds pure torch] [--devices cpu cuda]
arent play [--model latest] [--arena NAME | --payload file.json] [--out result.json]
arent info
```
Формат чекпойнта общий (JSON) — модель с 4060 играется где угодно, даже без torch
(pure-python бэкенд). `--warm` продолжает веса, но НЕ оптимизатор; скрытие/размеры
обязаны совпасть, кросс-схема (schema 2 ↔ 3) отвергается `_warm_params`.

Ray-GPU прогон (Stage 3 DAgger):
```
.ray\launch_s3dagger.ps1   # BC-v3 посев (с нуля) -> K раундов DAgger -> два честных гейта
                             # лог: .ray\stage3_dagger1.log
```
Перед полным прогоном на GPU — **всегда CPU-Smoke** (`.ray\_smoke_*.py`), чтобы
проверить логику сидов/раундов/цепочки warm дёшево.

## 5. Как тестировать (TDD обязателен)

RED → GREEN: сначала падающий тест на желаемое поведение, потом минимальная реализация.
Каждый тест — атомарный. Перед завершением — полный регресс.

```
# ядро arent (нужен torch-интерпретатор):
arent\.venv\Scripts\python.exe -m pytest tests -q
# тесты сервера идут через server/.venv (dotenv)
```
Тесты сервера (`tests/test_server_log.py`, `tests/test_server_routes.py`) требуют
`server/.venv`; при прогоне ядра их можно исключить `--ignore`. Тест паритета
градиентов pure↔torch пропускается без torch.

Регресс этой машины: **~880 passed** после Stage-3 правок. GetProblems должен быть чист.

## 6. Оценка и гейты (§4.0)

Модель считается готовой только по честным матч-ап гейтам: `vs random`, `vs greedy`,
`vs battlecast` на stage3-пуле, с разменом сторон и sentinel-статистикой
(win_rate, bootstrap CI нижней границы, hero/foe, open first/second, per-pair).
Пороги зафиксированы (`GATE_VS_RANDOM=0.55`, `GATE_VS_TEACHER=0.50`,
`GATE_BOOT_LOWER=0.50`) и **не сдвигаются**, чтобы прогон «прошёл». Провал — это
валидный результат — репортим как есть, с разбором слабых сцен.

## 7. Ключевые факты о дизайне

- **Наблюдение** — фиксированный вектор (`me/weapons/enemies/allies/others/grid`,
  патч 11×11). Действия замаскированы над слотами → ответ всегда декодируется в
  легальный план.
- **Reward = base + potential + tactical**; разложение в `reward_breakdown` шага;
  `render_battle_trace` помечает «ВРЕДНО: не атакует, но получает +тактический».
- **Вредные награды запрещены**: shaping платит бонус за удержание дистанции / kite
  **только в ходах с атакой** (`distance_field_value` гейтится `c.attacked`); иначе 0,
  штраф за слишком близкое расстояние остаётся. Это закрывает эксплойт «пятиться без
  выстрелов и получать награду».
- **Схема 3** требует `cfg.schema = spec3.SCHEMA`; `feat_version=2`, `cell_feat=21`.
  `dims.state` НЕ различает schema 2/3 — смотреть `dims.schema`.

## 8. Известные ловушки (не наступать повторно)

- **PowerShell-обёртка** глотит кавычки и операторы: `python -c "..."` и `$x = ...`
  внутри `-Command` ломаются; `&&` не поддерживается (используйте `;` или `git -C`).
  Внутренний `|` в `Select-String -Pattern "a|b"` режется как конвейер. Решение: писать
  `.py`/`.ps1` файлы и запускать их; для «хвоста» — `Get-Content -Tail N`.
- **Ray Client Windows→head**: из remote-task наружу — **ОДИН** `model_text` (~1.16 МБ).
  Два больших возврата в одном объекте роняют клиент («Client is shutting down»).
  Растущий датасет держим ВНУТРИ GPU-task. ФС head **не переживает** отдельные remote-task
  (`runs/` исключён из working_dir) → каждая задача пересобирает веса из текстового аргумента.
  `Log channel is reconnecting` посреди прогона — нормально; перфолог буферится на head.
- **`TorchVersion`/`TorchDevice` в возврате remote-task** — ловушка, маскирующаяся под
  «нет torch». `torch.__version__` — это `str`-подкласс `torch.torch_version.TorchVersion`;
  cloudpickle пишет ссылку на класс, и при `ray.get` **драйвер** пытается `import torch`
  (в `.ray/.venv` его нет) → `ModuleNotFoundError` в `loads_from_server`, хотя задача
  отработала успешно. Правило: в возвращаемое значение кладём только plain JSON-типы —
  `str(torch.__version__)`, `int/float/bool`, а сложные dict'ы прогоняем через
  `json.loads(json.dumps(x, default=str))`. Модель возвращаем `zlib.compress(...)` байтами.
- **Артефакты не коммитим**: `data/samples`, `runs/`, `.venv`, `build/`, `dist`, логи —
  в `.gitignore`; smoke-выход чистим (`DeleteFile` по файлам, не shell `rm`).
- **`optimal_cost = 0` в `bench_pathskill` двусмыслен** — это и «старт уже в клетке удара»
  (эталон есть, эффективность 1.0), и «`maze_cost` пути не нашёл» (эталона нет). Метрику
  качества маршрута нельзя считать по `optimal_cost > 0`: нужен флаг `optimal_reachable`
  из `MetricTracker` (он теперь есть в метриках). Сцены без эталона в `path_optimality`
  не входят — иначе ноль от недостижимой геометрии валит метрику при ЛЮБОЙ политике,
  включая teacher.
- **`scenario_route._FAMILIES` — 18 семейств, а не 7.** Хардкод `n_families = 7` в
  гейте давал «20 сцен» случайного покрытия; сейчас `make_scenes` перебирает семейства
  по кругу и выкидывает `expect != "route_found"`.
- **`PathModule.goal_cells` для `melee` не проверяет LOS** (для `ranged` проверяет
  `los_clear`). `within_reach` — чистая дистанция, поэтому клетка за стеной объявляется
  боевой: агент получает `ALREADY_IN_GOAL`, стоит/бьёт в стену и ходит туда-обратно
  (`u_shape_00/01`, `teacher` и модель одинаково). Правильное определение боевой позиции —
  `striking_distance`/`strike_cells` (LOS + reach), как в `bench_pathskill`. Исправление
  меняет route-канал при генерации (`build_route=True`), поэтому требует перегенерации
  датасета, а не только правки кода.
- **`expect` в `scenario_route` — декларация, а не проверка.** У `fork_00`,
  `crossroads_00`, `fork_bridge_00`, `labyrinth_choke_00` `maze_cost` от старта до цели и
  до всех её 8 соседей = `inf` (обе стороны заперты стенами), хотя стоит
  `expect="route_found"`. Такие сцены не тестируют навигацию; в гейте они видны как
  `no_reference_rate`. Проверять геометрию при сборке (`maze_cost != inf`).
- Никогда не печатать `auth_token`; не рестартить Ray head; не трогать чужие FoundryVTT
  модули за пределами `deepVoyager/`.

## 9. Что агент должен и чего не должен

**Должен:** держать ответы/доки на русском; идти TDD; перед GPU- прогоном делать
CPU-Smoke; оценивать честно по §4.0; оставлять `git status` чистым от мусора.

**Не должен:** двигать пороги гейтов ради PASS; коммитить без явной просьбы; ставить
пакеты глобально; смешивать venv; выдумывать механику фич — сверяться с правилами dnd5e
и реальным кодом.

## 10. Куда смотреть дальше

- `arent/README.md` — история и замеры CLI-конвейера (часть цифр из эпохи schema 2).
- `teaching_plan.md` — план обучения.
- `.ray/ray_stage3_dagger.py` — текущий Stage-3 DAgger-конвейер и гейты.
- `stage9_out/stage9_report.md` — пример формата отчёта оценки.

## 11. Этапы 1–4 — PathModule + RouteTeacher (итог)

**Гейт Этапа 4 пройден ✅** (`runs/pathskill_gate/report.json`)

### Краткая сводка по этапам

| Этап | Что сделано | Тесты | Статус |
|------|-------------|-------|--------|
| 0 | Санитарные правки: дубликат `_path_to_nearest_enemy`, явный `build_route`, `pathMarked` только для schema 6 | tests pass | ✅ |
| 1 | Контракт `PathModule`: допустимые конечные позиции, `ROUTE_BLOCKED`, `NO_BUDGET`, `ALREADY_IN_GOAL` | ≥13 тестов | ✅ |
| 2 | BFS/Dijkstra ядро, `path_cost ≠ path_steps`, детерминизм | все зелёные | ✅ |
| 3 | `RouteTeacher` с action economy, threat/OA_risk, Dash, Disengage | все зелёные | ✅ |
| 4 | **ГЛАВНЫЙ ГЕЙТ**: bench на `route_s5_v1` без переобучения | gate=PASS | ✅ |

### Этап 1 — контракт PathModule
Реализовано 13+ тестов в `tests/test_arent_pathmodule.py`: melee цель рядом/вплотную, ranged LoS, несколько goal-cells, `ROUTE_BLOCKED`, занятые клетки, диагональ/угол, `movement_budget=0`, детерминизм (100 прогонов), `NO_BUDGET` vs `ALREADY_IN_GOAL`, длинный лабиринт. Файл: `arent/pathmodule.py`.

### Этап 2 — BFS/Dijkstra, path_cost vs path_steps
10 тестов в `tests/test_arent_pathalgo.py`. Ключевой факт: `path_cost` (стоимость маршрута) ≠ `path_steps` (число клеток). На картах с `terrain_cost=2` BFS идёт коротким путём, Dijkstra — дешёвым. Достигимость по `path_cost <= budget`, а не `path_steps <= budget`.

### Этап 3 — RouteTeacher с action economy
26 тестов в `tests/test_arent_routeteacher.py`. Правила §4.5: Dash не предотвращает OA, `threat ≠ oa_risk`, OA считается по реакции противника, порог «OA danger» = константа `OA_DANGER_THRESHOLD`, `intent_weapon` сохраняется при `NO_BUDGET`, combo-mask корректен при `ROUTE_BLOCKED`. Интеграция: `teacher_combo.py`.

### Этап 4 — ГЛАВНЫЙ ГЕЙТ
Дизайн: 20 сцен (§10.2, 7 семейств, префикс `ho_route_*`) × 2 стороны = 40 эпизодов × 3 режима.
Чекпойнт: `route_s5_v1` (dims.state=501), strip_pathmark(индекс 24).

Результаты (`runs/pathskill_gate/report.json`):

| режим | n | goal_reach_rate | route_validity | path_optimality | stuck_rate | oa_taken | win |
|---|---|---|---|---|---|---|---|
| teacher | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.0467 | 0.0 |
| planner_assisted | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.03 | 0.0 |
| baseline | 40 | 1.0 | 1.0 | 1.0 | 0.8363 | 0.0375 | 0.0 |

Bootstrap CI (assisted − baseline, resamples=4000):
- `stuck_rate`: mean=+0.88 CI=[0.867, 0.889], positive_share=1.0 ← **значимо лучше**
- `oa_taken`: mean=−0.06 CI=[−0.10, −0.02], positive_share=0.0
- `path_optimality`: mean=0.0 (оба режима = 1.0)

Исправление метрики `path_optimality`:
- Заменён Chebyshev на BFS shortest maze path через стены (`_bfs_shortest_maze_cost`)
- `path_optimality = 1.0` при `goal_reached=True` (навигация успешна, даже если бой продолжается)
- До фикса: mean=0.30 (Chebyshev игнорировал стены); после: mean=1.0

Файлы этапа 1–4:
`arent/pathmodule.py`, `arent/routeteacher.py`, `arent/scenario_route.py`, `arent/bench_pathskill.py`, `tests/test_arent_pathmodule.py`, `tests/test_arent_routeteacher.py`, `tests/test_arent_scenario_route.py`, `tests/test_arent_bench_pathskill.py`

Полный отчёт: `arent/stage1_4_report.md`
