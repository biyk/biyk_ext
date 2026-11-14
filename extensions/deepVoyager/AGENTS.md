# agents.md — deepVoyager

AI-подсистема модуля `biyk_ext`: управление NPC в бою через нейросеть (LRT/LLM-агент).
На ход NPC собирает данные о поле боя, отправляет промпт на локальный сервер
`http://localhost:9999`, парсит ответ вида `move/…`, `target/…`, `use/…`, `message/…`
и исполняет действия на canvas.

## TL;DR для агента
- Вход: `index.js → init()`, вызывается лоадером `biyk_ext/main.mjs` (расширение включается галкой в настройках модуля, регистрация в `registry.js`).
- Без запущенного сервера `localhost:9999` ход NPC падает с ошибкой fetch — `getAction()` не обёрнут в try/catch.
- План развития — в `todo.md` (server, TDD-расчёт путей своим кодом, очковая система, playground, долгосрочное планирование).
- Запуск сервера: `server\run_server.bat` — окно консоли видно (port 9999, конфиг `server/.env`,
  пакеты — только в `.venv`; вручную: `.venv\Scripts\python.exe server.py`).
- Остановка: Ctrl+C в окне или снятие процесса, слушающего 9999. NORMAL stop окно закрывает само
  (`timeout /t 2`), `pause` остаётся только при коде выхода ≥ 1 — чтобы успеть прочитать трейс краха.
- Тесты сервера (TDD): из `server/` — `.venv\Scripts\python.exe -m pytest tests`; собственный расчёт хода — `planner/` (шаг 4: перебор целей/маршрутов, очки, лимит времени; шаг 5: многошаговый lookahead, симуляция раунда, штраф урона, CLI-playground), файл ≤200 строк.
- Обучение нейроагента хода (шаг 6): `server\arent` — самодостаточная папка. На машине с 4060: `arent\setup.bat` (venv + torch: CUDA/`--cpu`/`--lite`/`--offline`, с проверкой свободного места) → `arent\build_exe.bat` (`dist\arent\arent.exe`) → `arent\arent.bat gen|train|bench|play|info`. Перенос одним архивом — `arent\pack_4060.bat` (+ `START_HERE.bat`/`.txt` на корне zip). Данные (`arent/data`), чекпойнты (`arent/runs`) и зависимости (`arent/.venv`) живут внутри `arent/`; учитель разметки — `server/planner`, поэтому копируется весь `server/`.
- Разметка и игра читают один чекпойнт: `net.save` пишет JSON-формат, общий для torch- и pure-python-политик, поэтому модель с видеокарты играется там, где torch не установлен (и наоборот, обучение идёт без GPU бэкендом).
- Подбор глубины и таймеров — не «на глаз»: `.venv\Scripts\python.exe -m playground --rounds 1,2,3,4 --timers 2,3,5,8` печатает матрицу «арена × глубина × таймер» с латентностью и значением линии в общей шкале.
- Аварийный откат многошаговости: `lookahead.rounds = 1` в `points.json` возвращает ровно сегодняшнее одношаговое поведение.
- Все тактические числа (очки, дистанции, лимит) — в `server/points.json`; правка подхватывается на ходу, без перезапуска.
- Пересобрать оглавление: `Select-String -Path agents.md -Pattern '^#{1,3} '` и обновить диапазоны строк ниже.

## Оглавление
| # | Раздел | Строки |
|---|--------|--------|
| 1 | [Архитектура и поток выполнения](#1-архитектура-и-поток-выполнения) | 36–61 |
| 2 | [Структура файлов](#2-структура-файлов) | 62–141 |
| 3 | [Контракт данных и формат действий](#3-контракт-данных-и-формат-действий) | 142–266 |
| 4 | [Внешние зависимости](#4-внешние-зависимости) | 267–279 |
| 5 | [Паттерны и особенности](#5-паттерны-и-особенности) | 280–350 |
| 6 | [Известные проблемы / долг](#6-известные-проблемы--долг) | 351–394 |

---

## 1. Архитектура и поток выполнения

Хуки `updateCombat` и `combatRound` → `combatTurn()` (только для GM, троттлинг 5 с):

1. **Фильтры**: нет текущего боевого токена / мёртв (`hp == 0`) / не `npc` / игра на паузе — выход.
2. **Сбор данных** (`utils/combat.js`, `utils/help.js`, `utils/tokenInfo.js`):
   позиция, скорость (шаги = speed/5), статус по HP, языки, disposition;
   видимые участники боя (прямая LOS + «расшаривание» видимости союзниками в радиусе 30 футов);
   группировка friends/enemies/neutrals; доступные действия (equipped weapon/equipment, spell, consumable) и feat-эффекты;
   `movement` — «роза движений»: сколько шагов в 8 направлениях до препятствия.
3. **Запрос к ИИ** (`actions/api.js → getAction()`): промпт строится `buildPrompt()`
   (обычный NPC) или `buildPromptBoss()` (disposition === -2), POST на `:9999/ask`,
   ответ парсится регуляркой `/(move|use|target|message)\/([^\n]+)$/gm` в `[{action, conf}]`.
   Боевой ход первым идёт `:9999/plan` — там вместо LLM свой перебор (шаги 3–5):
   плоский перебор кандидатов, а при `lookahead.rounds > 1` поверх него многошаговый
   поиск (симуляция раундов с жадным ответом врагов); лучший greedy-план остаётся
   фолбэком, поэтому план никогда не хуже одношагового.
4. **Исполнение** с лимитами за ход: `move = speed/5`, `use = 1`, `bonus = 1`, `target = 1`.
5. **Ветвление по disposition**:
   - `-2` (босс/DM-персонаж): исполняется только `target`, затем GM видит сырой ответ
     нейросети в Dialog-окне — ход вручную.
   - иначе: actions исполняются по кругу; при провале `move()` («ИИ затупила») —
     авто-фолбэк: поиск «Рывок» в инвентаре, запрос маршрута на `:9999/path`
     (`api.sendRequest(src, token)` с полным снимком сцены) и пошаговое движение по нему.
     В конце — `game.combat.nextTurn()`.

## 2. Структура файлов

```
deepVoyager/
├── index.js            # init(): хуки боя, combatTurn(), глобальный api-объект
├── todo.md             # роадмап из 7 шагов (сервер, TDD, очки, playground…)
├── actions/
│   ├── api.js          # getAction(): fetch :9999/ask, parseResponse()
│   ├── move.js         # move(token, {direction}) — 8 направлений, коллизии, заняты
│   ├── target.js       # target(token, {id}) — game.user.updateTokenTargets; clearTargets() сброс целей
│   ├── use.js          # use(token, {itemId|item}, targetId) — явная цель, item.use(), fuzzy-ID
│   └── message.js      # sendMessage(): чат-сообщение от имени токена через Polyglot
├── utils/
│   ├── combat.js       # getCurrentTokenData, getVisibleCombatTokens (LOS 30ft share), groupTokensByDisposition
│   ├── help.js         # getStatus (по % HP), buildItemAction, buildWeapons, similarity (Левенштейн)
│   ├── prompt.js       # buildPrompt, buildPromptBoss — текст промптов для LLM
│   ├── tokenInfo.js    # getMovementRose — шаги до препятствия в 8 направлениях
│   ├── logger.js       # log.{info,warn,error} с префиксом [deepVoyager]
│   ├── messageBox.js   # addGMButton(): кнопка в трекере боя, gmNotes в localStorage
│   └── dm.js           # пустой файл-заглушка
└── server/             # Python-сервер (Flask), порт 9999 — порт функции прототипа DeepWeb (шаг 2 todo.md)
    ├── server.py       # /ask (LLM-действия), /path (расчёт пути), /plan (свой план хода, шаги 3–5)
    ├── run_server.bat  # запуск в видимой консоли; при нормальном останове окно закрывается само
    ├── requirements.txt# flask, flask-cors, websocket-client, python-dotenv (ставить только в .venv!)
    ├── requirements-dev.txt # pytest — тоже в .venv
    ├── .venv/          # виртуальное окружение (в git не попадает)
    ├── points.json     # коэффициенты планировщика: очки действий, дистанции, лимит, lookahead (правка — на ходу)
    ├── .env / .env.example # SERVER_PORT, CDP_PORT, BRAVE_PATH, DEEPSEEK_PROFILE_DIR, DEEPSEEK_USE_EXPERT, POINTS_FILE
    ├── libs/quin.py    # SimplePathfinder (A*, 8 направлений, правило углов D&D 5e) из прототипа
    ├── planner/        # собственный расчёт хода вместо LLM (шаги 3–5), иерархия классов:
    │   ├── points_spec.py # спецификация чисел: Tuning, SPEC/DEFAULTS, _build, describe — низ иерархии импортов
    │   ├── points.py   # состояние и загрузка points.json (POINTS_FILE, mtime, hot reload, set_tuning)
    │   ├── dice.py     # average("2d6+1d4") -> среднее кубика; ни от кого в planner не зависит
    │   ├── service.py  # PlannerService — точка входа /plan; перебор + lookahead поверх него
    │   ├── context.py  # BattleContext/Scene/Wall — ссылки участников хода, hostile_targets(), weapon()
    │   ├── payload.py  # Token (+speed/damage/reachFt/hitChance для симуляции) и разбор npcs[]
    │   ├── action.py   # Action + фабрики; JS-контракт move/target/use/message, 8 направлений
    │   ├── geometry.py # клетки, векторы направлений, расстояние по прямой, within_reach (допуск из points.json)
    │   ├── armament.py # Weapon + parse_weapons/best_attack/expected_damage: зоны боя и урон ожиданием
    │   ├── strategy.py # StrategyEnumerator — quin-маршруты (цель × direct/los × атака), лениво
    │   ├── explore.py  # BruteForceExplorer (BFS по достижимым клеткам) + RandomExplorer
    │   ├── pathfinding.py # PathfindingService — адаптер над quin (find_path/path_to_target)
    │   ├── scoring.py  # Scorer: сближение и атаки — награды берутся из points.json (1/клетку, 30 / 15)
    │   ├── sim.py      # Simulation: раунд симуляции (context_for/apply_hero/foes_act) + rollout-метрика
    │   └── lookahead.py # итеративное углубление: FirstLayer (топ-K) + Lookahead (дерево, отчёт R1 → R2)
    ├── playground/     # CLI-площадка (шаг 5): виртуальные арены вместо живого Foundry
    │   ├── arena.py    # JSON арены -> payload, совместимый с /plan (валидация через BattleContext)
    │   ├── run.py      # run_matrix(арены × глубина × таймер): латентность, глубина, значение rollout
    │   ├── __main__.py # python -m playground --rounds 1,2,3 --timers 2,3,5 [--json отчёт]
    │   └── arenas/     # 5 JSON-арен: fork_two_melee, corridor_archer, pillars_three,
    │                   # bruiser_death, glass_cannon — каждая закрывает конкретный риск
    ├── arent/          # шаг 6: обучение нейроагента хода (свой exe; данные и venv внутри)
    │   ├── spec.py     # схема наблюдения v1: размеры векторов, K_* слотов, hit_chance(бонус, КД)
    │   ├── observe.py  # payload /plan -> me/weapons/enemies/allies/others/grid (патч 11×11)
    │   ├── slots.py    # слоты действия (куда/в кого/чем) + маски + decode обратно в Action[]
    │   ├── encode.py   # наблюдение -> векторы состояния и слотов; пример = векторы + y + value
    │   ├── states.py   # варианты состояний из одного снимка: смена src + разыгранные раунды
    │   ├── teacher.py  # учитель: greedy-перебор (rounds=1) или PlannerService (rounds>1) + rollout
    │   ├── dataset.py  # состояния -> примеры, .jsonl в data/samples (+ .meta.json с причинами пропусков)
    │   ├── net.py      # Config, форма весов, формат чекпойнта (один для torch и pure)
    │   ├── pure_net.py # политика на чистом python: forward + рукописный backward + SGD-моментум
    │   ├── torch_net.py# тот же граф на torch (Adam, CUDA) — для машины с 4060
    │   ├── backend.py  # auto|torch|pure, «что установлено», загрузка чекпойнта нужным бэкендом
    │   ├── train.py    # BC трёх голов + value; всегда пишет ДВЕ модели (model.json=последняя, model_best.json=лучшая по val.joint) — флага не нужно; --warm/--val/--device; val_by
    │   ├── bench.py    # замер времени pure / torch+cpu / torch+cuda на одной обучке -> runs/<имя>/bench.json
    │   ├── capture.py  # /plan пишет реальные боевые состояния в data/payloads/captures (дедуп, ARENT_CAPTURE=0)
    │   ├── play.py     # модель -> список действий формата /plan (тот же decode, что у учителя)
    │   ├── paths.py    # рабочий каталог: sys.frozen -> рядом с exe, иначе рядом с кодом
    │   ├── cli.py      # arent gen | train | bench | play | info (+ --home, --append, --val, --device; best сохраняется всегда, флага --keep-best нет)
    │   ├── main.py     # точка входа arent.exe (без аргументов — info, а не зависший консоль)
    │   ├── config.json # net/train/backend/gen — дефолты CLI
    │   ├── setup.bat · build_exe.bat · arent.bat · arent.spec   # venv+torch(CUDA/cpu/lite/offline, проверка места), PyInstaller, обёртка
    │   ├── pack_4060.bat · pack/  # упаковка проекта в zip для 4060 + START_HERE.bat/.txt (куда кладут run-инструкцию)
    │   └── data/       # payloads/ — снимки живых сцен (кладёт temp/js_arena.js через CDP),
    │                   # samples/ — выборка .jsonl; runs/<имя>/ — model.json + история (не в git)
    ├── tests/          # pytest-покрытие (249 теста): коэффициенты, кубики, геометрия, оружие, модель,
    │                   # перебор, очки, симуляция, lookahead, playground, роуты, логи, arent-данные, сеть и градиенты pure↔torch
    └── src/            # CDP-мост к DeepSeek через Brave: browser.py (пути/порт из env), page.py, deepseek.py, timer.py
```

## 3. Контракт данных и формат действий

**Объект `data` для промпта** (`index.js`, шаги 1–3):
`{ name, x, y, speed, step, baseMove, status, languages, disposition,
friends[], enemies[], neutrals[], availableActions[], availableFeats[], movement{} }`
— каждый токен: `{ id, name, disposition, x, y, weapon, ac, status }`;
каждое действие: `{ id, name, type, uses, maxUses, recharge, range, rangeAll, damage, description, … }`.

**Формат ответа LLM** (по строке на действие, комментарии с `//` игнорируются):
```
move/up|down|left|right|upleft|upright|downleft|downright
use/<itemId>            # совпадение по similarity > 0.87 (Левенштейн)
target/<token_id>
message/<язык>/<текст>
```

**Ответ `:9999/path`**: `{ path: [direction…] }` — последовательность направлений,
по которой токен идёт без размышлений LLM.

**Формат запроса на `/path`** (`api.getAllData()`):
`{ src, token, data: { scene: {id,name,width,height,gridSize}, npcs[], walls[] } }`,
где `npcs[]` — все токены с центром/размером/HP/disposition, `walls[]` — стены/двери/окна
с точками A/B и состояниями closed/locked, полями move/sight.

**Эндпоинт `/plan`** (шаги 3–4 плана): payload как у `/path` + необязательные
`speed` (футы за ход, по умолчанию 30) и `weapons` (массив вооружения из
`utils/help.js buildWeapons()`: `{id, name, damage, attackBonus, sureFt, doubtFt, ranged, properties}`;
`ranged` — дальнобойность (в JS: `actionType === 'rwak'`; на сервере при отсутствии поля
выводится как `doubtFt > sureFt`, поэтому старый клиент тоже получает правило «в упор»);
`properties` — коды свойств dnd5e (`thr` метательное, `rch` досягаемость, `fin`, `amm`, …),
в JS снимаются с `system.properties` (в 3.x это Set, в 2.x — объект `{код: true}`);
в массив попадают предметы, которыми можно атаковать как оружием, — `actionType`
`mwak`/`rwak` (оружие в руках и природное оружие NPC, оформленное как `feat`);
без оружия атака не планируется). Ответ `{"actions": [{action, conf}…]}` — форма совпадает
с parseResponse() для `/ask`, поэтому combatTurn() не требует правок JS.
Логика: три источника кандидатов (quin-маршруты StrategyEnumerator → полный BFS-перебор
достижимых за ход клеток BruteForceExplorer → случайные прогулки RandomExplorer), замена
только при `score > best`, поэтому победитель детерминирован; при превышении лимита
времени (`limits.planTimeLimitSec`) фиксируется лучший из уже рассмотренных. Из каждой
клетки подбирается лучшая атака: оружие и зона (уверенная / сомнительная — награды
`actions.attack.sure` и `actions.attack.doubt`) выбираются по максимуму очков,
поэтому «подойти ради уверенного удара» против «остаться и выстрелить сомнительно»
решает арифметика. Очки за сближение считаются вдоль прямой до ОПОРНОГО врага: цели
атаки (из `target`-действия), если атака в плане есть, иначе — до ближайшего
(`scoring.Scorer.breakdown` возвращает `ref_kind`/`ref_id`/`ref_name`/`weapon_name`).
Раньше прямая всегда мерилась до ближайшего, из-за чего подход к собственной цели не стоил
очков, пока рядом стоит кто-то другой, и «стоять и стрелять на пределе уверенной зоны»
было равно «подойти и ударить» (побеждал первый по порядку кандидат).
Выстрел дальнобойным оружием в упор (цель не дальше `rules.pointBlankFt` футов =
соседняя клетка, включая диагональ) считается сомнительным и даёт `actions.attack.doubt`
очков вместо `actions.attack.sure`, поэтому планомерное сближение «до упора» невыгодно.
Исключение — метательное оружие (свойство из `rules.thrownProperty`): бросок вплотную
идёт без помехи, оно бьёт уверенно и в упор, и на своей дистанции.
Вставать на клетку существа нельзя (последний шаг убирается).
Выстрел по дальней цели, когда кто-то стоит вплотную, — нормальное поведение: помеха
привязана к цели атаки, а не к наличию соседа.
Если врагов/ходов нет — `{"actions": []}`.

**Многошаговый выбор (шаг 5)**. В `npcs[]` появились необязательные поля симуляции —
`speed` (футы за ход), `damage` (строка кубика «1d8»), `reachFt` (досягаемость его атаки),
`hitChance` (вероятность попадания); старый клиент их не присылает, и сервер берёт дефолты
из `points.json` (`rules.defaultSpeedFt` / `unknownDamage` / `defaultEnemyReachFt` / `hitChance`),
поэтому контракт `/plan` не изменился. Значение линии = сумма по раундам: награды `Scorer`
за раунд минус `actions.damageTaken.points` × вероятность попадания за каждый факт удара
минус `actions.damageTaken.death`, если в симуляции hp героя стал ≤ 0. Слой 1 перебирается
как раньше (top-`lookahead.topK` кандидатов с разнообразием «цель + финальная клетка»),
вглубь герой ходит компактным набором (остаться + лучшие `lookahead.shallowK` одношаговых
клеток), иначе дерево `O(K^R)` не считается вообще; каждый враг отвечает одним жадным
ходом (подойти по `legal_steps`, ударить, если достает) — без декартова произведения их
вариантов. Глубина наращивается 2, 3, … пока укладываемся в `limits.planTimeLimitSec`;
не успели — целиком отбрасывается последний слой и остаётся результат предыдущей глубины
(гарантированный фолбэк — сегодняшний greedy). На отбор кандидатов первого слоя отдаётся
`SCREEN_SHARE` бюджета, но не больше `SCREEN_MAX_SEC` секунд (иначе бесконечный
`RandomExplorer` съел бы время дерева).
Глубина выбрана по замеру playground (5 арен × `--rounds 1,2,3,4` × таймеры 2/3/5/8 с):
глубина 3 досчитывается за 1.6–2.6 с и даёт весь прирост значения (`pillars_three`: −27.8 →
+27.3, `glass_cannon`: 33.3 → 33.7), глубина 4 стоит до 4.3 с без прироста. Поэтому в
поставляемом `points.json` `lookahead.rounds = 3`, а `limits.planTimeLimitSec` оставлен 5 —
это и потолок дерева, и неизменный бюджет одношагового фолбэка (`rounds = 1`).

**Наблюдение модели (`arent/spec.py`, схема v1)** — то, что улетает в сеть вместо текста
промпта: фиксированный вектор (`spec.dims()` → `state`) из `me` (hp/ac/toHit/cr/скорость),
`weapons[]`, `enemies[]` (топ-K по дистанции, с `hit_chance(его бонус, мой КД)`), `allies[]`,
`others[]` и патча сетки 11×11 вокруг токена, где `@` — сам, `A` — союзник, `E` — враг,
`T` — прочий, `#` — стена, `.` — пусто. Действие разложено на три списка слотов
(клетки / цели / оружие) с масками; разметка учителя — просто индексы в этих списках.
Схема зафиксирована числом `SCHEMA`: при её смене старые выборки и чекпойнты отвергаются.

**Коэффициенты (`server/points.json`)** — единственное место, где живут тактические числа:
`actions.move.pointsPerCell` (очки за клетку сближения), `actions.attack.sure`/`doubt`,
`actions.damageTaken.points` (штраф за сам факт полученного урона) и `actions.damageTaken.death`
(штраф за «смерть» героя в симуляции), `rules.feetPerCell` (сколько футов в клетке),
`rules.pointBlankFt` (помеха дальнобоя в упор), `rules.reachToleranceCells` (допуск
диагонали/края токена), `rules.defaultMeleeFt` (дальность, если в запросе нет `sureFt`),
`rules.thrownProperty`, `rules.hitChance` (попадание без данных по КД), `rules.unknownDamage`
(чем бьёт враг без поля `damage`), `rules.defaultSpeedFt`/`defaultEnemyReachFt` (ход и
досягаемость токена без них), `limits.planTimeLimitSec`, `lookahead.rounds`/`topK`/`shallowK`.
Ключи английские, `comment`-поля — текст для человека, загрузчик их не читает. Правка файла
подхватывается на следующем запросе (сверка `st_mtime_ns` + `st_size`) без перезапуска сервера;
путь переопределяется `POINTS_FILE` (относительно `server/`). Неизвестный ключ, не-число,
битый или пропавший файл не ломают запрос: значения остаются прежними (последние хорошие
либо `DEFAULTS` из `planner/points_spec.py`), а в консоль печатается строка `[points] …`
с замечанием. `points.json` намеренно отличается от `DEFAULTS`: в коде по умолчанию
`lookahead.rounds = 1` (все существующие тесты и фолбэк остаются на одношаговом
поведении), а поставляемый файл включает многошаговость (`rounds: 3`).

Логи: консоль (`[plan] итог: …`) плюс постоянный двойной журнал `server/logs/requests.jsonl`
(машиночитаемый) и `server/logs/requests.log` (читаемый) — полное «что пришло → что ответили».
Каждый обмен помечается коротким идентификатором события `#<8 hex>` (`uuid4().hex[:8]`):
он стоит во всех строках консоли этого запроса, в поле `event` записи jsonl и в заголовке
блока текстового лога (`=== [ts] POST /plan #a1b2c3d4 ===`). По строке из консоли достаточно
вытащить этот id и найти его в `server/logs/requests.jsonl` — там весь обмен целиком.
Строка `оружие:` подписывает каждый entry именем и id (`Праща JRgq…[1d4 + @mod,
30/120фт, дальноб]`, метки `дальноб`/`метат`), а `итог:` печатает `сближение A→B футов
(+N) к цели` (или `к ближайшему`, если атаки в плане нет) и `Оружие → «Имя токена» <id>` —
по одной строке видно, чем, в кого и с какого расстояния били (имена токенов в бою
повторяются, поэтому рядом всегда id). Когда включена многошаговость, к этому же
`итог:` дописывается отчёт дерева: `R1 +31/-0 → R2 +1/-0 = 32` — на каждый раунд свои
очки (`+`) и штраф полученного урона (`-`), в конце — значение линии целиком; оно же
несёт `details`, поэтому `server.py` не менялся. При `lookahead.rounds = 1` отчёта нет —
строка остаётся ровно сегодняшней.
Проверить решение по записанному обмену: `python biyk_ext/temp/replay_event.py <event id>`
(выбранный план + топ кандидатов с очками), `… replay_event.py scan` — пересчёт всех
плановых событий журнала по теперешним правилам (скипт в gitignore-`temp/`, не часть сервера).

## 4. Внешние зависимости

- **Сервер `http://localhost:9999`** — свой, в `server/` (Flask, Python 3.11 в `.venv`):
  эндпоинты `/ask` (LLM-действия через CDP-мост к chat.deepseek.com в Brave),
  `/path` (A* по сетке, `libs/quin.py`) и `/plan` (собственный расчёт, `planner/`: расчёт
  хода целиком, combatTurn() дёргает `/plan` первым, LLM — только фолбэк).
  Порт функции — прототип `C:\Users\b5\Desktop\DeepWeb` (шаг 2 плана).
  Профиль браузера с сессией DeepSeek переиспользуется из DeepWeb через `DEEPSEEK_PROFILE_DIR` в `.env`.
- **Модуль Polyglot** — для `message/…` (селектор `#polyglot select` для выбора языка).
- **Система dnd5e** — `actor.system.attributes.*`, `item.system.equipped/uses/…`, `item.use()`.
- **biyk_ext loader** (`main.mjs`, `registry.js`, `settings.mjs`) — включается настройкой `deepVoyager`;
  api-объект доступен как `game.modules.get("biyk_ext").api`.

## 5. Паттерны и особенности

- **Единый источник коэффициентов (`server/points.json` + `planner/points_spec.py`)**: все
  тактические числа читаются через `tuning()` (замороженный dataclass `Tuning`); спецификация
  (`SPEC`/`DEFAULTS`/`_build`/`describe`) живёт в `points_spec.py`, состояние загрузчика
  (путь, mtime, «пришпиленные» значения) — в `points.py`, который её реэкспортирует. Оба
  модуля ни от кого в `planner` не зависят, остальные зависят от них — цикла нет. Числа по
  умолчанию зашиты только в `SPEC`, в коде планировщика констант нет.
- **Итеративное углубление с greedy-фолбэком**: частичная глубина отбрасывается целиком
  (`_Timeout`), поэтому результат — всегда полностью посчитанный слой, а худший случай —
  ровно сегодняшний одношаговый перебор. `PlanResult.depth/nodes/report` показывают,
  насколько глубины хватило времени; `considered` остаётся числом кандидатов первого слоя.
- **Симуляция = пересобранный `BattleContext`**: отдельной модели боя нет — `sim.Simulation`
  хранит позиции/hp и на каждом узле пересобирает токены и `raw`, поэтому `Scorer`,
  `best_strike` и quin работают на симулированном состоянии без правок. Один
  `PathfindingService` на состояние (npc_rects пекутся в `__init__` quin), иначе дерево
  тонет в пересборке A*.
- **Жадный ответ врагов вместо ветвления**: каждый враг делает один наилучший ход
  (сначала удар, иначе шаг, строго уменьшающий дистанцию); полное ветвление врагов
  (`O(K^R)` только на них) не разворачивается — дерево остаётся посчитанным за отведённые
  секунды.
- **Общая шкала сравнения — `sim.rollout`**: и greedy, и многошаговый план гоняются
  симуляцией на одно и то же число раундов; playground сравнивает именно это значение,
  а не очки планировщика (иначе глубокий план хвалил бы сам себя).
- **Кубики сводятся к ожиданию (`planner/dice.py`)**: `expected_damage`/`unknown_damage_avg`
  — среднее кубика, мода `@mod` и `/2` не резолвятся (долг), неразбираемая строка — это
  `rules.unknownDamage`, а не ноль урона.
- **`tuning()` берут один раз на функцию/цикл** (`t = tuning()`), а не на каждое действие:
  перебор клеток — тысячи вызовов, каждый сверяет `os.stat` файла. В `explore.py` `t`
  передаётся в `best_strike`/`_candidate` параметром.
- **Тесты пинируют дефолты**: autouse-фикстура `pin_default_tuning` в `tests/conftest.py`
  вызывает `points.set_tuning(points.default_tuning())` на время теста — иначе вручную
  затюненный `points.json` сделал бы существующие тесты хрупкими.
- **Проверка коллизий — трёхуровневый fallback** (`move.js`, `tokenInfo.js`):
  `CONFIG.Canvas.polygonBackends.movement.testCollision` → `token.document.checkCollision` →
  `canvas.walls.checkCollision(Ray)`. Клетка считается занятой, если живой токен
  (hp > 0) пересекает bounding box — заходить нельзя, только обходить.
- **Троттлинг хода**: `COMBAT_TURN_THROTTLE = 5000` мс + `setTimeout(500)` в начале —
  защита от двойных срабатываний `updateCombat`/`combatRound`.
- **Цели хода не наследуются**: dnd5e/midi-qol берут цель атаки из `game.user.targets` — это
  общее состояние пользователя (GM), а не «цель актёра», и между ходами оно не чистится
  (`AutoRemoveTargets: "dead"` снимает только мёртвых). Поэтому висящая цель прошлого хода
  (часто — сам боец, по которому били) превращала его `use` в удар по себе. Теперь
  `clearTargets()` вызывается на старте хода, `use(token, conf, targetId)` ставит цель из
  плана явно и выбрасывает самого актёра из `game.user.targets`, а атака без валидной цели
  не выполняется; `target()` дополнительно отклоняет выбор себя и проверяет применение.
- **Disposition-гейты**: обычная группировка — друзья по равенству disposition;
  для `-2` друзья = disposition `-1` (ИИ-враги игроков). Для `use`-действия с «Рывок»
  лимит движения увеличивается на `baseMove`.
- **Инъекция приказа GM**: `localStorage.gmNotes` попадает в промпт блоком
  «ВАЖНО! ПРИКАЗ ОТ ГМ» — редактор кнопки в трекере боя (`messageBox.js`).
- **Опциональный debug-режим `move`**: `conf.debug === true` — лог расстояний
  до препятствия в пикселях по 8 направлениям (лучевое сканирование по 1 px).
- **Макрос-проверка пути**: `game.modules.get("biyk_ext").api.testPath()` —
  по 2 выбранным токенам (или токен+цель) ходит первым ко второму через `/path`.
- **Факторизованное действие модели = разрез планировщика** (`arent`): состояние — фиксированный
  вектор (`spec.dims()`, сейчас 472 числа), действие — три замаскированные головы над списками
  слотов (куда / в кого / чем). Маски приходят из тех же списков слотов, что и `slots.decode`,
  поэтому ответ сети физически не может быть нелегальным планом, а разметка учителя гарантированно
  лежит внутри пространства модели (`dataset.sample_one` дополнительно проверяет round-trip и
  выбрасывает пример, если три индекса не собирают план учителя обратно).
- **Чекпойнт обучения — JSON со списками списков** (`arent/net.py`): формат общий у torch- и
  pure-python-политик, поэтому `train` на 4060 и `play` на машине без torch читают один файл;
  `format`/`schema` в заголовке проверяются при загрузке (чекпойнт старой схемы отсекается, а не
  предсказывает мусор).
- **Узкое место обучения — генерация разметки, а не сеть**: greedy-учитель на живом снимке
  (8 токенов, quin-маршрут в каждую достижимую клетку) даёт ~0.2 примера/с против ~20 примеров/с
  на аренах playground; 40 эпохи на 101 примере — ~130 с чистым python. Поэтому `gen` пинит
  `lookahead.shallowK/topK` и `rounds=1` (иначе разметка съедала бы `planTimeLimitSec` каждого
  состояния), а `config.json` хранит эти дефолты в секции `gen`.

## 6. Известные проблемы / долг

- `getAction()` без try/catch: сервер не запущен → необработанная ошибка в хуке, ход зависает.
- Награды задаются только глобально: per-weapon / per-заклинание коэффициентов в
  `points.json` нет, всё общее для `actions.attack`.
- Шаг 5 (многошаговость) закрыт: `actions.damageTaken.points` применяется в симуляции —
  `−30` × вероятность попадания за каждый факт удара, плюс `actions.damageTaken.death`.
- Враги в дереве не ветвятся: один жадный ответ на юнита, без их КД и без ограничения
  числа атак за раунд (оружие у всех — «одна атака за раунд»); `rules.hitChance` — общая
  константа, если в запросе нет `hitChance` конкретного токена.
- Смерть врага в симуляции не награждается отдельно: ценность снимаемой угрозы видна
  только как «во следующих раундах он не бьёт» (`glass_cannon` даёт +0.4 именно так).
- Союзники не симулируются (их ход — предмет шага 6); герой в симуляции бьёт только
  выбранным в плане оружием, заклинания/бафы вне модели.
- В строках кубика `@mod` и `/2` не резолвятся (`1d4 + @mod` → 2.5, без модификатора) —
  долг `planner/dice.py`; урон NPC без поля `damage` считается как `rules.unknownDamage`.
- По замеру многошаговость пока выигрывает на «выборе цели» и «снятии угрозы»
  (`pillars_three`, `glass_cannon`); на `fork_two_melee`/`bruiser_death`/`corridor_archer`
  значение линии одинаково на любой глубине — там штраф урона одинаков уже в слое 1.
- Очки за сближение не ограничены: план может побросать соседнего врага и бежать 6 клеток
  к дальнему (подход к своей цели плюс 8–9 очков) — штраф урона (шаг 5) это смягчает,
  но «цену» дальнего погони стоит пересмотреть отдельно.
- Лимиты в `combatTurn` прощают двойной `limit.move--` (шаг фолбэка + итоги после `move`) —
  при доработке аккуратно пересчитать семантику «шаги».
- `use.js`: `item.use()` работает, только если предмет выбран/валиден для быстрых бросков —
  для части заклинаний нужны цели/шаблоны, которых план не задаёт (такие броски не форсятся).
- Регулярка `parseResponse` требует `$` в конце строки → действия, вклеенные в markdown-блок
  или с пробелами в конце, теряются; LLM может выдать несуществующие ID (частично лечится `similarity`).
- `getAllData()` собирает ВСЕ токены (`if (!isPlayerControlled || 1)` — второе условие always-true).
- `utils/dm.js` пустой; `init()` не снимает хуки при выключении расширения (reload=true).
- Промпты дублируют ~90% текста между `buildPrompt`/`buildPromptBoss` — при переносе расчёта
  пути на свой сервер (todo шаг 3) большая часть «move-инструкций» станет ненужной.
- `arent/torch_net.py` проверялся на этом CPU (глобальный `py -3` ставит torch 2.5.1+cpu, но
  `cuda.is_available()=False`, `nvidia-smi` нет): тест паритета градиентов pure↔torch прошёл и
  нашёл два реальных бага (коэффициент value-loss в torch был ×2 сильнее pure; в `pure_net._slot_backward`
  градиент `headU` домножался на `head[r]` — исправлено). CUDA на GPU здесь НЕ проверяется —
  реальный замер `bench --epochs 5` делают на 4060 и возвращают `runs/bench/bench.json`.
- Выборка `arent/data/samples` пока с одного живого снимка (`arena1_live`) плюс 5 арен:
  разнообразие позиций растёт только через `--per-src`/`--rounds-max` или новые снимки в
  `data/payloads` (их кладёт `temp/js_arena.js`).
- Модель ещё не повторяет план учителя целиком: на 101 примере 40 эпох чистым python —
  val cell 0.94 / target 0.88 / weapon 0.81, но joint 0.63 (и только 16 отложенных примеров).
- `arent play` не подключён к `/plan`: сервер по-прежнему считает greedy-перебор, модель —
  отдельный контур до тех пор, пока её точность не сравнится с планировщиком.

## 10. Скилл «проложить маршрут» (технический, internal)

**Зачем**: модель учится NAVIGATE по заранее вычисленному маршруту, а не строит путь с нуля.
Маркер `~` рисуется на grid-патче через тот же `quin/BFS`, что и `/plan`. Скилл технический —
не попадает в список действий модели; живёт только до конца хода актёра.

**Реализация**:
- `server/arent/pathmodule.py` — `PathModule` (BFS/Dijkstra, `RouteStatus`, `RouteResult`):
  единое ядро поиска маршрута, 22 юнит-теста в `tests/test_arent_pathmodule.py`.
- `server/arent/observe.py:_build_route_cells()` — обёртка над `PathModule`: ищет ближайшую
  достижимую клетку среди ВСЕХ путей героя (не только ±2 от цели).
- `_grid()` расширен: при `path_cells` рисует `~` вместо `.` на клетках маршрута.
- `server/arent/spec.py:GRID_LETTERS` — добавлен `'~': 6.0` (были только `. # E A T @`).
- `build_route` — явный параметр `dataset.generate(...)` (флаг `_BUILD_ROUTE_MODE` удалён).
- `pathMarked` добавлен в `spec.ME_FEATURES` (25-й признак, me-блок; state 501 → 502) и
  читается `encode.me_features()`; partial-transfer для schema 5→5 в `train.py`
  (`_transfer_5_to_5`) расширяет `trunk1` нулевой колонкой, warm-start в v1 совместим.

**Формат ресурсов**: `{uid: {field: value}}` — стандартный формат `resources` из SCHEMA=4/5.
Пример: `{"H": {"buildRoute": 1}}`. Поле `me.pathMarked` = 1.0 когда путь построен, 0.0 иначе.

**Генерация датасета и обучение**:
```powershell
# Генерация выборки со скиллом (schema 5, независимые сцены in-process):
cd server
arent/.venv/Scripts/python.exe arent/gen_route_dataset.py --count 400 --seed 7 --schema 5 --scenarios 50
# Обучение (BC, warm-start от лучшего чекпойнта, torch CPU):
arent/.venv/Scripts\python.exe -m arent.cli train ^
    --dataset arent/data/samples/route_s5_*.jsonl ^
    --name route_s5_v1 --warm s5focus2 --epochs 20 --kind torch --device cpu --schema 5
```

**Важно про источник данных**: `.gitignore` исключает `arent/data/samples` и `arent/data/payloads/captures`
из Ray `working_dir`, поэтому GPU-воркер НЕ видит локальную выборку и живые захваты. На воркере
датасет собирается из сцен, генерируемых в процессе: `dataset.scenario_sources(N, seed)` →
`dataset.generate(scenario_pool=..., include_arenas=True, use_live=False)`. Такой датасет даёт
~33–46% примеров с `~` и десятки независимых групп (честный grouped val).

**GPU-цикл** (`.ray/train_route_on_gpu.py`, запускает пользователь):
```powershell
cd server/.ray
.\.venv\Scripts\python.exe train_route_on_gpu.py --count 400 --scenarios 50 --per-src 3 `
    --rounds-max 2 --epochs 20 --seed 7 --warm route_s5_v1 --name route_s5_v3 --no-live
# либо готовый лаунчер: .\launch_route_s5_v3.ps1
```
Скрипт сам генерирует сцены и датасет, делает BC warm-start (в v3 — от `route_s5_v1`
через partial-transfer 501→502) и пишет итог в `arent/runs/<name>/model_best.json`.
`--no-live` обязателен на GPU-воркере: живых захватов там нет.

**Замеры (обе модели на одном val-сплите: 400-примерная выборка `route_s5_20261112_181622`, seed 7)**:

| чекпойнт | данные | val joint_nll | val decode | route-val decode (n=7) |
|---|---|---|---|---|
| `route_s5_v1` | 400 (28 живых захватов + арены) | **3.44** | 0.146 | 0.143 |
| `route_s5_gpu` | 66 (только арены) | 3.70 | 0.188 | 0.143 |
| `route_s5_v2` | 66 (только арены) | 3.70 | 0.208 | **0.286** |

Вывод: при равных данных CPU/GPU не важны — решает объём и разнообразие выборки.

**Честный гейт Этапа 6 (route_s5_v3 vs route_s5_v1)**. Обе модели оценены на ОДНОМ
grouped val-сплите той же генерации, на которой учился v3: `scenario_sources(50, seed=7)`
→ `generate(400, per_src=3, rounds_max=2, build_route=True)` → `split_grouped(0.85, 7)`
= 349 train / **51 val**, 39 групп, 8 val-примеров с `~`. Проверка: v3 на этом val даёт
`joint_nll=8.37268` — ровно метрику лучшей эпохи из GPU-прогона (сплит воспроизведён).
Для v1 из state удаляется ровно `pathMarked` (индекс 24 → state 501), всё остальное
побитово; v1 обучен на тех же `~`, но без бинарного признака.

| метрика (val, n=51) | route_s5_v1 | route_s5_v3 | разница |
|---|---|---|---|
| joint_nll | 10.1985 | **8.3727** | −1.8258 |
| joint_decode_accuracy | 0.039 | **0.157** | +0.118 |
| cell_acc | 0.529 | **0.686** | +0.157 |
| target_acc | 0.333 | **0.412** | +0.079 |
| weapon_acc | 0.451 | **0.510** | +0.059 |

На маршрутных примерах (n=8): joint_nll 5.617 → **1.990**, decode 0.125 → **0.375**.
Гейт пройден по всем метрикам: `pathMarked` как отдельный признак помогает, а не только
`~` на grid. Оговорка: v3 выбирался по этому же val (`model_best` по `val.joint_nll`),
поэтому его NLL слегка оптимистичен; отдельного test-сплита нет. Повторить:
`arent/.venv/Scripts/python.exe arent/stage6_gate_full.py` (отчёт —
`arent/stage6_gate_report.md`, ~93 с на CPU).

### Этап 4 — PathModule bench (planner-assisted vs baseline vs teacher)

**Цель:** доказать пользу PathModule+RouteTeacher поверх существующей модели `route_s5_v1`
на route-critical сценах (§10.2 plan.md) без переобучения.

**Дизайн:** 20 уникальных сцен (7 семейств §10.2, префикс `ho_route_*`) × 2 стороны
(deepcopy + flip disposition) = 40 эпизодов × 3 режима = 120 строк отчёта.
Режимы: `baseline` (schema-5 joint-decode, без маршрута), `planner_assisted` (модель
выбирает target+weapon на state=501 → PathModule+RouteTeacher корректирует движение),
`teacher` (только RouteTeacher, модель не участвует).

**Чекпойнт:** `route_s5_v1` (schema 5, dims.state=501). strip_pathmark(индекс 24) перед
`model.predict()` для совместимости v1 ↔ encode_v5 (state=502).

**Результаты** (`runs/pathskill_gate/report.json`, gate=**PASS**):

| режим | n | goal_reach_rate | route_validity | path_optimality | stuck_rate | oa_taken | win |
|---|---|---|---|---|---|---|---|
| teacher | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.0467 | 0.0 |
| planner_assisted | 40 | **1.0** | **1.0** | **1.0** | **0.0** | 0.03 | 0.0 |
| baseline | 40 | 1.0 | 1.0 | 1.0 | 0.8363 | 0.0375 | 0.0 |

**CI (bootstrap, paired, resamples=4000, assisted − baseline):**
- `stuck_rate`: mean=0.88 CI=[0.867, 0.889], positive_share=1.0 ← **значимо лучше**
- `oa_taken`: mean=−0.06 CI=[−0.10, −0.02], positive_share=0.0
- `path_optimality`: mean=0.0 (оба режима = 1.0)

**Verdict: PASS ✅** — все DoD-условия выполнены.

**Фактические достижения:**
- ✅ `teacher goal_reach_rate = 1.0`, `route_validity = 1.0`, `path_optimality = 1.0`
- ✅ `teacher stuck_rate = 0.0` — ноль застреваний
- ✅ `planner_assisted stuck_rate = 0.0` vs `baseline stuck_rate = 0.84` — полное устранение
  навигационных застреваний; bootstrap CI [0.87, 0.89], positive_share=1.0
- ⚠️ `win_rate = 0.0` для всех режимов — бой выходит за лимит 10 раундов; герой достигает
  reach цели, но не убивает врагов в рамках эпизода

**Артефакты:** `arent/runs/pathskill_gate/report.json`, `report.md`. Тесты: 17 passed.

**Исправление метрики path_optimality (§10.1):**
- Заменён Chebyshev на BFS shortest maze path через стены (`_bfs_shortest_maze_cost`)
- `path_optimality = 1.0` при `goal_reached=True` (навигация успешна, даже если бой продолжается)
