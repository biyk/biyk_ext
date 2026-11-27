# arent/net.py — конфигурация сети, форма параметров и формат чекпойнта.
#
# Сеть факторизованная: ствол по состоянию + по голове на каждую группу слотов
# (куда / в кого / чем) + голова стоимости линии. Такой же разрез у жадного
# планировщика, поэтому ответ сети всегда декодируется в корректный список действий,
# и разметка учителя гарантированно лежит внутри пространства модели.
#
# Здесь нет ни тензоров, ни градиентов — только размеры, инициализация и JSON-формат:
# он один для pure-python и для torch, поэтому обученная на 4060 модель читается там,
# где torch не установлен.
import json
import math
import os
import random
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional

from arent import paths, spec

FORMAT = 1
SCHEMA = spec.SCHEMA
GROUPS = ("cells", "targets", "weapons")           # базовые три головы (v2-v4)
GROUPS_V5 = ("cells", "targets", "weapons", "maneuvers")  # v5 добавляет четвертую голову
Y_KEY = {"cells": "cell", "targets": "target", "weapons": "weapon"}
CONFIG_SECTIONS = ("net", "train", "backend")
KNOWN_SCHEMAS = (2, 3, 4, 5, 6)      # 2..5 — классические; 6 — spatial encoder (33×33×9)


def groups_for(schema) -> tuple:
    """Кортеж групп голов для данной схемы: v2-4 = 3, v5+ = 4 (включая «maneuvers»)."""
    return GROUPS_V5 if int(schema) >= 5 else GROUPS


def _profile(schema: Optional[int] = None) -> Dict[str, Any]:
    """Таблица схемы: dims/признаки голов/ключ метки клеток для активной версии задачи.

    Значение по умолчанию = SCHEMA (схема 2), поэтому все прежние вызовы работают ровно как
    раньше. Схема 3 меняет только голову клеток (move-plan: ширина признаков и ключ метки
    plan); состояние/цели/оружие общие со схемой 2.
    """
    s = SCHEMA if schema is None else int(schema)
    if s == 6:
        from arent import spec6, spec5 as _spec5
        return {"dims": spec6.dims6(),
                "feats": {"cells": spec6.CELL6_FEATURES, "targets": spec6.ENEMY_FEATURES6,
                           "weapons": spec6.WEAPON_FEATURES6,
                           "maneuvers": _spec5.MANEUVER_FEATURES},
                "y_key": {"cells": "plan", "targets": "target", "weapons": "weapon",
                          "maneuvers": "maneuver"}}
    if s == 5:
        from arent import spec5
        return {"dims": spec5.dims5(),
                "feats": {"cells": spec5.CELL5_FEATURES, "targets": spec.ENEMY_FEATURES,
                          "weapons": spec5.WEAPON_FEATURES5,
                          "maneuvers": spec5.MANEUVER_FEATURES},
                "y_key": {"cells": "plan", "targets": "target", "weapons": "weapon",
                          "maneuvers": "maneuver"}}
    if s == 4:
        from arent import spec4
        return {"dims": spec4.dims4(),
                "feats": {"cells": spec4.CELL4_FEATURES, "targets": spec.ENEMY_FEATURES,
                          "weapons": spec4.WEAPON_FEATURES4},
                "y_key": {"cells": "plan", "targets": "target", "weapons": "weapon"}}
    if s == 3:
        from arent import spec3
        return {"dims": spec3.dims3(),
                "feats": {"cells": spec3.CELL3_FEATURES, "targets": spec.ENEMY_FEATURES,
                          "weapons": spec.WEAPON_FEATURES},
                "y_key": {"cells": "plan", "targets": "target", "weapons": "weapon"}}
    return {"dims": spec.dims(),
            "feats": {"cells": spec.CELL_FEATURES, "targets": spec.ENEMY_FEATURES,
                      "weapons": spec.WEAPON_FEATURES},
            "y_key": dict(Y_KEY)}


def dims_for(schema: Optional[int] = None) -> Dict[str, int]:
    return _profile(schema)["dims"]


def y_key(schema: Optional[int] = None) -> Dict[str, str]:
    return _profile(schema)["y_key"]


@dataclass
class Config:
    """Что учим и как: размеры сети (net), оптимизация (train), выбор бэкенда."""
    hidden: int = 96          # ствол: состояние -> hidden
    head: int = 24            # общий слой слотов и ширина головы оценки
    seed: int = 7
    epochs: int = 40
    lr: float = 0.03
    batch: int = 32
    value_w: float = 0.5      # вес головы стоимости в общей потере
    weight_decay: float = 1e-4
    momentum: float = 0.9
    val_frac: float = 0.85
    kind: str = "auto"        # auto | torch | pure
    device: str = "auto"      # auto | cuda | cpu
    schema: int = 2           # версия задачи: 2 = клетка-действие, 3 = move-plan (см. spec3)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


def raw_config() -> Dict[str, Any]:
    """Весь arent/config.json (секции net/train/backend/gen), {} если файла нет."""
    path = paths.config_file()
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f) or {}


def default_config() -> Config:
    """Конфиг из config.json; неизвестные ключи (gen) игнорируются, секции сливаются."""
    data = raw_config()
    flat: Dict[str, Any] = {}
    for section in CONFIG_SECTIONS:
        flat.update(data.get(section) or {})
    return Config.from_dict(flat)


def gen_defaults() -> Dict[str, Any]:
    """Параметры генерации выборки по умолчанию (секция gen того же файла)."""
    return dict(raw_config().get("gen") or {})


def group_total(group: str, schema: Optional[int] = None) -> int:
    return dims_for(schema)[group]


def slot_size(group: str, schema: Optional[int] = None) -> int:
    return len(_profile(schema)["feats"][group])


def label_index(y: Optional[int], total: int) -> int:
    """-1 («не атаковать», «не стрелять») — это последний слот группы, а не отсутствующий."""
    if y is None or y < 0:
        return total - 1
    return min(int(y), total - 1)


def y_index(sample: Dict[str, Any], group: str, schema: Optional[int] = None) -> int:
    """Индекс правильного слота в группе по разметке примера (ключ метки — по схеме)."""
    y = (sample.get("y") or {}).get(y_key(schema)[group])
    return label_index(y, group_total(group, schema))


def masked_argmax(logits: List[float], mask: List[int]) -> int:
    """Лучший разрешённый слот; -1, если разрешённых нет (тогда действия не будет)."""
    best, value = -1, 0.0
    for i, logit in enumerate(logits):
        if i < len(mask) and mask[i] and (best < 0 or logit > value):
            best, value = i, logit
    return best


def _matrix(rows: int, cols: int, rng: random.Random) -> List[List[float]]:
    """Инициализация Glorot-uniform: без неё первый же relu всё залипает в нули."""
    limit = math.sqrt(6.0 / max(1, rows + cols))
    return [[round(rng.uniform(-limit, limit), 6) for _ in range(cols)] for _ in range(rows)]


def init_params(cfg: Config, dims: Dict[str, int] = None) -> Dict[str, Any]:
    """Слой-в-слой словарь списков: тот же формат у pure-python и у torch.

    Ключи: trunk1/b1 (состояние -> hidden), trunk2/b2 (hidden -> head),
    headW/headB/headU/headUB по группам слотов, valueW/valueB — оценка линии.
    Для schema 6 добавляются conv1W/conv1B/conv2W/conv2B; trunk1 вход = flat+conv_out.
    """
    d = dims or dims_for(getattr(cfg, "schema", SCHEMA))
    schema = d.get("schema", getattr(cfg, "schema", SCHEMA))
    rng = random.Random(cfg.seed)
    head_w, head_b, head_u, head_ub = {}, {}, {}, {}
    for group in groups_for(schema):
        cols = cfg.head + slot_size(group, schema)
        head_w[group] = _matrix(cfg.head, cols, rng)
        head_b[group] = [0.0] * cfg.head
        head_u[group] = [round(rng.uniform(-0.1, 0.1), 6) for _ in range(cfg.head)]
        head_ub[group] = 0.0
    if int(schema) == 6:
        # Schema 6: conv encoder + flat+conv -> hidden
        flat = d.get("flat_state", d["state"] - d.get("grid_flat", 9801))
        conv_out = (d.get("grid_r", 16) // 2) ** 2 * 16   # 8*8*16 = 1024
        trunk_in = flat + conv_out
        n_modes = int(d.get("modes", 3))
        return {
            "trunk1": _matrix(cfg.hidden, trunk_in, rng),
            "b1": [0.0] * cfg.hidden,
            "trunk2": _matrix(cfg.head, cfg.hidden, rng),
            "b2": [0.0] * cfg.head,
            "headW": head_w, "headB": head_b,
            "headU": head_u, "headUB": head_ub,
            "valueW": [round(rng.uniform(-0.1, 0.1), 6) for _ in range(cfg.head)],
            "valueB": 0.0,
            "conv1W": _matrix_4d(8, 9, 4, 4, rng),
            "conv1B": [0.0] * 8,
            "conv2W": _matrix_4d(16, 8, 4, 4, rng),
            "conv2B": [0.0] * 16,
            # Conditional scorer weight: W_m [n_modes, 5], init=0 (all modes equal at start).
            "combo_lm_w": [[0.0] * 5 for _ in range(n_modes)],
        }
    return {
        "trunk1": _matrix(cfg.hidden, d["state"], rng), "b1": [0.0] * cfg.hidden,
        "trunk2": _matrix(cfg.head, cfg.hidden, rng), "b2": [0.0] * cfg.head,
        "headW": head_w, "headB": head_b, "headU": head_u, "headUB": head_ub,
        "valueW": [round(rng.uniform(-0.1, 0.1), 6) for _ in range(cfg.head)],
        "valueB": 0.0,
    }


def _matrix_4d(d1: int, d2: int, d3: int, d4: int,
                rng: random.Random) -> List[List[List[List[float]]]]:
    """Glorot-uniform для 4D весов свёртки [out, in, kh, kw]."""
    limit = math.sqrt(6.0 / max(1, d1 * d2 * d3 * d4))
    return [[[[round(rng.uniform(-limit, limit), 6) for _ in range(d4)]
              for _ in range(d3)] for _ in range(d2)] for _ in range(d1)]


def param_count(cfg: Config, dims: Dict[str, int] = None) -> int:
    """Сколько весов в модели такой конфигурации (для отчёта; сверяется тестом)."""
    d = dims or dims_for(getattr(cfg, "schema", SCHEMA))
    schema = d.get("schema", getattr(cfg, "schema", SCHEMA))
    if int(schema) == 6:
        # Schema 6: conv + flat+conv -> hidden -> head -> heads
        flat = d.get("flat_state", d["state"] - d.get("grid_flat", 9801))
        conv_out = (d.get("grid_r", 16) // 2) ** 2 * 16   # 8*8*16 = 1024
        trunk_in = flat + conv_out
        total = cfg.hidden * (trunk_in + 1)           # trunk1 W+b
        total += cfg.head * (cfg.hidden + 1)          # trunk2 W+b
        total += cfg.head + 1                         # valueW+valueB
        for group in groups_for(schema):
            total += cfg.head * (cfg.head + slot_size(group, schema) + 1)  # head W+b
            total += cfg.head + 1                       # headU+headUB
        # Conv weights: out*in*kh*kw + out biases (ядро 4×4, stride 2, padding 1)
        total += 8 * 9 * 4 * 4 + 8     # conv1: 9->8
        total += 16 * 8 * 4 * 4 + 16   # conv2: 8->16
        total += int(d.get("modes", 3)) * 5  # conditional scorer W_m [n_modes, R=5]
        return total
    total = cfg.hidden * (d["state"] + 1) + cfg.head * (cfg.hidden + 1) + cfg.head + 1
    for group in groups_for(schema):
        total += cfg.head * (cfg.head + slot_size(group, schema) + 1) + cfg.head + 1
    return total


def save(model: Any, path: str, metrics: Dict[str, Any] = None) -> str:
    """Чекпойнт модели: конфиг + параметры + метрики текущего состояния весов."""
    return save_params(model.params, model.cfg, getattr(model, "name", "pure"), path, metrics,
                       dims=getattr(model, "dims", None))


def save_params(params: Dict[str, Any], cfg: "Config", backend_name: str, path: str,
                metrics: Dict[str, Any] = None, dims: Dict[str, int] = None) -> str:
    """Чекпойнт из готового словаря весов: так пишутся лучшая и последняя эпохи.

    Файл читаемый человеком, без bloat: только веса, размеры и то, чем они измерены.
    Схема 6 без conv-ключей — это чекпойнт, который нельзя честно загрузить: сохранять
    его молча нельзя (иначе энкодер теряется вместе с обучением).
    """
    schema = getattr(cfg, "schema", SCHEMA)
    if int(schema) == 6:
        missing = [k for k in ("conv1W", "conv1B", "conv2W", "conv2B") if k not in params]
        if missing:
            raise ValueError(f"save: чекпойнт схемы 6 без conv-слоёв {missing}")
    checkpoint = {"format": FORMAT, "schema": schema, "dims": dims or dims_for(schema),
                  "backend": backend_name, "config": cfg.to_dict(), "params": params,
                  "metrics": metrics or {}}
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, ensure_ascii=False, separators=(",", ":"))
    return path


def feature_version(schema: Optional[int] = None) -> int:
    """Текущая версия ПРИЗНАКОВ активной схемы (ЭТАП 6, часть 1.2).

    Номер схемы (SCHEMA) задаёт семантику действия, версия признаков — состав/ширину
    головы клеток. Для v3 убран slotIndex (22->21) при неизменной SCHEMA=3, поэтому
    признаки версируются отдельно: v2-признаки = 1, v3 permutation-invariant = 2.
    """
    s = SCHEMA if schema is None else int(schema)
    if s == 6:
        from arent import spec6
        return spec6.FEATURES_VERSION
    if s == 5:
        from arent import spec5
        return spec5.FEATURES_VERSION
    if s == 4:
        from arent import spec4
        return spec4.FEATURES_VERSION
    if s == 3:
        from arent import spec3
        return spec3.FEATURES_VERSION
    return 1


def _check_feature_compat(checkpoint: Dict[str, Any], where: str) -> None:
    """Отвергаем чекпойнты v3/v4 со СТАРЫМИ/несовместимыми признаками (по dims).

    Схема 3: permutation-invariant голова dims.feat_version==2 и cell_feat==21; старая
    (до ЭТАПА 5) — cell_feat==22 и вовсе без feat_version. Схема 4: feat_version spec4,
    cell_feat/weapon_feat/state по dims4(). v2 не тронут (прежнее поведение бит-в-бит).
    Несовместимые ширины молча дали бы мусор, поэтому сверяем dims и отвергаем явно."""
    s = int(checkpoint.get("schema", 0))
    dims = checkpoint.get("dims") or {}
    if s == 6:
        from arent import spec6
        want = spec6.dims6()
        got_ver = dims.get("feat_version")
        got_cell = dims.get("cell_feat")
        got_weap = dims.get("weapon_feat")
        got_state = dims.get("state")
        got_grid_flat = dims.get("grid_flat")
        got_maneuvers = dims.get("maneuvers")
        got_combo_rank = dims.get("combo_rank")
        got_modes = dims.get("modes")
        # Stage 6: старый 2D combo-чекпойнт (rank 2 / без метки rank) архитектурно
        # несовместим с 3D target × action × mode — отвергаем явно, не «доучивая».
        if got_combo_rank != spec6.COMBO_RANK:
            raise ValueError(
                f"{where}: чекпойнт схемы 6 имеет combo_rank={got_combo_rank}, ждём "
                f"{spec6.COMBO_RANK} (3D target × action × mode). Старые 2D-чекпойнты "
                f"несовместимы — переобучите модель по контракту rank 3.")
        if got_modes != len(spec6.MODES):
            raise ValueError(
                f"{where}: чекпойнт схемы 6 имеет modes={got_modes}, ждём "
                f"{len(spec6.MODES)} ({','.join(spec6.MODES)}). Переобучите модель по "
                f"контракту combo rank 3.")
        # Schema 6 — архитектурно новый граф (conv encoder); state/widths обязаны совпасть
        if (got_ver != spec6.FEATURES_VERSION or got_cell != want["cell_feat"]
                or got_weap != want["weapon_feat"] or got_grid_flat != want["grid_flat"]
                or got_maneuvers != want["maneuvers"] or got_state != want["state"]):
            raise ValueError(
                f"{where}: признаки v6 несовместимы — в чекпойнте cell_feat={got_cell}/"
                f"weapon_feat={got_weap}/state={got_state}/grid_flat={got_grid_flat}/"
                f"maneuvers={got_maneuvers}/feat_version={got_ver}, сейчас "
                f"cell_feat={want['cell_feat']}/weapon_feat={want['weapon_feat']}/"
                f"state={want['state']}/grid_flat={want['grid_flat']}/"
                f"maneuvers={want['maneuvers']}/feat_version={spec6.FEATURES_VERSION}.")
        return
    if s == 5:
        from arent import spec5
        want = spec5.dims5()
        got_ver = dims.get("feat_version")
        got_cell = dims.get("cell_feat")
        got_weap = dims.get("weapon_feat")
        got_state = dims.get("state")
        got_maneuvers = dims.get("maneuvers")
        # Все размерности должны совпадать, кроме state (может отличаться на 1 при
        # добавлении pathMarked — Этотап 3). Разница на 1 допустима: _warm_params
        # сделает partial-transfer trunk1 (новый признак = нулевой вклад).
        if (got_ver != spec5.FEATURES_VERSION or got_cell != want["cell_feat"]
                or got_weap != want["weapon_feat"] or got_maneuvers != want["maneuvers"]):
            raise ValueError(
                f"{where}: признаки v5 несовместимы — в чекпойнте cell_feat={got_cell}/"
                f"weapon_feat={got_weap}/state={got_state}/maneuvers={got_maneuvers}/"
                f"feat_version={got_ver}, сейчас cell_feat={want['cell_feat']}/"
                f"weapon_feat={want['weapon_feat']}/state={want['state']}/"
                f"maneuvers={want['maneuvers']}/feat_version={spec5.FEATURES_VERSION}.")
        if got_state != want["state"] and abs(int(got_state) - int(want["state"])) != 1:
            raise ValueError(
                f"{where}: состояние v5 несовместимо — в чекпойнте state={got_state}, "
                f"сейчас state={want['state']} (разница более 1 признака).")
        return
    if s == 4:
        from arent import spec4
        want = spec4.dims4()
        got_ver = dims.get("feat_version")
        got_cell = dims.get("cell_feat")
        got_weap = dims.get("weapon_feat")
        got_state = dims.get("state")
        if (got_ver != spec4.FEATURES_VERSION or got_cell != want["cell_feat"]
                or got_weap != want["weapon_feat"] or got_state != want["state"]):
            raise ValueError(
                f"{where}: признаки v4 несовместимы — в чекпойнте cell_feat={got_cell}/"
                f"weapon_feat={got_weap}/state={got_state}/feat_version={got_ver}, сейчас "
                f"cell_feat={want['cell_feat']}/weapon_feat={want['weapon_feat']}/"
                f"state={want['state']}/feat_version={spec4.FEATURES_VERSION}. Пересоберите "
                f"выборку/веса схемы 4 (экномика действий + Ao: хвост ресурсов и новые флаги).")
        return
    if s != 3:
        return
    from arent import spec3
    want = spec3.dims3()
    got_feat = dims.get("cell_feat")
    got_ver = dims.get("feat_version")
    if got_feat is None and got_ver is None:
        raise ValueError(
            f"{where}: чекпойнт схемы 3 без отметки версии признаков (dims.cell_feat/"
            f"feat_version) — это формат до ЭТАПА 5; конвейер ждёт feat_version="
            f"{spec3.FEATURES_VERSION} (cell_feat={want['cell_feat']}). Пересоберите выборку/веса.")
    if got_ver != spec3.FEATURES_VERSION or got_feat != want["cell_feat"]:
        raise ValueError(
            f"{where}: признаки v3 несовместимы — в чекпойнте cell_feat={got_feat}/"
            f"feat_version={got_ver}, сейчас cell_feat={want['cell_feat']}/"
            f"feat_version={spec3.FEATURES_VERSION} (ЭТАП 5 убрал slotIndex: 22->21). "
            f"Старые v3-модели ({spec3.CELL_FEAT_V1} признаков) не загружаются новым конвейером.")


def load(path: str, expect_schema: Optional[int] = None) -> Dict[str, Any]:
    """Чекпойнт -> dict; несовместимую схему молча не читаем (иначе сеть предсказывает мусор).

    Без expect_schema принимаем любую ИЗВЕСТНУЮ схему (файл сам описывает свою: конфиг и dims
    дают сети нужную форму). expect_schema задан — требуем ровно её (тёплый старт/совместимость).
    """
    with open(path, encoding="utf-8") as f:
        checkpoint = json.load(f)
    if int(checkpoint.get("format", 0)) != FORMAT:
        raise ValueError(f"Неизвестный формат чекпойнта: {checkpoint.get('format')!r}")
    got = int(checkpoint.get("schema", 0))
    if expect_schema is not None:
        if got != int(expect_schema):
            raise ValueError(f"Чекпойнт схемы {got}, а ждём {int(expect_schema)}: "
                             "нужна новая выборка (spec.SCHEMA менялся)")
    elif got not in KNOWN_SCHEMAS:
        raise ValueError(f"Неизвестная схема чекпойнта {got}: известны {KNOWN_SCHEMAS} "
                         "(spec.SCHEMA меняется)")
    _check_feature_compat(checkpoint, f"Чекпойнт {path}")
    return checkpoint
