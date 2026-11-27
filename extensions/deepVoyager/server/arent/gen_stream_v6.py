# arent/gen_stream_v6.py — потоковая генерация schema 6 с атомарными парами и возобновлением.
#
# Не меняет схему 6, разметку, RouteTeacher и состав сцен: обход сцен/вариантов полностью
# повторяет arent.dataset.generate(), но каждая завершённая пара obs0+obs1 сразу пишется
# в dataset.jsonl (одним write + fsync) и фиксируется в append-only pair_ledger.jsonl.
# Компактный progress.json хранит курсор/счётчики и перезаписывается после каждой пары.
# При O(n) размере журнала это даёт O(n) суммарный I/O вместо O(n^2).
#
# Файлы в out_dir:
#   dataset.jsonl      — одна строка = один пример; obs0 и obs1 одной пары идут подряд;
#   pair_ledger.jsonl  — по одной записи на завершённую пару: ключ, state_key, diag, сцена;
#   progress.json      — config_hash, курсор, RNG и живые счётчики;
#   gen_stats.json     — итоговый отчёт (совместим с прежним форматом лаунчера).
import hashlib
import json
import os
import random
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from arent import dataset, gen_s6_v44a, paths, spec6  # noqa: F401  (paths — совместимость лаунчера)
from planner.context import BattleContext
from planner.sim import Simulation

HASH_LEN = 20
_PHASES = ("obs0", "obs1")
LEDGER_NAME = "pair_ledger.jsonl"

# Stage 6 combo rank 3: старый генератор (s6_gen_10k_v44b) писал 2D combo_mask и
# несовместим с objective target × action × mode. Метка версии попадает в config/
# config_hash, поэтому продолжить старый прогон новым кодом нельзя — только новый
# прогон с новым именем датасета.
GENERATOR_VERSION = "s6_combo3d_v45a"
COMBO_RANK = spec6.COMBO_RANK


def _combo3d_ok(sample: Dict[str, Any]) -> bool:
    """Строка выборки несёт 3D combo_mask [T][A][M].

    combo_label может быть None (например, сцены без легальной атаки/маршрута с
    пустой combo-частью loss) — это валидная 3D-строка. Для не-null метки тре-
    буем mode_index: старый 2D-формат метки в новый генератор не должен попасть.
    """
    mask = sample.get("combo_mask")
    if (not isinstance(mask, list) or not mask or not isinstance(mask[0], list)
            or not mask[0] or not isinstance(mask[0][0], list)
            or len(mask[0][0]) != len(spec6.MODES)):
        return False
    label = sample.get("combo_label")
    if label is None:
        return True
    return isinstance(label, dict) and "mode_index" in label


class ConfigMismatchError(RuntimeError):
    """Параметры повторного запуска не совпадают с сохранённым прогоном."""

class LabelConflictError(RuntimeError):
    """Одно и то же состояние получило другую разметку — запись запрещена."""


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def _parts(sample: Dict[str, Any], with_label: bool) -> Dict[str, Any]:
    """Содержание сэмпла без meta/value. `meta.pair` намеренно не участвует."""
    out = {k: sample.get(k) for k in
           ("schema", "state", "cells", "targets", "weapons", "maneuvers", "mask", "legal")}
    if with_label:
        out["y"] = sample.get("y")
        out["combo_label"] = sample.get("combo_label")
        out["combo_mask"] = sample.get("combo_mask")
    # Candidate route features [T][A][M][R=5] — per-triple data for conditional scorer.
    crf = sample.get("candidate_route_feat")
    if crf is not None:
        out["candidate_route_feat"] = crf
    return out


def pair_key(pair: Sequence[Dict[str, Any]]) -> str:
    """Ключ полной пары: состояние ОБЕИХ фаз + разметка (combo включительно)."""
    blob = _canon([_parts(pair[0], True), _parts(pair[1], True)])
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:HASH_LEN]


def pair_state_key(pair: Sequence[Dict[str, Any]]) -> str:
    """Ключ только по содержимому (без y/combo): нужен для ловли конфликтов меток."""
    blob = _canon([_parts(pair[0], False), _parts(pair[1], False)])
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:HASH_LEN]


def _line(sample: Dict[str, Any]) -> bytes:
    return (json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _valid_pair_rows(pair: Sequence[Any]) -> bool:
    if len(pair) != 2:
        return False
    s0, s1 = pair
    if not isinstance(s0, dict) or not isinstance(s1, dict):
        return False
    m0, m1 = s0.get("meta") or {}, s1.get("meta") or {}
    if s0.get("schema") != 6 or s1.get("schema") != 6:
        return False
    # Старая 2D-пара (s6_gen_10k_v44b) в новый 3D-датасет не попадает.
    if not _combo3d_ok(s0) or not _combo3d_ok(s1):
        return False
    if m0.get("phase") != "obs0" or m1.get("phase") != "obs1":
        return False
    if not m0.get("pair") or m0.get("pair") != m1.get("pair"):
        return False
    if s0.get("combo_label") != s1.get("combo_label"):
        return False
    if s0.get("combo_mask") != s1.get("combo_mask"):
        return False
    return True


def _truncate(path: os.PathLike | str, size: int) -> None:
    with open(path, "r+b") as f:
        f.truncate(size)
        f.flush()
        os.fsync(f.fileno())


def recover_dataset(path: os.PathLike | str, return_offsets: bool = False):
    """Восстановить файл после обрыва: обрезать хвост до последней целой пары.

    Возвращает (число целых пар, ключи пар, ключи состояний, валидный offset в байтах),
    при return_offsets=True добавляет список байтовых смещений конца каждой пары.
    """
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        empty: Tuple[Any, ...] = (0, [], [], 0)
        return empty + ([],) if return_offsets else empty
    data = p.read_bytes()
    pos = 0
    last_good = 0
    pending: List[Dict[str, Any]] = []
    keys: List[str] = []
    state_keys: List[str] = []
    offsets: List[int] = []
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            break  # неполная строка — хвост
        try:
            row = json.loads(data[pos:nl].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            break
        if not isinstance(row, dict):
            break
        meta = row.get("meta") or {}
        if row.get("schema") != 6 or meta.get("phase") not in _PHASES or not meta.get("pair"):
            break
        pending.append(row)
        pos = nl + 1
        if len(pending) == 2:
            if not _valid_pair_rows(pending):
                break
            keys.append(pair_key(pending))
            state_keys.append(pair_state_key(pending))
            pending = []
            last_good = pos
            offsets.append(pos)
        elif len(pending) > 2:
            break
    if last_good != len(data):
        _truncate(p, last_good)
    result: Tuple[Any, ...] = (len(keys), keys, state_keys, last_good)
    return result + (offsets,) if return_offsets else result


def _read_ledger(path: os.PathLike | str) -> Tuple[List[Dict[str, Any]], List[int], int]:
    """Прочитать append-only журнал; битый хвост отрезать до последней целой записи."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return [], [], 0
    data = p.read_bytes()
    records: List[Dict[str, Any]] = []
    ends: List[int] = []
    pos = 0
    good = 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            break
        try:
            rec = json.loads(data[pos:nl].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            break
        if not isinstance(rec, dict) or not rec.get("key") or not rec.get("state_key"):
            break
        records.append(rec)
        pos = nl + 1
        ends.append(pos)
        good = pos
    if good != len(data):
        _truncate(p, good)
    return records, ends, good


def _rng_to_json(state) -> List[Any]:
    version, values, gauss = state
    return [int(version), [int(v) for v in values], gauss]


def _rng_from_json(raw: Sequence[Any]):
    return (int(raw[0]), tuple(int(v) for v in raw[1]), raw[2])


def _config_of(dataset_name: str, target_pairs: int, seed: int, per_src: int,
               rounds_max: int, schema: int, pool: Sequence[Tuple[str, Any]],
               manifest: Dict[str, Any]) -> Dict[str, Any]:
    digester = hashlib.sha256()
    for name, _payload in pool:
        digester.update(str(name).encode("utf-8"))
        digester.update(b"\n")
    return {
        "dataset_name": str(dataset_name),
        "schema": int(schema),
        "target_pairs": int(target_pairs),
        "seed": int(seed),
        "per_src": int(per_src),
        "rounds_max": int(rounds_max),
        "generator_version": GENERATOR_VERSION,
        "combo_rank": int(COMBO_RANK),
        "pool_digest": str(manifest.get("pool_digest", "")),
        "scene_names_digest": digester.hexdigest(),
        "scenes": len(pool),
    }


def _family_map(manifest: Dict[str, Any]) -> Dict[str, str]:
    return {str(e.get("name", "")): str(e.get("family", "unknown"))
            for e in manifest.get("scenes", [])}


class StreamingGenerator:
    """Один процесс, один обход сцен, потоковая запись и атомарное возобновление."""

    def __init__(self, out_dir: str, dataset_name: str, target_pairs: int, seed: int,
                 per_src: int, rounds_max: int, pool: Sequence[Tuple[str, Any]],
                 manifest: Dict[str, Any], schema: int = 6, build_route: bool = True,
                 on_progress=None):
        self.out_dir = str(out_dir)
        self.dataset_name = str(dataset_name)
        self.target_pairs = int(target_pairs)
        self.seed = int(seed)
        self.per_src = int(per_src)
        self.rounds_max = int(rounds_max)
        self.pool = list(pool)
        self.manifest = manifest
        self.schema = int(schema)
        self.build_route = bool(build_route)
        self.on_progress = on_progress  # необязательный логгер для Ray-воркера

        self.dataset_path = os.path.join(self.out_dir, "dataset.jsonl")
        self.ledger_path = os.path.join(self.out_dir, LEDGER_NAME)
        self.progress_path = os.path.join(self.out_dir, "progress.json")
        self.stats_path = os.path.join(self.out_dir, "gen_stats.json")

        self.config = _config_of(self.dataset_name, self.target_pairs, self.seed,
                                 self.per_src, self.rounds_max, self.schema,
                                 self.pool, self.manifest)
        self.config_hash = hashlib.sha1(_canon(self.config).encode("utf-8")).hexdigest()[:16]
        self.families_by_scene = _family_map(manifest)

        self.stats = self._empty_stats()
        self.written_keys: set = set()
        self.state_keys: Dict[str, str] = {}
        self.pair_diags: Dict[str, Dict[str, Any]] = {}
        self.arenas: set = set()
        self.cursor: Optional[Dict[str, Any]] = None
        self._fh = None
        self._lf = None

    # ---- stats -------------------------------------------------------------
    def _empty_stats(self) -> Dict[str, Any]:
        return {
            "config": dict(self.config),
            "config_hash": self.config_hash,
            "scenes_processed": 0,
            "pairs_written": 0,
            "duplicate_skipped": 0,
            "invalid_skipped": 0,
            "combo_mismatches": 0,
            "label_conflicts": 0,
            "holdout_scenes": 0,
            "skip": {},
            "families": {},
            "route_status": {},
            "combo_status": {},
            "modes": {},
            "phase_counts": {},
            "action_types": {},
            "maneuvers": {},
            "groups": 0,
            "gen_sec": 0.0,
            "dataset_mb": 0,
            "target_unique_pairs": self.target_pairs,
            "actual_unique_pairs": 0,
            "achieved_pct": 0.0,
            "recovered_pairs": 0,
            "stats_rebuilt": False,
        }

    @staticmethod
    def _bump(counter: Dict[str, int], key: Any, n: int = 1) -> None:
        k = str(key) if key is not None else "NONE"
        counter[k] = counter.get(k, 0) + n

    # ---- persistence -------------------------------------------------------
    def _atomic_json(self, path: str, payload: Dict[str, Any]) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass  # Windows: fsync каталога не всегда доступен

    def _save_progress(self) -> None:
        """Компактный снимок: курсор и счётчики. Ключи/diag лежат в журнале."""
        self._atomic_json(self.progress_path, {
            "config_hash": self.config_hash,
            "config": dict(self.config),
            "written_pairs": self.stats["pairs_written"],
            "cursor": self.cursor,
            "stats": dict(self.stats),
        })
        if self.on_progress is not None:
            self.on_progress(dict(self.stats))

    def _rebuild_stats(self, rows: List[Dict[str, Any]]) -> None:
        """Рассинхронизация progress: пересчитать распределения из датасета + журнала."""
        preserved = dict(self.stats)
        self.stats = self._empty_stats()
        self.stats["skip"] = dict(preserved.get("skip") or {})
        for s0, s1 in zip(rows[::2], rows[1::2]):
            key = pair_key([s0, s1])
            diag = self.pair_diags.get(key) or {}
            self._bump(self.stats["phase_counts"], (s0.get("meta") or {}).get("phase"))
            self._bump(self.stats["phase_counts"], (s1.get("meta") or {}).get("phase"))
            arena = str((s0.get("meta") or {}).get("arena", ""))
            self.arenas.add(arena)
            self._bump(self.stats["families"], self.families_by_scene.get(arena, "unknown"))
            status = diag.get("route_status") or (s0.get("combo_label") or {}).get(
                "route_status", "NO_COMBO_LABEL")
            self._bump(self.stats["route_status"], status)
            self._bump(self.stats["combo_status"], diag.get("combo_status"))
            self._bump(self.stats["modes"], diag.get("mode"))
            self._bump(self.stats["maneuvers"], diag.get("maneuver"))
            for action in diag.get("action_types") or []:
                self._bump(self.stats["action_types"], action)
        self.stats["pairs_written"] = len(rows) // 2
        self.stats["groups"] = len(self.arenas)
        self.stats["stats_rebuilt"] = True

    def _load_state(self) -> None:
        kept, keys, state_keys, offset, offsets = recover_dataset(
            self.dataset_path, return_offsets=True)
        ledger_exists = os.path.exists(self.ledger_path)
        records, ledger_ends, _ = _read_ledger(self.ledger_path)

        # Миграция прогонов, начатых до введения append-only журнала: старый
        # progress.json хранил written_keys внутри себя. Восстанавливаем журнал
        # из датасета, чтобы возобновление работало с прогонами любой версии.
        if not ledger_exists and os.path.exists(self.progress_path):
            with open(self.progress_path, encoding="utf-8") as f:
                legacy = json.load(f)
            legacy_keys = list(legacy.get("written_keys") or [])
            if len(legacy_keys) == kept:
                records = [{"key": k, "state_key": state_keys[i], "diag": {},
                            "scene": -1, "index": i}
                           for i, k in enumerate(legacy_keys)]
                with open(self.ledger_path, "w", encoding="utf-8") as f:
                    for rec in records:
                        f.write(json.dumps(rec, ensure_ascii=False,
                                           separators=(",", ":")) + "\n")
                    f.flush()
                    os.fsync(f.fileno())

        self.stats["recovered_pairs"] = kept

        # Сверка двух журналов: источник истины — пересечение датасета и журнала.
        if len(records) > len(keys):
            records = records[:len(keys)]
            _truncate(self.ledger_path, ledger_ends[len(records) - 1] if records else 0)
        elif len(records) < len(keys):
            cut = offsets[len(records) - 1] if records else 0
            if cut != offset:
                _truncate(self.dataset_path, cut)
            keys = keys[:len(records)]
            state_keys = state_keys[:len(records)]
            kept = len(records)

        self.written_keys = set(keys)
        self.state_keys = dict(zip(state_keys, keys))
        self.pair_diags = {r["key"]: dict(r.get("diag") or {}) for r in records}
        self.arenas = set()

        consistent = True
        if os.path.exists(self.progress_path):
            with open(self.progress_path, encoding="utf-8") as f:
                progress = json.load(f)
            if progress.get("config_hash") != self.config_hash:
                raise ConfigMismatchError(
                    "противоположная конфигурация прогона: %s != %s" %
                    (progress.get("config_hash"), self.config_hash))
            if int(progress.get("written_pairs", -1)) != kept:
                consistent = False
            else:
                self.stats = dict(progress.get("stats") or self.stats)
                self.cursor = progress.get("cursor")
                self.arenas = set((self.stats.get("arena_list") or []))
        else:
            consistent = kept == 0

        if not consistent:
            if kept:
                with open(self.dataset_path, "rb") as f:
                    blob = f.read(offsets[kept - 1])
                rows = [json.loads(line.decode("utf-8"))
                        for line in blob.splitlines() if line.strip()]
                self._rebuild_stats(rows)
            self.cursor = None  # переиграем сцены с начала; дедуп не даст повторов
            self._save_progress()

    # ---- write -------------------------------------------------------------
    def _write_pair(self, pair: Sequence[Dict[str, Any]], diag: Dict[str, Any]) -> bool:
        if not _valid_pair_rows(pair):
            self.stats["combo_mismatches"] += 1
            return False
        key = pair_key(pair)
        skey = pair_state_key(pair)
        if key in self.written_keys:
            self.stats["duplicate_skipped"] += 1
            return False
        if skey in self.state_keys and self.state_keys[skey] != key:
            self.stats["label_conflicts"] += 1
            raise LabelConflictError(
                "конфликт меток для состояния %s: %s != %s" %
                (skey, self.state_keys[skey], key))

        blob = _line(pair[0]) + _line(pair[1])
        self._fh.write(blob)          # обе строки — один write
        self._fh.flush()
        os.fsync(self._fh.fileno())   # зафиксировали пару целиком

        rec = {"key": key, "state_key": skey, "diag": dict(diag),
               "scene": int((self.cursor or {}).get("scene_index", -1)),
               "index": int(self.stats["pairs_written"])}
        self._lf.write((json.dumps(rec, ensure_ascii=False,
                                  separators=(",", ":")) + "\n").encode("utf-8"))
        self._lf.flush()
        os.fsync(self._lf.fileno())   # журнал догнал датасет

        self.written_keys.add(key)
        self.state_keys[skey] = key
        self.pair_diags[key] = dict(diag)
        self.stats["pairs_written"] += 1

        arena = str((pair[0].get("meta") or {}).get("arena", ""))
        self.arenas.add(arena)
        self._bump(self.stats["families"], self.families_by_scene.get(arena, "unknown"))
        self._bump(self.stats["phase_counts"], (pair[0].get("meta") or {}).get("phase"))
        self._bump(self.stats["phase_counts"], (pair[1].get("meta") or {}).get("phase"))
        self._bump(self.stats["route_status"], diag.get("route_status"))
        self._bump(self.stats["combo_status"], diag.get("combo_status"))
        self._bump(self.stats["modes"], diag.get("mode"))
        self._bump(self.stats["maneuvers"], diag.get("maneuver"))
        for action in diag.get("action_types") or []:
            self._bump(self.stats["action_types"], action)
        self._save_progress()
        return True

    # ---- main --------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        os.makedirs(self.out_dir, exist_ok=True)
        self._load_state()

        # pool_digest и holdout — до начала обхода
        _keys, computed = gen_s6_v44a.compute_geometry_keys_from_manifest(self.manifest)
        expected = str(self.manifest.get("pool_digest", ""))
        if computed != expected:
            raise RuntimeError("pool_digest mismatch: %s != %s" % (computed[:16], expected[:16]))
        for name, _payload in self.pool:
            if dataset.is_independent(name):
                self.stats["holdout_scenes"] += 1
                raise RuntimeError("holdout scene in training pool: %s" % name)

        rng = random.Random(self.seed)
        start_scene = 0
        if self.cursor and self.cursor.get("rng_state") is not None:
            rng.setstate(_rng_from_json(self.cursor["rng_state"]))
            start_scene = int(self.cursor.get("scene_index", 0))

        teacher = dataset.get_teacher(dataset.DEFAULT_TEACHER, rounds=1, time_limit_sec=1.0)
        sampler = dataset.SAMPLERS[self.schema]

        self._fh = open(self.dataset_path, "ab")
        self._lf = open(self.ledger_path, "ab")
        try:
            with dataset.pinned(rounds=1, time_limit_sec=1.0, shallow_k=None, top_k=None):
                for idx in range(start_scene, len(self.pool)):
                    if self.stats["pairs_written"] >= self.target_pairs:
                        break
                    name, payload = self.pool[idx]

                    # Курсор на НАЧАЛО сцены: при обрыве сцена переиграется с тем же RNG,
                    # уже записанные пары будут пропущены по ключу.
                    self.cursor = {"scene_index": idx,
                                   "rng_state": _rng_to_json(rng.getstate())}

                    scene_seed = self.seed ^ zlib.crc32(str(name).encode("utf-8"))
                    for state_payload, meta in dataset.variants(
                            payload, rng, count=self.per_src, rounds_max=self.rounds_max):
                        if self.stats["pairs_written"] >= self.target_pairs:
                            break
                        order = Simulation.of(
                            BattleContext.from_payload(state_payload),
                            env_seed=scene_seed).initiative_order
                        diag: Dict[str, Any] = {}
                        result = sampler(name, state_payload, teacher, meta, order,
                                         build_route=self.build_route, diag=diag)
                        if not isinstance(result, list):
                            sample, reason = result
                            if sample is None:
                                self._bump(self.stats["skip"], reason)
                            continue
                        rows = []
                        for sample, reason in result:
                            if sample is None:
                                self._bump(self.stats["skip"], reason)
                                continue
                            rows.append(sample)
                        if not rows:
                            continue
                        if len(rows) != 2:
                            self.stats["invalid_skipped"] += 1
                            continue
                        self._write_pair(rows, diag)

                    self.stats["scenes_processed"] = max(
                        int(self.stats["scenes_processed"]), idx + 1)
                    self.cursor = {"scene_index": idx + 1,
                                   "rng_state": _rng_to_json(rng.getstate())}
                    self._save_progress()
        finally:
            for fh in (self._fh, self._lf):
                if fh is not None:
                    fh.flush()
                    os.fsync(fh.fileno())
                    fh.close()
            self._fh = None
            self._lf = None

        gen_sec = time.time() - t0
        self.stats["gen_sec"] = round(gen_sec, 1)
        self.stats["groups"] = len(self.arenas)
        self.stats["actual_unique_pairs"] = self.stats["pairs_written"]
        self.stats["achieved_pct"] = round(
            self.stats["pairs_written"] / max(self.target_pairs, 1) * 100.0, 1)
        self.stats["dataset_mb"] = os.path.getsize(self.dataset_path) // 1024 // 1024
        self.stats["arena_list"] = sorted(self.arenas)
        self._save_progress()

        report = {
            "samples": self.stats["pairs_written"] * 2,
            "pairs": self.stats["pairs_written"],
            "groups": self.stats["groups"],
            "gen_sec": self.stats["gen_sec"],
            "dataset_mb": self.stats["dataset_mb"],
            "skip_stats": self.stats["skip"],
            "target_unique_pairs": self.target_pairs,
            "actual_unique_pairs": self.stats["pairs_written"],
            "achieved_pct": self.stats["achieved_pct"],
            "dataset_path": self.dataset_path,
            "scenes_processed": self.stats["scenes_processed"],
            "duplicate_skipped": self.stats["duplicate_skipped"],
            "combo_mismatches": self.stats["combo_mismatches"],
            "label_conflicts": self.stats["label_conflicts"],
            "holdout_scenes": self.stats["holdout_scenes"],
            "families": self.stats["families"],
            "route_status": self.stats["route_status"],
            "combo_status": self.stats["combo_status"],
            "phases": self.stats["phase_counts"],
            "action_types": self.stats["action_types"],
            "maneuvers": self.stats["maneuvers"],
            "config": self.stats["config"],
            "config_hash": self.config_hash,
            "recovered_pairs": self.stats["recovered_pairs"],
            "stats_rebuilt": self.stats["stats_rebuilt"],
        }
        self._atomic_json(self.stats_path, report)
        return self.stats
