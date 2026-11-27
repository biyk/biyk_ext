# tools/verify_gen_stream.py — аудит результата потоковой генерации schema 6.
#
# Проверяет Atomic pair layout, схему 6, уникальность пар, отсутствие конфликтов меток,
# holdout leakage и согласованность progress.json / gen_stats.json с датасетом.
# Ничего не изменяет в датасете (при наличии битого хвоста только сообщает о нём).
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

SERVER = str(Path(__file__).resolve().parent.parent)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import dataset
from arent.gen_stream_v6 import pair_key, pair_state_key, _valid_pair_rows

HOLDOUT_PREFIXES = ("ho_", "ho2_", "ho3_")


def audit(out_dir: str) -> dict:
    out = Path(out_dir)
    ds_path = out / "dataset.jsonl"
    raw = ds_path.read_bytes()
    lines = [line for line in raw.splitlines() if line.strip()]
    rows = [json.loads(line.decode("utf-8")) for line in lines]

    problems = []
    if len(rows) % 2:
        problems.append("нечётное число строк: последняя пара незавершена")
    pairs = [rows[i:i + 2] for i in range(0, len(rows) - 1, 2)]
    invalid_pairs = [i for i, p in enumerate(pairs) if not _valid_pair_rows(p)]
    if invalid_pairs:
        problems.append("невалидные пары: %s" % invalid_pairs[:5])

    keys = [pair_key(p) for p in pairs]
    skeys = [pair_state_key(p) for p in pairs]
    dup_pairs = len(keys) - len(set(keys))
    conflicts = len(skeys) - len(set(skeys))
    if dup_pairs:
        problems.append("дубликаты пар: %d" % dup_pairs)
    if conflicts:
        problems.append("конфликты меток: %d" % conflicts)

    schema_errors = []
    for idx, s in enumerate(rows):
        try:
            dataset.assert_compatible(s)
        except Exception as exc:
            schema_errors.append({"line": idx + 1, "error": str(exc)[:160]})
    if schema_errors:
        problems.append("schema/roundtrip: %d ошибок" % len(schema_errors))

    holdout = sorted({str((s.get("meta") or {}).get("arena", ""))
                      for s in rows
                      if str((s.get("meta") or {}).get("arena", "")).startswith(HOLDOUT_PREFIXES)})
    if holdout:
        problems.append("holdout leakage: %s" % holdout[:5])

    families = Counter()
    statuses = Counter()
    phases = Counter((s.get("meta") or {}).get("phase") for s in rows)
    for p in pairs:
        families[str((p[0].get("meta") or {}).get("arena", "unknown"))] += 1
        statuses[str((p[0].get("combo_label") or {}).get("route_status", "NO_COMBO_LABEL"))] += 1

    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    report = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))
    ledger_path = out / "pair_ledger.jsonl"
    if ledger_path.exists():
        ledger = [json.loads(line) for line in ledger_path.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        ledger_keys = [r.get("key") for r in ledger]
    else:  # совместимость с прогоном до введения append-only журнала
        ledger = []
        ledger_keys = list(progress.get("written_keys", []))

    consistent = (
        progress["written_pairs"] == len(pairs) == report["pairs"] == len(ledger_keys)
        and set(ledger_keys) == set(keys)
        and report.get("config_hash", progress["config_hash"]) == progress["config_hash"]
    )
    if not consistent:
        problems.append("progress.json / gen_stats.json не согласованы с датасетом")

    return {
        "dataset": str(ds_path),
        "bytes": len(raw),
        "jsonl_lines": len(rows),
        "pairs": len(pairs),
        "unique_pairs": len(set(keys)),
        "duplicate_pairs": dup_pairs,
        "label_conflicts": conflicts,
        "combo_mismatch_pairs": len(invalid_pairs),
        "schema_errors": schema_errors[:10],
        "phases": dict(phases),
        "families": dict(sorted(families.items())),
        "route_status_from_combo": dict(sorted(statuses.items())),
        "stats_route_status": report.get("route_status", {}),
        "stats_action_types": report.get("action_types", {}),
        "stats_families": report.get("families", {}),
        "stats_phases": report.get("phases", {}),
        "holdout_scenes": holdout,
        "ledger_records": len(ledger_keys),
        "progress_written_pairs": progress.get("written_pairs"),
        "stats_pairs": report.get("pairs"),
        "consistent": consistent,
        "config_hash": progress.get("config_hash"),
        "pool_digest": progress.get("config", {}).get("pool_digest"),
        "problems": problems,
        "verdict": "PASS" if not problems else "FAIL",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="каталог с dataset.jsonl/progress.json/gen_stats.json")
    args = ap.parse_args()
    print(json.dumps(audit(args.out), ensure_ascii=False, indent=2, sort_keys=True))
