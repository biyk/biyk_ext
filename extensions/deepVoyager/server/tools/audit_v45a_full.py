# -*- coding: utf-8 -*-
"""Независимый аудит полной выборки s6_combo3d_v45a (10 000 пар / 20 000 samples).

Дополняет tools/verify_gen_stream.py проверками candidate features, teacher-pinned
obs1, action labels, NO_BUDGET/empty-mask, group split и SHA256 всех файлов.
Ничего не меняет в датасете; отчёт пишется в <out>/audit_report.json.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

SERVER = str(Path(__file__).resolve().parent.parent)
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from arent import dataset, gen_stream_v6, joint, spec6, splitting  # noqa: E402
from tools.verify_gen_stream import audit as verify_audit  # noqa: E402

T, A, M, R = 9, 9, len(spec6.MODES), 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mask_rank3(mask):
    return (isinstance(mask, list) and len(mask) == T
            and all(isinstance(row, list) and len(row) == A
                    and all(isinstance(cell, list) and len(cell) == M
                            and all(v in (0, 1) for v in cell) for cell in row)
                    for row in mask))


def _crf_shape(crf):
    return (isinstance(crf, list) and len(crf) == T
            and all(isinstance(row, list) and len(row) == A
                    and all(isinstance(cell, list) and len(cell) == M
                            and all(isinstance(vec, list) and len(vec) == R
                                    and all(isinstance(x, (int, float)) for x in vec)
                                    for vec in cell)
                            for cell in row)
                    for row in crf))


def _nonempty(mask):
    return any(cell for row in mask for cell in row)


def audit_full(out_dir, target_pairs=10000):
    out = Path(out_dir)
    problems = []
    report = {"out": str(out), "target_pairs": target_pairs}

    # 1. Базовый аудит (парность, уникальность, схема, holdout, согласованность файлов).
    base = verify_audit(str(out))
    report["verify"] = base
    problems.extend(base["problems"])
    if base["pairs"] != target_pairs:
        problems.append("pairs=%d != %d" % (base["pairs"], target_pairs))
    if base["jsonl_lines"] != target_pairs * 2:
        problems.append("samples=%d != %d" % (base["jsonl_lines"], target_pairs * 2))
    if base["unique_pairs"] != target_pairs:
        problems.append("unique_pairs=%d != %d" % (base["unique_pairs"], target_pairs))

    # 2. Preflight / неизменяемость кода и параметров.
    cfg_path = out / "run_config.json"
    if cfg_path.exists():
        run_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        report["run_config"] = {k: run_cfg.get(k) for k in (
            "dataset_name", "generator_version", "combo_rank", "seed",
            "per_src", "rounds_max", "schema", "build_route", "target_unique_pairs")}
        if run_cfg.get("generator_version") != gen_stream_v6.GENERATOR_VERSION:
            problems.append("generator_version в run_config !== текущему коду")
        if int(run_cfg.get("combo_rank", 0)) != spec6.COMBO_RANK:
            problems.append("combo_rank != 3")
        changed = [rel for rel, digest in (run_cfg.get("source_sha256") or {}).items()
                   if sha256(os.path.join(SERVER, rel)) != digest]
        if changed:
            problems.append("source hash изменился во время генерации: %s" % changed)
        manifest_path = run_cfg.get("manifest_path")
        if manifest_path and os.path.exists(manifest_path):
            if sha256(manifest_path) != run_cfg.get("manifest_sha256"):
                problems.append("manifest sha256 изменился после preflight")
    else:
        problems.append("нет run_config.json")

    rows = [json.loads(line) for line in (out / "dataset.jsonl").read_bytes().splitlines()
            if line.strip()]
    pairs = [rows[i:i + 2] for i in range(0, len(rows) - 1, 2)]

    # 3. 3D-маска, mode labels, candidate features, teacher pin, action labels.
    counts = Counter()
    mask3d_ok = crf_ok = label_ok = pin_ok = action_ok = 0
    empty_mask = no_budget = 0
    examples = []
    for idx, (s0, s1) in enumerate(pairs):
        m0, m1 = s0.get("combo_mask"), s1.get("combo_mask")
        if _mask_rank3(m0) and _mask_rank3(m1) and m0 == m1:
            mask3d_ok += 1
        else:
            counts["bad_mask"] += 1
            continue

        if not _nonempty(m0):
            empty_mask += 1
        if "candidate_route_feat" in s1:
            counts["crf_in_obs1"] += 1
        crf = s0.get("candidate_route_feat")
        if _crf_shape(crf):
            crf_ok += 1
        else:
            counts["bad_crf_shape"] += 1

        lab = s0.get("combo_label")
        if lab != s1.get("combo_label"):
            counts["combo_label_mismatch"] += 1
            continue
        if lab is not None:
            ti, ai, mi = int(lab["target"]), int(lab["weapon"]), int(lab["mode_index"])
            ok = (0 <= ti < T and 0 <= ai < A and 0 <= mi < M
                  and lab["mode"] == spec6.MODES[mi] and m0[ti][ai][mi] == 1)
            if ok:
                label_ok += 1
            else:
                counts["bad_label"] += 1
            if lab.get("route_status") == "no_budget":
                no_budget += 1
            # Teacher-pinned obs1: те же path_exists/reachable, что у выбранной Candidate3D.
            # path_cost нормируется на скорость актёра, поэтому сравниваем только
            # наличие/достижимость и нулевой/ненулевой характер стоимости.
            if ok and crf and _crf_shape(crf):
                fp = crf[ti][ai][mi]
                obs1_tp = s1["targets"][ti][22:25]
                if (abs(fp[0] - obs1_tp[0]) < 1e-6
                        and abs(fp[2] - obs1_tp[2]) < 1e-6
                        and (fp[1] > 0) == (obs1_tp[1] > 0)):
                    pin_ok += 1
                else:
                    counts["pin_mismatch"] += 1
                    if len(examples) < 3:
                        examples.append({"pair": idx, "cand": fp[:3], "obs1": obs1_tp})

        # Action labels:joint-канон obs1 обязан проходить ensure_jointly_legal_v5.
        try:
            joint.ensure_jointly_legal_v5(s1, 6)
            action_ok += 1
        except Exception as exc:
            counts["bad_action_label"] += 1
            if len(examples) < 3:
                examples.append({"pair": idx, "error": str(exc)[:120]})

    if mask3d_ok != len(pairs):
        problems.append("3D combo mask: %d/%d" % (mask3d_ok, len(pairs)))
    if crf_ok != len(pairs):
        problems.append("candidate_route_feat shape: %d/%d" % (crf_ok, len(pairs)))
    if label_ok != sum(1 for p in pairs if p[0].get("combo_label")):
        problems.append("mode label: %d valid" % label_ok)
    if pin_ok != sum(1 for p in pairs if p[0].get("combo_label")):
        problems.append("teacher pin: %d/%d" % (
            pin_ok, sum(1 for p in pairs if p[0].get("combo_label"))))
    if action_ok != len(pairs):
        problems.append("action label: %d/%d" % (action_ok, len(pairs)))
    if counts.get("crf_in_obs1"):
        problems.append("candidate_route_feat в obs1: %d" % counts["crf_in_obs1"])
    report["contract"] = {
        "pairs": len(pairs), "mask3d": mask3d_ok, "crf_shape": crf_ok,
        "labeled_pairs": sum(1 for p in pairs if p[0].get("combo_label")),
        "mode_labels_ok": label_ok, "teacher_pin_ok": pin_ok,
        "action_labels_ok": action_ok, "empty_mask_pairs": empty_mask,
        "no_budget_pairs": no_budget, "issues": dict(counts), "examples": examples,
    }

    # 4. Grouped split + exact-state overlap (внутри split_grouped уже assert).
    try:
        _train, _val, split = splitting.split_grouped(rows, 0.85, 7, strict=True)
        report["split"] = {k: split[k] for k in (
            "method", "groups_total", "train_groups", "val_groups",
            "train_samples", "unlabeled_rows",
            "group_overlap", "exact_state_overlap", "warnings")}
        # _report в splitting.py пишет val_samples=0 — берём фактическое значение.
        report["split"]["val_samples"] = len(_val)
    except Exception as exc:
        problems.append("grouped split: %s" % str(exc)[:160])
        report["split"] = {"error": str(exc)[:200]}

    # 5. SHA256 всех итоговых файлов.
    final_files = [p.name for p in sorted(out.iterdir())
                   if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".log")]
    hashes = {name: sha256(out / name) for name in final_files if name != "audit_report.json"}
    report["sha256"] = hashes
    report["problems"] = problems
    report["verdict"] = "PASS" if not problems else "FAIL"

    audit_path = out / "audit_report.json"
    tmp = str(audit_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, audit_path)
    report["audit_report_sha256"] = sha256(audit_path)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-pairs", type=int, default=10000)
    args = ap.parse_args()
    result = audit_full(args.out, args.target_pairs)
    print(json.dumps({k: result[k] for k in (
        "verdict", "problems", "contract", "split", "sha256",
        "audit_report_sha256")}, ensure_ascii=False, indent=2, sort_keys=True))
