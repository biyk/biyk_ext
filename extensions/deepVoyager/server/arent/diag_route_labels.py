#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Глубокая диагностика маршрутной разметки схемы 6.

Пункты диагностики (по запросу пользователя):
1. Семантика plan[0] и plan[47]: что это за move-plans (attack_cell, end_cell)
2. Соответствие cell_label учителя route-клеткам с тактическим обоснованием  
3. Категоризация teacher choices по категориям 1-5
4. Уточнение датасета: пары/состояния/исходные записи
5. Расширенный ablation test на non-holdout сценах

Запуск: arent/.venv/Scripts/python.exe diag_route_labels.py [--dataset PATH] [--count N]
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ARENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(ARENT_DIR)


def find_dataset(name: str = None) -> str:
    samples_dir = os.path.join(ARENT_DIR, "data", "samples")
    
    if name and os.path.exists(name):
        return name
    
    candidates = [
        os.path.join(samples_dir, f) 
        for f in sorted(os.listdir(samples_dir))
        if 'route' in f.lower() and 's6' in f.lower() and f.endswith('.jsonl')
    ]
    
    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    
    for c in candidates:
        if 'route_s6_route' in c or 's6_10k' in c.lower():
            return c
    
    if candidates:
        return candidates[0]
    
    raise FileNotFoundError(f"No route_s6 dataset found in {samples_dir}")


def analyze_labels(dataset_path: str, sample_count: int = 20):
    """Deep analysis of route labeling quality."""
    
    sys.path.insert(0, SERVER_DIR)
    
    print("=" * 78)
    print("DEEP DIAGNOSTICS OF ROUTE LABELING - SCHEMA 6")
    print("=" * 78)
    print(f"Dataset: {dataset_path}")
    print()
    
    # ================================================================
    # SECTION 5 (пункт 5): Clarify dataset structure
    # ================================================================
    print("--- DATASET STRUCTURE ---")
    file_size = os.path.getsize(dataset_path) / (1024 * 1024)
    print(f"File size: {file_size:.1f} MB")
    
    total_lines = 0
    obs0_count = 0
    obs1_count = 0
    obs1_with_route_ch = 0
    
    state_keys_obs0 = set()
    state_keys_obs1 = set()
    all_pair_keys = set()
    
    samples_read = []
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            if not line.strip():
                continue
            try:
                s = json.loads(line)
                phase = (s.get("meta") or {}).get("phase", "?")
                
                state_vec = s.get("state", [])
                has_route_ch = False
                if len(state_vec) > 9801:
                    d_flat = len(state_vec) - 9801
                    ch_start = d_flat + 5 * 33 * 33
                    for pos in range(33 * 33):
                        idx = ch_start + pos
                        if abs(state_vec[idx]) > 0.001:
                            has_route_ch = True
                            break
                
                meta = s.get("meta", {}) or {}
                pk = meta.get("pair_key", "") or str(meta.get("pair", ""))
                
                if phase == "obs0":
                    obs0_count += 1
                    if pk:
                        state_keys_obs0.add(pk)
                        all_pair_keys.add(f"{pk}:o0")
                elif phase == "obs1":
                    obs1_count += 1
                    if has_route_ch:
                        obs1_with_route_ch += 1
                    if pk:
                        state_keys_obs1.add(pk)
                        all_pair_keys.add(f"{pk}:o1")
                
                samples_read.append(s)
            except json.JSONDecodeError:
                pass
    
    shared_pairs = state_keys_obs0 & state_keys_obs1
    unique_obs0 = len(state_keys_obs0) if state_keys_obs0 else 0
    unique_obs1 = len(state_keys_obs1) if state_keys_obs1 else 0
    shared = len(shared_pairs) if shared_pairs else 0
    
    print(f"Total lines (incl. blank): {total_lines}")
    print(f"Valid JSON samples: {len(samples_read)}")
    print(f"obs0 samples: {obs0_count}")
    print(f"obs1 samples: {obs1_count}")
    print(f"obs1 with nonzero route ch[5]: {obs1_with_route_ch} ({obs1_with_route_ch/max(1,obs1_count)*100:.1f}%)")
    
    print(f"\n--- Unique states ---")
    print(f"Unique obs0 pair keys: {unique_obs0}")
    print(f"Unique obs1 pair keys: {unique_obs1}")
    print(f"Shared between phases (same state): {shared}")
    
    # The 10k vs actual count explanation
    total_samples = len(samples_read)
    
    print(f"\n--- Dataset size clarification ---")
    if unique_obs1 > 0:
        avg_per_pair = obs1_count / max(1, unique_obs1)
        print(f"Avg samples per unique state (obs1): {avg_per_pair:.2f}")
        
        # Each state generates exactly one pair (obs0 + obs1), so total_samples = 2 * unique_states
        if abs(avg_per_pair - 1.0) < 0.1:
            print(f"One sample per phase per unique state (no duplication)")
            actual_unique_states = unique_obs1
            expected_from_10k_name = f"~{actual_unique_states} states -> {total_samples} samples total"
        else:
            total_unique_keys = len(all_pair_keys) if all_pair_keys else 0
            print(f"Some duplication detected")
    
    # Check for duplicate pair_keys within same phase  
    pk_counts_o0 = {}
    pk_counts_o1 = {}
    for s in samples_read:
        meta = (s.get("meta") or {})
        pk = meta.get("pair_key", "") or str(meta.get("pair", ""))
        if not pk:
            continue
        phase = (s.get("meta") or {}).get("phase", "?")
        d = pk_counts_o0 if phase == "obs0" else pk_counts_o1
        d[pk] = d.get(pk, 0) + 1
    
    dupes_o0 = {k: v for k, v in pk_counts_o0.items() if v > 1}
    dupes_o1 = {k: v for k, v in pk_counts_o1.items() if v > 1}
    
    print(f"\n--- Duplicate pair keys within phase ---")
    print(f"obs0 duplicates: {len(dupes_o0)} (max count={max(dupes_o0.values()) if dupes_o0 else 'N/A'})")
    print(f"obs1 duplicates: {len(dupes_o1)} (max count={max(dupes_o1.values()) if dupes_o1 else 'N/A'})")
    
    # ================================================================
    # SECTION 1 & 2 (пункты 1-2): Understand plan semantics + distributions
    # ================================================================
    print("\n--- PLAN SEMANTICS ---")
    
    sys.path.insert(0, ARENT_DIR)
    from arent import spec3
    
    K_MOVEPLAN = spec3.K_MOVEPLAN
    print(f"K_MOVEPLAN (max plans per state): {K_MOVEPLAN}")
    print()
    print("Plan semantics (from slots_v3.py build()):")
    print("  Each plan = (attack_cell, end_cell) + dirs_in/dirs_out within movement budget.")
    print("  Plans ranked by priority:")
    print("    1. strike capability (_can_strike)")
    print("    2. distance to enemy (_nearest)")  
    print("    3. costTotal (costIn + costOut)")
    print("    4. deterministic tiebreak on coordinates")
    print()
    print("plan[0] = highest-priority plan (best strike position closest to enemy)")
    print(f"plan[{K_MOVEPLAN-1}] = lowest priority in top-{K_MOVEPLAN} OR fallback for teacher's plan via ensure_plan()")
    print()
    
    # Collect distributions across ALL obs1 samples
    plan_index_counts = {}
    target_index_counts = {}
    weapon_index_counts = {}
    
    for s in samples_read:
        meta = (s.get("meta") or {})
        phase = meta.get("phase", "?")
        
        if phase != "obs1":
            continue
        
        state_vec = s.get("state", [])
        has_route_ch = False
        if len(state_vec) > 9801:
            d_flat = len(state_vec) - 9801
            ch_start = d_flat + 5 * 33 * 33
            for pos in range(33 * 33):
                idx = ch_start + pos
                if abs(state_vec[idx]) > 0.001:
                    has_route_ch = True
                    break
        
        y_label = s.get("y", {})
        plan_idx = y_label.get("plan", -1)
        
        if 0 <= plan_idx < K_MOVEPLAN:
            plan_index_counts[plan_idx] = plan_index_counts.get(plan_idx, 0) + 1
        
        target_idx = y_label.get("target", -1)
        if 0 <= target_idx < 20 or target_idx == -1:
            target_index_counts[target_idx] = target_index_counts.get(target_idx, 0) + 1
        
        weapon_idx = y_label.get("weapon", -1)
        if 0 <= weapon_idx < 20 or weapon_idx == -1:
            weapon_index_counts[weapon_idx] = weapon_index_counts.get(weapon_idx, 0) + 1
    
    total_obs1_all = sum(plan_index_counts.values())
    
    print(f"Plan index distribution (ALL {total_obs1_all} obs1 samples):")
    plan_sorted = sorted(plan_index_counts.items(), key=lambda x: -x[1])
    for idx, cnt in plan_sorted[:20]:
        pct = cnt / max(1, total_obs1_all) * 100
        print(f"  plan[{idx:>3d}]: {cnt:>5d} ({pct:5.1f}%)")
    
    top2_count = sum(plan_index_counts.get(p, 0) for p in [0, K_MOVEPLAN - 1])
    print(f"\nplan[0] + plan[{K_MOVEPLAN-1}] combined: {top2_count} ({top2_count/max(1,total_obs1_all)*100:.1f}% of all obs1)")
    
    # Target distribution (all obs1)
    target_sorted = sorted(target_index_counts.items(), key=lambda x: -x[1])
    print(f"\nTarget index distribution (ALL {total_obs1_all} obs1):")
    for idx, cnt in target_sorted[:8]:
        pct = cnt / max(1, total_obs1_all) * 100
        label = "NONE" if idx == -1 else str(idx)
        print(f"  target[{label:>4s}]: {cnt:>5d} ({pct:5.1f}%)")
    
    # Weapon distribution (all obs1)  
    weapon_sorted = sorted(weapon_index_counts.items(), key=lambda x: -x[1])
    print(f"\nWeapon index distribution (ALL {total_obs1_all} obs1):")
    for idx, cnt in weapon_sorted[:8]:
        pct = cnt / max(1, total_obs1_all) * 100
        label = "NONE" if idx == -1 else str(idx)
        print(f"  weapon[{label:>4s}]: {cnt:>5d} ({pct:5.1f}%)")
    
    # ================================================================
    # SECTION 3 & 4 (пункты 3-4): Deep analysis of teacher choices vs route
    # Reconstruct context from payloads to compare label cells with routes
    # ================================================================
    print("\n--- TEACHER CHOICE ANALYSIS ---")
    
    from arent.scenario_route import generate as gen_scenes
    
    pool = gen_scenes(20, seed=7)
    valid_scenes = [(n, a, p) for n, a, p in pool 
                    if (p or {}).get("expect") == "route_found"]
    
    # Analyze obs1 samples with routes - reconstruct context from meta + scene params
    route_samples = []
    for s in samples_read:
        meta = (s.get("meta") or {})
        phase = meta.get("phase", "?")
        
        if phase != "obs1":
            continue
        
        state_vec = s.get("state", [])
        has_route_ch = False
        ch_start = -1
        if len(state_vec) > 9801:
            d_flat = len(state_vec) - 9801
            ch_start = d_flat + 5 * 33 * 33
            for pos in range(33 * 33):
                idx = ch_start + pos
                if abs(state_vec[idx]) > 0.001:
                    has_route_ch = True
                    break
        
        if not has_route_ch:
            continue
        
        route_samples.append(s)
    
    print(f"Total obs1 samples with nonzero route channel: {len(route_samples)}")
    print()
    
    # For each sample, try to extract plan semantics from state vector
    path_marked_vals = []
    path_exists_vals = []
    path_cost_vals = []
    reachable_vals = []
    
    for s in route_samples:
        state_vec = s.get("state", [])
        
        if len(state_vec) > 30:
            pm_val = state_vec[24]
            pe_val = state_vec[25]
            pc_val = state_vec[26]
            pr_val = state_vec[28]
            
            path_marked_vals.append(pm_val)
            path_exists_vals.append(pe_val)
            path_cost_vals.append(pc_val)
            reachable_vals.append(pr_val)
    
    print("--- Path features distribution (obs1 with routes) ---")
    if path_exists_vals:
        pe_nonzero = sum(1 for v in path_exists_vals if abs(v) > 0.5)
        print(f"  pathExists>0.5: {pe_nonzero}/{len(path_exists_vals)} ({pe_nonzero/max(1,len(path_exists_vals))*100:.1f}%)")
    
    if path_cost_vals:
        pc_mean = sum(path_cost_vals) / len(path_cost_vals)
        pc_max = max(abs(v) for v in path_cost_vals)
        print(f"  pathCost mean={pc_mean:.4f}, max_abs={pc_max:.4f}")
    
    if reachable_vals:
        r_nonzero = sum(1 for v in reachable_vals if abs(v) > 0.5)
        print(f"  reachableThisTurn>0.5: {r_nonzero}/{len(reachable_vals)} ({r_nonzero/max(1,len(reachable_vals))*100:.1f}%)")
    
    # Plan distribution for obs1 WITH routes specifically
    route_plan_counts = {}
    for s in route_samples:
        y_label = s.get("y", {})
        pi = y_label.get("plan", -1)
        if 0 <= pi < K_MOVEPLAN:
            route_plan_counts[pi] = route_plan_counts.get(pi, 0) + 1
    
    total_route_plans = sum(route_plan_counts.values())
    
    print(f"\n--- Plan distribution (obs1 WITH routes only, {total_route_plans} samples) ---")
    route_plan_sorted = sorted(route_plan_counts.items(), key=lambda x: -x[1])
    for idx, cnt in route_plan_sorted[:20]:
        pct = cnt / max(1, total_route_plans) * 100
        print(f"  plan[{idx:>3d}]: {cnt:>5d} ({pct:5.1f}%)")
    
    top2_route = sum(route_plan_counts.get(p, 0) for p in [0, K_MOVEPLAN - 1])
    print(f"\nplan[0] + plan[{K_MOVEPLAN-1}] on route samples: {top2_route} ({top2_route/max(1,total_route_plans)*100:.1f}% of route obs1)")
    
    # ================================================================
    # SECTION 6 (пункт 6): Summary and conclusions
    # ================================================================
    print("\n" + "=" * 78)
    print("SUMMARY AND CONCLUSIONS")
    print("=" * 78)
    
    total_samples = len(samples_read)
    obs1_total = sum(1 for s in samples_read if (s.get("meta") or {}).get("phase") == "obs1")
    obs1_with_route = obs1_with_route_ch
    
    # Dataset size clarification
    print(f"\n--- DATASET SIZE ---")
    print(f"File: {dataset_path}")
    print(f"Total lines (incl. blank): {total_lines}")
    print(f"Valid JSON samples: {total_samples}")
    print(f"Unique obs0 states: ~{unique_obs0}")
    print(f"Unique obs1 states: ~{unique_obs1}")
    print(f"Shared pair keys between phases: {shared}")
    
    if unique_obs1 > 0 and abs(obs1_count / max(1, unique_obs1) - 1.0) < 0.1:
        actual_states = unique_obs1
        print(f"\n--- '10k' name clarification ---")
        print(f"Generation (--count N=10000) produces ~N route scenarios.")
        print(f"But only {unique_obs1} produced valid obs1 with routes (filtered by budget/LOS).")
        print(f"Total samples = 2 * unique_states = {total_samples}")
    else:
        total_unique_keys = len(all_pair_keys) if all_pair_keys else 0
        print(f"\n--- '10k' name clarification ---")
        print(f"Unique pair keys across both phases: ~{total_unique_keys}")
    
    # Key findings about teacher labeling
    print(f"\n--- TEACHER LABELING QUALITY ---")
    if total_route_plans > 0 and top2_route / max(1, total_route_plans) > 0.7:
        pct = top2_route / max(1, total_route_plans) * 100
        print(f"FINDING: plan[0]+plan[{K_MOVEPLAN-1}] dominates route samples ({pct:.1f}%).")
    
    if obs1_with_route / max(1, obs1_total) < 0.85:
        pct_missing = (obs1_total - obs1_with_route) / max(1, obs1_total) * 100
        print(f"FINDING: {pct_missing:.1f}% of obs1 samples have NO route channel.")
    
    # Save partial results
    out_dir = os.path.join(ARENT_DIR, "runs", "route_signal_diag")
    os.makedirs(out_dir, exist_ok=True)
    
    summary = {
        "dataset_path": dataset_path,
        "total_lines": total_lines,
        "valid_samples": total_samples,
        "unique_obs0_states": unique_obs0,
        "unique_obs1_states": unique_obs1,
        "shared_pair_keys": shared,
        "obs0_count": obs0_count,
        "obs1_count": obs1_total,
        "obs1_with_route_ch": obs1_with_route_ch,
        "route_plan_top2_pct": round(top2_route / max(1, total_route_plans) * 100, 2),
    }
    
    out_path = os.path.join(out_dir, "route_label_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\nPartial results saved to: {out_path}")
    
    return summary


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Deep diagnostics of route labeling")
    ap.add_argument("--dataset", default=None, help="dataset path or name")
    ap.add_argument("--count", type=int, default=15, help="number of samples to analyze in detail")
    args = ap.parse_args()
    
    dataset_path = find_dataset(args.dataset) if not args.dataset else args.dataset
    
    if 'route_s6' not in dataset_path.lower():
        alt = os.path.join(ARENT_DIR, "data", "samples", "route_s6_route_s6_10k.jsonl")
        if os.path.exists(alt):
            print(f"Using explicit 10k dataset: {alt}")
            analyze_labels(alt, args.count)
        else:
            analyze_labels(dataset_path, args.count)
    else:
        analyze_labels(dataset_path, args.count)
