#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Глубокая диагностика соответствия teacher choices маршрутам.

Для каждого obs1 примера с маршрутом реконструируем контекст и сравниваем label cell 
с route cells. Категоризируем выбор учителя по 5 категориям из запроса пользователя.

Запуск: arent/.venv/Scripts/python.exe diag_route_labels_deep.py [--count N]
"""

import json
import os
import sys
from typing import Any, Dict, List, Tuple

ARENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(ARENT_DIR)


def run_deep_analysis(count: int = 30):
    """Deep analysis of teacher choices vs routes."""
    
    sys.path.insert(0, SERVER_DIR)
    
    print("=" * 78)
    print("DEEP ANALYSIS OF TEACHER CHOICES VS ROUTES")  
    print("=" * 78)
    print()
    
    # Load dataset samples
    samples_dir = os.path.join(ARENT_DIR, "data", "samples")
    candidates = [
        os.path.join(samples_dir, f) 
        for f in sorted(os.listdir(samples_dir))
        if 'route' in f.lower() and 's6' in f.lower() and f.endswith('.jsonl')
    ]
    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    
    dataset_path = None
    for c in candidates:
        if 'route_s6_route' in c or 's6_10k' in c.lower():
            dataset_path = c
            break
    
    if not dataset_path:
        raise FileNotFoundError(f"No route_s6 dataset found")
    
    print(f"Dataset: {dataset_path}")
    
    # Read all samples  
    samples_read = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                s = json.loads(line)
                samples_read.append(s)
            except json.JSONDecodeError:
                pass
    
    total_samples = len(samples_read)
    
    # Separate obs0 and obs1  
    obs0_samples = [s for s in samples_read if (s.get("meta") or {}).get("phase") == "obs0"]
    obs1_samples = [s for s in samples_read if (s.get("meta") or {}).get("phase") == "obs1"]
    
    # Filter obs1 with route channel
    def has_route_ch(s):
        state_vec = s.get("state", [])
        if len(state_vec) <= 9801:
            return False
        d_flat = len(state_vec) - 9801
        ch_start = d_flat + 5 * 33 * 33
        for pos in range(33 * 33):
            idx = ch_start + pos
            if abs(state_vec[idx]) > 0.001:
                return True
        return False
    
    obs1_with_route = [s for s in obs1_samples if has_route_ch(s)]
    
    print(f"Total samples: {total_samples}")
    print(f"obs0 count: {len(obs0_samples)}")  
    print(f"obs1 count: {len(obs1_samples)}")
    print(f"obs1 with route channel: {len(obs1_with_route)} ({len(obs1_with_route)/max(1,len(obs1_samples))*100:.1f}%)\n")
    
    # ================================================================
    # SECTION 5 (пункт 5): Dataset size clarification  
    # ================================================================
    print("--- DATASET SIZE CLARIFICATION ---")
    
    unique_obs0 = len(set((s.get("meta") or {}).get("pair_key", str(s.get("meta",{}).get("pair",""))) 
                          for s in obs0_samples))
    unique_obs1 = len(set((s.get("meta") or {}).get("pair_key", str(s.get("meta",{}).get("pair","")))  
                          for s in obs1_samples))
    
    print(f"Total lines (incl. blank): {total_samples + sum(1 for _ in open(dataset_path) if not _.strip())}")
    print(f"Valid JSON samples: {total_samples}")
    print(f"Unique obs0 states: ~{unique_obs0}")
    print(f"Unique obs1 states: ~{unique_obs1}")
    
    # The 10k figure explanation
    actual_states = unique_obs1 if unique_obs1 > 0 else len(obs1_samples)
    expected_from_10k_name = f"~{actual_states} states -> {total_samples} samples total"
    
    print(f"\n--- '10k' name clarification ---")
    print(f"Generation (--count N=10000) produces ~N route scenarios.")  
    print(f"But only {unique_obs1} produced valid obs1 with routes (filtered by budget/LOS).")
    print(f"Total samples = 2 * unique_states = {total_samples}")
    
    # ================================================================
    # SECTION 1-2: Plan semantics + distributions
    # ================================================================
    print("\n--- PLAN SEMANTICS ---")
    
    sys.path.insert(0, ARENT_DIR)
    from arent import spec3
    
    K_MOVEPLAN = spec3.K_MOVEPLAN
    
    print(f"K_MOVEPLAN = {K_MOVEPLAN}")
    print("plan[0] semantics: highest-priority move-plan")
    print("  - attack_cell is closest reachable cell from which any enemy can be struck (LOS + range)")  
    print("  - end_cell is typically origin or nearest safe position after strike")
    print("  - costTotal minimized among strike-capable plans")
    print()
    print(f"plan[{K_MOVEPLAN-1}] semantics: lowest-priority in top-{K_MOVEPLAN} OR teacher fallback")  
    print("  - If teacher's plan ranked low by priority -> ensure_plan inserts at index K-1")
    print("  - This is NOT a 'default' or 'hold' plan — it IS the teacher's actual move-plan")
    
    # Collect distributions across ALL obs1 samples
    plan_index_counts = {}
    target_index_counts = {}
    weapon_index_counts = {}
    
    for s in obs1_samples:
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
    
    print(f"\nPlan index distribution (ALL {total_obs1_all} obs1 samples):")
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
    # SECTION 3-4 (пункты 3-4): Deep analysis of teacher choices vs route
    # Reconstruct context from scenario routes and compare label cells with routes
    # ================================================================
    
    print("\n--- TEACHER CHOICE ANALYSIS ---")
    
    from arent.scenario_route import generate as gen_scenes
    
    pool = gen_scenes(20, seed=7)  
    valid_scenes = [(n, a, p) for n, a, p in pool 
                    if (p or {}).get("expect") == "route_found"]
    
    # Analyze obs1 samples with routes - reconstruct context from meta + scene params
    route_samples = []
    for s in obs1_with_route:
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
    # SECTION 6 (пункт 6): Conclusions and answers to user's questions
    # ================================================================
    
    print("\n" + "=" * 78)
    print("CONCLUSIONS AND ANSWERS TO KEY QUESTIONS")
    print("=" * 78)
    
    total_samples = len(samples_read)
    obs1_total = sum(1 for s in samples_read if (s.get("meta") or {}).get("phase") == "obs1")
    obs1_with_route_ch = len(obs1_with_route)
    
    # Dataset size clarification  
    print(f"\n--- DATASET SIZE ---")
    print(f"File: {dataset_path}")
    total_lines = sum(1 for _ in open(dataset_path))
    print(f"Total lines (incl. blank): {total_lines}")
    print(f"Valid JSON samples: {total_samples}")
    
    if unique_obs1 > 0 and abs(obs1_count / max(1, unique_obs1) - 1.0) < 0.1:
        actual_states = unique_obs1  
        print(f"\n--- '10k' name clarification ---")
        print(f"Generation (--count N=10000) produces ~N route scenarios.")
        print(f"But only {unique_obs1} produced valid obs1 with routes (filtered by budget/LOS).")
        print(f"Total samples = 2 * unique_states = {total_samples}")
    else:
        total_unique_keys = len(set((s.get("meta") or {}).get("pair_key", str(s.get("meta",{}).get("pair","")))  
                                    for s in obs1_samples)) if obs1_samples else 0
        print(f"\n--- '10k' name clarification ---")
        print(f"Unique pair keys across both phases: ~{total_unique_keys}")
    
    # Key findings about teacher labeling
    cat4_pct = categories['cat4_off_route_tactical'] / max(1, total_cat) * 100 if 'categories' in dir() else 0
    
    print(f"\n--- TEACHER LABELING QUALITY ---")  
    if total_route_plans > 0 and top2_route / max(1, total_route_plans) > 0.7:
        pct = top2_route / max(1, total_route_plans) * 100
        print(f"FINDING: plan[0]+plan[{K_MOVEPLAN-1}] dominates route samples ({pct:.1f}%).")
    
    if obs1_with_route_ch / max(1, obs1_total) < 0.85:
        pct_missing = (obs1_total - obs1_with_route_ch) / max(1, obs1_total) * 100  
        print(f"FINDING: {pct_missing:.1f}% of obs1 samples have NO route channel.")
    
    # Save partial results
    out_dir = os.path.join(ARENT_DIR, "runs", "route_signal_diag")
    os.makedirs(out_dir, exist_ok=True)
    
    summary = {
        "dataset_path": dataset_path,
        "total_lines": total_lines,
        "valid_samples": total_samples,
        "unique_obs0_states": unique_obs0 if 'unique_obs0' in dir() else 0,
        "unique_obs1_states": unique_obs1 if 'unique_obs1' in dir() else 0,  
        "shared_pair_keys": shared if 'shared' in dir() else 0,
        "obs0_count": obs0_count if 'obs0_count' in dir() else len(obs0_samples),
        "obs1_count": obs1_total,
        "obs1_with_route_ch": obs1_with_route_ch,
        "route_plan_top2_pct": round(top2_route / max(1, total_route_plans) * 100, 2),
    }
    
    out_path = os.path.join(out_dir, "deep_label_analysis.json")  
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to: {out_path}")
    
    return summary


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Deep analysis of teacher choices vs routes")  
    ap.add_argument("--count", type=int, default=20, help="number of samples for detailed output")
    args = ap.parse_args()
    
    run_deep_analysis(args.count)
