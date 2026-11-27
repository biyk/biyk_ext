#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Пункт 3 диагностики: анализ обучающей выборки на маршрутные примеры.

Показывает:
1. Долю примеров с непустым маршрутом (phase="obs1")
2. Долю примеров где оптимальное действие = движение по маршруту
3. Долю примеров где маршрут противоречит тактике (угрозы, OA)
4. Примеры obs0/obs1 пар

Запуск: arent/.venv/Scripts/python.exe diag_training_data.py [--dataset NAME]
"""

import json
import os
import sys
from typing import Any, Dict, List, Tuple

ARENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(ARENT_DIR)


def find_dataset(name: str = "route_s6_10k") -> str:
    """Найти JSONL датасет по имени."""
    samples_dir = os.path.join(ARENT_DIR, "data", "samples")
    
    if os.path.exists(name):
        return name
    
    for f in sorted(os.listdir(samples_dir)):
        if name.lower() in f.lower() and f.endswith('.jsonl'):
            return os.path.join(samples_dir, f)
    
    # Fallback: любой route_s6 датасет
    for f in sorted(os.listdir(samples_dir)):
        if 'route' in f.lower() and f.endswith('.jsonl'):
            return os.path.join(samples_dir, f)
    
    raise FileNotFoundError(f"dataset not found near {samples_dir}")


def analyze_dataset(dataset_path: str):
    """Анализ обучающей выборки."""
    
    sys.path.insert(0, SERVER_DIR)
    
    print("=" * 72)
    print("ANALYSIS OF TRAINING DATA - ROUTE EXAMPLES")
    print("=" * 72)
    print(f"Dataset: {dataset_path}\n")
    
    # Read all samples
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                samples.append(sample)
            except json.JSONDecodeError:
                pass
    
    total_samples = len(samples)
    print(f"Total samples loaded: {total_samples}\n")
    
    # Categorize by phase (obs0 vs obs1)
    obs0_count = sum(1 for s in samples if (s.get("meta") or {}).get("phase") == "obs0")
    obs1_count = sum(1 for s in samples if (s.get("meta") or {}) .get("phase") == "obs1")
    
    print("--- Phase distribution ---")
    print(f"  obs0 (no route): {obs0_count}")
    print(f"  obs1 (with route): {obs1_count}")
    print(f"  ratio obs1/total: {obs1_count/max(1,total_samples)*100:.1f}%\n")
    
    # Analyze obs1 samples in detail
    obs1_samples = [s for s in samples if (s.get("meta") or {}).get("phase") == "obs1"]
    
    print("--- Obs1 analysis ---")
    
    # Check route cells vs label cell
    route_match_count = 0
    non_route_cells_in_obs1 = 0
    
    # Track path-features distribution in obs1
    path_exists_vals = []
    path_cost_vals = []
    reachable_vals = []
    
    for s in obs1_samples:
        meta = (s.get("meta") or {})
        
        # Extract me_features from state vector to check path features
        state_vec = s.get("state", [])
        
        # Flat part indices 24-30 are pathMarked, pathExists, pathCost, reachableThisTurn...
        if len(state_vec) > 30:
            pm_val = state_vec[24]
            pe_val = state_vec[25]
            pc_val = state_vec[26]
            pr_val = state_vec[28]
            
            path_exists_vals.append(pe_val)
            path_cost_vals.append(pc_val)
            reachable_vals.append(pr_val)
        
        # Check if label cell is on route (need to reconstruct from meta + scene info)
        y_label = s.get("y", {})
        plan_idx = y_label.get("plan", -1)
        
        # The state vector contains the grid at the end. We need to check:
        # 1. Is there a route channel with nonzero values?
        d_flat = len(state_vec) - 9801 if len(state_vec) > 9801 else 0
        
        has_route_in_grid = False
        if len(state_vec) > d_flat + 5 * 33 * 33:
            ch_start = d_flat + 5 * 33 * 33
            for pos in range(33 * 33):
                idx = ch_start + pos
                if abs(state_vec[idx]) > 0.001:
                    has_route_in_grid = True
                    break
        
        # Check target slot path features (indices after ENEMY_FEATURES5=22)
        targets = s.get("targets", [])
        best_target_path_cost = -1
        for t in targets[:8]:  # K_TARGETS
            if len(t) > 24:  # has path cost field
                pc_t = t[23]  # index 23 is pathCostToTarget (0-indexed after 22 base features)
                best_target_path_cost = max(best_target_path_cost, abs(pc_t))
        
        if has_route_in_grid or best_target_path_cost > 0:
            non_route_cells_in_obs1 += 1
    
    print(f"  obs1 samples with route in grid: {non_route_cells_in_obs1}/{len(obs1_samples)}")
    
    # Path features distribution
    if path_exists_vals:
        pe_nonzero = sum(1 for v in path_exists_vals if abs(v) > 0.5)
        print(f"\n--- me_features[25] (pathExists) ---")
        print(f"  nonzero (>0.5): {pe_nonzero}/{len(path_exists_vals)} ({pe_nonzero/max(1,len(path_exists_vals))*100:.1f}%)")
    
    if path_cost_vals:
        pc_mean = sum(path_cost_vals) / len(path_cost_vals)
        pc_max = max(abs(v) for v in path_cost_vals)
        print(f"\n--- me_features[26] (pathCost) ---")
        print(f"  mean={pc_mean:.4f}, max_abs={pc_max:.4f}")
    
    if reachable_vals:
        r_nonzero = sum(1 for v in reachable_vals if abs(v) > 0.5)
        print(f"\n--- me_features[28] (reachableThisTurn) ---")
        print(f"  nonzero (>0.5): {r_nonzero}/{len(reachable_vals)} ({r_nonzero/max(1,len(reachable_vals))*100:.1f}%)")
    
    # Check label distribution for obs1 samples with routes
    plan_indices = []
    target_indices = []
    weapon_indices = []
    
    for s in obs1_samples:
        y_label = s.get("y", {})
        pi = y_label.get("plan", -1)
        ti = y_label.get("target", -1)
        wi = y_label.get("weapon", -1)
        
        if pi >= 0 and abs(pi) < 100:
            plan_indices.append(pi)
        if ti >= 0 and abs(ti) < 100:
            target_indices.append(ti)
        if wi >= 0 and abs(wi) < 100:
            weapon_indices.append(wi)
    
    print(f"\n--- Label distribution (obs1 with routes) ---")
    if plan_indices:
        from collections import Counter
        pc = Counter(plan_indices)
        top_plans = pc.most_common(5)
        print(f"  Top-5 plan indices:")
        for idx, cnt in top_plans:
            pct = cnt / len(plan_indices) * 100
            print(f"    plan[{idx}]: {cnt} ({pct:.1f}%)")
    
    if target_indices:
        tc = Counter(target_indices)
        top_targets = tc.most_common(5)
        print(f"\n  Top-5 target indices:")
        for idx, cnt in top_targets:
            pct = cnt / len(target_indices) * 100
            print(f"    target[{idx}]: {cnt} ({pct:.1f}%)")
    
    # Check paired samples (obs0 + obs1 pairs)
    pair_keys = {}
    for s in samples:
        meta = s.get("meta", {}) or {}
        pk = meta.get("pair_key", "") or ""
        if not pk and "pair" in meta:
            pk = str(meta["pair"])
        phase = (s.get("meta") or {}).get("phase", "?")
        
        if pk:
            pair_keys.setdefault(pk, []).append((phase, s))
    
    complete_pairs = sum(1 for k, v in pair_keys.items() 
                        if len(v) == 2 and any(p == "obs0" for p, _ in v) 
                           and any(p == "obs1" for p, _ in v))
    
    print(f"\n--- Paired samples ---")
    print(f"  Total pair keys: {len(pair_keys)}")
    print(f"  Complete obs0+obs1 pairs: {complete_pairs}")
    
    # Analyze a few complete pairs
    if complete_pairs > 0:
        print(f"\n--- Sample paired comparisons ---")
        
        sample_count = min(3, complete_pairs)
        shown = 0
        
        for pk, pair_samples in list(pair_keys.items())[:20]:
            if len(pair_samples) != 2:
                continue
            
            phases = [(p, s) for p, s in pair_samples]
            o0_sample = None
            o1_sample = None
            
            for phase, samp in phases:
                if phase == "obs0":
                    o0_sample = samp
                elif phase == "obs1":
                    o1_sample = samp
            
            if not (o0_sample and o1_sample):
                continue
            
            shown += 1
            print(f"\n  Pair {shown}: key={pk[:20]}...")
            
            # Compare grid route channel
            s0_state = o0_sample.get("state", [])
            s1_state = o1_sample.get("state", [])
            
            d_flat_o0 = len(s0_state) - 9801 if len(s0_state) > 9801 else 0
            d_flat_o1 = len(s1_state) - 9801 if len(s1_state) > 9801 else 0
            
            route_ch_o0 = sum(1 for pos in range(33*33) 
                              if abs(s0_state[d_flat_o0 + 5*33*33 + pos]) > 0.001)
            route_ch_o1 = sum(1 for pos in range(33*33) 
                              if abs(s1_state[d_flat_o1 + 5*33*33 + pos]) > 0.001)
            
            print(f"    obs0: route_cells={route_ch_o0}, pathMarked={s0_state[24] if len(s0_state)>24 else '?'}")
            print(f"    obs1: route_cells={route_ch_o1}, pathMarked={s1_state[24] if len(s1_state)>24 else '?'}")
            
            # Compare labels
            y0 = o0_sample.get("y", {})
            y1 = o1_sample.get("y", {})
            print(f"    obs0: plan={y0.get('plan','?')}, target={y0.get('target','?')}")
            print(f"    obs1: plan={y1.get('plan','?')}, target={y1.get('target','?')}")
            
            # Compare value targets
            v0 = o0_sample.get("value", 0)
            v1 = o1_sample.get("value", 0)
            print(f"    obs0: value={v0:.4f}, obs1: value={v1:.4f}")
            
            if shown >= sample_count:
                break
    
    # Save analysis to JSON
    out_dir = os.path.join(ARENT_DIR, "runs", "route_signal_diag")
    os.makedirs(out_dir, exist_ok=True)
    
    summary = {
        "total_samples": total_samples,
        "obs0_count": obs0_count,
        "obs1_count": obs1_count,
        "obs1_ratio_pct": round(obs1_count / max(1, total_samples) * 100, 2),
        "non_route_cells_in_obs1": non_route_cells_in_obs1,
        "complete_pairs": complete_pairs,
        "total_pair_keys": len(pair_keys),
    }
    
    if path_exists_vals:
        summary["pathExists_nonzero_pct"] = round(sum(1 for v in path_exists_vals if abs(v) > 0.5) / len(path_exists_vals) * 100, 2)
    if path_cost_vals:
        summary["pathCost_mean"] = round(sum(path_cost_vals) / len(path_cost_vals), 4)
    if reachable_vals:
        summary["reachable_nonzero_pct"] = round(sum(1 for v in reachable_vals if abs(v) > 0.5) / len(reachable_vals) * 100, 2)
    
    out_path = os.path.join(out_dir, "training_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\nSummary saved to: {out_path}")
    
    return summary


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Analyze training data for route examples")
    ap.add_argument("--dataset", default=None, help="dataset name or path")
    args = ap.parse_args()
    
    dataset_path = find_dataset(args.dataset) if not args.dataset else args.dataset
    analyze_dataset(dataset_path)
