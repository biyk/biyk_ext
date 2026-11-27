#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика route-сигнала схемы 6: контролируемое сравнение obs0 vs obs1.

Запуск: arent/.venv/Scripts/python.exe diag_route_signal.py [--checkpoint NAME] [--count N]
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ARENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(ARENT_DIR)


def load_checkpoint(name: str):
    runs_dir = os.path.join(ARENT_DIR, "runs")
    
    if os.path.exists(name):
        ckpt_path = name
    else:
        for candidate in [os.path.join(runs_dir, name, "model_best.json"),
                          os.path.join(runs_dir, name, "model.json")]:
            if os.path.exists(candidate):
                ckpt_path = candidate
                break
        else:
            raise FileNotFoundError(f"checkpoint not found: {name}")
    
    sys.path.insert(0, SERVER_DIR)
    from arent import backend
    return backend.load_policy(ckpt_path, kind="auto"), ckpt_path


def run_diagnostic(checkpoint: str = "route_s6_10k", count: int = 5):
    """Запуск полной диагностики."""
    
    sys.path.insert(0, SERVER_DIR)
    import torch
    
    print("=" * 72)
    print("DIAGNOSTICS OF ROUTE-SIGNAL SCHEMA 6")
    print("=" * 72)
    
    # Load model
    model, ckpt_path = load_checkpoint(checkpoint)
    schema = int(getattr(getattr(model, "cfg", None), "schema", 2))
    hidden = int(getattr(getattr(model, "cfg", None), "hidden", 96))
    head_size = int(getattr(getattr(model, "cfg", None), "head", 24))
    
    print(f"\nModel: {ckpt_path}")
    print(f"Schema={schema}, hidden={hidden}, head={head_size}\n")
    
    # Generate test scenes via scenario_route
    sys.path.insert(0, ARENT_DIR)
    from arent.scenario_route import generate as gen_scenes
    
    pool = gen_scenes(count * 3, seed=7)
    valid_scenes = [(n, a, p) for n, a, p in pool 
                    if (p or {}).get("expect") == "route_found"]
    
    print(f"Scenes with route_found from pool: {len(valid_scenes)}\n")
    
    all_results = []
    
    # Import once at top level of loop to avoid re-import overhead
    import random as rng_mod
    
    for i, (scene_name, arena_raw, params) in enumerate(valid_scenes[:count]):
        print("-" * 72)
        print(f"SCENE {i+1}/{min(count, len(valid_scenes))}: {scene_name}")
        fam = params.get("family", "?") if params else "?"
        expect_val = params.get("expect", "?") if params else "?"
        budget = params.get("budget", 30) if params else 30
        print(f"  family={fam}, expect={expect_val}, budget={budget}")
        
        # Build payload from scene via build_payload
        sys.path.insert(0, SERVER_DIR)
        from playground.arena import build_payload
        payload = build_payload(arena_raw, scene_name)
        
        if not payload:
            print(f"  SKIP: failed to build payload")
            continue
        
        src_id = payload.get("src", "")
        data = payload.get("data", {}) or {}
        
        # Build BattleContext from payload
        from planner.context import BattleContext
        ctx_obj = BattleContext.from_payload(payload)
        
        src_cell = list(ctx_obj.src_cell)
        print(f"  src={src_id}, cell=({src_cell[0]},{src_cell[1]}), "
              f"speed_steps={ctx_obj.speed_steps}")
        
        # Build observation via observe.py (without route marker)
        from arent.observe import observe as obs_fn
        
        # Obs without buildRoute flag
        obs_no_route = obs_fn(ctx_obj, resources={"H": {"action": 1.0}})
        
        enemies_list = [e for e in obs_no_route.get("enemies", []) if e.get("alive")]
        print(f"  alive_enemies={len(enemies_list)}, "
              f"pathMarked={obs_no_route['me'].get('pathMarked', 'N/A')}")
        
        # Build route via PathModule (same as guided mode)
        from arent.pathmodule import PathModule, RouteStatus
        
        pm = PathModule(ctx_obj)
        route_result = None
        per_target_routes = {}
        
        if enemies_list:
            target_id = str(enemies_list[0]["id"])
            from arent.routeteacher import route_mode_for
            mode = route_mode_for(ctx_obj, None, target_id)
            route_result = pm.route(target_id, float(ctx_obj.speed_steps), mode)
            
            if route_result and route_result.status in (RouteStatus.ROUTE_FOUND, RouteStatus.NO_BUDGET):
                from arent import encode_v6
                per_target_routes = encode_v6.per_target_routes(ctx_obj, obs_no_route)
        
        status_str = route_result.status.value if route_result else "none"
        cells_count = len(route_result.cells) if route_result and route_result.cells else 0
        print(f"  route={status_str}, path_cells={cells_count}")
        if route_result and route_result.cells:
            first_cell = list(route_result.cells[0])
            goal = list(route_result.goal_cell) if route_result.goal_cell else None
            dest = list(route_result.destination)
            print(f"  first_route=({first_cell[0]},{first_cell[1]}), "
                  f"goal=({goal[0]},{goal[1]}), dest=({dest[0]},{dest[1]})")
        
        if cells_count == 0:
            print(f"  SKIP: no route for this scene")
            continue
        
        # Build obs with buildRoute flag (for grid '~' marks)
        from arent.observe import observe as obs_fn2
        obs_with_route = obs_fn(ctx_obj, resources={"H": {"action": 1.0, "buildRoute": 1.0}})
        
        # Build obs0 and obs1 via encode_v6 (both based on obs_no_route for consistency)
        from arent import slots_v3, encode_v6
        
        _ps = encode_v6.spec.PATCH_SIZE
        _pr = encode_v6.spec.PATCH_R
        
        slots = slots_v3.build(ctx_obj, obs_no_route)
        
        # Obs0: without route (route_result=None, per_target={})
        sample_o0 = encode_v6.observation6(ctx_obj, obs_no_route, slots, 
                                             route_result=None, per_target={})
        
        # Obs1: with route  
        use_obs_for_o1 = obs_with_route if cells_count > 0 else obs_no_route
        sample_o1 = encode_v6.observation6(ctx_obj, use_obs_for_o1, slots,
                                            route_result=route_result,
                                            per_target=per_target_routes)
        
        # === DIAGNOSTICS ===
        
        d = encode_v6.spec6.dims6()
        flat_len = d["flat_state"]
        grid_size_sq = encode_v6.spec6.GRID_SIZE ** 2  # 33*33=1089
        
        def extract_route_ch(state_vec):
            """Extract channel=5 (route) from state vector."""
            ch_start = 5 * grid_size_sq
            count_nonzero = 0
            for pos in range(grid_size_sq):
                idx = flat_len + ch_start + pos
                if idx < len(state_vec) and abs(state_vec[idx]) > 0.001:
                    count_nonzero += 1
            return count_nonzero
        
        nonzero_o0 = extract_route_ch(sample_o0["state"])
        nonzero_o1 = extract_route_ch(sample_o1["state"])
        
        # me_features comparison (indices 24-30 in state)
        def slice_me(state_vec, start=24, n=7):
            return [round(v, 4) for v in state_vec[start:start+n]]
        
        print(f"\n  --- Grid channel 5 (route) ---")
        print(f"    obs0: nonzero = {nonzero_o0}")
        ok_mark = "[OK]" if nonzero_o1 > 0 else "[EMPTY!]"
        print(f"    obs1: nonzero = {nonzero_o1}  {ok_mark}")
        
        # pathMarked and path-features (indices 24-29 in state)
        pm_idx, pe_idx, pc_idx, pr_idx = 24, 25, 26, 28
        print(f"\n  --- me_features[24:31] (pathMarked + path*) ---")
        print(f"    obs0: {slice_me(sample_o0['state'])}")
        print(f"    obs1: {slice_me(sample_o1['state'])}")
        
        # Forward pass through model for obs0 and obs1
        import torch.nn.functional as F
        
        state_t0 = torch.tensor([sample_o0["state"]], dtype=torch.float32)
        slots_dict_o0 = {g: torch.tensor([sample_o0[g]], dtype=torch.float32) 
                         for g in ["cells", "targets", "weapons", "maneuvers"]}
        masks_t0 = {g: torch.tensor([sample_o0["mask"][g]], dtype=torch.float32)
                    for g in slots_dict_o0}
        
        state_t1 = torch.tensor([sample_o1["state"]], dtype=torch.float32)
        slots_dict_o1 = {g: torch.tensor([sample_o1[g]], dtype=torch.float32) 
                         for g in ["cells", "targets", "weapons", "maneuvers"]}
        masks_t1 = {g: torch.tensor([sample_o1["mask"][g]], dtype=torch.float32)
                    for g in slots_dict_o1}
        
        with torch.no_grad():
            logits_o0, val_o0 = model._pass(state_t0, slots_dict_o0, masks_t0)
            logits_o1, val_o1 = model._pass(state_t1, slots_dict_o1, masks_t1)
        
        probs_o0 = F.softmax(logits_o0["cells"][0], dim=0).tolist()
        probs_o1 = F.softmax(logits_o1["cells"][0], dim=0).tolist()
        
        # Differences in logits and probabilities
        diff_logits_raw = logits_o1["cells"][0] - logits_o0["cells"][0]
        max_diff_idx = int(torch.argmax(torch.abs(diff_logits_raw)).item())
        max_diff_val = round(float(abs(diff_logits_raw[max_diff_idx]).item()), 8)
        
        # Mean absolute difference in logits (across all cells)
        mean_abs_diff = round(float(torch.mean(torch.abs(diff_logits_raw)).item()), 10)
        
        argmax_o0 = int(torch.argmax(logits_o0["cells"][0]).item())
        argmax_o1 = int(torch.argmax(logits_o1["cells"][0]).item())
        same_argmax = (argmax_o0 == argmax_o1)
        
        print(f"\n  --- Model cell-head output ---")
        delta_val = float(val_o1.item()) - float(val_o0.item())
        print(f"    value: obs0={round(float(val_o0.item()), 4)}, "
              f"obs1={round(float(val_o1.item()), 4)} (delta_v={delta_val:+.4f})")
        print(f"    max|logit_diff| = {max_diff_val} (idx={max_diff_idx})")
        print(f"    mean_abs|logit_diff| = {mean_abs_diff}")
        
        dr_max = (max_diff_idx // _ps) - _pr
        dc_max = (max_diff_idx % _ps) - _pr
        print(f"    max diff cell: ({dr_max:+2d},{dc_max:+2d})")
        
        print(f"    argmax(obs0)={argmax_o0}, argmax(obs1)={argmax_o1}")
        dr_a0 = (argmax_o0 // _ps) - _pr
        dc_a0 = (argmax_o0 % _ps) - _pr
        dr_a1 = (argmax_o1 // _ps) - _pr
        dc_a1 = (argmax_o1 % _ps) - _pr
        
        same_str = "SAME" if same_argmax else "DIFFERENT!"
        print(f"    argmax(obs0): ({dr_a0:+2d},{dc_a0:+2d}) prob={probs_o0[argmax_o0]:.8f}")
        print(f"    argmax(obs1): ({dr_a1:+2d},{dc_a1:+2d}) prob={probs_o1[argmax_o1]:.8f}  [{same_str}]")
        
        # Top-5 probabilities for obs0 and obs1
        top_k = 5
        probs_sorted_o0 = sorted(enumerate(probs_o0), key=lambda x: -x[1])[:top_k]
        probs_sorted_o1 = sorted(enumerate(probs_o1), key=lambda x: -x[1])[:top_k]
        
        print(f"\n  --- Top-{top_k} cells (prob) ---")
        for idx, prob in probs_sorted_o0:
            dr = (idx // _ps) - _pr
            dc = (idx % _ps) - _pr
            print(f"    obs0: ({dr:+2d},{dc:+2d}) prob={prob:.8f}")
        for idx, prob in probs_sorted_o1:
            dr = (idx // _ps) - _pr
            dc = (idx % _ps) - _pr
            print(f"    obs1: ({dr:+2d},{dc:+2d}) prob={prob:.8f}")
        
        # Compare probabilities of route cells vs non-route cells
        if route_result and route_result.cells:
            src_cell = ctx_obj.src_cell
            
            route_probs_o0, route_probs_o1 = [], []
            non_route_probs_o0, non_route_probs_o1 = [], []
            
            for rc in list(route_result.cells)[:5]:
                dr_c = rc[0] - src_cell[0]
                dc_c = rc[1] - src_cell[1]
                idx_flat = (dr_c + _pr) * _ps + (dc_c + _pr)
                
                if 0 <= idx_flat < len(probs_o0):
                    route_probs_o0.append(probs_o0[idx_flat])
                    route_probs_o1.append(probs_o1[idx_flat])
            
            # Random cells outside route for comparison
            rng = rng_mod.Random(42 + i)
            route_set = set(route_result.cells) if route_result else set()
            attempts = 0
            while len(non_route_probs_o0) < 5 and attempts < 100:
                dr_r = rng.randint(-_pr, _pr)
                dc_r = rng.randint(-_pr, _pr)
                if dr_r == 0 and dc_r == 0:
                    attempts += 1
                    continue
                cell_c = (src_cell[0] + dr_r, src_cell[1] + dc_r)
                if cell_c in route_set:
                    attempts += 1
                    continue
                idx_flat = (dr_r + _pr) * _ps + (dc_r + _pr)
                
                if 0 <= idx_flat < len(probs_o0):
                    non_route_probs_o0.append(probs_o0[idx_flat])
                    non_route_probs_o1.append(probs_o1[idx_flat])
                attempts += 1
            
            avg_r_o0 = sum(route_probs_o0) / max(1, len(route_probs_o0)) if route_probs_o0 else 0
            avg_r_o1 = sum(route_probs_o1) / max(1, len(route_probs_o1)) if route_probs_o1 else 0
            avg_nr_o0 = sum(non_route_probs_o0) / max(1, len(non_route_probs_o0)) if non_route_probs_o0 else 0
            avg_nr_o1 = sum(non_route_probs_o1) / max(1, len(non_route_probs_o1)) if non_route_probs_o1 else 0
            
            print(f"\n  --- Route cells vs non-route probabilities ---")
            delta_r = avg_r_o1 - avg_r_o0
            delta_nr = avg_nr_o1 - avg_nr_o0
            print(f"    Avg prob of route cells:     obs0={avg_r_o0:.8f}, "
                  f"obs1={avg_r_o1:.8f} (delta={delta_r:+.8f})")
            print(f"    Avg prob of non-route cells: obs0={avg_nr_o0:.8f}, "
                  f"obs1={avg_nr_o1:.8f} (delta={delta_nr:+.8f})")
            
            # Best route cell probability in obs1 vs argmax
            if route_probs_o1:
                best_route_idx = max(range(len(route_probs_o1)), 
                                     key=lambda j: route_probs_o1[j])
                print(f"    Best route cell (obs1): prob={route_probs_o1[best_route_idx]:.8f}")
            
            # Is argmax in the first 5 route cells?
            in_route = False
            if route_result and len(route_result.cells) > 0:
                for rc in list(route_result.cells)[:5]:
                    dr_c2 = rc[0] - src_cell[0]
                    dc_c2 = rc[1] - src_cell[1]
                    idx_check = (dr_c2 + _pr) * _ps + (dc_c2 + _pr)
                    if argmax_o0 == idx_check:
                        in_route = True
                        break
            
            route_str = "YES" if in_route else "NO"
            print(f"    argmax in first 5 route cells: {route_str}")
        
        # Collect result for summary
        all_results.append({
            "scene": scene_name,
            "family": fam,
            "route_status": status_str,
            "route_cells_count": cells_count,
            "nonzero_route_ch_o0": nonzero_o0,
            "nonzero_route_ch_o1": nonzero_o1,
            "pathMarked_o0": slice_me(sample_o0['state'])[0],
            "pathExists_o0": slice_me(sample_o0['state'])[1],
            "value_o0": round(float(val_o0.item()), 4),
            "value_o1": round(float(val_o1.item()), 4),
            "max_logit_diff": max_diff_val,
            "mean_abs_logit_diff": mean_abs_diff,
            "argmax_o0": argmax_o0,
            "argmax_o1": argmax_o1,
            "argmax_same": same_argmax,
        })
        
        print()
    
    # === SUMMARY ===
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    
    total = len(all_results)
    if total == 0:
        print("No data for summary.")
        return all_results
    
    scenes_with_route_ch_o1 = sum(1 for r in all_results if r["nonzero_route_ch_o1"] > 0)
    same_argmax_count = sum(1 for r in all_results if r["argmax_same"])
    
    avg_max_diff = sum(r["max_logit_diff"] for r in all_results) / total
    avg_mean_diff = sum(r["mean_abs_logit_diff"] for r in all_results) / total
    
    print(f"Total scenes: {total}")
    print(f"With route channel in obs1: {scenes_with_route_ch_o1}/{total}")
    print(f"Same argmax (obs0==obs1): {same_argmax_count}/{total}")
    print(f"Avg max|delta_logit|: {avg_max_diff:.8f}")
    print(f"Avg mean_abs|delta_logit|: {avg_mean_diff:.8f}")
    
    if same_argmax_count == total and scenes_with_route_ch_o1 > 0:
        print("\n*** CRITICAL RESULT:")
        print("    argmax of cell head is SAME for obs0 and obs1 on ALL scenes!")
        print("    This means route-channel DOES NOT affect cell selection.")
    
    # Save detailed result to JSON
    out_dir = os.path.join(ARENT_DIR, "runs", "route_signal_diag")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\nDetailed result saved to: {out_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Diagnostics of route-signal schema 6")
    ap.add_argument("--checkpoint", default="route_s6_10k", help="checkpoint name")
    ap.add_argument("--count", type=int, default=5, help="number of scenes to diagnose")
    args = ap.parse_args()
    
    run_diagnostic(args.checkpoint, args.count)
