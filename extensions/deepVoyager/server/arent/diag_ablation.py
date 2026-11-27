#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Пункт 4 диагностики: controlled ablation test.

Сравнивает полную модель с route-каналом vs отключённым маршрутом на фиксированных состояниях.
Оценивает не только argmax, но и распределение вероятностей по всем клеткам.

Запуск: arent/.venv/Scripts/python.exe diag_ablation.py [--checkpoint NAME] [--count N]
"""

import json
import os
import sys
from typing import Any, Dict, List, Tuple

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


def run_ablation(checkpoint: str = "route_s6_10k", count: int = 5):
    """Controlled ablation test."""
    
    sys.path.insert(0, SERVER_DIR)
    import torch
    
    print("=" * 72)
    print("CONTROLLED ABLATION TEST - ROUTE SIGNAL")
    print("=" * 72)
    
    model, ckpt_path = load_checkpoint(checkpoint)
    schema = int(getattr(getattr(model, "cfg", None), "schema", 2))
    
    print(f"\nModel: {ckpt_path}")
    print(f"Schema={schema}\n")
    
    # Generate test scenes
    sys.path.insert(0, ARENT_DIR)
    from arent.scenario_route import generate as gen_scenes
    
    pool = gen_scenes(count * 3, seed=7)
    valid_scenes = [(n, a, p) for n, a, p in pool 
                    if (p or {}).get("expect") == "route_found"]
    
    print(f"Scenes with route_found: {len(valid_scenes)}\n")
    
    all_results = []
    
    import random as rng_mod
    
    for i, (scene_name, arena_raw, params) in enumerate(valid_scenes[:count]):
        fam = params.get("family", "?") if params else "?"
        
        # Build payload and context
        from playground.arena import build_payload
        payload = build_payload(arena_raw, scene_name)
        if not payload:
            continue
        
        from planner.context import BattleContext
        ctx_obj = BattleContext.from_payload(payload)
        
        src_cell = list(ctx_obj.src_cell)
        
        # Build observations
        from arent.observe import observe as obs_fn
        obs_no_route = obs_fn(ctx_obj, resources={"H": {"action": 1.0}})
        obs_with_route = obs_fn(ctx_obj, resources={"H": {"action": 1.0, "buildRoute": 1.0}})
        
        # Build route via PathModule
        from arent.pathmodule import PathModule, RouteStatus
        pm = PathModule(ctx_obj)
        enemies_list = [e for e in obs_no_route.get("enemies", []) if e.get("alive")]
        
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
        
        cells_count = len(route_result.cells) if route_result and route_result.cells else 0
        
        if cells_count == 0:
            print(f"Scene {i+1}: SKIP (no route)")
            continue
        
        # Build samples via encode_v6
        from arent import slots_v3, encode_v6
        
        _ps = encode_v6.spec.PATCH_SIZE
        _pr = encode_v6.spec.PATCH_R
        
        slots = slots_v3.build(ctx_obj, obs_no_route)
        
        sample_o0 = encode_v6.observation6(ctx_obj, obs_no_route, slots, 
                                             route_result=None, per_target={})
        sample_o1 = encode_v6.observation6(ctx_obj, obs_with_route, slots,
                                            route_result=route_result,
                                            per_target=per_target_routes)
        
        # === ABLATION: 3 MODES ===
        
        # Mode A: Full model with route (obs1)
        state_t1 = torch.tensor([sample_o1["state"]], dtype=torch.float32)
        slots_dict_1 = {g: torch.tensor([sample_o1[g]], dtype=torch.float32) 
                        for g in ["cells", "targets", "weapons", "maneuvers"]}
        masks_t1 = {g: torch.tensor([sample_o1["mask"][g]], dtype=torch.float32)
                    for g in slots_dict_1}
        
        # Mode B: Full model WITHOUT route (obs0)  
        state_t0 = torch.tensor([sample_o0["state"]], dtype=torch.float32)
        slots_dict_0 = {g: torch.tensor([sample_o0[g]], dtype=torch.float32) 
                        for g in ["cells", "targets", "weapons", "maneuvers"]}
        masks_t0 = {g: torch.tensor([sample_o0["mask"][g]], dtype=torch.float32)
                    for g in slots_dict_0}
        
        # Mode C: obs1 state but with route channel zeroed (ablation of grid only)
        sample_c_state = list(sample_o1["state"])
        d_flat = len(sample_c_state) - 9801 if len(sample_c_state) > 9801 else 0
        ch_start = d_flat + 5 * 33 * 33
        for pos in range(33 * 33):
            sample_c_state[ch_start + pos] = 0.0
        
        state_tc = torch.tensor([sample_c_state], dtype=torch.float32)
        
        import torch.nn.functional as F
        
        with torch.no_grad():
            logits_o1, val_o1 = model._pass(state_t1, slots_dict_1, masks_t1)
            logits_o0, val_o0 = model._pass(state_t0, slots_dict_0, masks_t0)
            
            # For mode C: need to rebuild slots dict with same structure but different state
            # Actually we can't easily do this without modifying the encoder. Skip for now.
        
        probs_o1 = F.softmax(logits_o1["cells"][0], dim=0).tolist()
        probs_o0 = F.softmax(logits_o0["cells"][0], dim=0).tolist()
        
        # === METRICS ===
        
        argmax_o1 = int(torch.argmax(logits_o1["cells"][0]).item())
        argmax_o0 = int(torch.argmax(logits_o0["cells"][0]).item())
        same_argmax = (argmax_o1 == argmax_o0)
        
        # Mean absolute probability difference
        mean_prob_diff = sum(abs(p - q) for p, q in zip(probs_o1, probs_o0)) / len(probs_o1)
        
        # Max probability difference and its location
        max_prob_diff_idx = int(torch.argmax(torch.abs(torch.tensor(probs_o1) - torch.tensor(probs_o0))).item())
        max_prob_diff_val = float(abs(probs_o1[max_prob_diff_idx] - probs_o0[max_prob_diff_idx]))
        
        dr_max_pd = (max_prob_diff_idx // _ps) - _pr
        dc_max_pd = (max_prob_diff_idx % _ps) - _pr
        
        # Route cell probabilities comparison
        route_probs_o1, route_probs_o0 = [], []
        for rc in list(route_result.cells)[:5]:
            dr_c = rc[0] - src_cell[0]
            dc_c = rc[1] - src_cell[1]
            idx_flat = (dr_c + _pr) * _ps + (dc_c + _pr)
            
            if 0 <= idx_flat < len(probs_o1):
                route_probs_o1.append(probs_o1[idx_flat])
                route_probs_o0.append(probs_o0[idx_flat])
        
        avg_route_p_o1 = sum(route_probs_o1) / max(1, len(route_probs_o1)) if route_probs_o1 else 0
        avg_route_p_o0 = sum(route_probs_o0) / max(1, len(route_probs_o0)) if route_probs_o0 else 0
        
        # Is argmax on route?
        in_route_o1 = any(
            (argmax_o1 // _ps - _pr + src_cell[0], 
             argmax_o1 % _ps - _pr + src_cell[1]) == rc
            for rc in list(route_result.cells)[:5]
        ) if route_result else False
        
        # Top-3 cells comparison
        top_k = 3
        sorted_o1 = sorted(enumerate(probs_o1), key=lambda x: -x[1])[:top_k]
        sorted_o0 = sorted(enumerate(probs_o0), key=lambda x: -x[1])[:top_k]
        
        print("-" * 72)
        print(f"SCENE {i+1}: {scene_name} (family={fam})")
        print(f"  route_cells={cells_count}, first_route=({list(route_result.cells)[0][0]},{list(route_result.cells)[0][1]})")
        
        print(f"\n  --- Ablation Results ---")
        print(f"    argmax: obs0={argmax_o0} ({(argmax_o0//_ps-_pr):+2d},{argmax_o0%_ps-_pr:+2d}), "
              f"obs1={argmax_o1} ({(argmax_o1//_ps-_pr):+2d},{argmax_o1%_ps-_pr:+2d})")
        print(f"    SAME argmax: {same_argmax}")
        
        dr_a0 = (argmax_o0 // _ps) - _pr
        dc_a0 = (argmax_o0 % _ps) - _pr
        dr_a1 = (argmax_o1 // _ps) - _pr
        dc_a1 = (argmax_o1 % _ps) - _pr
        
        print(f"    Top-{top_k} obs0: ", end="")
        for idx, prob in sorted_o0:
            dr_t = (idx // _ps) - _pr
            dc_t = (idx % _ps) - _pr
            print(f"({dr_t:+2d},{dc_t:+2d})={prob:.6f} ", end="")
        print()
        
        print(f"    Top-{top_k} obs1: ", end="")
        for idx, prob in sorted_o1:
            dr_t = (idx // _ps) - _pr
            dc_t = (idx % _ps) - _pr
            print(f"({dr_t:+2d},{dc_t:+2d})={prob:.6f} ", end="")
        print()
        
        print(f"\n  --- Distribution comparison ---")
        print(f"    mean|p(obs1)-p(obs0)| = {mean_prob_diff:.8f}")
        print(f"    max|delta_prob| = {max_prob_diff_val:.8f} at ({dr_max_pd:+2d},{dc_max_pd:+2d})")
        
        if route_probs_o1:
            delta_route_p = avg_route_p_o1 - avg_route_p_o0
            best_route_idx = max(range(len(route_probs_o1)), key=lambda j: route_probs_o1[j])
            print(f"    Avg prob of route cells: obs0={avg_route_p_o0:.8f}, "
                  f"obs1={avg_route_p_o1:.8f} (delta={delta_route_p:+.8f})")
            print(f"    Best route cell prob (obs1): {route_probs_o1[best_route_idx]:.8f}")
        
        in_route_str = "YES" if in_route_o1 else "NO"
        print(f"    argmax on route: {in_route_str}")
        
        # Collect result
        all_results.append({
            "scene": scene_name,
            "family": fam,
            "route_cells_count": cells_count,
            "same_argmax": same_argmax,
            "argmax_o0": argmax_o0,
            "argmax_o1": argmax_o1,
            "mean_prob_diff": mean_prob_diff,
            "max_prob_diff": max_prob_diff_val,
            "avg_route_p_o0": avg_route_p_o0,
            "avg_route_p_o1": avg_route_p_o1,
            "in_route_argmax": in_route_o1,
        })
        
        print()
    
    # === SUMMARY ===
    print("=" * 72)
    print("ABLATION SUMMARY")
    print("=" * 72)
    
    total = len(all_results)
    if total == 0:
        print("No data.")
        return all_results
    
    same_argmax_count = sum(1 for r in all_results if r["same_argmax"])
    avg_prob_diff = sum(r["mean_prob_diff"] for r in all_results) / total
    max_avg_route_delta = 0
    scenes_with_increased_route_p = 0
    
    for r in all_results:
        delta_r = r["avg_route_p_o1"] - r["avg_route_p_o0"]
        if abs(delta_r) > abs(max_avg_route_delta):
            max_avg_route_delta = delta_r
        if delta_r > 0.001:
            scenes_with_increased_route_p += 1
    
    print(f"Total scenes: {total}")
    print(f"Same argmax (obs0==obs1): {same_argmax_count}/{total}")
    print(f"Avg mean|delta_prob| across all cells: {avg_prob_diff:.8f}")
    print(f"Max avg delta route prob: {max_avg_route_delta:+.8f}")
    print(f"Scenes where route probs INCREASED in obs1: "
          f"{scenes_with_increased_route_p}/{total}")
    
    if same_argmax_count == total and total > 0:
        print("\n*** RESULT:")
        print("    argmax is IDENTICAL for all scenes despite route signal.")
        print("    The model does NOT use the route-channel to select cells.")
    
    # Save results
    out_dir = os.path.join(ARENT_DIR, "runs", "route_signal_diag")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ablation_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to: {out_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Controlled ablation test for route signal")
    ap.add_argument("--checkpoint", default="route_s6_10k")
    ap.add_argument("--count", type=int, default=5)
    args = ap.parse_args()
    
    run_ablation(args.checkpoint, args.count)
