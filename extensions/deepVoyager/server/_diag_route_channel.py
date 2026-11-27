# diag: сравнение guided vs baseline на range_los_00
from arent import bench_s6_route as bb, bench_pathskill as bp
from playground import arena
from planner.context import BattleContext
from planner.sim import Simulation
from arent.pathmodule import PathModule
from arent.backend import load_policy
from arent.observe import encode_v6
import json

name = "ho_route_range_los_00"
scenes = {n: (raw, p) for n, raw, p in bb.make_scenes(40, 7)}

if name not in scenes:
    print(f"{name}: NOT FOUND")
else:
    raw, params = scenes[name]
    
    # Загрузим model
    model, path = bb.load_model("route_s6_10k")
    print(f"Model: {path}")
    
    episodes = list(bp._make_episode_payloads([(name, raw, params)], swap_sides=True))
    
    for ep_name, payload_ep, ep_params in episodes:
        sim = Simulation.of(BattleContext.from_payload(payload_ep), env_seed=7)
        hero_id = sim.hero_id
        target_id = sim._target_id
        
        print(f"\n=== {ep_name} ===")
        print(f"  hero@{sim.hero.cell}, enemy@{sim.pf.npc_map[target_id]}")
        
        # Прогоним teacher и guided по одному ходу и сравним observed states
        for mode in ["teacher", "s6_guided"]:
            turn_ctx = sim.context_for(hero_id)
            pm = PathModule(turn_ctx)
            goals = pm.goal_cells(target_id, "ranged")
            
            # Encode state
            try:
                obs = encode_v6(turn_ctx, target_id, build_route=(mode == "s6_guided"))
                state = obs.state
                # Покажем grid патч
                grid_start = 25 + 8*2  # me(25) + enemies(8*? ) - approximate
                # Правильнее: spec.dims()
                from arent import spec
                dims = spec.dims(spec.SCHEMA)
                grid_offset = dims.me + dims.enemies + dims.allies + dims.weapons
                grid_patch = state[grid_offset:grid_offset+121]  # 11x11
                
                # Найдём ~ маркер
                tilde_positions = [i for i, v in enumerate(grid_patch) if v > 0.5]
                
                # Проверим goal cells
                cheapest_goals = sorted(goals, key=lambda g: sim.pf._has_los(g[0], g[1], sim.pf.npc_map[target_id][0], sim.pf.npc_map[target_id][1]))[:3]
                
                print(f"  {mode}: steps={sim.hero.step}, goals={len(goals)}, tilde_positions={tilde_positions[:10]}, cheapest_goals={cheapest_goals[:3]}")
            except Exception as e:
                print(f"  {mode}: ERROR {e}")
