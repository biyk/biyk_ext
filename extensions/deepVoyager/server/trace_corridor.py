"""Trace corridor_long: why s6_guided gets stuck at ALREADY_IN_GOAL."""
import sys, json
sys.path.insert(0, r"C:\Users\b5\AppData\Local\FoundryVTT\Data\modules\biyk_ext\extensions\deepVoyager\server")

from arent import scenario_route, bench_pathskill as bp
from playground import arena

# Generate corridor_long scene
scenes = scenario_route.generate(1, seed=42, family="corridor_long")
print(f"Generated {len(scenes)} scenes")
n, raw, _params = scenes[0]
print(f"Scene name: {n}, family: {raw.get('family', 'unknown')}")

payload = arena.build_payload(raw, "corridor_long_00")
ctx = bp._build_ctx(payload)

src_tok = ctx.token(ctx.src_id)
print(f"\nSrc: {src_tok.id} at {ctx.cell_of(src_tok)} hp={src_tok.hp}")

targets = [t for t in ctx.tokens if t.disposition == 1]
for tgt in targets[:2]:
    tgt_cell = ctx.cell_of(tgt)
    print(f"Target: {tgt.id} at {tgt_cell} hp={tgt.hp} dist_from_src={bp.cell_distance(ctx.cell_of(src_tok), tgt_cell)}")
    
    pm = bp._init_pm(ctx)
    
    # Check melee goals
    melee_goals = pm.goal_cells(tgt.id, "melee")
    print(f"  melee goal_cells count: {len(melee_goals)}, first 5: {melee_goals[:5]}")
    
    # Check if src_cell is in melee goals
    src_cell = ctx.cell_of(src_tok)
    print(f"  src_cell in melee_goals? {src_cell in melee_goals}")
    
    # Now run full route with movement_budget = speed/5
    budget = src_tok.speed / 5.0
    route = pm.route(tgt.id, movement_budget=budget, weapon_mode="melee")
    print(f"  route.status={route.status.value}")
    print(f"  route.cells={route.cells[:5]}... len={len(route.cells)}")
    print(f"  route.reachable_this_turn={route.reachable_this_turn}")
    print(f"  route.goal_cell={route.goal_cell}")
    
    # Also check striking_distance directly
    from planner.los import sight_segments, striking_distance
    segments = sight_segments(ctx)
    reach_cells = tgt.reachFt / (ctx.scene.grid_size / 30.0) if hasattr(tgt, 'reachFt') and tgt.reachFt else 1.0
    print(f"  reach_cells estimate: {reach_cells}")
    for cell in melee_goals[:3]:
        sd = striking_distance(ctx, cell, tgt_cell, reach_cells, segments)
        print(f"    cell {cell}: striking_distance={sd}")
