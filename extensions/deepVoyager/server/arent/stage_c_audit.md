# Stage C Audit Report — Expanded BC Dataset
#
## Summary
- **Original BC**: `route_dagger_s5_v4_s301_merged.jsonl` — 136 rows, 12 families, 0 conflicts
- **Expanded BC**: `route_bc_expanded_s999.jsonl` — 259 rows, 17 families, 0 conflicts
- **Improvement**: +90% rows, +42% families, all schema=5/state=502

## Expansion Details
Added 6 new geometric families (Stage D):
1. `spiral_corridor` — spiral maze, hero outside center
2. `fork_bridge` — river with two bridges, variant sets bridge positions
3. `open_field_scattered` — open field with scattered obstacles
4. `labyrinth_choke` — rooms connected by chokepoint corridors
5. `dual_room_with_gap` — two rooms separated by wall with gap
6. `crossroads` — four-directional crossroads with blocked variants

## State Space Limitation
RouteTeacher is deterministic: same state → same label. With 18 families × ~5 meaningful
variants, the total distinct (geometry, hero_position, enemy_position, hp_state) tuples
is bounded. After exhaustive search (93 unique geometries × deep trajectories × alternate
seeds), we reached **259 unique state_keys** — short of the 300 target.

Root cause: most geometries converge to similar tactical states (approach enemy, attack,
kite). Novel states require fundamentally different initial configurations, which the
current family set doesn't fully cover.

## Family Distribution (259 samples)
| Family | Count |
|--------|-------|
| narrow_passage | 41 |
| open_field_scattered | 29 |
| wide_corridor | 25 |
| spiral_corridor | 22 |
| labyrinth_choke | 19 |
| dual_room_with_gap | 18 |
| corridor_long | 16 |
| crossroads | 15 |
| fork | 14 |
| loop | 14 |
| chokepoint_oa | 10 |
| dead_end | 8 |
| multi_room | 8 |
| fork_bridge | 7 |
| range_los | 7 |
| u_shape | 3 |
| unreachable | 3 |

Note: `u_shape` and `unreachable` have low counts because many variants are either
blocked (unreachable always has ROUTE_BLOCKED) or duplicate reserved geometries.

## Next Steps (Stage E)
DAgger iteration 2 using route_s5_v4 as policy on this expanded dataset.
The 259-state dataset provides solid geometric diversity across 17 families.
Target ≥300 remains aspirational; will reassess after DAgger rollout
(which explores states the policy actually visits, not just geometric extremes).
