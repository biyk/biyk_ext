# статистика combo label по v4.4a pool
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()))

from arent.gen_s6_v44a import build_pool_from_manifest
from arent import encode_v6, slots_v3
from planner.context import BattleContext

pool, manifest, fam = build_pool_from_manifest('arent/data/samples/v44a_full/v44a_manifest.json')

stats = {'label_none': 0, 'label_some': 0, 'with_cands_ge2': 0}
for i, (name, payload) in enumerate(pool):
    ctx = BattleContext.from_payload(payload)
    if not ctx.weapons or not ctx.hostile_targets():
        continue
    slots_obj = slots_v3.SlotsV3(ctx)
    combo = encode_v6.combo_entries(ctx, slots_obj)
    
    if combo['label'] is None:
        stats['label_none'] += 1
        if combo['candidates'] and len(combo['candidates']) >= 2:
            stats['with_cands_ge2'] += 1
    else:
        stats['label_some'] += 1

total = sum(stats.values())
print(f"Total scenes checked: {total}")
print(f"label=None (all blocked): {stats['label_none']} ({stats['label_none']/total*100:.1f}%)")
print(f"label=some (strategic exists): {stats['label_some']} ({stats['label_some']/total*100:.1f}%)")
print(f"  of which candidates>=2: {stats['with_cands_ge2']}")
