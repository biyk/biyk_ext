# аналитика v4.4a manifest
import json
from collections import Counter

m = json.load(open('arent/data/samples/v44a_full/v44a_manifest.json', 'r', encoding='utf-8'))
scenes = m['scenes']
print(f"Total scenes: {len(scenes)}")
print()

# declared vs actual
declared_neq_actual = [s for s in scenes if s.get('declared_expect') and s.get('expect') != s.get('declared_expect')]
print(f"Scenes with declared_expect != expect (corrected): {len(declared_neq_actual)}")
print()

# by family
fam_corrected = Counter()
fam_total = Counter()
for s in scenes:
    fam = s.get('family', 'unknown')
    fam_total[fam] += 1
    if s.get('declared_expect') and s.get('expect') != s.get('declared_expect'):
        fam_corrected[fam] += 1

print("Correction distribution by family:")
for fam in sorted(fam_corrected.keys()):
    total = fam_total[fam]
    corr = fam_corrected[fam]
    pct = corr/total*100 if total else 0
    print(f"  {fam:30s} corrected={corr:4d} / total={total:4d} ({pct:5.1f}%)")
print()

# route status distribution (all)
status_all = Counter()
for s in scenes:
    st = s.get('path_status') or 'missing'
    status_all[st] += 1

print("Route status distribution (ALL scenes, N=%d):" % len(scenes))
for st in sorted(status_all.keys(), key=lambda x: -status_all[x]):
    print(f"  {st:25s} {status_all[st]:5d}")
print()

# route status among CORRECTED only
status_corrected = Counter()
for s in declared_neq_actual:
    st = s.get('path_status') or 'missing'
    status_corrected[st] += 1

print(f"Route status distribution (CORRECTED only, N={len(declared_neq_actual)}):")
for st in sorted(status_corrected.keys(), key=lambda x: -status_corrected[x]):
    print(f"  {st:25s} {status_corrected[st]:5d}")
print()

# examples of corrections
print("Examples of declared!=expect (first 15):")
count = 0
for s in declared_neq_actual:
    name = s.get('name', '')[:40]
    decl = s.get('declared_expect')
    act = s.get('expect')
    fam = s.get('family', '')
    print(f"  {name:40s} declared={str(decl)!r:20s} actual={str(act)!r:20s} family={fam}")
    count += 1
    if count >= 15:
        break
print()

# check holdout leak
ho_in_pool = [s for s in scenes if s.get('name', '').startswith('ho_route_')]
print(f"Holdout scenes leaked into pool: {len(ho_in_pool)}")
if ho_in_pool:
    for s in ho_in_pool[:5]:
        print(f"  {s['name']}")

# check V44_UNREACHABLE family name
unreachable_fams = set()
for s in scenes:
    fam = s.get('family', '')
    if 'unreach' in fam.lower() or 'nav_long_approach' in fam:
        unreachable_fams.add(fam)
print(f"\nFamilies containing 'unreach': {sorted(unreachable_fams)}")

# geometry_hash uniqueness
hashes = [s.get('geometry_hash') for s in scenes]
print(f"\nUnique geometry hashes: {len(set(hashes))} / {len(hashes)} total")
