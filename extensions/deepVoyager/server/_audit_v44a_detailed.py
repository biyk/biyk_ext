# аудит v4.4a - расширенный
import json
from collections import Counter

m = json.load(open('arent/data/samples/v44a_full/v44a_manifest.json', 'r', encoding='utf-8'))
scenes = m['scenes']
print(f"Total scenes in manifest: {len(scenes)}")
print()

# families present
fam_total = Counter(s.get('family', 'unknown') for s in scenes)
print("Families in manifest:")
for fam, cnt in sorted(fam_total.items(), key=lambda x: -x[1]):
    print(f"  {fam:35s} {cnt:4d}")
print()

# corrected stats
declared_neq_actual = [s for s in scenes if s.get('declared_expect') and s.get('expect') != s.get('declared_expect')]
print(f"Corrected scenes (declared!=expect): {len(declared_neq_actual)}")
print()

fam_corrected = Counter()
for s in declared_neq_actual:
    fam_corrected[s.get('family', 'unknown')] += 1

print("Correction breakdown by family:")
for fam in sorted(fam_total.keys()):
    total = fam_total[fam]
    corr = fam_corrected.get(fam, 0)
    pct = corr/total*100 if total else 0
    print(f"  {fam:35s} corrected={corr:4d} / total={total:4d} ({pct:5.1f}%)")
print()

# expected correction count - check ALL scenes with declared_expect set
all_with_declared = [s for s in scenes if s.get('declared_expect') is not None]
print(f"Scenes with declared_expect field: {len(all_with_declared)}")

# declared distribution
decl_dist = Counter(s.get('declared_expect') for s in all_with_declared)
print("\nDeclared expectation distribution:")
for decl, cnt in decl_dist.most_common():
    print(f"  {str(decl):20s} {cnt:5d}")

# actual distribution among corrected
act_dist = Counter(s.get('expect') for s in declared_neq_actual)
print(f"\nActual expectation distribution among CORRECTED (N={len(declared_neq_actual)}):")
for act, cnt in act_dist.most_common():
    print(f"  {str(act):20s} {cnt:5d}")

# Check for v44_unreachable family
unreach_fams = [fam for fam in fam_total.keys() if 'unreach' in fam.lower()]
print(f"\nFamilies with 'unreach': {unreach_fams}")

# Sample corrections with full info
print("\nSample corrections (first 20 with full details):")
for i, s in enumerate(declared_neq_actual[:20]):
    name = s.get('name', '')[:45]
    fam = s.get('family', '')
    decl = s.get('declared_expect')
    act = s.get('expect')
    path_st = s.get('path_status', 'missing')
    walls = s.get('walls_count', '?')
    tokens = s.get('tokens_count', '?')
    print(f"  [{i+1:2d}] {name:45s} | fam={fam:25s} | decl={str(decl):15s} -> actual={str(act):15s} | walls={walls!s:3s} tokens={tokens}")
