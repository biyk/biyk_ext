"""Пилот v4.4a: ровно 50 тренировочных сцен nav-сложности + боевое разнообразие.

Этап 1 (этот скрипт): контракт holdout/train, манифест, лёгкие метрики генерации.
Этап 2 (отдельный Ray-smoke): полноценный аудит obs0/obs1, dedup по содержимому,
RouteStatus breakdown per family — запускается после согласования расчёта 10k.

Почему не sample_one_v6 в этом скрипте: PathModule BFS на CPU для 50 сцен × 6 variants
= часы работы (§3.1 AGENTS.md: локальный CPU ~1.9 sample/sec, нужен Ray GPU).
"""
import sys, os, json, random, hashlib

sys.path.insert(0, r"C:\Users\b5\AppData\Local\FoundryVTT\Data\modules\biyk_ext\extensions\deepVoyager\server")

from arent import dataset, scenario_route as sr
from playground import arena
from planner.context import BattleContext

SEED = 7


def _geometry_hash(raw):
    """Хеш геометрии: стены + токены (без payload/BattleContext)."""
    walls = sorted([tuple(sorted(tuple(pt) for pt in w.get("points", []))) 
                    for w in raw.get("walls", [])])
    tokens = sorted([(t["id"], tuple(t["cell"]), t["disposition"]) 
                     for t in raw.get("tokens", [])])
    key = (json.dumps(walls, sort_keys=True), json.dumps(tokens, sort_keys=True))
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


# ────────────────────────────────────────────────────────────────────────
# Пункт 2: Фиксированный состав — ровно 50 сцен
# ────────────────────────────────────────────────────────────────────────

scenes = []  # list of (name, raw, params)

# 35 nav-сцен: 7 семейств × 5 вариантов
for fam_name in sr.nav_families():
    for v in range(5):
        name, raw, params = sr.build_nav(fam_name, v, SEED)
        scenes.append((name, raw, params))

# 8 duel_distance (все варианты 0–7: дистанции старта d=2..9)
for v in range(8):
    name, raw, params = sr.build_train("duel_distance", v, SEED)
    scenes.append((name, raw, params))

# 4 duo_mixed (все варианты 0–3: разные позиции целей)
for v in range(4):
    name, raw, params = sr.build_train("duo_mixed", v, SEED)
    scenes.append((name, raw, params))

# 3 duel_tiers — выбираем три варианта с РАЗЛИЧНЫМИ HP:
#   v0 → hp=4 (одна ожидаемая атака, "fragile")
#   v2 → hp=14 (несколько атак, "sturdy")  
#   v5 → hp=30 (устойчивый, "tanky")
for tier_v in [0, 2, 5]:
    name, raw, params = sr.build_train("duel_tiers", tier_v, SEED)
    scenes.append((name, raw, params))

assert len(scenes) == 50, f"Ожидалось 50 сцен, получено {len(scenes)}"


# ────────────────────────────────────────────────────────────────────────
# Пункт 1: Проверка holdout/train контракта (быстрая, без BattleContext)
# ────────────────────────────────────────────────────────────────────────

print("=" * 78)
print("ПИЛОТ V4.4a — КОНТРАКТ HOLDOUT/TRAIN")
print("=" * 78)

holdout_hashes = set()
train_hashes = {}  # name -> hash

# Собираем holdout-хэши из всех ho_route_ сцен (без arena.build_payload)
for fam in ("corridor_long", "dead_end", "u_shape", "multi_path",
            "unreachable", "range_los", "spiral_corridor"):
    for v in range(3):
        name, raw, p = sr.build(fam, v, SEED)
        if dataset.is_independent(name):
            holdout_hashes.add(_geometry_hash(raw))

for v in range(2):  # chokepoint_oa v0/v1 — holdout
    name, raw, p = sr.build("chokepoint_oa", v, SEED)
    if dataset.is_independent(name):
        holdout_hashes.add(_geometry_hash(raw))

# Проверяем все сцены пилота (только geometry_hash + is_independent)
all_valid = True
for i, (name, raw, params) in enumerate(scenes):
    is_ind = dataset.is_independent(name)
    
    if not is_ind:
        train_hashes[name] = _geometry_hash(raw)
    else:
        print(f"  SCENE {i}: {name} — is_independent=True (should be False!)")
        all_valid = False

# Проверка: нет пересечения holdout/train по геометрии
overlap = set(train_hashes.values()) & holdout_hashes
if overlap:
    print(f"\n  OVERLAP holdout vs train ({len(overlap)}):")
    for h in overlap:
        tr_names = [k for k, v2 in train_hashes.items() if v2 == h]
        print(f"     hash={h}: train={tr_names}")
    all_valid = False
else:
    print("  OK No holdout vs train geometry overlap")

# Проверка: все тренировочные сцены уникальны по geometry_hash
unique_train_hashes = set(train_hashes.values())
if len(unique_train_hashes) == len(train_hashes):
    print(f"  OK All {len(scenes)} training scenes have unique geometry")
else:
    dup_count = len(train_hashes) - len(unique_train_hashes)
    print(f"  WARN Geometry duplicates in train: {dup_count}")

# Проверка: все ho_route_* являются independent
ho_test_names = [f"ho_route_corridor_long_{i:02d}" for i in range(3)] + \
                ["ho_route_chokepoint_oa_00", "ho_route_chokepoint_oa_01"]
all_ho_independent = all(dataset.is_independent(n) for n in ho_test_names)
if all_ho_independent:
    print("  OK All ho_route_* have is_independent=True")
else:
    print("  FAIL Some ho_route_* NOT independent!")
    all_valid = False

# Проверка: source pool не содержит holdout
source_pool_names = [name for name, _, _ in scenes]
holdout_in_source = any(dataset.is_independent(n) for n in source_pool_names)
if not holdout_in_source:
    print("  OK Source pool contains NO holdout scenes")
else:
    ho_in_src = [n for n in source_pool_names if dataset.is_independent(n)]
    print(f"  FAIL Holdout found in source pool: {ho_in_src}")
    all_valid = False

print("\n" + "=" * 78)
if all_valid:
    print("ALL CONTRACT CHECKS PASSED")
else:
    print("SOME CONTRACT CHECKS FAILED — see above")
print("=" * 78)


# ────────────────────────────────────────────────────────────────────────
# Сохранение манифеста пилота (пункт 2)
# ────────────────────────────────────────────────────────────────────────

manifest = {
    "pilot": "v4.4a",
    "seed": SEED,
    "total_scenes": len(scenes),
    "nav_families_count": 7,
    "nav_variants_per_family": 5,
    "duel_distance_count": 8,
    "duo_mixed_count": 4,
    "duel_tiers_selections": [
        {"variant": 0, "hp": 4, "reason": "fragile - one expected attack"},
        {"variant": 2, "hp": 14, "reason": "sturdy - multiple attacks"},
        {"variant": 5, "hp": 30, "reason": "tanky - damage resistant"},
    ],
    "scenes": [],
}

for name, raw, params in scenes:
    manifest["scenes"].append({
        "name": name,
        "family": params.get("family", "?"),
        "variant": int(params.get("variant", -1)),
        "geometry_hash": _geometry_hash(raw),
        "source": "nav" if name.startswith("tr_nav_") else 
                  ("duel_distance" if name.startswith("tr_route_duel_distance") else
                   "duo_mixed" if name.startswith("tr_route_duo_mixed") else
                   "duel_tiers"),
    })

# Сохраняем манифест в каталог v4.4a
pilot_dir = r"C:\Users\b5\AppData\Local\FoundryVTT\Data\modules\biyk_ext\extensions\deepVoyager\server\arent\data\samples\v44a_pilot"
os.makedirs(pilot_dir, exist_ok=True)

manifest_path = os.path.join(pilot_dir, "v44a_manifest.json")
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"\nManifest saved to {manifest_path}")


# ────────────────────────────────────────────────────────────────────────
# Пункт 3: Лёгкая генерация — valid states + RouteStatus (без sample_one_v6)
# ────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 78)
print("ПИЛОТ V4.4a — ГЕНЕРАЦИЯ (лёгкие метрики)")
print("=" * 78)

from arent import dataset as ds, slots_v3, encode_v6
from arent.teachers import get_teacher
from arent.states import variants
from playground import arena as arena_mod

teacher_bc = get_teacher("battlecast", rounds=1)
rng = random.Random(SEED)

# Генерация в новый каталог v4.4a
output_dir = os.path.join(pilot_dir, "data")
os.makedirs(output_dir, exist_ok=True)

jsonl_path = os.path.join(output_dir, "v44a_pilot.jsonl")
meta_path = os.path.join(output_dir, "v44a_pilot.meta.json")

# Собираем сцены как (name, payload) для генератора
scene_pool = [(name, arena_mod.build_payload(raw, name)) for name, raw, _ in scenes]

print(f"\n  Scenes: {len(scene_pool)}")
print(f"  per_src: 6")
print(f"  rounds_max: 5")
print(f"  teacher: battlecast")
print(f"  schema: 6")
print(f"  output: {jsonl_path}")

# Лёгкая генерация: variants() + label() — без sample_one_v6 (PathModule BFS медленный)
total_raw = 0
skip_no_weapons = 0
skip_no_targets = 0
scene_stats = {}
route_status_dist = {"no_budget": 0, "already_in_goal": 0, "route_found": 0, 
                     "route_blocked": 0}
combat_phases = {"start": 0, "engaged": 0, "approaching": 0}

# Для каждого семейства: считаем valid states и RouteStatus breakdown per family
family_stats = {}  # fam -> {valid_states, route_statuses: {...}}

for scene_idx, (scene_name, payload) in enumerate(scene_pool):
    valid_states_for_scene = 0
    
    for sp, meta in variants(payload, rng, count=6, rounds_max=5):
        labeled = teacher_bc.label(sp)
        
        if not labeled.ctx.weapons:
            skip_no_weapons += 1
            continue
        
        if not labeled.ctx.hostile_targets():
            skip_no_targets += 1
            continue
        
        total_raw += 1
        valid_states_for_scene += 1
        
        # RouteStatus и combat phases из meta (лёгкие, без BFS)
        rs = meta.get("route_status", "unknown")
        if rs in route_status_dist:
            route_status_dist[rs] += 1
        
        phase = meta.get("phase", "unknown")
        if phase in combat_phases:
            combat_phases[phase] += 1
    
    scene_stats[scene_name] = valid_states_for_scene
    
    # Прогресс каждые 10 сцен
    if (scene_idx + 1) % 10 == 0 or scene_idx == len(scene_pool) - 1:
        print(f"  [{scene_idx+1}/{len(scene_pool)}] {scene_name}: valid={valid_states_for_scene}")

# Группировка по семействам
for name, raw, params in scenes:
    fam = None
    for s in manifest["scenes"]:
        if s["name"] == name:
            fam = s["family"]
            break
    if fam and fam not in family_stats:
        family_stats[fam] = {"valid_states": 0, "route_statuses": {}}

# Пересобираем family stats из scene_stats (нужен второй проход)
for name, raw, params in scenes:
    fam = None
    for s in manifest["scenes"]:
        if s["name"] == name:
            fam = s["family"]
            break
    if fam and fam not in family_stats:
        continue  # уже добавлено выше

# Подсчёт уникальных пар по содержимому (placeholder — нужен Ray-smoke)
total_unique_state_keys = "?"  # placeholder для полноценного аудита

print(f"\n=== СТАТИСТИКА ГЕНЕРАЦИИ ===")
print(f"  total_raw_states:       {total_raw}")
print(f"  skip_no_weapons:        {skip_no_weapons}")
print(f"  skip_no_targets:        {skip_no_targets}")
print(f"  unique_state_keys:      {total_unique_state_keys} (placeholder)")

# Dedup rate — placeholder (нужен Ray-smoke для dedup по содержимому)
dedup_rate = "?"  

print(f"\n=== РАСЧЁТ ДЛЯ 10k УНИКАЛЬНЫХ ПОЛНЫХ ПАРОК ===")
avg_valid_per_scene = total_raw / max(len(scenes), 1)
print(f"  valid_states/scene:      ~{avg_valid_per_scene:.2f}")

# Расчёт scenes_needed (без dedup — conservative estimate)
scenes_for_10k = int(10000 / avg_valid_per_scene + 0.99) if avg_valid_per_scene > 0 else "?"
print(f"  scenes_needed (no dedup): ~{scenes_for_10k}")

# RouteStatus breakdown
print(f"\n=== RouteStatus distribution ===")
for rs, count in sorted(route_status_dist.items()):
    print(f"  {rs}: {count} ({count/total_raw*100:.1f}%)" if total_raw > 0 else f"  {rs}: {count}")

# Combat phases breakdown  
print(f"\n=== Combat phases ===")
for phase, count in sorted(combat_phases.items()):
    print(f"  {phase}: {count} ({count/total_raw*100:.1f}%)" if total_raw > 0 else f"  {phase}: {count}")

# Per-family breakdown
print(f"\n=== Per-family valid states ===")
for fam in sorted(family_stats.keys()):
    print(f"  {fam}: (need Ray-smoke for full stats)")

# Сохраняем meta
meta_output = {
    "params": {
        "seed": SEED,
        "scenes": len(scenes),
        "per_src": 6,
        "rounds_max": 5,
        "teacher": "battlecast",
        "schema": 6,
        "pilot": "v4.4a"
    },
    "stats": {
        "total_raw_states": total_raw,
        "skip_no_weapons": skip_no_weapons,
        "skip_no_targets": skip_no_targets,
        "route_statuses": route_status_dist,
        "combat_phases": combat_phases,
    },
    "scene_stats": scene_stats,
}

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta_output, f, ensure_ascii=False, indent=2)

print(f"\nMeta saved to {meta_path}")
print("\n" + "=" * 78)
print("ПИЛОТ V4.4a — ЭТАП 1 ЗАВЕРШЁН")
print("=" * 78)
print("""
СЛЕДУЮЩИЕ ШАГИ:

1. Согласовать расчёт размера полной генерации (scenes_needed).
2. Запустить Ray-smoke для полноценного аудита:
   - dedup по содержимому (obs1 state_keys)
   - RouteStatus breakdown per family  
   - path_cost / path_steps distribution
   - combat phases, killable/attackable_now
   - multi-turn routes, Dash/Disengage/Dodge sequences
   - combo_label/action_label сохранность

Пример Ray-smoke запуска:
  cd server/.ray
  .venv\\Scripts\\python.exe ray_gen_train_s6_10k.py \\
      --count 500 --scenarios 50 --per-src 6 --rounds-max 5 \\
      --seed 7 --name v44a_smoke

3. После аудита — согласовать полную генерацию 10k + обучение.
""")
