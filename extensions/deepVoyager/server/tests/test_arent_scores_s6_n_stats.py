# tests/test_arent_scores_s6_n_stats.py — проверка корректности n_joint/n_combo для schema 6.
#
# Ключевые свойства (проверяем программно, а не «на глазок» из summary.json):
#   1. n_combo  учитывает ТОЛЬКО obs0 строки с непустым combo_mask в позиции метки.
#   2. n_joint  учитывает ТОЛЬКО obs1 строки с legal=True.
#   3. При NO_BUDGET целевая тройка (stay_cell, NONE_target, NONE_weapon) лежит внутри
#      legal-маски → NO_BUDGET-пример включается в joint_NLL (как и должно по §8).
#   4. При ROUTE_BLOCKED / NO_GOAL_CELLS combo_mask пустой → obs0 исключаем из combo_NLL;
#      obs1 всё ещё считается в joint_NLL если legal=True.
#   5. Формула даёт n_combo <= n_joint при любой выборке (в каждой паре obs0 либо пустой
#      combo_mask, либо полный — но obs1 всегда считается если legal есть).
#
# Smoke-датасет route_s6_contract_smoke имеет ровно такую ситуацию (n_combo < n_joint на
# train, n_combo == n_joint на val), которую и проверяем ниже через фактический dataset.

import pytest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]        # deepVoyager/server
DATA_DIR   = SERVER_DIR / "arent" / "data" / "samples"


def _load_jsonl(path: Path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                import json
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def smoke_pairs():
    """Загружаем smoke датасет route_s6_contract_smoke как list[dict] (obs0+obs1 вместе)."""
    p = DATA_DIR / "route_s6_contract_smoke.jsonl"
    assert p.exists(), f"{p} не найден — прогоните make_smoke_s6.py"
    return _load_jsonl(p)


class TestNStatsSmokeDataset:
    def test_n_combo_counts_obs0_nonempty_mask(self, smoke_pairs):
        """n_combo = количество obs0 строк, где combo_mask непустая."""
        from arent.scores import metrics
        from arent import backend, net

        cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
        model = backend.build(cfg, kind="torch")

        combos = [s for s in smoke_pairs
                  if (s.get("meta") or {}).get("phase") == "obs0"
                  and bool(s.get("combo_label"))
                  and any(bool(row) for row in (s.get("combo_mask") or []))]
        joints = [s for s in smoke_pairs
                  if (s.get("meta") or {}).get("phase") == "obs1"
                  and s.get("legal")]

        rep = metrics(model, smoke_pairs)
        assert rep["n_combo"] == len(combos), (
            f"n_combo={rep['n_combo']}, ожидалось {len(combos)}; "
            f"obs0 с непустым маской: {[s['meta']['arena'] for s in combos]}")
        assert rep["n_joint"] == len(joints), (
            f"n_joint={rep['n_joint']}, ожидалось {len(joints)}; "
            f"obs1 legal: {[s['meta']['arena'] for s in joints]}")

    def test_train_vs_val_n_stats_follow_grouped_split(self, smoke_pairs):
        """Групповой сплит 85/15 даёт n_combo/train != n_joint/train только при наличии
        маршрутных статусов, дающих пустую combo_mask (ROUTE_BLOCKED, NO_GOAL_CELLS)."""
        from arent.splitting import split_grouped
        from arent.scores import metrics
        from arent import backend, net
        cfg = net.Config(schema=6, hidden=8, head=4, seed=7)
        model = backend.build(cfg, kind="torch")

        train, val, report = split_grouped(smoke_pairs, frac=0.85, seed=7)

        tr = metrics(model, train)
        va = metrics(model, val)

        # TRAIN: есть ROUTE_BLOCKED + NO_GOAL_CELLS => n_combo < n_joint
        assert tr["n_combo"] <= tr["n_joint"], \
            f"train: n_combo={tr['n_combo']} > n_joint={tr['n_joint']}; ожидаемо n_combo <= n_joint"
        # VAL: один статус pair_032 => n_combo == n_joint
        assert va["n_combo"] == va["n_joint"], \
            f"val: n_combo={va['n_combo']} != n_joint={va['n_joint']}"

        # Конкретные числа smoke (17 пар, 1 группа в val):
        # TRAIN: 11 пар → obs0 с непустой маской и допустимым индексом = 9, obs1 legal = 11
        #   2 пары ROUTE_BLOCKED/NO_GOAL_CELLS → пустая combo_mask → ислючаются из combo_NLL
        # VAL: 6 пар  → все легальны, n_combo=n_joint=6
        assert tr["n_combo"] == 9 and tr["n_joint"] == 11, \
            f"train n_combo/n_joint: {tr['n_combo']}/{tr['n_joint']}"
        assert va["n_combo"] == 6 and va["n_joint"] == 6, \
            f"val n_combo/n_joint: {va['n_combo']}/{va['n_joint']}"

    def test_no_budget_still_joins_joint_nll(self, smoke_pairs):
        """NO_BUDGET obs1 строки имеют legal=True (stay, NONE, NONE) и включаются в joint.
        При этом combo_label.mode может быть 'melee'/'ranged' (режим стратегии сохраняется),
        а целевая тройка (target=NONE_SLOT, weapon=NONE_SLOT) лежит внутри legal-маски."""
        no_budget_obs1 = [s for s in smoke_pairs
                          if (s.get("meta") or {}).get("phase") == "obs1"
                          and s.get("legal")
                          and (s.get("y") or {}).get("target", 0) < 0
                          and (s.get("y") or {}).get("weapon", 0) < 0]
        assert len(no_budget_obs1) >= 1, "нет NO_BUDGET obs1 в smoke"
        from arent.joint import ensure_jointly_legal_v5
        for s in no_budget_obs1:
            ip, it, iw, im = ensure_jointly_legal_v5(s, 6)
            assert it == len(s["targets"]) - 1 and iw == len(s["weapons"]) - 1, \
                f"NO_BUDGET target/weapon должны быть NONE_SLOT, got target={it}, weapon={iw}"