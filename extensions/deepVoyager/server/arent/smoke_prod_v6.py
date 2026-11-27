# arent/smoke_prod_v6.py — production-smoke схемы 6.
#
# Цель §7 v1: один проход с реальным маршрутом — `play.act` строит `PathModule.route`
# к ближайшему живому врагу и подаёт obs1 в сеть; полный двухпроходный §7 (pinned combo,
# obs0 фиксирует цель/оружие) — отдельный блокер перед 10k, поэтому явно помечен
# result["route"]["pinned_combo"] = False.
#
# Запуск (оба окружения):
#   arent\.venv\Scripts\python.exe arent\smoke_prod_v6.py   # torch-эталон + чекпойнт
#   .venv\Scripts\python.exe arent\smoke_prod_v6.py         # pure, без torch
#
# Проверяем: модель схемы 6 с conv-слоями играется pure-бэкендом, откат torch→pure
# громкий (fallback_reason), route-канал доходит до сети (phase=obs1), предсказание
# легально, pure и torch на одних весах дают одинаковый ответ.
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from arent import backend, dataset, net, play, paths, spec6
from planner.context import BattleContext

RUNS = paths.runs_dir()
NAME = "smoke_prod_v6"
CKPT = os.path.join(RUNS, NAME, "model.json")


def _scene_with_enemy():
    """Детерминированная боеспособная сцена схемы 6 (scenario_sources seed=7)."""
    pool, _ = dataset.scenario_sources(6, seed=7)
    for _name, payload in pool:
        ctx = BattleContext.from_payload(payload)
        if ctx.weapons and [t for t in ctx.hostile_targets() if t.is_alive]:
            return payload
    return None


def _real_capture():
    """Самый крупный реальный capture (data/payloads/captures) — production-снимок."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = glob.glob(os.path.join(here, "data", "payloads", "captures", "*.json"))
    if not files:
        return None
    path = max(files, key=os.path.getsize)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return raw.get("payload") or raw


def run_prod(payload: dict, kind: str = "auto") -> dict:
    """Один прогон play.act по payload: ответ + бэкенд + маршрут + фаза."""
    model = backend.load_policy(CKPT, kind=kind)
    t0 = time.monotonic()
    result = play.act(model, payload)
    took = time.monotonic() - t0
    return {
        "backend": getattr(model, "loaded_as", kind),
        "expected_kind": getattr(model, "expected_kind", kind),
        "fallback_reason": getattr(model, "fallback_reason", None),
        "schema": result["schema"],
        "phase": result["phase"],
        "label": result["y"],
        "value": result["value"],
        "joint_prob": result["joint"]["prob"],
        "route": result["route"],
        "actions": result["actions"],
        "n_plans": result["counts"]["cells"],
        "n_targets": result["counts"]["targets"],
        "n_weapons": result["counts"]["weapons"],
        "took_ms": round(took * 1000, 1),
    }


def _check_prod(res: dict, budget: float) -> None:
    assert res["schema"] == spec6.SCHEMA, f"schema {res['schema']}"
    assert res["phase"] == "obs1", "маршрут должен попасть в obs1"
    assert res["route"] is not None, "маршрут есть в ответе"
    assert res["route"]["target"], "маршрут привязан к цели"
    assert res["route"]["pinned_combo"] is False, "v1: без pinned-комбо"
    assert res["route"]["status"] in {"route_found", "no_budget", "already_in_goal"}
    assert res["route"]["mode"] in {"melee", "ranged"}
    assert 0 <= res["label"]["plan"] < res["n_plans"]
    assert -1 <= res["label"]["target"] < res["n_targets"] + 1
    assert -1 <= res["label"]["weapon"] < res["n_weapons"] + 1
    dirs = [a["conf"]["direction"] for a in res["actions"]
            if a["action"] == "move" and a["conf"].get("direction")]
    assert len(dirs) <= budget, "бюджет движения не превышен"


def main() -> int:
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch_available = backend.torch_ready()
    print(f"smoke_prod_v6: torch={'да' if torch_available else 'нет'}, checkpoint={CKPT}")

    payload = _scene_with_enemy()
    assert payload, "нужна боеспособная сцена из scenario_sources"
    budget = float(BattleContext.from_payload(payload).speed_steps)

    if torch_available:
        cfg = net.Config(schema=6, hidden=16, head=8, seed=11)
        model = backend.build(cfg, kind="torch", device="cpu")
        net.save(model, CKPT)
        print(f"чекпойнт: {CKPT} ({net.param_count(cfg)} весов, schema=6)")
    else:
        assert os.path.exists(CKPT), ("нет чекпойнта — запустите на arent-.venv "
                                      "и скопируйте runs/smoke_prod_v6/ сюда")

    res = run_prod(payload, kind="auto")
    print(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True))
    _check_prod(res, budget)
    print(f"production play OK: backend={res['backend']}, phase={res['phase']}, "
          f"{res['took_ms']} мс")

    if torch_available:
        pure = run_prod(payload, kind="pure")
        torch_res = run_prod(payload, kind="torch")
        assert pure["label"] == torch_res["label"], \
            f"pure {pure['label']} != torch {torch_res['label']}"
        assert abs(pure["value"] - torch_res["value"]) <= 1e-4, \
            f"pure value {pure['value']} != torch {torch_res['value']}"
        assert pure["route"] == torch_res["route"]
        print("паритет pure↔torch OK")
    else:
        assert res["backend"] == "pure"
        assert res["fallback_reason"], "откат должен быть громким (fallback_reason)"
        print(f"откат torch→pure loud: {res['fallback_reason']}")

    capture = _real_capture()
    if capture is not None:
        cap = run_prod(capture, kind="auto")
        print(f"реальный capture: backend={cap['backend']}, phase={cap['phase']}, "
              f"actions={len(cap['actions'])}, {cap['took_ms']} мс")
        assert cap["schema"] == spec6.SCHEMA
        assert cap["phase"] in {"obs0", "obs1"}

    print("smoke_prod_v6: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
