# stage6_gate_full.py — честный гейт Этапа 6: route_s5_v3 (pathMarked) vs route_s5_v1.
#
# Воспроизводит РОВНО ту генерацию, что делал GPU-воркер (.ray/train_route_on_gpu.py):
#   scenario_sources(50, seed=7) -> generate(count=400, per_src=3, rounds_max=2,
#   include_arenas=True, use_live=False, schema=5, build_route=True)
# и РОВНО тот val-сплит, что делал train.run: splitting.split_grouped(samples, cfg.val_frac, cfg.seed).
#
# Базовая модель v1 обучена на тех же `~` на grid, но БЕЗ бинарного признака pathMarked
# (state=501). Поэтому для неё из state=502 убирается ровно один признак — pathMarked,
# индекс 24 (me-блок идёт первым, pathMarked — последний в ME_FEATURES).
import os
import sys
import time

sys.path.insert(0, ".")

from arent import backend, dataset, net, spec5, splitting
from arent.scores import metrics, by_source
from arent.teachers import DEFAULT_TEACHER

SERVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(SERVER, "arent", "stage6_gate_report.md")

V3 = os.path.join(SERVER, "arent", "runs", "route_s5_v3", "model_best.json")
V1 = os.path.join(SERVER, "arent", "runs", "route_s5_v1", "model_best.json")

PATH_MARKED_INDEX = 24  # me-блок первый, pathMarked последний в spec.ME_FEATURES


def strip_pathmark(state_502):
    """state=502 (с pathMarked) -> state=501 (без него): удалить ровно индекс 24."""
    return state_502[:PATH_MARKED_INDEX] + state_502[PATH_MARKED_INDEX + 1:]


def has_route(sample):
    grid = sample.get("state", [])[-121:]
    return 6.0 in grid          # GRID_LETTERS['~'] == 6.0


def evaluate(model_path, samples, label, say):
    model = backend.load_policy(model_path, kind="auto")
    m = metrics(model, samples)
    for key in ("joint_nll", "joint_decode_accuracy", "cell", "target", "weapon", "n", "n_joint"):
        say("  %-10s %-22s %s" % (label, key, m.get(key)))
    return m


def main():
    out = []

    def say(line=""):
        print(line)
        out.append(line)

    cfg = net.default_config()
    say("=== Stage 6 Gate (FULL): route_s5_v3 vs route_s5_v1 ===")
    say("cfg: schema=%s val_frac=%s seed=%s hidden=%s head=%s" % (
        spec5.SCHEMA, cfg.val_frac, cfg.seed, cfg.hidden, cfg.head))
    say()

    # 1) Ровно как GPU-воркер: независимые сцены + арены, без live
    say("[1] scenario_sources(50, seed=7)")
    pool, manifest = dataset.scenario_sources(50, cfg.seed)
    say("    валидных сцен: %d" % len(pool))
    say("[2] dataset.generate(count=400, per_src=3, rounds_max=2, build_route=True)")
    t0 = time.monotonic()
    samples, stats = dataset.generate(
        count=400, seed=cfg.seed, per_src=3, rounds_max=2,
        teacher=DEFAULT_TEACHER, scenario_pool=pool, scenario_manifest=manifest,
        include_arenas=True, use_live=False, schema=spec5.SCHEMA, build_route=True,
    )
    say("    сгенерировано %d за %.1f c, пропущено %d, групп %s" % (
        len(samples), time.monotonic() - t0,
        sum(stats.get("skip", {}).values()), stats.get("groups")))
    route = [s for s in samples if has_route(s)]
    say("    с маршрутом '~': %d (%.0f%%)" % (len(route), 100.0 * len(route) / max(1, len(samples))))
    say()

    # 2) Ровно тот же сплит, что в train.run
    train_set, val, split_report = splitting.split_grouped(samples, cfg.val_frac, cfg.seed)
    val_route = [s for s in val if has_route(s)]
    say("[3] split_grouped(frac=%.2f, seed=%d): train=%d val=%d groups=%s" % (
        cfg.val_frac, cfg.seed, len(train_set), len(val), split_report.get("groups_total")))
    say("    val с маршрутом: %d; train с маршрутом: %d" % (
        len(val_route), sum(1 for s in train_set if has_route(s))))
    say()

    # 3) v3 на валидации как есть (state=502, pathMarked)
    if val:
        lens = {len(s["state"]) for s in val}
        stripped = {len(strip_pathmark(s["state"])) for s in val}
        say("    sanity: len(state)=%s, после удаления pathMarked=%s" % (sorted(lens), sorted(stripped)))
        assert lens == {502} and stripped == {501}, "state layout изменился — проверь индекс pathMarked"

    say("[4] route_s5_v3 (state=502, с pathMarked):")
    m3 = evaluate(V3, val, "v3", say)
    say()

    # 4) v1 на тех же примерах, но state=501 (pathMarked удалён)
    say("[5] route_s5_v1 (state=501, pathMarked удалён из state):")
    val_v1 = []
    for s in val:
        s2 = dict(s)
        s2["state"] = strip_pathmark(s["state"])
        val_v1.append(s2)
    m1 = evaluate(V1, val_v1, "v1", say)
    say()

    # 5) Подвыборка только маршрутных примеров — там скилл и должен давать эффект
    say("[6] только val-примеры с маршрутом '~' (n=%d):" % len(val_route))
    if val_route:
        mr3 = metrics(backend.load_policy(V3, kind="auto"), val_route)
        val_route_v1 = []
        for s in val_route:
            s2 = dict(s)
            s2["state"] = strip_pathmark(s["state"])
            val_route_v1.append(s2)
        mr1 = metrics(backend.load_policy(V1, kind="auto"), val_route_v1)
        for key in ("joint_nll", "joint_decode_accuracy", "cell", "target", "weapon"):
            say("  %-10s %-22s %s" % ("v1/route", key, mr1.get(key)))
        for key in ("joint_nll", "joint_decode_accuracy", "cell", "target", "weapon"):
            say("  %-10s %-22s %s" % ("v3/route", key, mr3.get(key)))
    else:
        mr3 = mr1 = {}
    say()

    # 6) Итог
    say("=" * 68)
    say("ИТОГ (один grouped val-сплит из той же генерации, n=%d)" % len(val))
    say("=" * 68)
    hdr = "  %-20s | %12s | %12s | %8s" % ("metric", "route_s5_v1", "route_s5_v3", "diff")
    say(hdr)
    say("  " + "-" * 62)

    def line(name, a, b):
        if a is None or b is None:
            say("  %-20s | %12s | %12s | %8s" % (name, a, b, "-"))
        else:
            say("  %-20s | %12.4f | %12.4f | %+8.4f" % (name, a, b, b - a))

    line("joint_nll", m1["joint_nll"], m3["joint_nll"])
    line("decode_acc", m1["joint_decode_accuracy"], m3["joint_decode_accuracy"])
    line("cell_acc", m1["cell"], m3["cell"])
    line("target_acc", m1["target"], m3["target"])
    line("weapon_acc", m1["weapon"], m3["weapon"])
    say()
    say("  на маршрутных примерах (n=%d):" % len(val_route))
    if val_route:
        line("joint_nll_route", mr1["joint_nll"], mr3["joint_nll"])
        line("decode_acc_route", mr1["joint_decode_accuracy"], mr3["joint_decode_accuracy"])
    else:
        say("  (нет маршрутных примеров в val)")
    say()
    say("  v3 лучше по joint_nll: %s" % (m3["joint_nll"] < m1["joint_nll"]))
    say("  v3 лучше по decode_acc: %s" % (m3["joint_decode_accuracy"] > m1["joint_decode_accuracy"]))
    say("  ВАЖНО: v3 выбирался по этому же val (model_best по val.joint_nll), поэтому его NLL")
    say("  смещён в свою пользу; у v1 такого преимущества нет. Отдельного test-сплита нет.")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\nreport: %s" % REPORT)


if __name__ == "__main__":
    main()
