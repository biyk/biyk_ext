# arent/audit_d8_backend.py — D8 audit: what backend actually serves policy.predict() in Foundry.
#
# Run FROM server/ with the interpreter that serves Flask, not the training venv:
#   server\.venv\Scripts\python.exe arent\audit_d8_backend.py
# The script changes nothing; it prints facts about backends, schema 6 and checkpoint transport.
# ASCII-only output: the production console is cp1251 and cannot print arrows/emoji.
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from arent import backend, net, paths  # noqa: E402


def _line(title: str) -> None:
    print(f"\n=== {title} ===")


def check_environment() -> None:
    _line("production interpreter environment")
    print("python:", sys.version.split()[0])
    print("available backends:", backend.available())
    for mod in ("torch", "numpy"):
        try:
            __import__(mod)
            print(f"{mod}: OK")
        except Exception as exc:  # noqa: BLE001
            print(f"{mod}: FAIL: {type(exc).__name__}: {exc}")


def check_schema_support() -> None:
    _line("schema support in net")
    print("KNOWN_SCHEMAS:", net.KNOWN_SCHEMAS)
    for schema in (5, 6):
        try:
            d = net.dims_for(schema)
            keys = [k for k in ("schema", "state", "cells", "targets", "weapons") if k in d]
            print(f"dims_for({schema}):", {k: d[k] for k in keys})
        except Exception as exc:  # noqa: BLE001
            print(f"dims_for({schema}): RAISES {type(exc).__name__}: {exc}")


def check_checkpoints() -> None:
    _line("checkpoints and their size")
    runs = os.path.join(paths.workspace(), "runs")
    if not os.path.isdir(runs):
        print("no runs/ dir")
        return
    rows = []
    for name in sorted(os.listdir(runs)):
        for fname in ("model_best.json", "model.json"):
            path = os.path.join(runs, name, fname)
            if os.path.exists(path):
                head = json.load(open(path, encoding="utf-8"))
                rows.append((name, head.get("schema"), head.get("backend"),
                             os.path.getsize(path) / 1024 / 1024))
                break
    for name, schema, kind, mb in rows:
        print(f"{name:24s} schema={schema} backend={kind} size={mb:.2f} MB")
    sizes = [mb for _n, _s, _k, mb in rows]
    if sizes:
        print(f"total: {len(sizes)} checkpoints, {min(sizes):.2f}-{max(sizes):.2f} MB")


def check_production_load() -> None:
    _line("production load path (backend.load_policy, kind=auto)")
    path = os.path.join(paths.workspace(), "runs", "route_s5_v1", "model_best.json")
    if not os.path.exists(path):
        print("route_s5_v1/model_best.json not found - skipped")
        return
    checkpoint = json.load(open(path, encoding="utf-8"))
    print("checkpoint: schema=", checkpoint.get("schema"),
          "backend=", checkpoint.get("backend"),
          "dims.state=", checkpoint.get("dims", {}).get("state"),
          "current dims_for(5).state=", net.dims_for(5)["state"])
    model = backend.load_policy(path)
    print("load_policy(kind=auto) ->", type(model).__name__)
    if type(model).__name__ != "PurePolicy":
        return
    width_ckpt = len(model.params["trunk1"][0])
    for width in (width_ckpt, net.dims_for(5)["state"]):
        sample = {"state": [0.0] * width, "mask": {}}
        for group in net.groups_for(5):
            sample[group] = [[0.0] * net.slot_size(group, 5)] * net.dims_for(5)[group]
            sample["mask"][group] = [1] * net.dims_for(5)[group]
        try:
            model.predict(sample)
            verdict = "silently computed" if width != width_ckpt else "ok"
        except Exception as exc:  # noqa: BLE001
            verdict = f"raised {type(exc).__name__}: {exc}"
        print(f"pure.predict(state={width}) with weights {width_ckpt}: {verdict}")


def bench_pure_conv() -> None:
    """Cost of a 33x33x9 conv encoder on pure CPython (no numpy)."""
    _line("pure CPython conv encoder cost")
    side, cin, f1, f2 = 33, 9, 16, 24

    def conv(inp, ih, iw, channels, weight, cout, stride=1, pad=1, k=3):
        oh = (ih + 2 * pad - k) // stride + 1
        ow = (iw + 2 * pad - k) // stride + 1
        out = [[[0.0] * cout for _ in range(ow)] for _ in range(oh)]
        for oy in range(oh):
            for ox in range(ow):
                acc = [0.0] * cout
                for ky in range(k):
                    iy = oy * stride - pad + ky
                    if iy < 0 or iy >= ih:
                        continue
                    for kx in range(k):
                        ix = ox * stride - pad + kx
                        if ix < 0 or ix >= iw:
                            continue
                        px = inp[iy][ix]
                        for c in range(channels):
                            v = px[c]
                            for f in range(cout):
                                acc[f] += v * weight[c][f][ky][kx]
                out[oy][ox] = acc
        return out

    grid = [[[1.0] * cin for _ in range(side)] for _ in range(side)]   # worst case: no zeros
    w1 = [[[[0.01] * 3 for _ in range(3)] for _ in range(f1)] for _ in range(cin)]
    w2 = [[[[0.01] * 3 for _ in range(3)] for _ in range(f2)] for _ in range(f1)]
    t0 = time.perf_counter()
    g1 = conv(grid, side, side, cin, w1, f1, stride=2)
    g2 = conv(g1, len(g1), len(g1[0]), f1, w2, f2, stride=1)
    flat = [v for row in g2 for px in row for v in px]
    t1 = time.perf_counter()
    print(f"conv 9->{f1} stride2: {len(g1)}x{len(g1[0])}x{f1}")
    print(f"conv {f1}->{f2} stride1: {len(g2)}x{len(g2[0])}x{f2}, flatten={len(flat)}")
    t2 = time.perf_counter()
    weights = [[0.001] * len(flat) for _ in range(256)]
    dense = [sum(x * w for x, w in zip(flat, row)) for row in weights]
    t3 = time.perf_counter()
    print(f"dense {len(flat)}->256: {t3 - t2:.3f} s (first output {dense[0]:.3f})")
    print(f"encoder + dense total (dense worst case): {t3 - t0:.3f} s")


if __name__ == "__main__":
    check_environment()
    check_schema_support()
    check_checkpoints()
    check_production_load()
    bench_pure_conv()
