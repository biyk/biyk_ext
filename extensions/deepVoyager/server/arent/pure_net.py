# arent/pure_net.py — политика на чистом python: тот же граф, что у torch_net.
#
# Нужна ровно для двух вещей: обучить небольшую модель там, где torch не установлен
# (на этой машине), и играть чекпойнтом, собранным на видеокарте: формат параметров
# общий (net.init_params), поэтому файл весов переносится между бэкендами.
# Ствол relu, голова группы = relu([ствол ; вектор слота]) -> скаляр, стоимость —
# линейная по стволу. Градиенты рукописные, шаг — SGD с моментумом.
import math
from typing import Any, Dict, List

from arent import joint, net
from arent.net import GROUPS, groups_for, masked_argmax

PAD = -1e30     # как в torch_net: вне маски слот получает крайне отрицательный logp


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _relu(v: List[float]) -> List[float]:
    return [x if x > 0.0 else 0.0 for x in v]


def _lin(rows: List[List[float]], bias: List[float], x: List[float]) -> List[float]:
    return [b + _dot(row, x) for row, b in zip(rows, bias)]


def _softmax(values: List[float]) -> List[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def _logp_map(logits):
    """(allowed, log-softmax-значения) каждой головы -> {group: {slot: logp}}."""
    out, allowed = {}, {}
    for group, (slots, values) in logits.items():
        probs = _softmax(values)
        out[group] = {i: math.log(max(pr, 1e-30)) for i, pr in zip(slots, probs)}
        allowed[group] = slots
    return out, allowed


def _combo_nonempty(mask) -> bool:
    """Есть ли хотя бы одна легальная тройка в 3D combo_mask [T][A][M]."""
    return bool(mask) and any(any(any(cell for cell in row) for row in ta) for ta in mask)


def _conv2d(x: List[float], w: List[List[List[List[float]]]], b: List[float],
            in_ch: int, out_ch: int, size: int, k: int = 4, s: int = 2,
            p: int = 1) -> List[float]:
    """Свёртка без внешних зависимостей: channel-major вход/выход, как у torch.

    x — плоский вход [in_ch][size][size] (channel-major), w — [out][in][k][k],
    b — [out]. Возвращает плоский [out_ch][out][out], out = (size+2p-k)//s+1.
    Порядок обхода ровно тот же, что у Conv2d/`view(B, -1)` в torch_net, поэтому
    flatten(conv2) читается как [oc][oh][ow] бит-в-бит.
    """
    out = (size + 2 * p - k) // s + 1
    if out <= 0:
        raise ValueError(f"conv: вход {size} меньше ядра {k} при padding={p}")
    if len(x) != in_ch * size * size:
        raise ValueError(f"conv: ожидалось {in_ch * size * size} значений входа "
                         f"({in_ch}×{size}×{size}), получено {len(x)}")
    if len(w) != out_ch or len(b) != out_ch:
        raise ValueError(f"conv: вес/смещение не совпадают с out_ch={out_ch}")
    plane = size * size
    res = [0.0] * (out_ch * out * out)
    for oc in range(out_ch):
        woc, base = w[oc], oc * out * out
        for oh in range(out):
            h0 = oh * s - p
            for ow in range(out):
                w0 = ow * s - p
                total = b[oc]
                for ic in range(in_ch):
                    wic = woc[ic]
                    xic = ic * plane
                    for kh in range(k):
                        ih = h0 + kh
                        if ih < 0 or ih >= size:
                            continue
                        xrow = xic + ih * size
                        wrow = wic[kh]
                        for kw in range(k):
                            iw = w0 + kw
                            if 0 <= iw < size:
                                total += wrow[kw] * x[xrow + iw]
                res[base + oh * out + ow] = total
    return res


def _conv_shape(size: int, k: int = 4, s: int = 2, p: int = 1) -> int:
    return (size + 2 * p - k) // s + 1


def _zeros_like(obj: Any) -> Any:
    """Зеркало структуры параметров под градиенты и моментум (списки, словари, скаляры).

    Рекурсивно: conv-веса — 4D [out][in][k][k], плоское копирование «как для 2D»
    ломает структуру и тихо даёт неверные градиенты.
    """
    if isinstance(obj, dict):
        return {k: _zeros_like(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_zeros_like(v) for v in obj]
    return 0.0


def _conv2d_backward(dout: List[float], x: List[float], w: List[List[List[List[float]]]],
                     b: List[float], size: int, k: int = 4, s: int = 2,
                     p: int = 1):
    """Обратный проход свёртки из _conv2d: (dx, dw, db).

    dout — градиент по flatten(conv_out) [out_ch][out][out]; x — flatten входа
    [in_ch][size][size]; w/b — те же веса, что и в прямом проходе. Порядок обхода
    зеркален _conv2d, поэтому индексы сходятся бит-в-бит сConv2d из torch.
    """
    out_ch, in_ch = len(w), len(w[0])
    out = (size + 2 * p - k) // s + 1
    dx = [0.0] * (in_ch * size * size)
    dw = [[[[0.0] * k for _ in range(k)] for _ in range(in_ch)] for _ in range(out_ch)]
    db = [0.0] * out_ch
    plane, oplane = size * size, out * out
    for oc in range(out_ch):
        woc, dwoc = w[oc], dw[oc]
        base = oc * oplane
        for oh in range(out):
            h0 = oh * s - p
            for ow in range(out):
                g = dout[base + oh * out + ow]
                if not g:
                    continue
                db[oc] += g
                w0 = ow * s - p
                for ic in range(in_ch):
                    wic, dwic = woc[ic], dwoc[ic]
                    xic = ic * plane
                    for kh in range(k):
                        ih = h0 + kh
                        if ih < 0 or ih >= size:
                            continue
                        xrow, wrow, dwrow = xic + ih * size, wic[kh], dwic[kh]
                        for kw in range(k):
                            iw = w0 + kw
                            if 0 <= iw < size:
                                xi = xrow + iw
                                dwrow[kw] += g * x[xi]
                                dx[xi] += g * wrow[kw]
    return dx, dw, db


class PurePolicy:
    """Прямой проход + рукописный backward + SGD с моментумом (батч = сумма градиентов)."""

    name = "pure"

    def __init__(self, cfg: net.Config, params: Dict[str, Any] = None):
        self.cfg = cfg
        self.dims = net.dims_for(cfg.schema)
        self.ykey = net.y_key(cfg.schema)
        self._groups = groups_for(cfg.schema)
        self.params = params if params is not None else net.init_params(cfg)
        self.grad = _zeros_like(self.params)
        self.vel = _zeros_like(self.params)

    def _stem_input(self, state: List[float], conv_cache=None) -> List[float]:
        """Вход trunk1: для схем 2–5 это сам state (бит-в-бит как раньше).

        Для схемы 6 раскладка state = [flat_state ; grid 33×33×9 в channel-major], и
        вход ствола = flat_state + flatten(conv2(relu(conv1(grid)))), т.е. ровно то же,
        что делает torch_net._pass. Любое несовпадение ширин — явная ошибка: молча
        скормить conv-слою плоский вектор значило бы предсказывать мусор.
        """
        if int(self.cfg.schema) != 6:
            return state
        d, p = self.dims, self.params
        flat = int(d.get("flat_state", 0))
        grid_flat = int(d.get("grid_flat", 0))
        want = flat + grid_flat
        if len(state) != want:
            raise ValueError(
                f"schema 6: длина state {len(state)} != flat_state+grid_flat={want} "
                f"(flat_state={flat}, grid_flat={grid_flat}). Пересоберите наблюдение "
                f"encode_v6.observation6 / чекпойнт схемы 6.")
        missing = [k for k in ("conv1W", "conv1B", "conv2W", "conv2B") if k not in p]
        if missing:
            raise ValueError(f"schema 6: в весах нет свёрточных слоёв {missing} — "
                             "чекпойнт собран старым net.init_params без conv.")
        size = int(d.get("grid_size", 33))
        grid = list(state[flat:])
        c1pre = _conv2d(grid, p["conv1W"], p["conv1B"], 9, 8, size)
        c1 = _relu(c1pre)
        c2pre = _conv2d(c1, p["conv2W"], p["conv2B"], 8, 16, _conv_shape(size))
        c2 = _relu(c2pre)
        stem = list(state[:flat]) + c2
        rows = len(p["trunk1"])
        width = len(p["trunk1"][0]) if rows else 0
        if width != len(stem):
            raise ValueError(
                f"schema 6: trunk1 ждёт {width} входов, а flat+conv даёт {len(stem)} "
                f"(flat_state={flat}, conv_out={len(c2)}). Проверьте dims/чекпойнт.")
        if conv_cache is not None:
            # Промежуточные значения нужны только BC-шагу (обратный проход conv);
            # инференс их не создаёт.
            conv_cache.append({"grid": grid, "c1pre": c1pre, "c1": c1,
                               "c2pre": c2pre, "c2": c2, "flat": flat, "size": size})
        return stem

    def forward(self, sample: Dict[str, Any], conv_cache=None):
        """Состояние -> (а1, ствол, logits по группам, стоимость). Слоты вне маски не считаем.

        conv_cache (необязательный список) наполняется промежуточными тензорами
        свёрточного энкодера схемы 6 — они нужны BC-шагу для обратного прохода.
        """
        p = self.params
        a1pre = _lin(p["trunk1"], p["b1"], self._stem_input(sample["state"], conv_cache))
        a1 = _relu(a1pre)
        z2 = _lin(p["trunk2"], p["b2"], a1)
        t = _relu(z2)
        logits, cache = {}, {}
        for group in self._groups:
            rows, bias = p["headW"][group], p["headB"][group]
            head, ub = p["headU"][group], p["headUB"][group]
            allowed, values, kept = [], [], {}
            for i, (vec, ok) in enumerate(zip(sample[group], sample["mask"][group])):
                if not ok:
                    continue
                u_in = t + list(vec)
                h_in = _lin(rows, bias, u_in)
                values.append(ub + _dot(head, _relu(h_in)))
                kept[i] = (u_in, h_in)
                allowed.append(i)
            logits[group] = (allowed, values)
            cache[group] = kept
        value = p["valueB"] + _dot(p["valueW"], t)
        return a1pre, a1, z2, t, logits, cache, value

    def head_logp(self, sample: Dict[str, Any]):
        """Полнодлинные log-softmax каждой головы + value: вход общего joint-декодера serving.

        Тот же закон головы, что у обучения: softmax берётся по masked-слотам forward (те же
        allowed, что в _accumulate/joint NLL), вне маски — PAD. joint.argmax читает эти векторы
        по индексам слотов и никогда не трогает PAD-позиции (они не входят в A(s)).
        Возвращает РОВНО (cells, targets, weapons, value) — для v2/3/4/5. Maneuver-логи
        доступны только через all_head_logp.
        """
        *_, logits, _cache, value = self.forward(sample)
        totals = joint.group_totals(self.cfg.schema)
        vecs: Dict[str, List[float]] = {}
        for group in GROUPS:
            allowed, values = logits[group]
            vec = [PAD] * totals[group]
            if allowed:
                for i, p in zip(allowed, _softmax(values)):
                    vec[i] = math.log(max(p, 1e-30))
            vecs[group] = vec
        return vecs["cells"], vecs["targets"], vecs["weapons"], round(float(value), 4)

    def all_head_logp(self, sample: Dict[str, Any]):
        """5-tuple (cells, targets, weapons, maneuvers, value) — для v5 joint-декодера."""
        *_, logits, _cache, value = self.forward(sample)
        totals = joint.group_totals_v5(self.cfg.schema)
        vecs: Dict[str, List[float]] = {}
        for group in self._groups:
            allowed, values = logits[group]
            vec = [PAD] * totals[group]
            if allowed:
                for i, p in zip(allowed, _softmax(values)):
                    vec[i] = math.log(max(p, 1e-30))
            vecs[group] = vec
        return (vecs["cells"], vecs["targets"], vecs["weapons"], vecs["maneuvers"],
                round(float(value), 4))

    def predict(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        *_, logits, _cache, value = self.forward(sample)
        out: Dict[str, Any] = {"value": round(value, 4)}
        for group in self._groups:
            allowed, values = logits[group]
            best = masked_argmax(values, [1] * len(values)) if allowed else -1
            out[self.ykey[group]] = allowed[best] if best >= 0 else -1
            out[self.ykey[group] + "Prob"] = round(_softmax(values)[best], 4) if best >= 0 else 0.0
        return out

    def step_batch(self, batch: List[Dict[str, Any]], lr: float = None) -> Dict[str, Any]:
        """Один шаг оптимизатора по батчу: сумма градиентов, потом обновление.

        Схема 6 — парный BC-шаг: combo_NLL(obs0) + joint_NLL(obs1) + value MSE,
        с обратным проходом через conv-энкодер. Батч обязан содержать целые пары
        (см. torch_net._pairs_v6 / scores.pair_batches).
        """
        if int(self.cfg.schema) == 6:
            return self._step_batch_v6(batch, lr=lr)
        report = {"loss": 0.0, "value": 0.0}
        for group in self._groups:
            report[self.ykey[group]] = 0.0
        for sample in batch:
            self._accumulate(sample, report)
        n = max(1, len(batch))
        self._update((lr if lr is not None else self.cfg.lr) / n)
        scaled = {k: round(v / n, 4) for k, v in report.items()}
        scaled["n"] = n
        return scaled

    # ── SCHEMA 6: парный BC-шаг (combo + joint + conv) ───────────────────────────
    def _step_batch_v6(self, batch: List[Dict[str, Any]], lr: float = None) -> Dict[str, Any]:
        """Тот же objective, что torch_net._step_batch_v6, на чистом python.

        Батч — целые пары obs0+obs1 (ключ scores.pair_key). Градиенты накапливаются
        уже НОРМИРОВАННЫМИ (combo — среднее по валидным парам, joint/value — по
        всем парам), поэтому обновление идёт с обычным lr, без деления на n.
        """
        from arent.scores import pair_key
        buckets: Dict[str, List[int]] = {}
        for i, sample in enumerate(batch):
            buckets.setdefault(pair_key(sample), []).append(i)
        pairs: List[tuple] = []
        for key, items in buckets.items():
            if len(items) != 2:
                raise ValueError(
                    f"schema 6: пара {key}: {len(items)} пример(ов) вместо 2 — "
                    "obs0/obs1 должны лежать в одном батче (режьте scores.pair_batches)")
            items.sort(key=lambda i: 0 if (batch[i].get("meta") or {}).get("phase") == "obs0" else 1)
            pairs.append((items[0], items[1]))
        if not pairs:
            raise ValueError("schema 6: пустой батч — учить нечего")

        n_pairs = len(pairs)
        n_valid = sum(1 for i0, _i1 in pairs if _combo_nonempty(batch[i0].get("combo_mask")))
        acc = {"pairs": n_pairs, "n_valid": n_valid, "combo_valid": 0,
               "combo_sum": 0.0, "joint_sum": 0.0, "value_sum": 0.0}
        for i0, i1 in pairs:
            self._accumulate_v6_pair(batch[i0], batch[i1], acc)
        self._update(lr if lr is not None else self.cfg.lr)

        combo = acc["combo_sum"] / acc["combo_valid"] if acc["combo_valid"] else 0.0
        joint = acc["joint_sum"] / n_pairs
        value = acc["value_sum"] / n_pairs
        report = {"loss": round(combo + joint + 0.5 * self.cfg.value_w * value, 4),
                  "value": round(value, 4), "combo": round(combo, 4),
                  "joint": round(joint, 4), "n": len(batch), "pairs": n_pairs,
                  "combo_pairs": acc["combo_valid"],
                  "combo_skipped": n_pairs - acc["combo_valid"]}
        return report

    def _accumulate_v6_pair(self, s0: Dict[str, Any], s1: Dict[str, Any],
                            acc: Dict[str, Any]) -> None:
        """Одна пара: combo_NLL(obs0) + joint_NLL(obs1) + value, плюс backward."""
        p, g = self.params, self.grad
        totals = joint.group_totals_v5(self.cfg.schema)
        n_pairs, n_valid = acc["pairs"], max(1, acc["n_valid"])
        cc0, cc1 = [], []
        a1pre0, a1_0, z2_0, t0, logits0, cache0, value0 = self.forward(s0, cc0)
        a1pre1, a1_1, z2_1, t1, logits1, cache1, value1 = self.forward(s1, cc1)
        lp0, allowed0 = _logp_map(logits0)
        lp1, allowed1 = _logp_map(logits1)
        dt0, dt1 = [0.0] * len(t0), [0.0] * len(t1)

        # ── obs0: совместная 3D-комбинация target × action × mode ──────────────
        mask = s0.get("combo_mask")
        if mask is None:
            raise ValueError(
                f"schema 6: obs0 без combo_mask ({joint.example_id(s0)}) — "
                "перегенерируйте выборку по контракту combo rank 3.")
        T, A, M = totals["targets"], totals["weapons"], int(self.dims["modes"])
        label = s0.get("combo_label") or {}
        ti = net.label_index(label.get("target", -1), T)
        ai = net.label_index(label.get("weapon", -1), A)
        mi = net.label_index(label.get("mode_index", 0), M)
        # Candidate route features [T][A][M][R=5] from s0 (pre-computed, not obs1).
        crf = s0.get("candidate_route_feat")  # [T][A][M][R=5] or None
        if crf is None:
            T_a = int(self.dims["targets"])
            A_a = int(self.dims["weapons"])
            M_a = M
            crf = [[[[0.0]*5 for _ in range(M_a)] for _ in range(A_a)] for _ in range(T_a)]
        # W_m from params: [n_modes, R=5], init=zero.
        lm_w = self.params.get("combo_lm_w", [[0.0]*5 for _ in range(M)])
        n_modes_actual = len(lm_w)
        R_feat = 5
        # Compute lm[t,a,m] = sum_k W_m[m,k] * feat[t,a,m,k] — per-triple candidate features.
        lm_table3d = []  # [T][A][M]
        for t_idx in range(len(crf)):
            row_a = []
            for a_idx in range(len(crf[t_idx])):
                row_m = []
                for m_idx in range(n_modes_actual):
                    val = sum(lm_w[m_idx][k] * crf[t_idx][a_idx][m_idx][k]
                              for k in range(R_feat))
                    row_m.append(val)
                row_a.append(row_m)
            lm_table3d.append(row_a)
        triples, top = [], float("-inf")
        for t in range(min(len(mask), T)):
            for a in range(min(len(mask[t]), A)):
                for m in range(min(len(mask[t][a]), M)):
                    if not mask[t][a][m]:
                        continue
                    lm_val = lm_table3d[t][a][m] if t < len(lm_table3d) and a < len(lm_table3d[t]) and m < n_modes_actual else 0.0
                    u = lp0["targets"].get(t, PAD) + lp0["weapons"].get(a, PAD) + lm_val
                    triples.append((t, a, m, u))
                    top = max(top, u)
        if triples:
            exps = [math.exp(u - top) for _t, _a, _m, u in triples]
            ssum = sum(exps) or 1e-30
            logz = top + math.log(ssum)
            nll_val = (logz
                       - (lp0["targets"].get(ti, PAD) + lp0["weapons"].get(ai, PAD)
                          + lm_table3d[ti][ai][mi] if ti < len(lm_table3d) and ai < len(lm_table3d[ti]) and mi < n_modes_actual else 0.0))
            acc["combo_sum"] += nll_val
            acc["combo_valid"] += 1
            mt, ma = {}, {}
            for (t, a, _m, _u), e in zip(triples, exps):
                pr = e / ssum
                mt[t] = mt.get(t, 0.0) + pr
                ma[a] = ma.get(a, 0.0) + pr
            scale = 1.0 / n_valid
            for i in allowed0["targets"]:
                d = (mt.get(i, 0.0) - (1.0 if i == ti else 0.0)) * scale
                if d:
                    self._slot_backward("targets", cache0["targets"][i], d, dt0)
            for i in allowed0["weapons"]:
                d = (ma.get(i, 0.0) - (1.0 if i == ai else 0.0)) * scale
                if d:
                    self._slot_backward("weapons", cache0["weapons"][i], d, dt0)
            # Gradient dNLL/dW_m[k] = E_pr[feat[t,a,m,k]] - feat[label,k].
            # Отрицание label-члена критично: без него pure не совпадает с autograd torch
            # (table expected − actual). Label-троица та же, что в nll_val выше.
            lm_grad = [[0.0]*5 for _ in range(n_modes_actual)]
            for (t, a, m_val, _u), e in zip(triples, exps):
                pr_tam = e / ssum  # probability of this triple
                for k_idx in range(5):
                    lm_grad[m_val][k_idx] += pr_tam * crf[t][a][m_val][k_idx]
            if (ti < len(crf) and ai < len(crf[ti])
                    and mi < len(crf[ti][ai]) and mi < n_modes_actual):
                label_feat = crf[ti][ai][mi]
                for k_idx in range(5):
                    lm_grad[mi][k_idx] -= label_feat[k_idx]
            self.grad.setdefault("combo_lm_w", [[0.0]*5 for _ in range(n_modes_actual)])
            for m_idx in range(n_modes_actual):
                for k_idx in range(5):
                    self.grad["combo_lm_w"][m_idx][k_idx] += lm_grad[m_idx][k_idx] * scale

        # ── obs1: полный 4D joint NLL по A(s) ──────────────────────────────────
        ip, it, iw, im = joint.ensure_jointly_legal_v5(s1, self.cfg.schema)
        legal = s1["legal"]
        P, W, Mm = totals["cells"], totals["weapons"], totals["maneuvers"]
        quads, top = [], float("-inf")
        for pp, rowp in enumerate(legal[:P]):
            for tt, rowt in enumerate(rowp[:T]):
                for ww, roww in enumerate(rowt[:W]):
                    for mm, ok in enumerate(roww[:Mm]):
                        if not ok:
                            continue
                        u = (lp1["cells"].get(pp, PAD) + lp1["targets"].get(tt, PAD)
                             + lp1["weapons"].get(ww, PAD) + lp1["maneuvers"].get(mm, PAD))
                        quads.append((pp, tt, ww, mm, u))
                        top = max(top, u)
        if not quads:
            raise ValueError(f"пример {joint.example_id(s1)}: A(s) пуста — пустая нормировка")
        exps = [math.exp(u - top) for _p, _t, _w, _m, u in quads]
        ssum = sum(exps) or 1e-30
        logz = top + math.log(ssum)
        labels = (("cells", ip), ("targets", it), ("weapons", iw), ("maneuvers", im))
        nll = logz - sum(lp1[grp].get(idx, PAD) for grp, idx in labels)
        acc["joint_sum"] += nll
        marg = {grp: {} for grp in self._groups}
        for (pp, tt, ww, mm, _u), e in zip(quads, exps):
            pr = e / ssum
            for grp, idx in (("cells", pp), ("targets", tt), ("weapons", ww), ("maneuvers", mm)):
                marg[grp][idx] = marg[grp].get(idx, 0.0) + pr
        wanted = dict(labels)
        scale = 1.0 / n_pairs
        for grp in self._groups:
            wi = wanted[grp]
            for i in allowed1[grp]:
                d = (marg[grp].get(i, 0.0) - (1.0 if i == wi else 0.0)) * scale
                if d:
                    self._slot_backward(grp, cache1[grp][i], d, dt1)

        # ── value: MSE среднего двух проходов ──────────────────────────────────
        diff = (value0 + value1) / 2.0 - float(s0.get("value", 0.0))
        acc["value_sum"] += diff * diff
        dv = self.cfg.value_w * diff / (2.0 * n_pairs)
        for t, dt in ((t0, dt0), (t1, dt1)):
            for j in range(len(p["valueW"])):
                g["valueW"][j] += dv * t[j]
                dt[j] += dv * p["valueW"][j]
            g["valueB"] += dv

        # ── ствол + свёрточный энкодер (обратный проход в grid) ────────────────
        for sample, cc, dt, a1pre, a1, z2 in (
                (s0, cc0[0], dt0, a1pre0, a1_0, z2_0),
                (s1, cc1[0], dt1, a1pre1, a1_1, z2_1)):
            flat = cc["flat"]
            stem = list(sample["state"][:flat]) + cc["c2"]
            dx = self._trunk_backward(stem, a1pre, a1, z2, dt)
            self._conv_backward(dx, cc, g)

    def _conv_backward(self, dx_stem: List[float], cc: Dict[str, Any], g: Dict[str, Any]) -> None:
        """Пустить градиент ствола через relu→conv2→relu→conv1 в веса энкодера."""
        flat, size = cc["flat"], cc["size"]
        d2 = [dx_stem[flat + i] if cc["c2pre"][i] > 0.0 else 0.0
              for i in range(len(cc["c2pre"]))]
        dx1, dw2, db2 = _conv2d_backward(d2, cc["c1"], self.params["conv2W"],
                                         self.params["conv2B"], _conv_shape(size))
        d1 = [dx1[i] if cc["c1pre"][i] > 0.0 else 0.0 for i in range(len(dx1))]
        _dx0, dw1, db1 = _conv2d_backward(d1, cc["grid"], self.params["conv1W"],
                                          self.params["conv1B"], size)
        for key, dw, db in (("conv2W", dw2, db2), ("conv1W", dw1, db1)):
            gw = g[key]
            for oc in range(len(dw)):
                for ic in range(len(dw[oc])):
                    for kh in range(len(dw[oc][ic])):
                        row = gw[oc][ic][kh]
                        for kw in range(len(row)):
                            row[kw] += dw[oc][ic][kh][kw]
        for key, db in (("conv2B", db2), ("conv1B", db1)):
            gb = g[key]
            for oc in range(len(db)):
                gb[oc] += db[oc]

    def _accumulate(self, sample: Dict[str, Any], report: Dict[str, float]) -> None:
        if int(self.cfg.schema) >= 5:
            raise NotImplementedError(
                f"_accumulate (BC) для схемы {int(self.cfg.schema)} требует "
                "joint/парного loss; используйте torch-пайплайн (Этап 7).")
        a1pre, a1, z2, t, logits, cache, value = self.forward(sample)
        p, g = self.params, self.grad
        dt = [0.0] * len(t)
        # Совместный BC-лог: тот же нормированный joint по A(s), что у torch_net/PPO.
        # Метка проходит general validation (есть legal + принадлежит A(s)) -> ip,it,iw.
        ip, it, iw = joint.ensure_jointly_legal(sample, self.cfg.schema)
        legal = sample["legal"]
        totals = joint.group_totals(self.cfg.schema)
        wanted = {"cells": ip, "targets": it, "weapons": iw}
        lp: Dict[str, Dict[int, float]] = {}
        allowed_map: Dict[str, List[int]] = {}
        for group in self._groups:
            allowed, values = logits[group]
            probs = _softmax(values)
            lp[group] = {i: math.log(max(pr, 1e-30)) for i, pr in zip(allowed, probs)}
            allowed_map[group] = allowed
        Lc, Lt, Lw = lp["cells"], lp["targets"], lp["weapons"]
        exps: List[float] = []
        triples = []
        top = float("-inf")
        for pos in range(totals["cells"]):
            row = legal[pos]
            for tt in range(totals["targets"]):
                wl = row[tt]
                for ww in range(totals["weapons"]):
                    if wl[ww] and pos in Lc and tt in Lt and ww in Lw:
                        u = Lc[pos] + Lt[tt] + Lw[ww]
                        triples.append((pos, tt, ww, u))
                        if u > top:
                            top = u
        if not triples:
            raise ValueError(f"пример {joint.example_id(sample)}: A(s) не покрывает "
                             "размеченные слоты — пустая нормировка")
        for pos, tt, ww, u in triples:
            exps.append(math.exp(u - top))
        ssum = sum(exps) or 1e-30
        logZ = top + math.log(ssum)
        mc, mt, mw = {}, {}, {}
        for (pos, tt, ww, _u), e in zip(triples, exps):
            pr = e / ssum                                    # joint-вероятность тройки
            mc[pos] = mc.get(pos, 0.0) + pr
            mt[tt] = mt.get(tt, 0.0) + pr
            mw[ww] = mw.get(ww, 0.0) + pr
        marg = {"cells": mc, "targets": mt, "weapons": mw}
        report["loss"] += logZ - (Lc[ip] + Lt[it] + Lw[iw])   # joint NLL демонстрационного действия
        for group in self._groups:
            report[self.ykey[group]] += -lp[group][wanted[group]]   # вклад головы (диагностика)
        # dNLL/d(логит) = joint-маргиналь − onehot (независимые softmax-члены сокращаются).
        for group in self._groups:
            m = marg[group]
            wi = wanted[group]
            for i in allowed_map[group]:
                delta = m.get(i, 0.0) - (1.0 if i == wi else 0.0)
                if delta:
                    self._slot_backward(group, cache[group][i], delta, dt)
        diff = value - float(sample.get("value", 0.0))
        dv = self.cfg.value_w * diff
        report["value"] += abs(diff)
        report["loss"] += 0.5 * self.cfg.value_w * diff * diff
        vw = p["valueW"]
        gv = g["valueW"]
        for j in range(len(vw)):
            gv[j] += dv * t[j]
            dt[j] += dv * vw[j]
        g["valueB"] += dv
        self._trunk_backward(sample["state"], a1pre, a1, z2, dt)

    def _slot_backward(self, group: str, kept: Any, delta: float, dt: List[float]) -> None:
        """Градиенты головы по слоту: dlogit=delta, дальше relu([ствол ; вектор])."""
        u_in, h_in = kept
        p, g = self.params, self.grad
        head, rows = p["headU"][group], p["headW"][group]
        gu, gb, gw = g["headU"][group], g["headB"][group], g["headW"][group]
        g["headUB"][group] += delta
        for r in range(len(h_in)):
            if h_in[r] <= 0.0:
                continue
            dh = delta * head[r]              # dL/d(до relu) слоя головы
            gu[r] += delta * h_in[r]          # dL/d headU[r] = delta * relu(h_in[r])
            gb[r] += dh
            grow, wrow = gw[r], rows[r]
            for c, value in enumerate(u_in):
                grow[c] += dh * value
            for j in range(len(dt)):
                dt[j] += dh * wrow[j]

    def _trunk_backward(self, state, a1pre, a1, z2, dt) -> List[float]:
        """Градиент ствола; возвращает dL/d(state) — для v6 это flat+conv-вход.

        Возврат не ломает старые схемы (там результат игнорируется), а схеме 6
        позволяет пустить градиент дальше в свёрточный энкодер.
        """
        p, g = self.params, self.grad
        dz2 = [dt[j] if z2[j] > 0.0 else 0.0 for j in range(len(dt))]
        g2, g1 = g["trunk2"], g["trunk1"]
        da1 = [0.0] * len(a1)
        for r in range(len(g2)):
            if not dz2[r]:
                continue
            grow, wrow = g2[r], p["trunk2"][r]
            g["b2"][r] += dz2[r]
            for c in range(len(grow)):
                grow[c] += dz2[r] * a1[c]
                da1[c] += dz2[r] * wrow[c]
        dx = [0.0] * len(state)
        for r in range(len(g1)):
            d = da1[r] * (1.0 if a1pre[r] > 0.0 else 0.0)
            if not d:
                continue
            g["b1"][r] += d
            grow, wrow = g1[r], p["trunk1"][r]
            for c in range(len(grow)):
                grow[c] += d * state[c]
                dx[c] += d * wrow[c]
        return dx

    def _update(self, lr: float) -> None:
        p, g, v = self.params, self.grad, self.vel
        wd = self.cfg.weight_decay
        for key in ("trunk1", "trunk2"):
            for i, row in enumerate(p[key]):
                self._sgd(row, g[key][i], v[key][i], lr, wd)
        for key in ("b1", "b2", "valueW"):
            self._sgd(p[key], g[key], v[key], lr, wd)
        for group in self._groups:
            for i, row in enumerate(p["headW"][group]):
                self._sgd(row, g["headW"][group][i], v["headW"][group][i], lr, wd)
            self._sgd(p["headB"][group], g["headB"][group], v["headB"][group], lr, wd)
            self._sgd(p["headU"][group], g["headU"][group], v["headU"][group], lr, wd)
            p["headUB"][group], v["headUB"][group] = self._sgd_scalar(
                p["headUB"][group], g["headUB"][group], v["headUB"][group], lr, wd)
            g["headUB"][group] = 0.0
        # Свёрточный энкодер схемы 6: веса 4D [out][in][k][k], шаг по последнему
        # измерению обычным _sgd. Без этого conv-градиент считается, но не применяется.
        for key in ("conv1W", "conv2W"):
            if key not in p:
                continue
            for oc in range(len(p[key])):
                for ic in range(len(p[key][oc])):
                    for kh in range(len(p[key][oc][ic])):
                        self._sgd(p[key][oc][ic][kh], g[key][oc][ic][kh],
                                  v[key][oc][ic][kh], lr, wd)
        for key in ("conv1B", "conv2B"):
            if key in p:
                self._sgd(p[key], g[key], v[key], lr, wd)
        p["valueB"], v["valueB"] = self._sgd_scalar(p["valueB"], g["valueB"], v["valueB"], lr, wd)
        g["valueB"] = 0.0
        # Conditional scorer weight: [n_modes, 5] — update each row with _sgd.
        if "combo_lm_w" in p and "combo_lm_w" in g:
            for m_idx in range(len(p["combo_lm_w"])):
                self._sgd(p["combo_lm_w"][m_idx], g["combo_lm_w"][m_idx], v["combo_lm_w"][m_idx], lr, wd)
    def _sgd(self, w: List[float], gw: List[float], vw: List[float], lr: float, wd: float) -> None:
        m = self.cfg.momentum
        for i in range(len(w)):
            vw[i] = m * vw[i] + gw[i] + wd * w[i]
            w[i] -= lr * vw[i]
            gw[i] = 0.0

    def _sgd_scalar(self, w: float, gw: float, vw: float, lr: float, wd: float):
        v = self.cfg.momentum * vw + gw + wd * w
        return w - lr * v, v
