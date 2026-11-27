# arent/torch_net.py — тот же политик, что pure_net, но на torch (CUDA на машине с 4060).
#
# Граф повторяет pure_net слой в слой, поэтому чекпойнт net.save читается обоими
# бэкендами: обучил на видеокарте — играет машина без torch. Пакет torch импортируется
# только когда он реально установлен (backend проверяет это сам).
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from arent import joint, net, spec6
from arent.net import GROUPS, groups_for

PAD = -1e30                      # вместо -inf: он остаётся конечным и не ломает sum


def _dist(logits: torch.Tensor, mask: torch.Tensor):
    """Замаскированное распределение: запрещённые слоты → вероятности 0 (после softmax).

    Общий примитив и для BC (step_batch), и для PPO (torch_rl.act/_eval): один и тот же
    закон головы. Возвращает (probs, logp).
    """
    masked = logits.masked_fill(mask == 0, PAD)
    logp = F.log_softmax(masked, dim=-1)
    return logp.exp(), logp


def _joint_batch(lcs: torch.Tensor, lts: torch.Tensor, lws: torch.Tensor,
                 legal: torch.Tensor):
    """Нормированный joint logπ по множеству допустимых троек: произведение голов + mask.

    lcs [B,P], lts [B,T], lws [B,W] — замаскированные log-softmax каждой головы; legal
    [B,P,T,W] — 1 на совместно допустимых тройках (arent/joint.py). Совместный закон:
    logπ(p,t,w) = Lc[p]+Lt[t]+Lw[w] − logZ, где logZ — logsumexp только по допустимым;
    недопустимые обнулены (PAD → exp=0). Возвращает (logπ [B,P,T,W], logZ [B]). Единая
    реализация для BC-потери и PPO (rollout==update==BC): torch_rl переимпортирует её сюда.
    """
    joint_t = lcs[:, :, None, None] + lts[:, None, :, None] + lws[:, None, None, :]
    joint_t = joint_t.masked_fill(legal == 0, PAD)
    logZ = torch.logsumexp(joint_t.reshape(joint_t.shape[0], -1), dim=1)      # [B]
    return joint_t - logZ[:, None, None, None], logZ


def _joint_batch_v5(lcs: torch.Tensor, lts: torch.Tensor, lws: torch.Tensor,
                    lms: torch.Tensor, legal: torch.Tensor):
    """4D joint logπ по допустимому множеству v5: (позиция × цель × оружие × манёвр).

    Разложение того же закона, что 3D _joint_batch, на четвёртое измерение: логит-сумма
    голов + маска legal [B,P,T,W,M]. Манёвр взаимоисключает атаку, и это УЖЕ зашито в A(s)
    (joint.legal_mask_v5 кладёт 1 только на (p, NT, NW, m) для манёвра и на (p, t, w, NONE)
    для атаки), поэтому здесь не нужна отдельная логика исключения — только broadcasting.
    Возвращает (logπ [B,P,T,W,M], logZ [B]).
    """
    joint_t = (lcs[:, :, None, None, None] + lts[:, None, :, None, None]
               + lws[:, None, None, :, None] + lms[:, None, None, None, :])
    joint_t = joint_t.masked_fill(legal == 0, PAD)
    logZ = torch.logsumexp(joint_t.reshape(joint_t.shape[0], -1), dim=1)      # [B]
    return joint_t - logZ[:, None, None, None, None], logZ


def _combo_batch(lts: torch.Tensor, las: torch.Tensor, combo_mask: torch.Tensor,
                 candidate_feat: Optional[torch.Tensor] = None,
                 lm_weight: Optional[torch.Tensor] = None):
    """logπ(t,a,m) с СОВМЕСТНОЙ условной нормировкой по 3D combo_mask (obs0, §8).

    Не произведение независимых softmax: logπ(t,a,m) = Lt[t]+La[a]+lm(t,a,m) − logZ,
    где lm — conditional scorer term из per-triple candidate route features (§7):
      lm(t,a,m) = W_m · feat[t,a,m,:]  ∈ R[M].

    Ось M не имеет отдельной головы (решение Stage 6): режим задаётся совместимостью
    действия, зашитой в маске. Conditional scorer использует candidate-specific route
    features [T,A,M,R=5] из предварительного расчёта, а НЕ маршрут учителя из obs1.

    `candidate_feat` [B,T,A,M,R=5] — path_exists/cost_norm/reachable/strategic/has_route; None → lm=0.
    `lm_weight` [n_modes, R=5] — learnable W_m; None → lm=0.
    """
    n_modes = int(combo_mask.shape[-1])
    R_feat = int(candidate_feat.shape[-1]) if candidate_feat is not None else 5
    lm_weight_r = int(lm_weight.shape[1]) if lm_weight is not None else R_feat
    # Единое целевое устройство — устройство логитов голов. Вычисления НЕ опускаются
    # на CPU: наоборот, все пришедшие tensors (включая learnable W_m) приводятся к
    # тому же устройству, где живёт модель. Parameter.to() сохраняет grad-связь.
    target = lts.device
    if las.device != target:
        las = las.to(target)
    if combo_mask.device != target:
        combo_mask = combo_mask.to(target)
    if candidate_feat is not None and candidate_feat.device != target:
        candidate_feat = candidate_feat.to(target)
    if lm_weight is not None and lm_weight.device != target:
        lm_weight = lm_weight.to(target)
    # Conditional scorer term: l_m(t,a,m) — per-triple, зависит от action и mode.
    joint_t = (lts[:, :, None, None] + las[:, None, :, None]).expand(
        -1, -1, -1, n_modes)
    if candidate_feat is not None and lm_weight is not None:
        # lm(t,a,m) = W_m[m,:] · feat[t,a,m,:] — scalar for each triple.
        # candidate_feat [B,T,A,M,R], W_m [n_modes, R] -> lm [B,T,A,M].
        lm = torch.einsum('mk,btamk->btam', lm_weight, candidate_feat)
    else:
        lm = None

    if lm is not None:
        joint_t = joint_t + lm  # [B,T,A,M] += [B,T,A,M]
    joint_t = joint_t.masked_fill(combo_mask == 0, PAD)
    logZ = torch.logsumexp(joint_t.reshape(joint_t.shape[0], -1), dim=1)     # [B]
    return joint_t - logZ[:, None, None, None], logZ


def _pairs_v6(batch: List[Dict[str, Any]]) -> List[tuple]:
    """Индексы ЦЕЛЫХ пар (obs0, obs1) в батче; внутри пары obs0 идёт первым.

    Ключ пары — `meta.pair` (пишет dataset.sample_one_v6). Fallback — scores.pair_key.
    Непарный пример валит шаг ValueError: combo_NLL без obs1 (или наоборот) не
    определён, и «доучивать половину objective» молча нельзя.
    """
    from arent.scores import pair_key
    groups: Dict[str, List[int]] = {}
    for i, sample in enumerate(batch):
        groups.setdefault(pair_key(sample), []).append(i)
    pairs: List[tuple] = []
    for key, items in groups.items():
        if len(items) != 2:
            raise ValueError(
                f"schema 6: пара {key}: {len(items)} пример(ов) вместо 2 — "
                "obs0/obs1 должны лежать в одном батче (режьте scores.pair_batches)")
        items.sort(key=lambda i: 0 if (batch[i].get("meta") or {}).get("phase") == "obs0" else 1)
        pairs.append((items[0], items[1]))
    return pairs


def _module(cfg: net.Config) -> torch.nn.Module:
    """Ствол по состоянию + по голове на группу слотов + линейная голова стоимости.

    Для schema 6 добавляется двухсвёрточный энкодер grid 33×33×9 → 8×8×16, затем flatten + concat с flat_state.
    """
    d = net.dims_for(cfg.schema)
    groups = groups_for(cfg.schema)
    s6 = int(cfg.schema) == 6
    layers = torch.nn.ModuleDict({
        "trunk1": torch.nn.Linear(d["state"] if not s6 else d.get("flat_state", 0) + 1024, cfg.hidden),
        "trunk2": torch.nn.Linear(cfg.hidden, cfg.head),
        "heads": torch.nn.ModuleDict({g: torch.nn.Linear(cfg.head + net.slot_size(g, cfg.schema), cfg.head)
                                      for g in groups}),
        "score": torch.nn.ModuleDict({g: torch.nn.Linear(cfg.head, 1) for g in groups}),
        "value": torch.nn.Linear(cfg.head, 1),
    })
    if s6:
        layers.add_module("conv1", torch.nn.Conv2d(9, 8, kernel_size=4, stride=2, padding=1))
        layers.add_module("conv2", torch.nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1))
    return layers


class TorchPolicy:
    """Батчевый обучаемый политик: logits по группам (маскированные) + стоимость линии."""

    name = "torch"

    def __init__(self, cfg: net.Config, params: Dict[str, Any] = None, device: str = None):
        self.cfg = cfg
        self.dims = net.dims_for(cfg.schema)
        self.ykey = net.y_key(cfg.schema)
        self._groups = groups_for(cfg.schema)
        cuda = torch.cuda.is_available()
        want = (device or "auto")
        self.device = torch.device("cuda" if want in ("auto", "cuda") and cuda else "cpu")
        torch.manual_seed(cfg.seed)
        self.layers = _module(cfg).to(self.device)
        # Conditional scorer weight: W_m [n_modes, R=5] — learnable mode-dependent term.
        n_modes_cfg = int(getattr(cfg, "modes", len(spec6.MODES)))
        self._combo_lm_w = torch.nn.Parameter(
            torch.zeros(n_modes_cfg, 5, device=self.device))  # init=0: все режимы равны при старте
        all_params = list(self.layers.parameters()) + [self._combo_lm_w]
        self.optim = torch.optim.Adam(all_params, lr=cfg.lr,
                                      weight_decay=cfg.weight_decay)
        if params is not None:
            self.set_params(params)

    # ------------------------------------------------------------------ параметры
    def set_params(self, params: Dict[str, Any]) -> None:
        """Веса из формата net.init_params (rows x cols — как у torch.Linear).

        Схема 6 строгая: без conv-ключей граф остался бы со случайным энкодером, поэтому
        такой чекпойнт отвергается явной ошибкой, а не загружается «наполовину».
        """
        conv_keys = ("conv1W", "conv1B", "conv2W", "conv2B")
        has_conv = all(k in params for k in conv_keys)
        if int(self.cfg.schema) == 6 and not has_conv:
            missing = [k for k in conv_keys if k not in params]
            raise ValueError(f"schema 6: чекпойнт без conv-слоёв {missing} — "
                             "пересоберите веса net.init_params(схема 6).")
        with torch.no_grad():
            self.layers["trunk1"].weight.copy_(_t(params["trunk1"]))
            self.layers["trunk1"].bias.copy_(_t(params["b1"]))
            self.layers["trunk2"].weight.copy_(_t(params["trunk2"]))
            self.layers["trunk2"].bias.copy_(_t(params["b2"]))
            self.layers["value"].weight.copy_(_t([params["valueW"]]))
            self.layers["value"].bias.copy_(_s(params["valueB"]))
            if has_conv:
                self.layers["conv1"].weight.copy_(_t4(params["conv1W"]))
                self.layers["conv1"].bias.copy_(_t(params["conv1B"]))
                self.layers["conv2"].weight.copy_(_t4(params["conv2W"]))
                self.layers["conv2"].bias.copy_(_t(params["conv2B"]))
            for group in self._groups:
                self.layers["heads"][group].weight.copy_(_t(params["headW"][group]))
                self.layers["heads"][group].bias.copy_(_t(params["headB"][group]))
                self.layers["score"][group].weight.copy_(_t([params["headU"][group]]))
                self.layers["score"][group].bias.copy_(_s(params["headUB"][group]))
            # Conditional scorer weight (schema 6+): optional, init=0 if missing.
            if "combo_lm_w" in params:
                w = torch.tensor(params["combo_lm_w"], dtype=torch.float32,
                                 device=self.device)
                self._combo_lm_w.data.copy_(w)

    @property
    def params(self) -> Dict[str, Any]:
        """Те же списки, что пишет/читает pure_net (float32 -> float, детачим)."""
        with torch.no_grad():
            out = {"trunk1": _l(self.layers["trunk1"].weight), "b1": _l(self.layers["trunk1"].bias),
                   "trunk2": _l(self.layers["trunk2"].weight), "b2": _l(self.layers["trunk2"].bias),
                   "valueW": _l(self.layers["value"].weight)[0],
                   "valueB": float(self.layers["value"].bias.item()),
                   "headW": {}, "headB": {}, "headU": {}, "headUB": {}}
            if int(self.cfg.schema) == 6:
                # Без conv-ключей save/load терял энкодер: чекпойнт схемы 6 обязан их нести.
                out["conv1W"] = _l4(self.layers["conv1"].weight)
                out["conv1B"] = _l(self.layers["conv1"].bias)
                out["conv2W"] = _l4(self.layers["conv2"].weight)
                out["conv2B"] = _l(self.layers["conv2"].bias)
                # Conditional scorer weight: [n_modes, 5] — learnable mode-dependent term.
                out["combo_lm_w"] = _l(self._combo_lm_w.detach())
            for group in self._groups:
                out["headW"][group] = _l(self.layers["heads"][group].weight)
                out["headB"][group] = _l(self.layers["heads"][group].bias)
                out["headU"][group] = _l(self.layers["score"][group].weight)[0]
                out["headUB"][group] = float(self.layers["score"][group].bias.item())
        return out

    # ------------------------------------------------------------------ прямой проход
    def _batch(self, samples: List[Dict[str, Any]]):
        state = torch.tensor([s["state"] for s in samples], dtype=torch.float32,
                             device=self.device)
        slots = {g: torch.tensor([s[g] for s in samples], dtype=torch.float32,
                                 device=self.device) for g in self._groups}
        masks = {g: torch.tensor([s["mask"][g] for s in samples], dtype=torch.float32,
                                 device=self.device) for g in self._groups}
        return state, slots, masks

    def _pass(self, state, slots, masks):
        s6 = int(self.cfg.schema) == 6
        if s6:
            # Schema 6: split flat+grid, conv grid → 1024, concat → trunk1
            d = self.dims
            flat_len = d.get("flat_state", 0)
            grid_flat = d.get("grid_flat", 9801)
            assert state.shape[1] == flat_len + grid_flat, \
                f"schema 6 state wrong length {state.shape[1]} expected {flat_len + grid_flat}"
            flat = state[:, :flat_len]           # [B, flat]
            grid = state[:, flat_len:]            # [B, grid_flat]
            # Reshape grid: [B, 9, 33, 33] -> conv1 -> [B, 8, 16, 16] -> conv2 -> [B, 16, 8, 8]
            grid_4d = grid.view(grid.shape[0], 9, 33, 33)
            conv_out = F.relu(self.layers["conv2"](F.relu(self.layers["conv1"](grid_4d))))
            conv_flat = conv_out.view(conv_out.shape[0], -1)   # [B, 1024]
            stem_input = torch.cat([flat, conv_flat], dim=1)   # [B, flat+1024]
            stem = F.relu(self.layers["trunk2"](F.relu(self.layers["trunk1"](stem_input))))
        else:
            stem = F.relu(self.layers["trunk2"](F.relu(self.layers["trunk1"](state))))
        logits = {}
        for group in self._groups:
            wide = stem.unsqueeze(1).expand(-1, slots[group].size(1), -1)
            hit = F.relu(self.layers["heads"][group](torch.cat([wide, slots[group]], dim=2)))
            raw = self.layers["score"][group](hit).squeeze(2)
            logits[group] = raw.masked_fill(masks[group] == 0, PAD)
        return logits, self.layers["value"](stem).squeeze(1)

    def head_logp(self, sample: Dict[str, Any]):
        """Полнодлинные log-softmax каждой головы + value: вход общего joint-декодера serving.

        Тот же примитив закона головы (_dist), что у BC-шага и PPO act/_eval: masked
        log-softmax по всем слотам; вне маски значения крайне отрицательные и joint-argmax
        их не выбирает (mask A(s) их всё равно исключает).
        Возвращает РОВНО (cells, targets, weapons, value) — для v2/3/4/5.
        """
        state, slots, masks = self._batch([sample])
        with torch.no_grad():
            logits, value = self._pass(state, slots, masks)
            vecs = {g: [float(x) for x in _dist(logits[g], masks[g])[1][0].tolist()]
                    for g in GROUPS}
        return vecs["cells"], vecs["targets"], vecs["weapons"], round(float(value.item()), 4)

    def all_head_logp(self, sample: Dict[str, Any]):
        """5-tuple (cells, targets, weapons, maneuvers, value) для v5 joint-декодера."""
        state, slots, masks = self._batch([sample])
        with torch.no_grad():
            logits, value = self._pass(state, slots, masks)
            vecs = {g: [float(x) for x in _dist(logits[g], masks[g])[1][0].tolist()]
                    for g in self._groups}
        return (vecs["cells"], vecs["targets"], vecs["weapons"], vecs["maneuvers"],
                round(float(value.item()), 4))

    def predict(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        state, slots, masks = self._batch([sample])
        with torch.no_grad():
            logits, value = self._pass(state, slots, masks)
            out: Dict[str, Any] = {"value": round(float(value.item()), 4)}
            for group in self._groups:
                row, ok = logits[group][0], sample["mask"][group]
                index = int(torch.argmax(row).item())
                allowed = index < len(ok) and ok[index]
                out[self.ykey[group]] = index if allowed else -1
                prob = F.softmax(row, dim=0)[index] if allowed else 0.0
                out[self.ykey[group] + "Prob"] = round(float(prob.item()), 4)
        return out

    def step_batch(self, batch: List[Dict[str, Any]], lr: float = None) -> Dict[str, Any]:
        """Совместный BC-шаг: NLL нормированного joint-политики + value MSE.

        Тот же закон, что у PPO (torch_rl._eval) и у инференса: logπ(a*|s) из
        _joint_batch поверх sample["legal"]. action_loss = mean_i( -logπ(a*_i) ) =
        mean_i( logZ_i - Σ_g Lg_g[a*_i] ). Градиент по логиту головы = joint-маргиналь -
        onehot, а не независимая softmax - onehot (этим loss отличается от суммы CE).
        Метка проходит joint.ensure_jointly_legal: нет маски / недопустимая -> ValueError.
        """
        if lr is not None:
            for group_ in self.optim.param_groups:
                group_["lr"] = lr
        if int(self.cfg.schema) == 6:
            return self._step_batch_v6(batch, lr=lr)
        if int(self.cfg.schema) >= 5:
            return self._step_batch_v5(batch)
        state, slots, masks = self._batch(batch)
        trip = [joint.ensure_jointly_legal(s, self.cfg.schema) for s in batch]   # (ip,it,iw)
        idx = {"cells": [x[0] for x in trip], "targets": [x[1] for x in trip],
               "weapons": [x[2] for x in trip]}
        targets = {g: torch.tensor(idx[g], dtype=torch.long, device=self.device)
                   for g in GROUPS}
        wanted = torch.tensor([float(s.get("value", 0.0)) for s in batch], dtype=torch.float32,
                              device=self.device)
        legal = torch.tensor([s["legal"] for s in batch], dtype=torch.float32,
                             device=self.device)                                # [B,P,T,W]
        self.optim.zero_grad(set_to_none=True)
        logits, value = self._pass(state, slots, masks)
        head = {g: _dist(logits[g], masks[g])[1] for g in GROUPS}                # log-softmax [B,size]
        logpi, _logZ = _joint_batch(head["cells"], head["targets"], head["weapons"], legal)
        ar = torch.arange(len(batch), device=self.device)
        action_loss = -logpi[ar, targets["cells"], targets["targets"], targets["weapons"]].mean()
        value_loss = F.mse_loss(value, wanted)
        # 0.5 — чтобы градиент был value_w * diff, как в pure_net._accumulate: иначе на
        # torch стоимость давит вдвое сильнее и метрики двух бэкендов несопоставимы.
        total = action_loss + 0.5 * self.cfg.value_w * value_loss
        total.backward()
        self.optim.step()
        # Diagnostic per head: независимая CE каждой головы (НЕ оптимизируется, только отчёт).
        parts = {self.ykey[g]: round(float(F.cross_entropy(logits[g], targets[g]).item()), 4)
                 for g in GROUPS}
        report = {"loss": round(float(total.item()), 4),
                  "value": round(float(value_loss.item()), 4)}
        report.update(parts)
        report["n"] = len(batch)
        return report

    def _step_batch_v6(self, batch: List[Dict[str, Any]], lr: float = None) -> Dict[str, Any]:
        """Schema 6 BC-шаг §8: combo_NLL(obs0) + joint_NLL(obs1) + value MSE.

        Батч обязан состоять из ЦЕЛЫХ пар (obs0, obs1) одного состояния — их режет
        scores.pair_batches. Раскладка objective:
          • obs0 (без маршрута): combo_NLL(target × weapon × mode) с СОВМЕСТНОЙ
            нормировкой по комбинациям, встречающимся хотя бы в одном ходе A(s)
            (маргиналь legal-маски по позиции и манёвру). Не среднее независимых CE.
          • obs1 (с маршрутом): полный 4D joint NLL по A(s), как _step_batch_v5.
          • value: MSE среднего двух проходов против ценности учителя.
        Непарный пример (или пара, разрезанная по батчам) -> ValueError.
        """
        if lr is not None:
            for group_ in self.optim.param_groups:
                group_["lr"] = lr
        pairs = _pairs_v6(batch)
        if not pairs:
            raise ValueError("schema 6: пустой батч — учить нечего")
        o0 = [batch[i] for i, _ in pairs]
        o1 = [batch[j] for _, j in pairs]
        state0, slots0, masks0 = self._batch(o0)
        state1, slots1, masks1 = self._batch(o1)
        # obs1 несёт действие текущего хода: полный joint-план (канонизация v5).
        trips = [joint.ensure_jointly_legal_v5(sample, self.cfg.schema) for sample in o1]
        idx = {"cells": [x[0] for x in trips], "targets": [x[1] for x in trips],
               "weapons": [x[2] for x in trips], "maneuvers": [x[3] for x in trips]}
        labels = {g: torch.tensor(idx[g], dtype=torch.long, device=self.device)
                  for g in self._groups}
        # obs0 несёт ТОЛЬКО стратегическую метку combo (target × weapon × mode).
        # Канонизация ensure_jointly_legal_v5 здесь запрещена: она обнулила бы target
        # при weapon=NONE (NO_BUDGET), потеряв намерение §8.
        total_t = int(self.dims["targets"])
        total_a = int(self.dims["weapons"])
        n_modes = int(self.dims.get("modes", len(spec6.MODES)))
        combo_t, combo_a, combo_m, combo_masks = [], [], [], []
        for sample in o0:
            mask = sample.get("combo_mask")
            if mask is None:
                raise ValueError(
                    f"schema 6: obs0 без combo_mask ({joint.example_id(sample)}) — "
                    "перегенерируйте выборку по контракту §8.")
            label = sample.get("combo_label") or {}
            combo_t.append(net.label_index(label.get("target", -1), total_t))
            combo_a.append(net.label_index(label.get("weapon", -1), total_a))
            combo_m.append(net.label_index(label.get("mode_index", 0), n_modes))
            combo_masks.append(mask)
        combo_ti = torch.tensor(combo_t, dtype=torch.long, device=self.device)
        combo_ai = torch.tensor(combo_a, dtype=torch.long, device=self.device)
        combo_mi = torch.tensor(combo_m, dtype=torch.long, device=self.device)
        combo_mask_t = torch.tensor(combo_masks, dtype=torch.float32,
                                    device=self.device)                 # [B,T,A,M]
        if combo_mask_t.dim() != 4:
            raise ValueError(
                f"schema 6: combo_mask должен быть 3D [T][A][M], получен ранг {combo_mask_t.dim()-1} — "
                "старые 2D-чекпойнты/датасеты несовместимы с combo rank 3.")
        wanted = torch.tensor([float(s.get("value", 0.0)) for s in o0],
                              dtype=torch.float32, device=self.device)
        legal1 = torch.tensor([s["legal"] for s in o1], dtype=torch.float32,
                              device=self.device)

        self.optim.zero_grad(set_to_none=True)
        logits0, value0 = self._pass(state0, slots0, masks0)
        logits1, value1 = self._pass(state1, slots1, masks1)
        ar = torch.arange(len(o0), device=self.device)

        # obs0: conditional scorer использует candidate-specific route features [T,A,M,R=5].
        # Каждая пара (t,a,m) имеет свой набор признаков из предварительного расчёта,
        # а не маршрут учителя из obs1. Хранятся как sample["candidate_route_feat"].
        cand_feats_b = []
        for b_idx in range(len(o0)):
            crf = o0[b_idx].get("candidate_route_feat")  # [T][A][M][R=5] or None
            if crf is not None:
                cand_feats_b.append(crf)
            else:
                T_a = int(self.dims["targets"])
                A_a = int(self.dims["weapons"])
                M_a = n_modes
                # Zero tensor [T,A,M,R=5] as fallback.
                cand_feats_b.append([[[[0.0]*5 for _ in range(M_a)] for _ in range(A_a)] for _ in range(T_a)])

        cand_feat_t = torch.tensor(cand_feats_b, dtype=torch.float32, device=self.device)  # [B,T,A,M,R]

        
        # obs0: conditional; separate mode head.
        head0 = {g: _dist(logits0[g], masks0[g])[1] for g in self._groups}

        combo_logp, _combo_z = _combo_batch(head0["targets"], head0["weapons"],
                                            combo_mask_t, cand_feat_t, self._combo_lm_w)
        combo_valid = combo_mask_t.reshape(len(o0), -1).sum(dim=1) > 0
        if bool(combo_valid.any()):
            inside = combo_mask_t[ar, combo_ti, combo_ai, combo_mi] > 0
            bad = combo_valid & ~inside
            if bool(bad.any()):
                rows = [int(i) for i in torch.nonzero(bad).reshape(-1)]
                raise ValueError(
                    "schema 6: combo_label вне combo_mask в строках "
                    f"{rows} — маска §4.4 не ослабляется ради метки.")
            per_pair = -combo_logp[ar, combo_ti, combo_ai, combo_mi]
            combo_loss = per_pair[combo_valid].mean()
        else:
            combo_loss = torch.zeros((), dtype=torch.float32, device=self.device)

        # obs1: полный совместный план (тот же закон, что serving/PPO).
        head1 = {g: _dist(logits1[g], masks1[g])[1] for g in self._groups}
        logpi, _logZ = _joint_batch_v5(head1["cells"], head1["targets"], head1["weapons"],
                                       head1["maneuvers"], legal1)
        joint_loss = -logpi[ar, labels["cells"], labels["targets"],
                            labels["weapons"], labels["maneuvers"]].mean()

        value_loss = F.mse_loss((value0 + value1) / 2, wanted)
        total = combo_loss + joint_loss + 0.5 * self.cfg.value_w * value_loss
        total.backward()
        self.optim.step()
        parts = {self.ykey[g]: round(float(F.cross_entropy(logits1[g], labels[g]).item()), 4)
                 for g in self._groups}
        report = {"loss": round(float(total.item()), 4),
                  "value": round(float(value_loss.item()), 4),
                  "combo": round(float(combo_loss.item()), 4),
                  "joint": round(float(joint_loss.item()), 4)}
        report.update(parts)
        report["n"] = len(batch)
        report["pairs"] = len(pairs)
        report["combo_pairs"] = int(combo_valid.sum().item())
        report["combo_skipped"] = len(o0) - report["combo_pairs"]
        return report

    def _step_batch_v5(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Совместный BC-шаг схемы 5: 4D joint NLL поверх legal [B,P,T,W,M] + value MSE.

        Тот же закон, что у PPO-act/инференса (torch_rl._eval, joint.decode_v5): logπ(a*|s) из
        _joint_batch_v5 поверх sample["legal"]. Метка учителя проходит joint.ensure_jointly_legal_v5
        (канон maneuver≠NONE ⇒ weapon=NONE ⇒ target=NONE + попадание в A(s)); недопустимая ->
        ValueError, чтобы в датасете не осталось размеченного вне menю хода. Градиент получает и
        maneuver-голова: на позитивном манёвре onehot по m ≠ NONE толкает её вероятность вверх.
        """
        state, slots, masks = self._batch(batch)
        trip = [joint.ensure_jointly_legal_v5(s, self.cfg.schema) for s in batch]  # (ip,it,iw,im)
        idx = {"cells": [x[0] for x in trip], "targets": [x[1] for x in trip],
               "weapons": [x[2] for x in trip], "maneuvers": [x[3] for x in trip]}
        targets = {g: torch.tensor(idx[g], dtype=torch.long, device=self.device)
                   for g in self._groups}
        wanted = torch.tensor([float(s.get("value", 0.0)) for s in batch], dtype=torch.float32,
                              device=self.device)
        legal = torch.tensor([s["legal"] for s in batch], dtype=torch.float32,
                             device=self.device)                              # [B,P,T,W,M]
        self.optim.zero_grad(set_to_none=True)
        logits, value = self._pass(state, slots, masks)
        head = {g: _dist(logits[g], masks[g])[1] for g in self._groups}        # log-softmax [B,size]
        logpi, _logZ = _joint_batch_v5(head["cells"], head["targets"], head["weapons"],
                                       head["maneuvers"], legal)
        ar = torch.arange(len(batch), device=self.device)
        action_loss = -logpi[ar, targets["cells"], targets["targets"],
                             targets["weapons"], targets["maneuvers"]].mean()
        value_loss = F.mse_loss(value, wanted)
        total = action_loss + 0.5 * self.cfg.value_w * value_loss
        total.backward()
        self.optim.step()
        parts = {self.ykey[g]: round(float(F.cross_entropy(logits[g], targets[g]).item()), 4)
                 for g in self._groups}
        report = {"loss": round(float(total.item()), 4),
                  "value": round(float(value_loss.item()), 4)}
        report.update(parts)
        report["n"] = len(batch)
        return report


def _t(rows: List[Any]) -> torch.Tensor:
    """Вложенный список -> 2D-тензор, плоский список -> 1D (bias), скаляр -> _s."""
    if isinstance(rows, list) and rows and not isinstance(rows[0], list):
        return torch.tensor([float(x) for x in rows], dtype=torch.float32)
    return torch.tensor([[float(x) for x in row] for row in rows], dtype=torch.float32)


def _t4(rows: List[Any]) -> torch.Tensor:
    """4D вес свёртки [out, in, kh, kw] -> тензор(torch.float32)."""
    return torch.tensor(
        [[[[float(x) for x in k] for k in h] for h in w] for w in rows],
        dtype=torch.float32)


def _l4(tensor: torch.Tensor) -> List[Any]:
    """4D тензор -> вложенные списки float [out][in][kh][kw] (формат net.init_params)."""
    def deep(obj):
        if isinstance(obj, list):
            return [deep(x) for x in obj]
        return float(obj)
    return deep(tensor.detach().cpu().tolist())


def _s(value: Any) -> torch.Tensor:
    """Скалярный параметр формата -> тензор из одного элемента (bias у Linear(.,1))."""
    return torch.tensor([float(value)], dtype=torch.float32)


def _l(tensor: torch.Tensor) -> List[Any]:
    """Тензор -> вложенные списки float (1D остаётся 1D)."""
    rows = tensor.detach().cpu().tolist()
    return rows if rows and isinstance(rows[0], list) else rows
