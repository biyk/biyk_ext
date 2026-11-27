# arent/scores.py — метрики качества политика и разбивка по состояниям.
#
# Вынесено из train.py, чтобы сам цикл обучения оставался компактным. Тесты и отчёты
# ссылаются на них как на train.metrics / train.by_source (re-export в train.py).
#
# ЭТАП 8: семантика метрик согласована с objective и serving. BC минимизирует joint NLL
# (logπ по A(s)), serving выбирает joint argmax по A(s) — значит и отбор чекпойпта меряет
# ЭТИ же величины по ВСЕЙ выборке (не по последнему батчу):
#  • joint_nll                  — средняя -logπ правильного действия по совместному закону
#                                 (logZ по A(s) минус сумма masked log-softmax голов);
#                                 МЕНЬШЕ = ЛУЧШЕ, основной критерий отбора;
#  • joint_decode_accuracy      — доля примеров, где ДЕТЕТЕРМИНИРОВАННЫЙ joint argmax по
#                                 A(s) (тот же joint.argmax, что играет в serving) угадал
#                                 метку; БОЛЬШЕ = ЛУЧШЕ, сопутствующая метрика;
#  • independent_baseline_accuracy — старый «joint» = все три НЕЗАВИСИМЫЙ argmax голов
#                                 одновременно равны метке. Чистая диагностика: serving
#                                 так больше не выбирает, по этому числу чекпойпт НЕ судят;
#  • value_mse / value_mae      — стоимость отдельно от action loss (в критерий не входит);
#  • cell/target/weapon         — по-slotовая accuracy независимых голов (диагностика).
import math
from typing import Any, Dict, List, Optional

from arent import joint, net
from arent.net import GROUPS, y_index


def _joint_bits(model: Any, sample: Dict[str, Any], schema: int):
    """(joint_nll, decode_угадал) для одного примера — единая формула для метрик и тестов."""
    legal = sample["legal"]
    if int(schema) >= 5:
        # v5+: 4D A(s) (позиция × цель × оружие × манёвр). Тройка ensure_jointly_legal
        # игнорировала maneuver и падала на 4D-маске — метрика обязана считать тот же
        # закон, что обучение и serving.
        ip, it, iw, im = joint.ensure_jointly_legal_v5(sample, schema)
        lcs, lts, lws, lms, _v = model.all_head_logp(sample)
        nll = joint.logz_v5(legal, lcs, lts, lws, lms) - (
            lcs[ip] + lts[it] + lws[iw] + lms[im])
        pick = joint.argmax_v5(legal, lcs, lts, lws, lms, schema)
        ok = int(pick.get("plan", -1) == ip and pick.get("target") == it
                 and pick.get("weapon") == iw and pick.get("maneuver") == im)
        return nll, ok
    ip, it, iw = joint.ensure_jointly_legal(sample, schema)
    lcs, lts, lws, _v = model.head_logp(sample)
    nll = joint.logz(legal, lcs, lts, lws) - (lcs[ip] + lts[it] + lws[iw])
    pick = joint.argmax(legal, lcs, lts, lws, schema)
    yk = net.y_key(schema)
    ok = int(pick[yk["cells"]] == ip and pick["target"] == it and pick["weapon"] == iw)
    return nll, ok


def combo_lm_table(candidate_feat: Any, lm_weight: Any,
                   t_n: int, a_n: int, n_modes: int) -> Optional[List[List[List[float]]]]:
    """lm[t][a][m] = W_m · CRF[t,a,m] — ОДНА формула для метрик и serving.

    Тренировочный путь (torch_net._combo_batch / pure_net._accumulate_v6_pair) считает
    тот же скаляр; здесь он нужен, чтобы метрика и production-chooser не «упрощали»
    функцию до lts[t]+lws[a]. Возвращает None, когда весов или признаков нет (тогда
    слагаемое lm = 0 и формула вырождается в старую — обратная совместимость).
    """
    if not candidate_feat or not lm_weight:
        return None
    table = [[[0.0] * n_modes for _ in range(a_n)] for _ in range(t_n)]
    for t in range(min(t_n, len(candidate_feat))):
        row_a = candidate_feat[t] or []
        for a in range(min(a_n, len(row_a))):
            row_m = row_a[a] or []
            for m in range(min(n_modes, len(lm_weight))):
                feat = row_m[m] if m < len(row_m) else ()
                w = lm_weight[m] or ()
                table[t][a][m] = sum(float(w[k]) * float(feat[k])
                                     for k in range(min(len(w), len(feat))))
    return table


def _combo_bits(model: Any, sample: Dict[str, Any]):
    """(combo_nll, decode_угадал) по стратегической метке obs0 (§8, combo rank 3).

    Условная нормировка — совместная по 3D combo_mask [T][A][M]; отдельной mode-головы
    нет, режим задаётся совместимостью действия в маске. Метка берётся из `combo_label`,
    НЕ из `y`: при NO_BUDGET y канонизирован в (NONE, NONE), а намерение сохраняется.

    u(t,a,m) = lts[t] + lws[a] + W_m·CRF[t,a,m] — тот же закон, что в loss и в play.
    """
    label = sample.get("combo_label")
    mask = sample.get("combo_mask")
    if not label or not mask:
        return None
    total_t = len(mask)
    total_a = len(mask[0]) if total_t else 0
    n_modes = len(mask[0][0]) if total_a else 0
    t = int(label.get("target", -1))
    a = int(label.get("weapon", -1))
    m = int(label.get("mode_index", 0))
    # Консистентно с net.label_index: -1 = последний слот (NONE_SLOT).
    ti = total_t - 1 if t < 0 else min(t, total_t - 1)
    ai = total_a - 1 if a < 0 else min(a, total_a - 1)
    mi = n_modes - 1 if m < 0 else min(m, n_modes - 1)
    if not (n_modes and mask[ti][ai][mi]):
        return None
    _lcs, lts, las, _lms, _v = model.all_head_logp(sample)
    params = getattr(model, "params", None) or {}
    lm = combo_lm_table(sample.get("candidate_route_feat"),
                        params.get("combo_lm_w"), total_t, total_a, n_modes)
    top, vals = float("-inf"), []
    best, best_triple = float("-inf"), None
    for ti_row, row in enumerate(mask):
        for ai_row, modes in enumerate(row):
            for mi_row, ok in enumerate(modes):
                if not ok:
                    continue
                u = lts[ti_row] + las[ai_row] + (lm[ti_row][ai_row][mi_row] if lm else 0.0)
                vals.append(u)
                top = max(top, u)
                if u > best:
                    best, best_triple = u, (ti_row, ai_row, mi_row)
    if not vals:
        return None
    logz = top + math.log(sum(math.exp(u - top) for u in vals))
    label_u = lts[ti] + las[ai] + (lm[ti][ai][mi] if lm else 0.0)
    return logz - label_u, int(best_triple == (ti, ai, mi))


def metrics(model: Any, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Метрики по ВСЕМУ набору: joint NLL/decode-accuracy + combo (schema 6) + value.

    Ключ метки группы клеток зависит от схемы (cell в v2, plan в v3), но имена метрик
    стабильны. joint_* считаются только если модель отдаёт head_logp, а пример несёт
    совместную маску legal (её пишет encode для обеих схем с Этапа 2); для моделей без
    head_logp joint-поля остаются None — отбор чекпойпта тогда невозможен и train.py
    сообщит об этом явно, ничего не подменяя молча.

    Схема 6: joint_NLL/decode — ТОЛЬКО по obs1 (действие текущего хода), combo_NLL/decode
    — ТОЛЬКО по obs0 (стратегическое намерение). Смешивать фазы в одной метрике нельзя:
    obs0 не обучается маршрутной метке, а obs1 — стратегической.
    """
    schema = getattr(getattr(model, "cfg", None), "schema", net.SCHEMA)
    yk = net.y_key(schema)
    has_joint = hasattr(model, "head_logp")
    hits = {group: 0 for group in GROUPS}
    indep = decode_ok = nj = 0
    combo_ok = nc = 0
    jnll = cnll = vae = vse = 0.0
    for sample in samples:
        out = model.predict(sample)                    # независимый argmax каждой головы
        good = []
        for group in GROUPS:
            same = out[yk[group]] == y_index(sample, group, schema)
            good.append(same)
            hits[group] += 1 if same else 0
        indep += 1 if all(good) else 0                 # старый «joint»: диагностика, не выбор
        value = float(out["value"])
        target = float(sample.get("value", 0.0))
        vae += abs(value - target)
        vse += (value - target) ** 2
        if not has_joint:
            continue
        phase = (sample.get("meta") or {}).get("phase")
        if int(schema) == 6:
            if phase == "obs1" and sample.get("legal"):
                nll, ok = _joint_bits(model, sample, schema)
                jnll += nll
                decode_ok += ok
                nj += 1
            elif phase == "obs0":
                bits = _combo_bits(model, sample)
                if bits is not None:
                    nll, ok = bits
                    cnll += nll
                    combo_ok += ok
                    nc += 1
        elif sample.get("legal"):
            nll, ok = _joint_bits(model, sample, schema)
            jnll += nll
            decode_ok += ok
            nj += 1
    n = max(1, len(samples))
    return {"cell": round(hits["cells"] / n, 3), "target": round(hits["targets"] / n, 3),
            "weapon": round(hits["weapons"] / n, 3),
            "independent_baseline_accuracy": round(indep / n, 3),
            "joint_decode_accuracy": round(decode_ok / nj, 3) if nj else None,
            "joint_nll": round(jnll / nj, 5) if nj else None,
            "combo_decode_accuracy": round(combo_ok / nc, 3) if nc else None,
            "combo_nll": round(cnll / nc, 5) if nc else None,
            "value_mae": round(vae / n, 4), "value_mse": round(vse / n, 6),
            "n": len(samples), "n_joint": nj, "n_combo": nc}


def batches(order: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    return [order[i:i + max(1, size)] for i in range(0, len(order), max(1, size))]


def pair_key(sample: Dict[str, Any]) -> str:
    """Идентификатор пары (obs0, obs1) одного состояния схемы 6.

    Источник правды — `meta.pair`, который пишет dataset.sample_one_v6. Fallback по
    (arena, src, variant, cell) нужен только для старых выборок; он не различает две
    разные сцены с совпавшими метками, поэтому основной путь — meta.pair.
    """
    meta = sample.get("meta") or {}
    if meta.get("pair"):
        return str(meta["pair"])
    return "|".join(str(x) for x in (meta.get("arena"), meta.get("src"),
                                     meta.get("variant"), meta.get("cell")))


def pair_batches(order: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    """Батчи из ЦЕЛЫХ пар obs0+obs1: режем по парам, а не по строкам.

    Схема 6 считает combo_NLL по obs0 и joint_NLL по obs1 ОДНОГО состояния; если
    разрезать выборку построчно (как batches), фазы разъезжаются по разным батчам и
    пара теряется. Поэтому:
      • пара собирается по pair_key, внутри пары obs0 идёт первым;
      • неполная пара -> ValueError (молча выкидывать половину нельзя);
      • размер батча округляется вниз до чётного (берём size//2 пар).
    """
    size = max(2, int(size))
    size -= size % 2
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for sample in order:
        buckets.setdefault(pair_key(sample), []).append(sample)
    pairs: List[List[Dict[str, Any]]] = []
    for key, items in buckets.items():
        if len(items) != 2:
            raise ValueError(
                f"пара {key}: {len(items)} пример(ов) вместо 2 — obs0/obs1 разрезаны или "
                "выборка непарная; схема 6 обучается только целыми парами")
        items.sort(key=lambda s: 0 if (s.get("meta") or {}).get("phase") == "obs0" else 1)
        pairs.append(items)
    per = size // 2
    return [[sample for pair in pairs[i:i + per] for sample in pair]
            for i in range(0, len(pairs), per)]



def sample_joint_nll(model: Any, sample: Dict[str, Any]) -> float:
    """Joint NLL одного примера: logZ по A(s) минус сумма masked-логхедов на метке.

    Ровно тот член, который минимизирует BC-шаг (pure_net._accumulate report["loss"],
    torch_net.step_batch action_loss) без value-добавки: -logπ_joint(a*|s). Требует
    model.head_logp и sample["legal"]; метка проходит ensure_jointly_legal.
    Общий примитив для метрик и тестов: формула живёт в одном месте.
    """
    schema = int(sample.get("schema", getattr(getattr(model, "cfg", None), "schema", net.SCHEMA)))
    return _joint_bits(model, sample, schema)[0]


def epoch_loss(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Средний loss эпохи по ВСЕМ батчам с весом по размеру (не «последний батч»).

    step_batch уже возвращает СРЕДНЕЕ по своему батчу и его размер n; взвешивание по n
    даёт точное среднее по всем обработанным примерам, не зависящее от разбиения.
    """
    num = den = 0.0
    for rep in reports:
        lv = rep.get("loss")
        if lv is None:
            continue
        k = max(1, int(rep.get("n", 1)))
        num += float(lv) * k
        den += k
    return {"loss": round(num / den, 4) if den else None, "n_samples": int(den)}


def by_source(model: Any, samples: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Метрики по имени состояния (meta.arena, иначе meta.src): проверка на забывание.

    После дообучения сравнивают эти строчки между прогонами: если joint_nll старой арены
    вырос, новые примеры затёрли прежний навык, и датасет надо мешать.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for sample in samples:
        meta = sample.get("meta") or {}
        name = str(meta.get("arena") or meta.get("src") or "?")
        groups.setdefault(name, []).append(sample)
    return {name: metrics(model, chunk) for name, chunk in sorted(groups.items())}
