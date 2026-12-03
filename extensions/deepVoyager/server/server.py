# extensions/deepVoyager/server/server.py
# Flask-сервер для deepVoyager: /ask (LLM-действия) и /path (расчёт пути).
# Портирован из прототипа C:\Users\b5\Desktop\DeepWeb (шаг 2 плана todo.md).
import json
import sys
import os
import io
import hashlib
import time
import uuid
from datetime import datetime
from typing import Any, Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

# UTF-8 консоль в Windows; при захвате вывода (pytest) .buffer может отсутствовать
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if getattr(_stream, "buffer", None) is not None and getattr(_stream, "encoding", "").lower() != "utf-8":
        setattr(sys, _stream_name, io.TextIOWrapper(_stream.buffer, encoding="utf-8"))

from dotenv import load_dotenv
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

from flask import Flask, request, jsonify
from flask_cors import CORS
from src.deepseek import ask
from libs.quin import find_path_from_data
from planner.service import PlannerService
from planner.armament import parse_properties
from planner.points import tuning
from arent import capture as arent_capture   # сбор живых состояний для обучения (arent/capture.py)

app = Flask(__name__)
CORS(app)

app.config['JSON_AS_ASCII'] = False

# DeepSeek временно выключен: /ask не запускает браузер/чат, пока DEEPSEEK_ENABLED!=true.
DEEPSEEK_ENABLED = os.getenv("DEEPSEEK_ENABLED", "false").strip().lower() == "true"

# Чем ходит боец: planner — эвристический учитель (по умолчанию, как раньше),
# model — нейронная политика arent/play.py. PLAN_MODEL — имя прогона в arent/runs
# (например s41es) или путь к model.json. Импорт arent ленивый: без model-режима
# сервер стартует ровно так же и без новых зависимостей.
PLAN_AGENT = os.getenv("PLAN_AGENT", "planner").strip().lower()
PLAN_MODEL = os.getenv("PLAN_MODEL", "").strip()
_MODELS: Dict[str, Any] = {}     # путь чекпойнета -> модель: load_policy дорог, запросов много
_CHECKPOINT_HASHES: Dict[str, str] = {}
_CHECKSUM_CHUNK = 1024 * 1024


def _checkpoint_sha256(path):
    """SHA256 файла, который реально загрузил backend: доказательство «не подменили».

    Считается один раз на процесс; ошибка чтения не ломает ход — в журнал уйдёт null.
    """
    if not path:
        return None
    if path not in _CHECKPOINT_HASHES:
        try:
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(_CHECKSUM_CHUNK), b""):
                    digest.update(chunk)
            _CHECKPOINT_HASHES[path] = digest.hexdigest()
        except OSError:
            return None
    return _CHECKPOINT_HASHES[path]


def _state_id(data):
    """Короткий идентификатор снимка: Observation в журнал не пишем целиком."""
    blob = data if data is not None else {}
    try:
        text = json.dumps(blob, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        text = str(blob)
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _model_path():
    """runs/<имя>/model.json по PLAN_MODEL, иначе — самый свежий чекпойнет."""
    from arent import play
    path = play._checkpoint_path(PLAN_MODEL) or play.latest_checkpoint()
    if not path:
        raise RuntimeError(f"Чекпойнета модели нет: PLAN_MODEL={PLAN_MODEL!r}")
    return path


def _model_of():
    """Одна и та же сеть на весь прогон: load_policy один раз, дальше только прямой проход."""
    from arent import backend
    path = _model_path()
    if path not in _MODELS:
        _MODELS[path] = backend.load_policy(path)
    return path, _MODELS[path]


def model_plan(data):
    """Ход нейромодели: play.act отдаёт тот же {"actions": [...]}, что и планировщик.

    В result["modelPath"] кладём реально прошёдший чекпойнет — лог просит имя прогона,
    но повторно лезть в runs/ на каждый запрос незачем (и тест тогда герметичен).
    """
    from arent import play
    path, model = _model_of()
    result = play.act(model, data)
    result["modelPath"] = path
    # Диагностика загрузки — только чтение атрибутов; на действие модели не влияет.
    result["checkpoint_sha256"] = _checkpoint_sha256(path)
    result["backend"] = getattr(model, "loaded_as", None)
    result["backend_expected"] = getattr(model, "expected_kind", None)
    result["backend_fallback_reason"] = getattr(model, "fallback_reason", None)
    return result


def _run_of(path):
    """runs/<имя>/model.json -> <имя>: как подписать прогон в логе."""
    return os.path.basename(os.path.dirname(path or "")) or "?"


def _log(tag, msg):
    """Строка в консоль сервера: видно каждый запрос и его итог."""
    print(f"[{tag}] {msg}", flush=True)


def _event_id():
    """Короткий id обмена: по нему строки консоли связываются с записью в logs/."""
    return uuid.uuid4().hex[:8]


# Постоянный журнал запросов/ответов: пути читаются в момент записи (тесты
# подменяют модульные переменные). Каталог — server/logs или PLAN_LOG_DIR.
LOG_DIR = os.getenv("PLAN_LOG_DIR") or os.path.join(SCRIPT_DIR, "logs")
LOG_JSONL = os.path.join(LOG_DIR, "requests.jsonl")   # машиночитаемый, по записи в строку
LOG_TEXT = os.path.join(LOG_DIR, "requests.log")      # читаемый блоками
TELEMETRY_JSONL = os.path.join(LOG_DIR, "turns.jsonl")  # один сеанс = один файл, строка на ход
PLAN_TELEMETRY: Dict[str, Dict[str, Any]] = {}          # event_id из JS -> диагностика плана
_LAST_ROUTE_COST: Dict[str, Any] = {}                   # (episode, actor) -> path_cost прошлого хода
_LAST_STUCK: Dict[str, int] = {}                        # (episode, actor) -> stuck_streak
_LAST_PLAN_SUMMARY: Dict[str, Any] = {}                 # для /telemetry/status
_TELEMETRY_CACHE_MAX = 256


def _log_exchange(endpoint, request_obj, response_obj, summary="", event=""):
    """Полное «что пришло -> что ответили» в оба файла; ошибки не ломают запрос."""
    ts = datetime.now().isoformat(timespec="seconds")
    try:
        os.makedirs(os.path.dirname(LOG_JSONL), exist_ok=True)
        with open(LOG_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": ts, "event": event, "endpoint": endpoint,
                                "request": request_obj,
                                "response": response_obj, "summary": summary},
                               ensure_ascii=False) + "\n")
        with open(LOG_TEXT, "a", encoding="utf-8") as f:
            f.write(f"=== [{ts}] POST /{endpoint} #{event} ===\n"
                    f"ПРИШЛО: {json.dumps(request_obj, ensure_ascii=False)}\n"
                    f"ОТВЕТ: {json.dumps(response_obj, ensure_ascii=False)}\n"
                    f"ИТОГ: {summary}\n\n")
    except OSError as e:
        _log("log", f"не удалось записать в файл: {e}")


def _bounded_put(cache, key, value, limit=_TELEMETRY_CACHE_MAX):
    """Кэш планов ограничен: забравшийся event_id не должен расти бесконечно."""
    cache[key] = value
    while len(cache) > limit:
        cache.pop(next(iter(cache)))


def _cache_plan_telemetry(telemetry_id, server_event, data, actions, result, agent, timing):
    """Сохранить диагностику плана; ответ /plan при этом остаётся ровно {"actions": [...]}."""
    names = result.get("names") or {}
    intent = dict(result.get("intent") or {})
    route = dict(result.get("route") or {})
    if route:
        budget = route.get("movement_budget")
        if budget is None:
            try:
                budget = float(data.get("speed") or 30) / 5.0
            except (TypeError, ValueError):
                budget = None
        route["movement_budget"] = budget
    intent["weapon_id"] = intent.get("action")
    intent["weapon_name"] = names.get("weapon")
    pinned = route.get("pinned_combo")
    if pinned is None:
        pinned = intent.get("pinned")
    fallback_reason = result.get("backend_fallback_reason")
    if not fallback_reason and intent.get("fallback"):
        fallback_reason = "intent_fallback"

    plan = {
        "cell": names.get("cell"),
        "maneuver": names.get("maneuver"),
        "action_weapon": names.get("weapon"),
        "pinned_combo": bool(pinned),
        "fallback_reason": fallback_reason,
        "value": result.get("value"),
        "actions": actions,
        "schema": result.get("schema"),
        "execution_version": result.get("execution_version"),
    }
    row = {
        "event_id": telemetry_id,
        "server_event": server_event,
        "session_id": data.get("session_id"),
        "episode_id": data.get("episode_id"),
        "round": data.get("round"),
        "actor_id": data.get("actor_id"),
        "src": data.get("src"),
        "plan": plan,
        "intent": intent,
        "route": route,
        "state_id": _state_id(data.get("data") if data.get("data") is not None else data),
        "agent": agent,
        "checkpoint": result.get("modelPath"),
        "checkpoint_sha256": result.get("checkpoint_sha256"),
        "backend": result.get("backend"),
        "backend_expected": result.get("backend_expected"),
        "backend_fallback_reason": result.get("backend_fallback_reason"),
        "timing": dict(timing),
    }
    _bounded_put(PLAN_TELEMETRY, telemetry_id, row)
    _LAST_PLAN_SUMMARY.clear()
    _LAST_PLAN_SUMMARY.update({
        "event_id": telemetry_id, "agent": agent, "plan": plan,
        "pinned_combo": plan["pinned_combo"],
        "intent": intent, "route": route,
        "checkpoint": row["checkpoint"], "checkpoint_sha256": row["checkpoint_sha256"],
        "backend": row["backend"], "backend_expected": row["backend_expected"],
        "backend_fallback_reason": row["backend_fallback_reason"],
    })


def _write_telemetry_row(row):
    ts = datetime.now().isoformat(timespec="milliseconds")
    record = {"ts": ts, **row}
    try:
        os.makedirs(os.path.dirname(TELEMETRY_JSONL), exist_ok=True)
        with open(TELEMETRY_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        _log("telemetry", f"не удалось записать строку хода: {e}")
    return record


def _derived_execution_flags(actual, route, streak_key):
    """Сервер знает route.status, поэтому уточняет стояние/застревание из факта Foundry."""
    actions = (actual.get("execution") or {}).get("actions") or []
    if not actions:
        return None
    moved = bool((actual.get("actor") or {}).get("moved"))
    attacked = any(a.get("action") == "use" and not a.get("maneuver") and a.get("success")
                   for a in actions if isinstance(a, dict))
    defended = any(a.get("success") and any(k in str(a.get("maneuver") or "").lower()
                                            for k in ("disengag", "отступлен", "dodg", "уворот"))
                   for a in actions if isinstance(a, dict))
    status = (route or {}).get("status")
    benign = status in ("already_in_goal", "route_blocked", "no_goal_cells", None)
    no_progress = not moved and not attacked and not defended and not benign
    streak = (_LAST_STUCK.get(streak_key, 0) + 1) if no_progress else 0
    _bounded_put(_LAST_STUCK, streak_key, streak)
    if moved:
        standing = None
    elif attacked:
        standing = "standing_in_strike"
    elif defended:
        standing = "standing_defensive"
    else:
        standing = "standing_unexplained"
    return {"no_progress": no_progress, "stuck_streak": streak,
            "stuck": streak >= 2, "standing_type": standing}


def describe_actions(actions):
    """Список действий для лога: каждый move подписан направлением (move→right)."""
    parts = []
    for a in actions:
        if a["action"] == "move":
            parts.append(f"move→{a['conf'].get('direction', '?')}")
        else:
            parts.append(a["action"])
    return "[" + ", ".join(parts) + "]"


def describe_weapons(payload):
    """Список оружия из запроса для лога: «Праща id[урон, sure/doubtфт, метка]»."""
    return ", ".join(weapon_description(w) for w in payload.get("weapons") or []) or "без оружия"


def weapon_description(entry):
    """Одна запись: имя (если прислано) + id + урон, зоны попадания и метка."""
    wid, name = str(entry.get("id")), str(entry.get("name") or "")
    label = f"{name} {wid}" if name and name != wid else wid
    return (f"{label}[{entry.get('damage') or '-'}, {entry.get('sureFt')}/"
            f"{entry.get('doubtFt')}фт{weapon_marks(entry)}]")


def weapon_marks(entry):
    """Метки для консоли: метат (в упор уверенно) либо дальноб (в упор с помехой)."""
    if tuning().thrown_property in parse_properties(entry.get("properties")):
        return ", метат"
    return ", дальноб" if is_ranged_entry(entry) else ""


def is_ranged_entry(entry):
    """Дальнобойная ли запись: явный флаг, иначе — по длинной дистанции."""
    if "ranged" in entry:
        return bool(entry["ranged"])
    return _feet(entry.get("doubtFt")) > _feet(entry.get("sureFt"))


def _feet(value):
    """Футы из payload в число; мусор (строка/None) — нули, лог не должен падать."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


@app.route("/ask", methods=["POST"])
def ask_endpoint():
    event = _event_id()
    if not DEEPSEEK_ENABLED:
        _log("ask", f"#{event} ОТКЛОНЁН: DeepSeek временно отключён (DEEPSEEK_ENABLED=false в .env)")
        return jsonify({"error": "DeepSeek disabled (set DEEPSEEK_ENABLED=true to enable)"}), 503
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        _log("ask", f"#{event} запрос LLM, {len(data['text'])} симв.")
        response = ask(data["text"])
        _log("ask", f"#{event} ответ: {str(response)[:120]}...")
        _log_exchange("ask", data, {"response": str(response)}, event=event)
        return jsonify({"response": response}), 200, {"Content-Type": "application/json; charset=utf-8"}
    except Exception as e:
        _log("ask", f"#{event} ошибка: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/path", methods=["POST"])
def path_endpoint():
    event = _event_id()
    data = request.get_json()
    if not data:
        return jsonify({"error": "Missing JSON body"}), 400
    try:
        _log("path", f"#{event} src={data.get('src')} token={data.get('token')} "
                     f"mode={data.get('mode')}")
        path = find_path_from_data(data)
        _log("path", f"#{event} итог: {path}")
        _log_exchange("path", data, {"path": path}, str(path), event=event)
        return jsonify({"path": path}), 200, {"Content-Type": "application/json; charset=utf-8"}
    except ValueError as e:
        _log("path", f"#{event} ошибка входа: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        _log("path", f"#{event} ошибка: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/plan", methods=["POST"])
def plan_endpoint():
    # Собственный расчёт хода NPC вместо ответа LLM (пункт 3 todo.md).
    # Контракт совпадает с /ask: {"actions": [...]}.
    event = _event_id()
    _tp = time.perf_counter()
    data = request.get_json(silent=True)
    _t_parse = (time.perf_counter() - _tp) * 1000.0        # read+parse всего снимка сцены
    if not data:
        _log("plan", f"#{event} ОШИБКА: пустое JSON-тело запроса")
        return jsonify({"error": "Missing JSON body"}), 400
    _log("plan", f"#{event} src={data.get('src')} token={data.get('token')} "
                 f"speed={data.get('speed')} оружие: {describe_weapons(data)}")
    try:
        _tp = time.perf_counter()
        if PLAN_AGENT == "model":
            result = model_plan(data)
            actions = result["actions"]
            n = result["names"]
            summary = (f"итог: {len(actions)} действий -> {describe_actions(actions)} | "
                       f"модель {_run_of(result['modelPath'])} | клетка: {n['cell']} | цель: {n['target']} | "
                       f"оружие: {n['weapon']} | ценность: {result['value']:.3f}")
        else:
            result = PlannerService().run_result(data)
            actions = result.action_dicts
            summary = (f"итог: {len(actions)} действий -> {describe_actions(actions)} | "
                       f"очков: {result.score:g} | вариантов просчитано: {result.considered}"
                       + (f" | {result.details}" if result.details else ""))
        _t_run = (time.perf_counter() - _tp) * 1000.0       # контекст+слоты+joint-декод (инференс)
        _tp = time.perf_counter()
        _log("plan", f"#{event} {summary}")
        _log_exchange("plan", data, {"actions": actions}, summary, event=event)
        _t_log = (time.perf_counter() - _tp) * 1000.0        # запись полного req+resp в 2 файла
        # agent в подписи обязателен: capture читается как разметка учителя, а ответ
        # политики — не эталон, его в разметку брать нельзя
        agent = "model" if PLAN_AGENT == "model" else "planner"
        _tp = time.perf_counter()
        arent_capture.capture(data, {"actions": actions, "agent": agent}, event=event)
        _t_cap = (time.perf_counter() - _tp) * 1000.0        # sha1(payload)+глоб/dir+запись+prune
        _log("plan-prof", f"#{event} parse={_t_parse:.1f} run={_t_run:.1f} "
                         f"log={_t_log:.1f} capture={_t_cap:.1f} "
                         f"total={(time.perf_counter() - _tp + _t_run + _t_parse + _t_log):.1f} мс")
        # Журнал не участвует в решении: кэшируем уже посчитанный план и только после
        # всех штатных записей. Любая ошибка телеметрии не меняет ответ Foundry.
        try:
            telemetry_result = result if isinstance(result, dict) else {
                "actions": actions, "names": {}, "value": getattr(result, "score", None),
                "route": None, "intent": None,
            }
            _cache_plan_telemetry(
                str(data.get("telemetry_id") or event), event, data, actions,
                telemetry_result, agent,
                {"inference_ms": round(_t_run, 2), "parse_ms": round(_t_parse, 2),
                 "log_ms": round(_t_log, 2), "capture_ms": round(_t_cap, 2)},
            )
        except Exception as e:
            _log("telemetry", f"#{event} не удалось кэшировать план: {e}")
        return jsonify({"actions": actions}), 200, {"Content-Type": "application/json; charset=utf-8"}
    except ValueError as e:
        _log("plan", f"#{event} ошибка входа: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        _log("plan", f"#{event} ошибка: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/telemetry", methods=["POST"])
def telemetry_endpoint():
    """Факт исполнения из Foundry + кэшированный план = одна строка turns.jsonl."""
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "Missing JSON body"}), 400
    event_id = str(body.get("event_id") or body.get("event") or "").strip()
    if not event_id:
        return jsonify({"error": "Missing event_id"}), 400
    actual = body.get("actual") if isinstance(body.get("actual"), dict) else {}
    planned = PLAN_TELEMETRY.pop(event_id, None) or {}

    row = {"event_id": event_id, "server_event": planned.get("server_event")}
    for key in ("session_id", "episode_id", "round", "actor_id", "src", "state_id",
                "agent", "checkpoint", "checkpoint_sha256", "backend",
                "backend_expected", "backend_fallback_reason", "timing"):
        row[key] = body.get(key) if body.get(key) is not None else planned.get(key)
    for key in ("plan", "intent", "route"):
        value = planned.get(key)
        row[key] = value if isinstance(value, dict) else {}
    row["actor"] = actual.get("actor") or {}
    row["execution"] = actual.get("execution") or {}
    for key in ("planned_actions", "actual_target_id", "stuck_streak", "no_progress",
                "stuck", "standing_type", "target_switch", "resources",
                "interesting", "battle_result"):
        row[key] = actual.get(key)
    streak_key = (str(row.get("episode_id")), str(row.get("actor_id")))
    flags = _derived_execution_flags(actual, row["route"], streak_key)
    if flags:
        row.update(flags)

    # path_cost меняется между планами соседних ходов одного и того же боя.
    route = row["route"] or {}
    cost_key = (str(row.get("episode_id")), str(row.get("actor_id")))
    current_cost = route.get("path_cost")
    previous_cost = _LAST_ROUTE_COST.get(cost_key)
    row["path_cost_delta"] = (current_cost - previous_cost
                              if current_cost is not None and previous_cost is not None else None)
    if current_cost is not None:
        _bounded_put(_LAST_ROUTE_COST, cost_key, current_cost)
    _write_telemetry_row(row)
    return jsonify({"ok": True, "event_id": event_id}), 200, \
        {"Content-Type": "application/json; charset=utf-8"}


@app.route("/telemetry/status", methods=["GET"])
def telemetry_status():
    """Перед демо: какой чекпойнт/бэкенд реально загружен и что решил последний /plan."""
    status = {
        "agent": PLAN_AGENT,
        "model_config": PLAN_MODEL,
        "checkpoint": None,
        "checkpoint_sha256": None,
        "backend": None,
        "backend_expected": None,
        "backend_fallback_reason": None,
        "last_plan": dict(_LAST_PLAN_SUMMARY),
    }
    if PLAN_AGENT == "model":
        try:
            path, model = _model_of()
            status.update({
                "checkpoint": path,
                "checkpoint_sha256": _checkpoint_sha256(path),
                "backend": getattr(model, "loaded_as", None),
                "backend_expected": getattr(model, "expected_kind", None),
                "backend_fallback_reason": getattr(model, "fallback_reason", None),
            })
        except Exception as e:
            status["error"] = str(e)
    return jsonify(status), 200, {"Content-Type": "application/json; charset=utf-8"}


if __name__ == "__main__":
    port = int(os.getenv("SERVER_PORT", "9999"))
    _log("server", f"старт на порту {port}; DeepSeek: "
                   + ("ВКЛЮЧЁН" if DEEPSEEK_ENABLED else "ОТКЛЮЧЁН (DEEPSEEK_ENABLED=false)"))
    if PLAN_AGENT == "model":
        try:
            path = _model_path()
            _log("server", f"ходит НЕЙРОМОДЕЛЬ: {_run_of(path)} ({path})")
        except Exception as e:                     # плохой PLAN_MODEL видно сразу, а не в бою
            _log("server", f"PLAN_AGENT=model, но чекпойнет не loaded: {e}")
    else:
        _log("server", "ходит планировщик-учитель (PLAN_AGENT=planner)")
    app.run(host="0.0.0.0", port=port)
