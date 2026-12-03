# tests/test_server_telemetry.py — походный JSONL: план /plan + факт из Foundry.
import json

import pytest

import server
from conftest import make_scene_payload


ACTIONS = [{"action": "target", "conf": {"id": "B"}}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_JSONL", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(server, "LOG_TEXT", str(tmp_path / "requests.log"))
    monkeypatch.setattr(server, "TELEMETRY_JSONL", str(tmp_path / "turns.jsonl"))
    monkeypatch.setattr(server, "PLAN_TELEMETRY", {})
    monkeypatch.setattr(server, "_LAST_ROUTE_COST", {})
    monkeypatch.setattr(server, "_LAST_STUCK", {})
    monkeypatch.setattr(server, "_LAST_PLAN_SUMMARY", {})
    monkeypatch.setattr(server.arent_capture, "capture", lambda *a, **kw: "x")
    server.app.config["TESTING"] = True
    return server.app.test_client(), tmp_path


@pytest.fixture
def model_agent(monkeypatch):
    def act(model, payload):
        return {
            "actions": ACTIONS,
            "names": {"cell": "right->right", "target": "B",
                      "weapon": "Меч", "maneuver": None},
            "value": 0.42,
            "route": {"status": "route_found", "target": "B",
                      "destination": [2, 0], "path_steps": 2,
                      "path_cost": 2, "pinned_combo": True},
            "intent": {"target": "B", "action": "sword", "mode": "melee",
                       "pinned": True, "fallback": False},
            "mode": "melee",
            "schema": 6,
        }

    monkeypatch.setattr("arent.play.act", act)
    monkeypatch.setattr(server, "PLAN_AGENT", "model")
    monkeypatch.setattr(server, "_model_of",
                        lambda: ("C:/tmp/v45a_model_best.json", object()))
    monkeypatch.setattr(server, "_checkpoint_sha256", lambda path: "sha-test")


def _plan_payload(event_id="ev1"):
    return {**make_scene_payload(), "telemetry_id": event_id,
            "session_id": "demo_001", "episode_id": "battle_001",
            "round": 3, "actor_id": "A"}


def test_plan_keeps_exact_response_but_caches_telemetry(env, monkeypatch, model_agent):
    client, tmp = env
    resp = client.post("/plan", json=_plan_payload())

    # Контракт Foundry и requests.jsonl не меняются — telemetry живёт отдельно.
    assert resp.status_code == 200
    assert resp.get_json() == {"actions": ACTIONS}
    request_log = json.loads((tmp / "requests.jsonl").read_text(encoding="utf-8"))
    assert request_log["response"] == {"actions": ACTIONS}

    cached = server.PLAN_TELEMETRY["ev1"]
    assert cached["event_id"] == "ev1"
    assert cached["server_event"] == request_log["event"]
    assert cached["session_id"] == "demo_001"
    assert cached["episode_id"] == "battle_001"
    assert cached["actor_id"] == "A"
    assert cached["plan"]["pinned_combo"] is True
    assert cached["plan"]["action_weapon"] == "Меч"
    assert cached["intent"]["weapon_id"] == "sword"
    assert cached["intent"]["weapon_name"] == "Меч"
    assert cached["route"]["path_cost"] == 2
    assert cached["checkpoint_sha256"] == "sha-test"
    assert cached["state_id"]                       #Observation целиком не пишем
    assert cached["timing"]["inference_ms"] >= 0


def test_telemetry_merges_plan_and_actual_into_one_row(env, monkeypatch, model_agent):
    client, tmp = env
    assert client.post("/plan", json=_plan_payload("ev2")).status_code == 200

    actual = {
        "actor": {"cell_before": [0, 0], "cell_after": [2, 0],
                  "hp_before": 42, "hp_after": 37},
        "execution": {"action": "move", "damage_dealt": 0,
                      "damage_received": 5, "legal": True},
        "stuck_streak": 0,
        "standing_type": None,
        "target_switch": {"changed": False, "reason": None},
        "resources": {"action": 0, "bonus": 0, "reaction": 0, "movement_cells": 2},
        "interesting": ["no_budget_keeps_moving"],
    }
    resp = client.post("/telemetry", json={"event_id": "ev2", "actual": actual})
    assert resp.status_code == 200

    lines = (tmp / "turns.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1                          # одна строка на ход
    row = json.loads(lines[0])
    assert row["event_id"] == "ev2"
    assert row["session_id"] == "demo_001"
    assert row["episode_id"] == "battle_001"
    assert row["round"] == 3
    assert row["actor"] == actual["actor"]
    assert row["execution"] == actual["execution"]
    assert row["plan"]["pinned_combo"] is True
    assert row["intent"]["target"] == "B"
    assert row["route"]["status"] == "route_found"
    assert row["stuck_streak"] == 0
    assert row["interesting"] == ["no_budget_keeps_moving"]
    assert "npcs" not in row and "walls" not in row and "data" not in row
    assert "ev2" not in server.PLAN_TELEMETRY      # событие не пишется дважды


def test_telemetry_without_cached_plan_still_writes_a_row(env):
    client, tmp = env
    resp = client.post("/telemetry", json={
        "event_id": "orphan", "actual": {"execution": {"legal": False}},
    })
    assert resp.status_code == 200
    row = json.loads((tmp / "turns.jsonl").read_text(encoding="utf-8"))
    assert row["event_id"] == "orphan"
    assert row["plan"] == {} and row["route"] == {}
    assert row["execution"] == {"legal": False}


def test_failed_plan_does_not_leave_telemetry_cache(env, monkeypatch):
    client, tmp = env

    def boom():
        raise RuntimeError("Чекпойнета модели нет")

    monkeypatch.setattr(server, "PLAN_AGENT", "model")
    monkeypatch.setattr(server, "_model_of", boom)
    resp = client.post("/plan", json=_plan_payload("bad"))
    assert resp.status_code == 500
    assert server.PLAN_TELEMETRY == {}
    assert not (tmp / "turns.jsonl").exists()


def test_path_cost_delta_uses_previous_route_for_same_battle(env, monkeypatch, model_agent):
    client, tmp = env
    monkeypatch.setattr(server, "_LAST_ROUTE_COST", {})
    client.post("/plan", json=_plan_payload("r1"))
    client.post("/telemetry", json={"event_id": "r1", "actual": {}})
    client.post("/plan", json=_plan_payload("r2"))
    client.post("/telemetry", json={"event_id": "r2", "actual": {}})

    rows = [json.loads(line) for line in
            (tmp / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["path_cost_delta"] is None
    assert rows[1]["path_cost_delta"] == 0


def test_telemetry_server_recomputes_stuck_with_route_status(env, monkeypatch, model_agent):
    client, tmp = env
    client.post("/plan", json=_plan_payload("stuck1"))
    # route.status=route_found,JS прислал «стояние без атаки» — сервер обязан
    # засчитать no-progress по §10.1, а не верить отсутствию поля.
    client.post("/telemetry", json={"event_id": "stuck1", "actual": {
        "actor": {"moved": False},
        "execution": {"actions": [{"action": "move", "success": False}]},
        "stuck_streak": 0,
    }})
    row = json.loads((tmp / "turns.jsonl").read_text(encoding="utf-8"))
    assert row["no_progress"] is True
    assert row["stuck_streak"] == 1
    assert row["standing_type"] == "standing_unexplained"


def test_status_endpoint_exposes_checkpoint_and_last_plan(env, monkeypatch, model_agent):
    client, tmp = env
    client.post("/plan", json=_plan_payload("st1"))
    resp = client.get("/telemetry/status")
    assert resp.status_code == 200
    status = resp.get_json()
    assert status["agent"] == "model"
    assert status["checkpoint_sha256"] == "sha-test"
    assert status["backend"] in (None, "pure", "torch")
    assert status["last_plan"]["pinned_combo"] is True
