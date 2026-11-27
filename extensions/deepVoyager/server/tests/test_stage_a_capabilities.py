# tests/test_stage_a_capabilities.py — Stage A: capability gap + unified action catalog.
#
# TDD: фиксирует capability gap до реализации. Проверяет:
#   - supports_mode(mode) / mode_available(mode) на Weapon/action entries
#   - Dagger thrown: melee + ranged
#   - melee-only: только melee
#   - ranged-only: только ranged
#   - spell action: spell mode, не выводится из ranged
#   - unknown capability fail-closed
from conftest import make_weapon

from planner.armament import DOUBT, SURE, parse_weapons


def _w(**kwargs):
    return parse_weapons([make_weapon("w", **kwargs)])[0]


def _action(entry):
    """Parse a single action-catalog entry through the unified parser."""
    from planner.armament import parse_actions

    actions = parse_actions([entry])
    assert len(actions) == 1
    return actions[0]


# ── supports_mode / mode_available ──────────────────────────────────────────

def test_melee_only_supports_melee():
    w = _w(name="sword", sure_ft=5, doubt_ft=5)
    assert w.supports_mode("melee") is True
    assert w.supports_mode("ranged") is False
    assert w.supports_mode("spell") is False
    assert w.mode_available("melee") is True
    assert w.mode_available("ranged") is False


def test_ranged_only_supports_ranged():
    w = _w(name="bow", sure_ft=30, doubt_ft=120, ranged=True)
    assert w.supports_mode("melee") is False
    assert w.supports_mode("ranged") is True
    assert w.supports_mode("spell") is False
    assert w.mode_available("ranged") is True


def test_thrown_dagger_supports_melee_and_ranged():
    # Thrown-melee: can be used in melee and as thrown ranged attack.
    # JS buildWeapons marks thr as not ranged; capability must still expose both.
    w = _w(name="dagger", sure_ft=20, doubt_ft=60, ranged=True, properties=["thr", "fin"])
    assert w.supports_mode("melee") is True
    assert w.supports_mode("ranged") is True
    assert w.supports_mode("spell") is False
    assert w.mode_available("melee") is True
    assert w.mode_available("ranged") is True


def test_thrown_dagger_point_blank_is_sure_in_melee_and_ranged():
    w = _w(name="dagger", sure_ft=20, doubt_ft=60, ranged=True, properties=["thr"])
    # At point blank, melee use is sure; thrown use is also sure (no disadvantage).
    assert w.mode_at(1.0, mode="melee") == SURE
    assert w.mode_at(1.0, mode="ranged") == SURE
    assert w.mode_at(4.0, mode="ranged") == SURE
    assert w.mode_at(8.0, mode="ranged") == DOUBT


def test_spell_action_supports_spell_not_derived_from_ranged():
    a = _action({
        "id": "fire-bolt", "name": "Fire Bolt", "damage": "1d10",
        "attackBonus": 5, "sureFt": 120, "doubtFt": 120,
        "actionKind": "spell", "modes": ["spell"],
    })
    assert a.supports_mode("spell") is True
    assert a.supports_mode("ranged") is False
    assert a.supports_mode("melee") is False
    assert a.mode_available("spell") is True
    # Spell mode is explicit, not inferred from ranged.
    assert a.action_kind == "spell"


def test_spell_action_not_included_as_ranged_by_ranged_flag():
    a = _action({
        "id": "sacred-flame", "name": "Sacred Flame", "damage": "1d8",
        "attackBonus": 0, "sureFt": 60, "doubtFt": 60,
        "actionKind": "spell", "modes": ["spell"], "ranged": True,
    })
    assert a.supports_mode("spell") is True
    assert a.supports_mode("ranged") is False


def test_unknown_capability_fail_closed():
    a = _action({
        "id": "mystery", "name": "Mystery", "damage": "1d6",
        "attackBonus": 0, "sureFt": 5, "doubtFt": 5,
        "actionKind": "spell",
        # no modes, unknown capability
    })
    assert a.supports_mode("melee") is False
    assert a.supports_mode("ranged") is False
    assert a.supports_mode("spell") is False
    assert a.mode_available("melee") is False


def test_mode_at_unknown_mode_fail_closed():
    w = _w(name="sword", sure_ft=5, doubt_ft=5)
    assert w.mode_at(1.0, mode="spell") is None
    assert w.mode_at(1.0, mode="unknown") is None


def test_weapon_backward_compat_no_modes_field():
    # Old payloads without modes/actionKind: infer from ranged/thrown as before.
    w = _w(name="sword", sure_ft=5, doubt_ft=5)
    assert w.action_kind == "weapon"
    assert w.supports_mode("melee") is True


# ── unified catalog / payload / slots contract ──────────────────────────────

def _ctx_with_actions(actions, weapons=None):
    from conftest import make_npc
    from planner.context import BattleContext

    npcs = [make_npc("A", 0, 0, name="A"), make_npc("B", 90, 0, name="B", disposition=-1)]
    payload = {
        "src": "A", "token": "B",
        "data": {
            "scene": {"id": "s", "name": "t", "width": 900, "height": 900, "gridSize": 90},
            "npcs": npcs, "walls": [],
        },
    }
    if weapons is not None:
        payload["weapons"] = weapons
    if actions is not None:
        payload["actions"] = actions
    return BattleContext.from_payload(payload)


def test_context_from_payload_actions_unified_catalog():
    spell = {
        "id": "fb", "name": "Fire Bolt", "damage": "1d10", "attackBonus": 5,
        "sureFt": 120, "doubtFt": 120, "actionKind": "spell", "modes": ["spell"],
    }
    sword = {
        "id": "sw", "name": "Sword", "damage": "1d8", "attackBonus": 3,
        "sureFt": 5, "doubtFt": 5,
    }
    ctx = _ctx_with_actions(actions=[sword, spell], weapons=[sword])
    assert [a.id for a in ctx.actions] == ["sw", "fb"]
    assert [w.id for w in ctx.weapons] == ["sw"]  # weapon-only subset for schema 2-5 compat
    assert ctx.action("fb").action_kind == "spell"
    assert ctx.action("sw").action_kind == "weapon"
    # weapon() is weapon-only lookup (legacy schema 2-5 semantics)
    assert ctx.weapon("sw").id == "sw"
    assert ctx.weapon("fb") is None


def test_context_from_payload_weapons_only_backward_compat():
    sword = {"id": "sw", "name": "Sword", "damage": "1d8", "attackBonus": 3, "sureFt": 5, "doubtFt": 5}
    ctx = _ctx_with_actions(actions=None, weapons=[sword])
    assert [a.id for a in ctx.actions] == ["sw"]
    assert [w.id for w in ctx.weapons] == ["sw"]


def test_slots_build_decode_roundtrip_with_spell_action():
    from arent import slots_v3
    from planner.armament import parse_actions

    spell = {
        "id": "fb", "name": "Fire Bolt", "damage": "1d10", "attackBonus": 5,
        "sureFt": 120, "doubtFt": 120, "actionKind": "spell", "modes": ["spell"],
    }
    sword = {
        "id": "sw", "name": "Sword", "damage": "1d8", "attackBonus": 3,
        "sureFt": 5, "doubtFt": 5, "actionKind": "weapon", "modes": ["melee"],
    }
    ctx = _ctx_with_actions(actions=[sword, spell], weapons=[sword])
    # Observe emits actions; build in action_space should include spell.
    from arent.observe import observe
    obs = observe(ctx)
    obs["action_space"] = "actions"
    slots = slots_v3.build(ctx, obs, action_space="actions")
    ids = [w["id"] for w in slots.weapons]
    assert "fb" in ids
    assert "sw" in ids
    # decode/label roundtrip for selecting spell action
    plan_i = 0
    target_i = 0
    weapon_i = ids.index("fb")
    label = {"plan": plan_i, "target": target_i, "weapon": weapon_i, "action": weapon_i}
    actions = slots_v3.decode(slots, label)
    assert any(a.action == "use" and a.conf.get("itemId") == "fb" for a in actions)
    got = slots_v3.label_of(ctx, slots, actions)
    assert got is not None
    assert got["weapon"] == weapon_i
    assert got["action"] == weapon_i


def test_spell_action_payload_shape_parses_and_is_fail_closed_without_modes():
    from planner.armament import parse_actions

    # Shape that JS buildActions would emit for rsak spell attack.
    js_like = {
        "id": "spell1", "name": "Ray of Frost", "damage": "1d8",
        "attackBonus": 4, "sureFt": 60, "doubtFt": 60,
        "ranged": True, "properties": [], "actionKind": "spell", "modes": ["spell"],
    }
    a = parse_actions([js_like])[0]
    assert a.action_kind == "spell"
    assert a.supports_mode("spell") is True
    assert a.supports_mode("ranged") is False

    # Missing modes for non-weapon: fail-closed
    bad = dict(js_like)
    bad.pop("modes")
    b = parse_actions([bad])[0]
    assert b.supported_modes() == ()
