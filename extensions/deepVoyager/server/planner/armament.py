# planner/armament.py — вооружение NPC: зоны уверенного и сомнительного попадания.
#
# Очки (см. planner/scoring.py и points.json): уверенная атака — attack.sure (30),
# сомнительная — attack.doubt (15).
#  • ближний бой: зоны совпадают (5 футов, 10 — если у оружия есть досягаемость),
#    поэтому «сомнительного» удара у него не бывает;
#  • дальнобойное: уверенная = range.value (например 30 футов),
#    сомнительная = range.long (например 120 футов);
#  • выстрел в упор (цель в 5 футах) — с помехой, то есть сомнительный;
#  • метательное (свойство thr) — исключение: бросок в упор идёт без помехи,
#    поэтому вплотную и на своей дистанции оно бьёт уверенно.
# Дальности, признаки и свойства приходят из Foundry в поле payload['weapons']
# (см. utils/help.js buildWeapons); старый клиент без новых полей — выводим ranged сам.
# Пороги (5 футов «в упор», допуск reach, базовая ближняя дальность, код свойства
# «метательное») — в points.json, читаются через planner/points.py.
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from planner.dice import average
from planner.points import tuning

SURE = "sure"       # уверенное попадание
DOUBT = "doubt"     # сомнительное (вне уверенной, но в длинной дистанции)
_MODES = ("melee", "ranged", "spell")


@dataclass(frozen=True)
class Weapon:
    id: str
    name: str
    damage: str
    attack_bonus: int
    sure_ft: float
    doubt_ft: float
    ranged: bool = False
    properties: Tuple[str, ...] = ()
    # Unified action catalog (Stage A / schema 6 action axis)
    action_kind: str = "weapon"          # "weapon" | "spell" | ...
    modes: Tuple[str, ...] = ()          # explicit capability; empty = infer for weapons
    melee_ft: float = 0.0                # melee reach for thrown-melee; 0 = infer

    @property
    def thrown(self) -> bool:
        """Метательное ли оружие (свойство thr из points.json): бросок вплотную без помехи."""
        return tuning().thrown_property in self.properties

    @property
    def expected_damage(self) -> float:
        """Сколько урона ждать от оружия (пункт 5): симуляция меряет ожиданием, а не броском.

        Неразбираемая строка урона — это не «ноль урона», а неизвестность:
        берём rules.unknownDamage, иначе бой с безымянным ударом выглядел бы безопасным.
        """
        return average(self.damage) or tuning().unknown_damage_avg

    @property
    def sure_cells(self) -> float:
        return self.sure_ft / tuning().feet_per_cell

    @property
    def doubt_cells(self) -> float:
        return self.doubt_ft / tuning().feet_per_cell

    @property
    def melee_reach_ft(self) -> float:
        """Melee reach in feet. For thrown-melee, separate from thrown range."""
        if self.melee_ft > 0:
            return self.melee_ft
        if "melee" in self.supported_modes():
            if self.thrown:
                return 10.0 if "rch" in self.properties else float(tuning().default_melee_ft)
            return self.sure_ft
        return 0.0

    def supported_modes(self) -> Tuple[str, ...]:
        """Static capability modes. Explicit modes win; unknown/empty for non-weapon is fail-closed."""
        if self.modes:
            # explicit: keep only known modes in stable order
            return tuple(m for m in _MODES if m in self.modes)
        if self.action_kind != "weapon":
            return ()  # fail-closed for unknown non-weapon capabilities
        # Infer weapon modes from legacy fields.
        modes = []
        is_ranged_cap = bool(self.ranged) or (self.doubt_ft > self.sure_ft and not self.thrown)
        has_melee_cap = (not self.ranged and not self.thrown) or self.thrown or (
            self.sure_ft <= float(tuning().default_melee_ft) * 2 and not self.ranged)
        # Simpler, robust inference:
        # - pure ranged (ranged flag, not thrown) -> ranged
        # - thrown -> melee + ranged
        # - otherwise melee
        if self.thrown:
            modes = ["melee", "ranged"]
        elif self.ranged:
            modes = ["ranged"]
        else:
            modes = ["melee"]
        return tuple(modes)

    def supports_mode(self, mode: str) -> bool:
        """Static capability: can this action ever be used in `mode`?"""
        return str(mode) in self.supported_modes()

    def mode_available(self, mode: str, _ctx: Any = None) -> bool:
        """Current availability. Stage A baseline: supported == available."""
        return self.supports_mode(mode)

    def _mode_at_melee(self, dist_cells: float) -> Optional[str]:
        t = tuning()
        reach = self.melee_reach_ft / t.feet_per_cell
        if reach <= 0:
            return None
        if dist_cells <= reach + t.reach_tolerance:
            return SURE
        return None

    def _mode_at_ranged(self, dist_cells: float) -> Optional[str]:
        t = tuning()
        feet = t.feet_per_cell
        # Ranged/thrown range uses sure_ft/doubt_ft as ranged envelope.
        if dist_cells <= self.sure_ft / feet + t.reach_tolerance:
            if (self.ranged and not self.thrown
                    and dist_cells <= t.point_blank_cells + t.reach_tolerance):
                return DOUBT          # стрелять вплотную — только с помехой
            return SURE
        if dist_cells <= self.doubt_ft / feet + t.reach_tolerance:
            return DOUBT
        return None

    def _mode_at_spell(self, dist_cells: float) -> Optional[str]:
        t = tuning()
        feet = t.feet_per_cell
        if dist_cells <= self.sure_ft / feet + t.reach_tolerance:
            return SURE
        if dist_cells <= self.doubt_ft / feet + t.reach_tolerance:
            return DOUBT
        return None

    def mode_at(self, dist_cells: float, mode: Optional[str] = None) -> Optional[str]:
        """Режим попадания на дистанции dist_cells (клетки) — или None, если не достать.

        mode=None preserves legacy behavior (best compatible mode for distance).
        mode specified: fail-closed if not supported.
        """
        if mode is not None:
            mode = str(mode)
            if not self.supports_mode(mode):
                return None
            if mode == "melee":
                return self._mode_at_melee(dist_cells)
            if mode == "ranged":
                return self._mode_at_ranged(dist_cells)
            if mode == "spell":
                return self._mode_at_spell(dist_cells)
            return None

        # Legacy behavior: keep old semantics for existing callers.
        t = tuning()
        feet = t.feet_per_cell
        # допуск тот же, что у within_reach: полклетки на диагональ/край токена
        if dist_cells <= self.sure_ft / feet + t.reach_tolerance:
            if (self.ranged and t.thrown_property not in self.properties
                    and dist_cells <= t.point_blank_cells + t.reach_tolerance):
                return DOUBT          # стрелять вплотную — только с помехой
            return SURE
        if dist_cells <= self.doubt_ft / feet + t.reach_tolerance:
            return DOUBT
        return None


def parse_properties(raw: Any) -> Tuple[str, ...]:
    """payload['properties'] -> кортеж кодов свойств; мусор (None/числа) — строки без пустых."""
    if isinstance(raw, dict):        # dnd5e 2.x: {"thr": true, ...}
        raw = [k for k, v in raw.items() if v]
    return tuple(str(code) for code in (raw or []) if code not in (None, ""))


def _parse_modes(raw: Any) -> Tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for m in raw or []:
        if m is None:
            continue
        ms = str(m).strip().lower()
        if ms and ms not in out:
            out.append(ms)
    return tuple(out)


def parse_actions(raw: Optional[Iterable[Dict[str, Any]]]) -> Tuple[Weapon, ...]:
    """Unified action catalog parser: weapons + supported spell-cast actions.

    Backward compatible with legacy weapon payloads. Unknown non-weapon capabilities
    without explicit modes are fail-closed (no supported modes).
    """
    t = tuning()
    out = []
    for entry in raw or []:
        wid = entry.get("id")
        if not wid:
            continue
        sure = float(entry.get("sureFt") or t.default_melee_ft)
        doubt = float(entry.get("doubtFt") or sure)
        doubt = max(sure, doubt)      # сомнительная не короче уверенной
        props = parse_properties(entry.get("properties"))
        ranged = entry.get("ranged")
        if ranged is None:
            # длинная дистанция бывает только у дальнобойного, но метательное — не он
            ranged = doubt > sure and t.thrown_property not in props
        action_kind = str(entry.get("actionKind") or entry.get("action_kind")
                          or entry.get("kind") or "weapon").strip().lower()
        modes = _parse_modes(entry.get("modes"))
        melee_ft = float(entry.get("meleeFt") or entry.get("melee_ft") or 0.0)
        if melee_ft <= 0 and "thr" in props:
            melee_ft = 10.0 if "rch" in props else float(t.default_melee_ft)
        out.append(Weapon(
            id=str(wid), name=str(entry.get("name") or wid),
            damage=str(entry.get("damage") or ""),
            attack_bonus=int(entry.get("attackBonus") or 0),
            sure_ft=sure, doubt_ft=doubt, ranged=bool(ranged), properties=props,
            action_kind=action_kind, modes=modes, melee_ft=melee_ft,
        ))
    return tuple(out)


def parse_weapons(raw: Optional[Iterable[Dict[str, Any]]]) -> Tuple[Weapon, ...]:
    """Backward-compatible alias: parses weapon entries as before."""
    return parse_actions(raw)


def best_attack(weapons: Iterable[Weapon], dist_cells: float) -> Optional[Tuple[Weapon, str]]:
    """(оружие, режим) с максимумом очков атаки на этой дистанции; None — если не достать.

    Очки за зону берутся из points.json, поэтому «уверенная лучше сомнительной» —
    следствие настройки attack.sure > attack.doubt, а не жёсткого правила.
    При равных очках выбирается оружие с большим бонусом атаки.
    """
    t = tuning()
    best = None
    for weapon in weapons:
        mode = weapon.mode_at(dist_cells)
        if mode is None:
            continue
        points = t.attack_sure if mode == SURE else t.attack_doubt
        key = (points, weapon.attack_bonus)
        if best is None or key > best[0]:
            best = (key, weapon, mode)
    return (best[1], best[2]) if best else None
