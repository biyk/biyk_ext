# planner/context.py — доменная модель боевой ситуации.
#
# Строится из payload эндпоинтов /plan и /path — это формат api.getAllData()
# со стороны Foundry (extensions/deepVoyager/index.js):
# { src, token, data: { scene: {...}, npcs: [...], walls: [...] } }
# Опциональные поля шага 4: speed (футы за ход) и weapons (массив вооружения,
# см. planner/armament.py — дальности уверенного/сомнительного попадания).
# Разбор npcs[] и сам токен — в planner/payload.py (там же необязательные поля
# пункта 5: speed/damage/reachFt/hitChance для симуляции чужих ходов).
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from planner.armament import Weapon, parse_actions, parse_weapons
from planner.geometry import Cell
from planner.payload import Token, parse_tokens
from planner.points import tuning


@dataclass(frozen=True)
class Scene:
    height_px: int
    width_px: int
    grid_size: int

    @property
    def cols(self) -> int:
        return self.width_px // self.grid_size

    @property
    def rows(self) -> int:
        return self.height_px // self.grid_size

    def cell_of(self, x: float, y: float) -> Tuple[int, int]:
        """(row, col) клетки, содержащей точку (x, y) в пикселях."""
        return int(y // self.grid_size), int(x // self.grid_size)


@dataclass(frozen=True)
class Wall:
    ax: int
    ay: int
    bx: int
    by: int
    move: int
    sight: int

    @property
    def blocks_movement(self) -> bool:
        # В данных Foundry move: 0 = нет стены, > 0 — блокирует движение
        return self.move > 0


@dataclass(frozen=True)
class BattleContext:
    """Иммутабельный снимок поля боя + ссылки на участников хода."""
    scene: Scene
    tokens: Tuple[Token, ...]
    walls: Tuple[Wall, ...]
    src_id: str
    target_id: Optional[str]
    raw: Dict[str, Any]  # исходный payload.data — для адаптеров (libs.quin)
    speed_steps: int = 6           # шагов (клеток) за ход: speed_ft / rules.feetPerCell
    weapons: Tuple[Weapon, ...] = ()  # чем атаковать; пусто — атаки нет
    actions: Tuple[Weapon, ...] = ()  # unified action catalog (weapons + spell-cast actions)
    maneuver_items: Tuple[Dict[str, Any], ...] = ()  # v5: [{'id':..., 'kind':'dash'|...},...]

    def token(self, token_id: str) -> Optional[Token]:
        return next((t for t in self.tokens if t.id == token_id), None)

    def weapon(self, weapon_id: str) -> Optional[Weapon]:
        """Weapon-only lookup by itemId. Legacy schema 2-5 semantics."""
        wid = str(weapon_id)
        return next((w for w in self.weapons if w.id == wid), None)

    def action(self, weapon_id: str) -> Optional[Weapon]:
        """Unified action catalog lookup (weapons + spell-cast actions)."""
        wid = str(weapon_id)
        return next((w for w in self.actions if w.id == wid),
                    next((w for w in self.weapons if w.id == wid), None))

    def maneuver_kind(self, item_id: str) -> Optional[str]:
        """Вид маневра (dash/dodge/disengage) по itemId, если предмет — маневр."""
        for m in self.maneuver_items:
            if m.get("id") == item_id:
                return m.get("kind")
        return None

    def is_maneuver(self, item_id: str) -> bool:
        """Фича-маневр, а не оружие: `use` такого предмета — не удар (урона нет)."""
        return any(m.get("id") == item_id for m in self.maneuver_items)

    @property
    def src(self) -> Token:
        t = self.token(self.src_id)
        if t is None:
            raise ValueError(f"Src-токен не найден в данных сцены: {self.src_id!r}")
        return t

    def cell_of(self, token: Token) -> Cell:
        return self.scene.cell_of(token.center_x, token.center_y)

    @property
    def src_cell(self) -> Cell:
        return self.cell_of(self.src)

    def is_hostile(self, t: Token) -> bool:
        """Враждебен ли токен текущему (правила группировки как в utils/combat.js).

        Нейтральные (disposition 0) не воюют; для -2 (босс) друзья — это -1.
        """
        s = self.src.disposition
        if t.id == self.src_id or not t.is_alive:
            return False
        if s == 0 or t.disposition == 0:
            return False
        if s == -2:
            return t.disposition == 1
        return t.disposition != s

    def hostile_targets(self) -> List[Token]:
        """Живые враги + явный target_id из запроса (если это не src и он жив)."""
        result = [t for t in self.tokens if self.is_hostile(t)]
        if self.target_id and self.target_id != self.src_id:
            explicit = self.token(self.target_id)
            if explicit is not None and explicit.is_alive and explicit not in result:
                result.append(explicit)
        return result

    # ------------------------------------------------------------------
    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "BattleContext":
        """Валидация и разбор запроса. ValueError — на некорректный вход (HTTP 400)."""
        if not payload:
            raise ValueError("Missing JSON body")
        src_id = payload.get("src")
        data = payload.get("data")
        if not src_id or not data:
            raise ValueError("Missing required fields")

        scene_raw = data.get("scene") or {}
        if not scene_raw.get("gridSize"):
            raise ValueError("Missing scene.gridSize")
        scene = Scene(
            height_px=int(scene_raw["height"]),
            width_px=int(scene_raw["width"]),
            grid_size=int(scene_raw["gridSize"]),
        )

        tokens = parse_tokens(data)

        walls = []
        for w in data.get("walls") or []:
            pts = w.get("points") or {}
            a, b = pts.get("A"), pts.get("B")
            if not a or not b:
                raise ValueError(f"Wall {w.get('id')} has no A/B points")
            walls.append(Wall(
                ax=int(a["x"]), ay=int(a["y"]),
                bx=int(b["x"]), by=int(b["y"]),
                move=int(w.get("move") or 0), sight=int(w.get("sight") or 0),
            ))

        # Маневры src-токена: клиент кладёт их в npcs[] (у каждого токена свои).
        # Верхний уровень payload — legacy-форма и явный override: если ключ есть,
        # он главнее (в т.ч. пустой список = «маневров нет»), иначе читаем npcs[].
        if "maneuvers" in payload:
            raw_maneuvers = tuple(payload.get("maneuvers") or [])
        else:
            raw_maneuvers = ()
            for npc in data.get("npcs") or []:
                if npc.get("id") == src_id:
                    raw_maneuvers = tuple(npc.get("maneuvers") or [])
                    break
        raw_catalog = payload.get("actions") if "actions" in payload else payload.get("weapons")
        all_actions = parse_actions(raw_catalog or [])
        weapons_only = tuple(a for a in all_actions if a.action_kind == "weapon")
        return cls(
            scene=scene, tokens=tuple(tokens), walls=tuple(walls),
            src_id=src_id, target_id=payload.get("token"), raw=data,
            speed_steps=int(float(payload.get("speed") or 30) // tuning().feet_per_cell),
            weapons=weapons_only,
            actions=all_actions,
            maneuver_items=raw_maneuvers,
        )
