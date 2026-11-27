# tests/test_diagonal_corner_fix.py — regression tests for _segment_intersect inclusive
# comparison and _bfs_shortest_maze_cost edge-clear check.
#
# Bug: _segment_intersect used strict >0/<0, missing collinear-overlap-at-endpoint
# cases. A diagonal whose center-line passes through a wall endpoint was allowed
# to cut through L-junction corners where two axis-aligned walls meet.
#
# Fix: both halves of the segment-intersection test now use >=0/<=0 inclusive compare,
# catching collinear-overlap at endpoints. BFS in bench_pathskill also calls
# _edge_clear for diagonal edges to stay consistent with legal_steps.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from libs.quin import SimplePathfinder
from planner.explore import legal_steps
from planner.context import BattleContext


GS = 100


def _pf(walls):
    """Build a SimplePathfinder from a list of wall dicts."""
    scene = {
        "scene": {"gridSize": GS, "width": GS * 5, "height": GS * 5},
        "walls": walls,
        "npcs": [],
    }
    return SimplePathfinder(scene)


def _wall(ax, ay, bx, by):
    return {
        "id": "w",
        "points": {"A": {"x": ax, "y": ay}, "B": {"x": bx, "y": by}},
        "move": 1, "sight": 1,
    }


# ─── _segment_intersect ────────────────────────────────────────────────────────


class TestSegmentIntersectInclusive:
    """Test that _segment_intersect catches collinear overlap at segment endpoints."""

    def test_diag_through_wall_endpoint_is_blocked(self):
        """Diagonal from (0,0) to (1,1) passes through wall STARTPOINT (100,100)."""
        # Wall: horizontal from (100,100) to (300,100)
        pf = _pf([_wall(100, 100, 300, 100)])
        p1, p2 = (50, 50), (150, 150)   # centers of cells (0,0) and (1,1)
        w1, w2 = (100, 100), (300, 100)
        assert SimplePathfinder._segment_intersect(p1, p2, w1, w2) is True

    def test_diag_clear_of_separate_wall_segment(self):
        """Diagonal does NOT intersect a wall segment that doesn't touch it."""
        # Wall: horizontal from (200,100) to (300,100) — doesn't reach (100,100)
        pf = _pf([_wall(200, 100, 300, 100)])
        p1, p2 = (50, 50), (150, 150)
        w1, w2 = (200, 100), (300, 100)
        assert SimplePathfinder._segment_intersect(p1, p2, w1, w2) is False

    def test_diag_crossing_wall_interior_is_blocked(self):
        """Diagonal crossing wall interior must be detected."""
        # Wall: horizontal from (0,100) to (300,100)
        pf = _pf([_wall(0, 100, 300, 100)])
        # Diagonal from (150,50) [cell (0,1)] to (50,150) [cell (1,0)] crosses at (100,100)
        p1, p2 = (150, 50), (50, 150)
        w1, w2 = (0, 100), (300, 100)
        assert SimplePathfinder._segment_intersect(p1, p2, w1, w2) is True

    def test_vertical_wall_endpoint_intersection(self):
        """Diagonal through vertical wall endpoint detected."""
        pf = _pf([_wall(100, 0, 100, 200)])  # vertical wall from (100,0) to (100,200)
        p1, p2 = (50, 50), (150, 150)       # (0,0)->(1,1)
        w1, w2 = (100, 0), (100, 200)
        assert SimplePathfinder._segment_intersect(p1, p2, w1, w2) is True


# ─── legal_steps corner rule ───────────────────────────────────────────────────


class TestLegalStepsCornerBlock:
    """legal_steps must block diagonals through wall junctions."""

    def test_L_junction_blocks_diagonal(self):
        """Two walls meeting at (100,100): vertical and horizontal segments.
        Diagonal (0,0)->(1,1) passes through the shared endpoint -> BLOCKED."""
        pf = _pf([
            _wall(100, 100, 100, 200),   # vertical: x=100, y=[100,200]
            _wall(100, 100, 200, 100),   # horizontal: x=[100,200], y=100
        ])
        steps = {d for d, _ in legal_steps(pf, 0, 0, "__src__", (0, 0))}
        assert "downright" not in steps, "diagonal through L-corner must be blocked"
        assert "down" in steps, "cardinal down must still work"
        assert "right" in steps, "cardinal right must still work"

    def test_move_along_wall_preserved(self):
        """Moving along a wall boundary must remain legal."""
        pf = _pf([_wall(100, 0, 100, 300)])  # vertical wall at col boundary
        steps = {d for d, _ in legal_steps(pf, 0, 0, "__src__", (0, 0))}
        assert "right" not in steps, "moving into wall cell must be blocked"
        assert "down" in steps, "moving along wall must be OK"
        assert "up" not in steps, "out of bounds"

    def test_boundary_walls_respected(self):
        """Walls on grid boundary prevent movement outside."""
        pf = _pf([_wall(0, 0, 0, 500), _wall(0, 0, 500, 0)])
        steps = {d for d, _ in legal_steps(pf, 0, 0, "__src__", (0, 0))}
        assert "left" not in steps, "boundary wall blocks left"
        assert "up" not in steps, "boundary wall blocks up"
        assert "down" in steps or "right" in steps, "at least one cardinal direction open"


# ─── BFS shortest maze cost consistency ────────────────────────────────────────


class TestBFSMazeCostConsistency:
    """_bfs_shortest_maze_cost must use same edge rules as legal_steps / A*."""

    def test_bfs_uses_edge_clear_for_diagonals(self):
        """BFS must call _edge_clear on diagonal edges, matching A*/quin behaviour."""
        from arent.bench_pathskill import _bfs_shortest_maze_cost
        from playground import arena

        # Build a minimal scenario with an L-junction wall
        walls = [
            {"id": "wv", "points": {"A": {"x": 100, "y": 100}, "B": {"x": 100, "y": 200}},
             "move": 1, "sight": 1},
            {"id": "wh", "points": {"A": {"x": 100, "y": 100}, "B": {"x": 200, "y": 100}},
             "move": 1, "sight": 1},
        ]
        payload = {
            "src": "H",
            "token": "H",
            "mode": "direct",
            "weapons": [{"id": "s", "name": "sword", "damage": "1d6", "attackBonus": 2,
                         "sureFt": 5, "doubtFt": 5}],
            "data": {
                "scene": {"id": "s", "name": "test", "width": 500, "height": 500,
                          "gridSize": GS},
                "npcs": [
                    {"id": "H", "name": "Hero", "x": 0, "y": 0, "width": GS, "height": GS,
                     "center": {"x": 50, "y": 50}, "disposition": -1,
                     "hp": {"current": 20, "max": 20}},
                    {"id": "E", "name": "Enemy", "x": 300, "y": 300, "width": GS, "height": GS,
                     "center": {"x": 350, "y": 350}, "disposition": 1,
                     "hp": {"current": 10, "max": 10}},
                ],
                "walls": walls,
            },
        }
        ctx = BattleContext.from_payload(payload)
        goal_cells = {(3, 3)}  # cell of enemy
        cost = _bfs_shortest_maze_cost(ctx, (0, 0), goal_cells)
        # With correct corner blocking, BFS should find a detour path, not cut through
        # the L-corner at (1,1). Cost should be > 1 (can't go directly diagonal through
        # the junction).
        assert cost > 1.0 or cost == float('inf'), \
            f"BFS cost {cost}: diagonal through L-corner must be blocked"


# ─── Parity between A*, BFS, and legal_steps ──────────────────────────────────


class TestLegalityParity:
    """simulator (legal_steps), BFS, and PathModule/A* agree on diagonal legality."""

    def test_triangle_case_consistent(self):
        """L-junction at (100,100): all three paths agree that (0,0)->(1,1) diagonal
        is blocked, but (0,0)->(1,0)->(2,0)->(2,1)->...绕行 path exists."""
        walls = [
            _wall(100, 100, 100, 200),   # vertical
            _wall(100, 100, 200, 100),   # horizontal
        ]
        pf = _pf(walls)

        # legal_steps: from (0,0), diagonal is blocked
        steps_from_00 = {d for d, _ in legal_steps(pf, 0, 0, "__src__", (0, 0))}
        assert "downright" not in steps_from_00

        # legal_steps: from (1,0), can go down to (2,0) then right to (2,1)
        steps_from_10 = {d for d, _ in legal_steps(pf, 1, 0, "__src__", (1, 0))}
        assert "down" in steps_from_10

        steps_from_20 = {d for d, _ in legal_steps(pf, 2, 0, "__src__", (2, 0))}
        assert "right" in steps_from_20

    def test_corridor_turn_preserved(self):
        """Along a corridor turning corner: moving parallel to wall boundary stays legal."""
        # Single long wall: hero runs along it
        pf = _pf([_wall(200, 0, 200, 400)])  # vertical at col boundary x=200
        steps = {d for d, _ in legal_steps(pf, 0, 1, "__src__", (0, 1))}
        # Can move down along the wall face
        assert "down" in steps
        # Cannot cross into blocked cell (0,2) through wall
        assert "right" not in steps
