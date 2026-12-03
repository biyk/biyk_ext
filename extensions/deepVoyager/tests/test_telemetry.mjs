import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const src = path.resolve(__dirname, '../utils/telemetry.js');
const tmp = path.resolve(__dirname, '._telemetry_tmp.mjs');
fs.copyFileSync(src, tmp);
const t = await import(pathToFileURL(tmp).href);
process.on('exit', () => { try { fs.unlinkSync(tmp); } catch {} });

let passed = 0;
let failed = 0;
function run(name, fn) {
  try {
    fn();
    console.log(`ok - ${name}`);
    passed++;
  } catch (e) {
    console.error(`not ok - ${name}`);
    console.error(e);
    failed++;
  }
}

function state(entries) {
  return { scene: { gridSize: 50 }, npcs: entries.map(([id, x, y, hp, disposition]) => ({
    id, x, y, width: 50, hp: { current: hp, max: 40 }, disposition,
  })) };
}

const exec = (actions, errors = []) => ({ actions, errors });

run('cellOf uses the grid size and rounds to a cell', () => {
  assert.deepEqual(t.cellOf({ x: 612, y: 305, width: 50 }, 50), [12, 6]);
  assert.deepEqual(t.cellOf({ x: 99, y: 149, width: 50 }, 50), [2, 3]);
});

run('diffTokens derives cells, HP, damage and kills without storing the observation', () => {
  const before = t.tokenMap(state([['A', 0, 0, 40, -1], ['E1', 100, 0, 12, 1], ['E2', 200, 0, 8, 1]]));
  const after = t.tokenMap(state([['A', 50, 0, 35, -1], ['E1', 100, 0, 0, 1], ['E2', 200, 0, 8, 1]]));
  const d = t.diffTokens(before, after, 'A');
  assert.deepEqual(d.cell_before, [0, 0]);
  assert.deepEqual(d.cell_after, [1, 0]);
  assert.equal(d.hp_before, 40);
  assert.equal(d.hp_after, 35);
  assert.equal(d.damage_received, 5);
  assert.equal(d.damage_dealt, 12);
  assert.deepEqual(d.killed_targets, ['E1']);
  assert.equal(d.moved, true);
});

run('standing in strike is not a stuck turn, repeated no-progress is', () => {
  const strike = t.deriveStuck({
    moved: false,
    attacked: true,
    defended: false,
    routeStatus: 'already_in_goal',
    previousStreak: 1,
  });
  assert.equal(strike.no_progress, false);
  assert.equal(strike.stuck_streak, 0);
  assert.equal(t.deriveStanding({ moved: false, attacked: true, defended: false }),
    'standing_in_strike');

  const first = t.deriveStuck({ moved: false, attacked: false, defended: false,
    routeStatus: 'no_budget', previousStreak: 0 });
  const second = t.deriveStuck({ moved: false, attacked: false, defended: false,
    routeStatus: 'no_budget', previousStreak: first.stuck_streak });
  assert.equal(first.no_progress, true);
  assert.equal(first.stuck_streak, 1);
  assert.equal(second.stuck_streak, 2);
  assert.equal(second.stuck, true);
  assert.equal(t.deriveStanding({ moved: false, attacked: false, defended: false }),
    'standing_unexplained');
  assert.equal(t.deriveStanding({ moved: false, attacked: false, defended: true }),
    'standing_defensive');
});

run('buildActual keeps plan separate from fact and marks target switch after death', () => {
  const actual = t.buildActual({
    beforeState: state([['A', 0, 0, 40, -1], ['E1', 100, 0, 12, 1], ['E2', 300, 0, 9, 1]]),
    afterState: state([['A', 0, 0, 38, -1], ['E1', 100, 0, 0, 1], ['E2', 300, 0, 9, 1]]),
    actorId: 'A',
    gridSize: 50,
    plannedActions: [{ action: 'target', conf: { id: 'E2' } }],
    execution: exec([
      { action: 'target', target: 'E2', success: true },
      { action: 'use', itemId: 'bow', target: 'E2', success: true, mode: 'ranged' },
    ]),
    limit: { move: 5, use: 0, bonus: 1, target: 0 },
    moveBudget: 6,
    routeStatus: 'already_in_goal',
    intentTargetId: 'E2',
    previousTargetId: 'E1',
    previousStreak: 0,
  });
  assert.equal(actual.actor.hp_after, 38);
  assert.equal(actual.actor.damage_received, 2);
  assert.equal(actual.standing_type, 'standing_in_strike');
  assert.equal(actual.stuck_streak, 0);
  assert.equal(actual.actual_target_id, 'E2');
  assert.deepEqual(actual.target_switch, { changed: true, reason: 'target_dead' });
  assert.deepEqual(actual.resources, {
    action: 1, bonus: 0, reaction: 0, reaction_measured: false, movement_cells: 1,
  });
  assert.equal(actual.battle_result, null);
  assert(actual.interesting.includes('target_changed_after_death'));
  assert(actual.interesting.includes('ranged_weapon_chosen'));
  assert(actual.execution.actions.length === 2);
});

run('battle_result reports a win when every enemy is down', () => {
  const actual = t.buildActual({
    beforeState: state([['A', 0, 0, 40, -1], ['E1', 100, 0, 12, 1]]),
    afterState: state([['A', 0, 0, 40, -1], ['E1', 100, 0, 0, 1]]),
    actorId: 'A', gridSize: 50, plannedActions: [], execution: exec([]),
    limit: { move: 6, use: 1, bonus: 1, target: 1 }, moveBudget: 6,
  });
  assert.equal(actual.battle_result, 'win');
});

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exitCode = 1;
