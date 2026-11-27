import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// help.js is ESM source but .js; copy to .mjs for Node runtime test without package.json type changes.
const src = path.resolve(__dirname, '../utils/help.js');
const tmp = path.resolve(__dirname, '._help_tmp.mjs');
fs.copyFileSync(src, tmp);
const { buildWeapons, buildActions } = await import(pathToFileURL(tmp).href);
process.on('exit', () => { try { fs.unlinkSync(tmp); } catch {} });

function mockItem(overrides = {}) {
  const base = {
    id: 'i1',
    name: 'Item',
    type: 'weapon',
    system: {
      equipped: true,
      actionType: 'mwak',
      attackBonus: 2,
      damage: { parts: [['1d6+2', 'slashing']] },
      range: { value: 5, long: null, units: 'ft' },
      properties: new Set(['fin']),
    },
    labels: { toHit: '+4', derivedDamage: [{ formula: '1d6 + 2' }] },
  };
  const item = { ...base, ...overrides };
  item.system = { ...base.system, ...(overrides.system || {}) };
  if (overrides.system?.damage) item.system.damage = overrides.system.damage;
  if (overrides.system?.range) item.system.range = overrides.system.range;
  if (overrides.system?.properties) item.system.properties = overrides.system.properties;
  item.labels = { ...base.labels, ...(overrides.labels || {}) };
  return item;
}

function mockToken(items) {
  return { actor: { items } };
}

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

// --- weapon attacks ---
run('buildWeapons returns equipped weapon attacks only', () => {
  const sword = mockItem({ id: 'sw', name: 'Sword', type: 'weapon' });
  const unequipped = mockItem({ id: 'ue', name: 'Unequipped', system: { equipped: false } });
  const feat = mockItem({ id: 'bite', name: 'Bite', type: 'feat', system: { actionType: 'mwak', equipped: undefined } });
  const token = mockToken([sword, unequipped, feat]);
  const ws = buildWeapons(token);
  assert.deepEqual(ws.map(w => w.id), ['sw', 'bite']);
  assert.equal(ws[0].actionKind, 'weapon');
  assert.deepEqual(ws[0].modes, ['melee']);
});

// --- msak/rsak spell-cast actions ---
run('buildActions includes msak/rsak spell attacks with damage', () => {
  const sword = mockItem({ id: 'sw', name: 'Sword', type: 'weapon' });
  const fireBolt = mockItem({
    id: 'fb', name: 'Fire Bolt', type: 'spell',
    system: {
      equipped: undefined, actionType: 'rsak', attackBonus: 5,
      damage: { parts: [['1d10', 'fire']] },
      range: { value: 120, long: null, units: 'ft' },
      properties: new Set(),
    },
    labels: { toHit: '+7', derivedDamage: [{ formula: '1d10' }] },
  });
  const shockingGrasp = mockItem({
    id: 'sg', name: 'Shocking Grasp', type: 'spell',
    system: {
      equipped: undefined, actionType: 'msak', attackBonus: 5,
      damage: { parts: [['1d8', 'lightning']] },
      range: { value: 5, long: null, units: 'ft' },
      properties: new Set(),
    },
    labels: { toHit: '+7', derivedDamage: [{ formula: '1d8' }] },
  });
  const token = mockToken([sword, fireBolt, shockingGrasp]);
  const actions = buildActions(token);
  assert.deepEqual(actions.map(a => a.id), ['sw', 'fb', 'sg']);
  assert.equal(actions[1].actionKind, 'spell');
  assert.deepEqual(actions[1].modes, ['spell']);
  assert.equal(actions[2].actionKind, 'spell');
  assert.deepEqual(actions[2].modes, ['spell']);
});

// --- no damage spell excluded ---
run('buildActions excludes spell attack without damage (fail-closed)', () => {
  const noDmg = mockItem({
    id: 'nodmg', name: 'No Damage Spell', type: 'spell',
    system: {
      equipped: undefined, actionType: 'rsak', attackBonus: 5,
      damage: { parts: [] }, range: { value: 60, long: null },
      properties: new Set(),
    },
    labels: { toHit: '+7' },
  });
  const nullDmg = mockItem({
    id: 'nulldmg', name: 'Null Damage', type: 'spell',
    system: {
      equipped: undefined, actionType: 'msak',
      damage: { parts: [[null, 'force']] }, range: { value: 5, long: null },
      properties: new Set(),
    },
  });
  const token = mockToken([noDmg, nullDmg]);
  assert.deepEqual(buildActions(token), []);
});

// --- unknown types excluded ---
run('buildActions excludes unknown/non-attack spell types', () => {
  const utility = mockItem({
    id: 'util', name: 'Shield', type: 'spell',
    system: { actionType: 'util', damage: { parts: [] }, range: { value: 0, long: null } },
  });
  const save = mockItem({
    id: 'save', name: 'Fireball', type: 'spell',
    system: { actionType: 'save', damage: { parts: [['8d6', 'fire']] }, range: { value: 150, long: null } },
  });
  const consumable = mockItem({
    id: 'pot', name: 'Potion', type: 'consumable',
    system: { actionType: 'heal', damage: { parts: [] }, range: { value: 0, long: null }, properties: new Set() },
  });
  const unknownSpellAttack = mockItem({
    id: 'unk', name: 'Unknown', type: 'spell',
    system: { actionType: 'heal', damage: { parts: [['1d8', 'healing']] }, range: { value: 30, long: null }, properties: new Set() },
  });
  const token = mockToken([utility, save, consumable, unknownSpellAttack]);
  assert.deepEqual(buildActions(token), []);
  assert.deepEqual(buildWeapons(token), []);
});

// --- both catalogs passed in /plan payload ---
run('/plan payload includes weapons and actions catalogs', () => {
  const sword = mockItem({ id: 'sw', name: 'Sword', type: 'weapon' });
  const fireBolt = mockItem({
    id: 'fb', name: 'Fire Bolt', type: 'spell',
    system: {
      equipped: undefined, actionType: 'rsak', attackBonus: 5,
      damage: { parts: [['1d10', 'fire']] },
      range: { value: 120, long: null, units: 'ft' },
      properties: new Set(),
    },
    labels: { toHit: '+7', derivedDamage: [{ formula: '1d10' }] },
  });
  const token = mockToken([sword, fireBolt]);
  const weapons = buildWeapons(token);
  const actionCatalog = buildActions(token);

  // Replicate index.js getPlanActions payload shape
  const srcToken = { id: 'src1' };
  const targetId = 'tgt1';
  const speed = 30;
  const data = { scene: { id: 's', name: 'n', width: 100, height: 100, gridSize: 100 }, npcs: [], walls: [] };
  const payload = { src: srcToken.id, token: targetId, speed, weapons, data };
  if (Array.isArray(actionCatalog) && actionCatalog.length) payload.actions = actionCatalog;

  assert.equal(payload.src, 'src1');
  assert.equal(payload.token, 'tgt1');
  assert.equal(payload.speed, 30);
  assert.deepEqual(payload.weapons.map(w => w.id), ['sw']);
  assert.deepEqual(payload.actions.map(a => a.id), ['sw', 'fb']);
  assert.ok(Array.isArray(payload.weapons));
  assert.ok(Array.isArray(payload.actions));
  assert.ok(payload.weapons.every(w => w.actionKind === 'weapon'));
  assert.ok(payload.actions.some(a => a.actionKind === 'spell'));
});

run('buildWeapons is backward compatible and does not include spells', () => {
  const spell = mockItem({
    id: 'fb', name: 'Fire Bolt', type: 'spell',
    system: { actionType: 'rsak', damage: { parts: [['1d10', 'fire']] }, range: { value: 120, long: null }, properties: new Set() },
  });
  const token = mockToken([spell]);
  assert.deepEqual(buildWeapons(token), []);
  assert.equal(buildActions(token).length, 1);
});

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
