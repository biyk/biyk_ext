// Чистые функции походного журнала хода:-plan отдельно, факт Foundry отдельно.
// Никаких Foundry-глобалов: модуль можно прогонять в Node-тестах.

export function newTelemetryId() {
    const cryptoRef = globalThis.crypto;
    if (cryptoRef && typeof cryptoRef.randomUUID === 'function') return cryptoRef.randomUUID();
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function cellOf(entry, gridSize) {
    const step = Number(gridSize);
    const size = Number.isFinite(step) && step > 0 ? step : (Number(entry?.width) || 1);
    return [Math.round((Number(entry?.x) || 0) / size),
            Math.round((Number(entry?.y) || 0) / size)];
}

export function tokenMap(state, gridSize) {
    const out = {};
    const step = state?.scene?.gridSize || gridSize;
    for (const npc of state?.npcs || []) {
        if (!npc?.id) continue;
        out[npc.id] = {
            cell: cellOf(npc, step),
            hp: Number(npc.hp?.current ?? 0),
            max: Number(npc.hp?.max ?? 0),
            disposition: npc.disposition,
        };
    }
    return out;
}

export function diffTokens(before, after, actorId) {
    const b = before[actorId] || {};
    const a = after[actorId] || {};
    let damageDealt = 0;
    const killed = [];
    for (const [id, afterToken] of Object.entries(after)) {
        if (id === actorId) continue;
        if (b.disposition !== undefined && afterToken.disposition === b.disposition) continue;
        const hpBefore = Number((before[id] || {}).hp ?? 0);
        const hpAfter = Number(afterToken.hp ?? 0);
        const damage = Math.max(0, hpBefore - hpAfter);
        if (damage > 0) damageDealt += damage;
        if (hpBefore > 0 && hpAfter <= 0) killed.push(id);
    }
    const cellBefore = b.cell || null;
    const cellAfter = a.cell || null;
    return {
        cell_before: cellBefore,
        cell_after: cellAfter,
        hp_before: Number(b.hp ?? 0),
        hp_after: Number(a.hp ?? 0),
        damage_dealt: damageDealt,
        damage_received: Math.max(0, Number(b.hp ?? 0) - Number(a.hp ?? 0)),
        killed_targets: killed,
        moved: Boolean(cellBefore && cellAfter &&
            (cellBefore[0] !== cellAfter[0] || cellBefore[1] !== cellAfter[1])),
    };
}

export function deriveStanding({ moved, attacked, defended }) {
    if (moved) return null;
    if (attacked) return 'standing_in_strike';
    if (defended) return 'standing_defensive';
    return 'standing_unexplained';
}

export function deriveStuck({ moved, attacked, defended, routeStatus, previousStreak = 0 }) {
    // §10.1: no-progress — второго и последующего подряд считаем застреванием.
    // Стояние в ударе/защите и уже достигнутая позиция — не no-progress.
    const benign = ['already_in_goal', 'route_blocked', 'no_goal_cells', null, undefined];
    const noProgress = !moved && !attacked && !defended && !benign.includes(routeStatus);
    const stuckStreak = noProgress ? (Number(previousStreak) || 0) + 1 : 0;
    return { no_progress: noProgress, stuck_streak: stuckStreak, stuck: stuckStreak >= 2 };
}

export function resourceUsage({ limit = {}, moveBudget = 0 }) {
    const clamp = (x) => Math.max(0, Math.min(1, Number(x) || 0));
    return {
        action: clamp(1 - Number(limit.use ?? 1)),
        bonus: clamp(1 - Number(limit.bonus ?? 1)),
        reaction: 0,          // движок сегодня не считает реакции — честно помечаем
        reaction_measured: false,
        movement_cells: Math.max(0, Number(moveBudget) - Number(limit.move ?? 0)),
    };
}

export function deriveTargetSwitch({ plannedTargetId, previousTargetId,
                                     beforeMap = {}, afterMap = {}, intentTargetId = null }) {
    if (!previousTargetId || !plannedTargetId || previousTargetId === plannedTargetId) {
        return { changed: false, reason: null };
    }
    const afterHp = Number((afterMap[previousTargetId] ||
                            beforeMap[previousTargetId] || {}).hp ?? 1);
    const reason = afterHp <= 0 ? 'target_dead'
        : (intentTargetId && intentTargetId !== previousTargetId ? 'intent_changed' : 'unknown');
    return { changed: true, reason };
}

function isManeuver(action, kind) {
    const text = String(action?.maneuver || '').toLowerCase();
    if (kind === 'dash') return /dash|рывок|ускоренн/.test(text);
    if (kind === 'defensive') return /disengag|отступлен|dodg|уворот|уклонен/.test(text);
    return false;
}

export function interestingSituations({ beforeMap = {}, actorId, plannedTargetId,
                                        route = {}, routeStatus, executedActions = [],
                                        targetSwitch = {}, diff = {}, moved = false }) {
    const out = [];
    const actor = beforeMap[actorId] || {};
    const enemies = Object.entries(beforeMap)
        .filter(([id, token]) => id !== actorId && token.hp > 0 &&
            (actor.disposition === undefined || token.disposition !== actor.disposition));
    if (plannedTargetId && enemies.length && actor.cell) {
        const dist = (a, b) => Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
        const nearest = enemies.map(([id, token]) => [id, dist(token.cell, actor.cell)])
            .sort((a, b) => a[1] - b[1])[0]?.[0];
        if (nearest && nearest !== plannedTargetId) out.push('dangerous_target_over_nearest');
    }
    if (routeStatus === 'no_budget' && moved) out.push('no_budget_keeps_moving');
    if (targetSwitch.reason === 'target_dead') out.push('target_changed_after_death');
    if (executedActions.some(a => a.success && isManeuver(a, 'dash'))) out.push('dash_used');
    if (executedActions.some(a => a.success && isManeuver(a, 'defensive'))) out.push('disengage_under_threat');
    const mode = route.mode || executedActions.find(a => a.action === 'use')?.mode;
    if (mode === 'ranged' && executedActions.some(a => a.action === 'use' && a.success)) {
        out.push('ranged_weapon_chosen');
    }
    if (route.goal && diff.cell_before && route.path_steps >
        Math.max(Math.abs(route.goal[0] - diff.cell_before[0]),
                 Math.abs(route.goal[1] - diff.cell_before[1])) + 2) {
        out.push('detour_around_obstacle');
    }
    return [...new Set(out)];
}

export function battleResult(beforeMap = {}, afterMap = {}, actorId) {
    const actorAfter = afterMap[actorId];
    if (actorAfter && Number(actorAfter.hp ?? 1) <= 0) return 'loss';
    const actorBefore = beforeMap[actorId] || {};
    const enemies = Object.entries(beforeMap)
        .filter(([id, token]) => id !== actorId &&
            (actorBefore.disposition === undefined || token.disposition !== actorBefore.disposition));
    if (!enemies.length) return null;
    const allDown = enemies.every(([id]) => Number((afterMap[id] || {}).hp ?? 1) <= 0);
    return allDown ? 'win' : null;
}

export function buildActual({ beforeState, afterState, actorId, gridSize,
                              plannedActions = [], execution = {}, limit = {},
                              moveBudget = 0, route = {}, routeStatus = null,
                              intentTargetId = null, previousTargetId = null,
                              previousStreak = 0 }) {
    const beforeMap = tokenMap(beforeState, gridSize);
    const afterMap = tokenMap(afterState, gridSize);
    const diff = diffTokens(beforeMap, afterMap, actorId);
    const actions = execution.actions || [];
    const attacked = actions.some(a => a.action === 'use' && !a.maneuver && a.success);
    const defended = actions.some(a => a.action === 'use' && isManeuver(a, 'defensive') && a.success);
    const stuck = deriveStuck({ moved: diff.moved, attacked, defended,
                                routeStatus, previousStreak });
    const plannedTargetId = plannedActions.find(a => a.action === 'target' && a.conf?.id)?.conf.id
        || actions.find(a => a.target)?.target || null;
    const targetSwitch = deriveTargetSwitch({ plannedTargetId, previousTargetId,
                                              beforeMap, afterMap, intentTargetId });
    const illegalActions = actions.filter(a => a.success === false).length;
    const actualTargetId = actions.find(a => a.target && a.success)?.target || null;
    return {
        actor: diff,
        execution: {
            ...execution,
            action: actions.find(a => a.success)?.action || null,
            action_target: actualTargetId,
            actual_damage_target: diff.damage_dealt > 0 ? actualTargetId : null,
            damage_dealt: diff.damage_dealt,
            damage_received: diff.damage_received,
            legal: illegalActions === 0 && (execution.errors || []).length === 0,
            illegal_actions: illegalActions,
        },
        planned_actions: plannedActions,
        actual_target_id: actualTargetId,
        stuck_streak: stuck.stuck_streak,
        no_progress: stuck.no_progress,
        stuck: stuck.stuck,
        standing_type: deriveStanding({ moved: diff.moved, attacked, defended }),
        target_switch: targetSwitch,
        resources: resourceUsage({ limit, moveBudget }),
        interesting: interestingSituations({ beforeMap, actorId, plannedTargetId,
                                             route, routeStatus, executedActions: actions,
                                             targetSwitch, diff, moved: diff.moved }),
        battle_result: battleResult(beforeMap, afterMap, actorId),
    };
}
