//! Runtime, shadow-time, and TTFT estimation for placement and backfilling.
use super::place::{Placement, kv_need};
use super::{Scheduler, worth_saving};
use crate::backend::Backend;
use crate::pool::{Layout, Preparation, SlotState};
use crate::{Demand, Millis, Tokens};

impl Scheduler {
    /// Estimates the earliest time (ms from `now`) that running work on some
    /// serving backend with known speed estimates will free enough room for
    /// `head_demand`. Returns `None` when no serving backend's running work is
    /// estimable.
    pub(super) fn head_shadow_ms(&self, head_demand: &Demand, now: Millis) -> Option<Millis> {
        let floor = head_demand
            .min_prompt()
            .saturating_add(head_demand.min_generation);
        let mut best: Option<Millis> = None;
        for backend in &self.backends {
            let limit = backend.pool.layout.request_limit();
            if !backend.serves(head_demand.model) || floor > limit {
                continue;
            }
            let exclusive = head_demand.exclusive
                || (!head_demand.pinned && matches!(backend.pool.layout, Layout::Unified { .. }));
            let mut running_slots: Vec<(Millis, Tokens)> = Vec::new();
            let mut estimable = true;
            let mut fixed_usage = backend.pool.stray;
            let mut faulted = false;
            for state in &backend.pool.slots {
                match state {
                    SlotState::Empty | SlotState::Idle(_) => {}
                    SlotState::Running(_) | SlotState::Preparing(_) => {
                        let Some(entry) = self.slot_remaining_ms(backend, state, now) else {
                            estimable = false;
                            break;
                        };
                        running_slots.push(entry);
                    }
                    SlotState::Faulted { holding, .. } => {
                        faulted = true;
                        fixed_usage = fixed_usage.saturating_add(*holding);
                    }
                    SlotState::Evicting { .. } | SlotState::Preempting { .. } => {
                        fixed_usage = fixed_usage.saturating_add(state.usage());
                    }
                }
            }
            if !estimable || running_slots.is_empty() {
                continue;
            }
            running_slots.sort_by_key(|(rem_ms, _)| *rem_ms);
            let candidate = match backend.pool.layout {
                Layout::Unified { capacity } => {
                    if exclusive {
                        if backend.pool.stray > 0 || faulted {
                            None
                        } else {
                            running_slots.iter().map(|(rem_ms, _)| *rem_ms).max()
                        }
                    } else {
                        let head_need = kv_need(head_demand, backend.overrun, capacity);
                        let running_usage: Tokens = running_slots
                            .iter()
                            .map(|(_, tokens)| *tokens)
                            .fold(0, Tokens::saturating_add);
                        let non_evictable = fixed_usage.saturating_add(running_usage);
                        let deficit = non_evictable
                            .saturating_add(head_need)
                            .saturating_sub(capacity);
                        let mut freed: Tokens = 0;
                        let mut found = None;
                        for (rem_ms, tokens) in &running_slots {
                            freed = freed.saturating_add(*tokens);
                            if freed >= deficit {
                                found = Some(*rem_ms);
                                break;
                            }
                        }
                        found
                    }
                }
                Layout::Split { .. } => {
                    if exclusive {
                        running_slots.iter().map(|(rem_ms, _)| *rem_ms).max()
                    } else {
                        Some(running_slots[0].0)
                    }
                }
            };
            if let Some(time) = candidate {
                best = Some(best.map_or(time, |current| current.min(time)));
            }
        }
        best
    }

    fn slot_remaining_ms(
        &self,
        backend: &Backend,
        state: &SlotState,
        now: Millis,
    ) -> Option<(Millis, Tokens)> {
        match state {
            SlotState::Running(running) => {
                let exp_gen = self.expected_generation(
                    running.waiting.demand.class,
                    running.waiting.demand.generation,
                );
                if exp_gen > 0 && !backend.decode_observed {
                    return None;
                }
                let decode_ms = tokens_to_ms(exp_gen, backend.decode_tps);
                let rem = if let Some(started_at) = running.started_at {
                    let elapsed = u128::from(now.saturating_sub(started_at));
                    decode_ms.saturating_sub(elapsed)
                } else {
                    let uncached = running
                        .waiting
                        .demand
                        .prompt
                        .saturating_sub(running.reuse.tokens);
                    if uncached > 0 && !backend.prefill_observed {
                        return None;
                    }
                    let prefill_ms = tokens_to_ms(uncached, backend.prefill_tps);
                    let elapsed = u128::from(now.saturating_sub(running.since));
                    prefill_ms.saturating_add(decode_ms).saturating_sub(elapsed)
                };
                Some((u64::try_from(rem).unwrap_or(u64::MAX), running.reserved))
            }
            SlotState::Preparing(claim) => {
                if !backend.has_speed_estimate() {
                    return None;
                }
                let op_elapsed = now.saturating_sub(claim.op_started_at);
                let op_rem = match &claim.preparation {
                    Preparation::Restoring { .. } => backend.restore_ms.saturating_sub(op_elapsed),
                    Preparation::Saving { .. } => backend.save_ms.saturating_sub(op_elapsed),
                    Preparation::Clearing { save, restore, .. } => {
                        let save_part = if save.is_some() {
                            backend.save_ms.saturating_sub(op_elapsed)
                        } else {
                            0
                        };
                        let restore_part = if restore.is_some() {
                            backend.restore_ms
                        } else {
                            0
                        };
                        save_part.saturating_add(restore_part)
                    }
                };
                let uncached = claim
                    .waiting
                    .demand
                    .prompt
                    .saturating_sub(claim.reuse.tokens);
                let prefill_ms = tokens_to_ms(uncached, backend.prefill_tps);
                let exp_gen =
                    self.expected_generation(claim.waiting.demand.class, claim.generation);
                let decode_ms = tokens_to_ms(exp_gen, backend.decode_tps);
                let total = u128::from(op_rem)
                    .saturating_add(prefill_ms)
                    .saturating_add(decode_ms);
                Some((
                    u64::try_from(total).unwrap_or(u64::MAX),
                    claim.reserved.max(claim.holding),
                ))
            }
            _ => None,
        }
    }

    pub(super) fn est_runtime_ms(&self, demand: &Demand, placement: &Placement) -> Option<Millis> {
        let backend = self.backend(placement.slot.backend)?;
        let uncached = demand.prompt.saturating_sub(placement.reuse.tokens);
        let exp_gen = self.expected_generation(demand.class, placement.generation);
        let clearing_save = placement.clear
            && matches!(
                backend.pool.slots.get(placement.slot.index),
                Some(SlotState::Idle(resident))
                    if worth_saving(&self.config.eviction, backend.swap, resident)
            );
        let busy = backend.pool.busy();
        let ttft_ms = u128::from(estimate_ttft_ms(
            backend,
            uncached,
            placement.restore.is_some(),
            placement.save_first || clearing_save,
            busy,
        ));
        let decode_ms = tokens_to_ms(exp_gen, backend.decode_tps);
        let total = ttft_ms.saturating_add(decode_ms);
        Some(u64::try_from(total).unwrap_or(u64::MAX))
    }
}

pub(super) fn estimate_ttft_ms(
    backend: &Backend,
    uncached_tokens: Tokens,
    has_restore: bool,
    has_save: bool,
    busy: usize,
) -> u64 {
    let restore_ms = if has_restore { backend.restore_ms } else { 0 };
    let save_ms = if has_save { backend.save_ms } else { 0 };
    let io_ms = u128::from(restore_ms).saturating_add(u128::from(save_ms));
    let prefill_ms = tokens_to_ms(uncached_tokens, backend.prefill_tps);
    let contention = u128::from(busy as u64).saturating_add(1);
    let total = io_ms.saturating_add(prefill_ms.saturating_mul(contention));
    u64::try_from(total).unwrap_or(u64::MAX)
}

fn tokens_to_ms(tokens: Tokens, tps: u64) -> u128 {
    if tokens == 0 {
        0
    } else {
        (u128::from(tokens) * 1000).div_ceil(u128::from(tps.max(1)))
    }
}
