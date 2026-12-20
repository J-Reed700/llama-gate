//! The scheduler: events in, commands out.
//!
//! Every decision is a pure function of the scheduler's state and the event
//! it is handling. The caller performs the returned commands (forward a
//! request, save, restore or erase a slot, stop a request, answer a
//! refusal) and reports their outcomes back as further events.
//!
//! This module holds the state and the event handlers; [`protocol`] defines
//! the public configuration/event/command DTOs, [`place`] decides where and
//! when requests run, [`estimate`] computes runtime and TTFT estimates, and
//! [`status`] describes the state.
mod estimate;
mod place;
mod protocol;
mod status;

pub use protocol::{
    Backfill, Command, Event, EvictOutcome, EvictionPolicy, Notice, Observation, PreemptOutcome,
    RestoreOutcome, SaveOutcome, SchedulerConfig,
};
pub use status::{BackendStatus, SlotStatus, Status, WaitingStatus};

use crate::backend::{Backend, Shape, ewma_u64};
use crate::evict::EvictionOrder;
use crate::pool::{Pool, Preparation, Resident, Reuse, SlotState, Waiting};
use crate::queue::QueueOrder;
use crate::{
    BackendId, Class, ClassId, ClientId, Demand, Millis, OpId, Prefix, Rejection, SlotId,
    SnapshotId, SnapshotIndex, TicketId, Tokens,
};
use place::Launch;
use std::collections::{BTreeMap, BTreeSet};

/// A server's partial reuse is given up after this many misses without a
/// single hit.
const PARTIAL_TRIALS: u32 = 3;

/// Prior expected generation length per class before any request finishes.
const DEFAULT_EXPECTED_GENERATION: Tokens = 256;

struct Finish {
    ticket: TicketId,
    resident: Option<Tokens>,
    generated: Option<Tokens>,
    cached: Option<Tokens>,
    now: Millis,
    record_telemetry: bool,
}

pub struct Scheduler {
    config: SchedulerConfig,
    backends: Vec<Backend>,
    waiting: Vec<Waiting>,
    order: Box<dyn QueueOrder>,
    victims: Box<dyn EvictionOrder>,
    sequence: u64,
    ops: u64,
    closing: bool,
    /// Requests started during the current scheduling pass, which are never
    /// paused in the same pass.
    fresh: BTreeSet<TicketId>,
    /// Per-class EWMA of observed generation length (strictly for runtime
    /// estimation, never for KV cell reservations).
    class_expected_generation: Vec<(Tokens, bool)>,
}

impl std::fmt::Debug for Scheduler {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Scheduler")
            .field("backends", &self.backends.len())
            .field("usage", &self.usage())
            .field("waiting", &self.waiting.len())
            .finish_non_exhaustive()
    }
}

impl Scheduler {
    /// A scheduler with no backends yet: announce each with
    /// [`Event::BackendUp`]. Requests arriving before then wait.
    pub fn new(
        config: SchedulerConfig,
        order: Box<dyn QueueOrder>,
        victims: Box<dyn EvictionOrder>,
    ) -> Self {
        assert!(!config.classes.is_empty(), "at least one class is required");
        let class_expected_generation =
            vec![(DEFAULT_EXPECTED_GENERATION, false); config.classes.len()];
        Self {
            config,
            backends: Vec::new(),
            waiting: Vec::new(),
            order,
            victims,
            sequence: 0,
            ops: 0,
            closing: false,
            fresh: BTreeSet::new(),
            class_expected_generation,
        }
    }

    /// Applies one event and returns the work it makes possible.
    pub fn handle(&mut self, event: Event) -> Vec<Command> {
        let now = event.now();
        let mut out = Vec::new();
        match event {
            Event::Arrived { ticket, demand, .. } => self.arrive(ticket, demand, now, &mut out),
            Event::Withdrawn {
                ticket, relayed, ..
            } => self.withdraw(ticket, relayed, now, &mut out),
            Event::Started { ticket, .. } => self.started(ticket, now),
            Event::Finished {
                ticket,
                resident,
                generated,
                cached,
                ..
            } => self.finish(
                Finish {
                    ticket,
                    resident,
                    generated,
                    cached,
                    now,
                    record_telemetry: true,
                },
                &mut out,
            ),
            Event::Bounced { ticket, .. } => self.bounced(ticket, now),
            Event::Evicted {
                slot, op, outcome, ..
            } => self.evicted(slot, op, outcome, now, &mut out),
            Event::Saved {
                slot, op, outcome, ..
            } => self.saved(slot, op, outcome, now, &mut out),
            Event::Restored {
                slot, op, outcome, ..
            } => self.restored(slot, op, outcome, now, &mut out),
            Event::Preempted {
                slot, op, outcome, ..
            } => self.preempted(slot, op, outcome, now, &mut out),
            Event::Observed { slots, .. } => self.observe(&slots, now, &mut out),
            Event::BackendUp {
                backend,
                shape,
                restarted,
                snapshots,
                ..
            } => self.backend_up(backend, shape, restarted, snapshots, now, &mut out),
            Event::BackendDown { backend, .. } => self.backend_down(backend),
            Event::Tick { .. } => self.tick(now, &mut out),
            Event::Shutdown { .. } => self.shutdown(&mut out),
        }
        self.schedule(now, &mut out);
        out
    }

    /// Applies a new configuration. `class_of` maps each class id of the
    /// old configuration to its id in the new one (classes may have been
    /// added, removed, or reordered); requests keep their place in line.
    pub fn reconfigure(
        &mut self,
        config: SchedulerConfig,
        class_of: impl Fn(crate::ClassId) -> crate::ClassId,
    ) {
        assert!(!config.classes.is_empty(), "at least one class is required");
        for waiting in &mut self.waiting {
            waiting.demand.class = class_of(waiting.demand.class);
        }
        for backend in &mut self.backends {
            for state in &mut backend.pool.slots {
                match state {
                    SlotState::Preparing(claim) => {
                        claim.waiting.demand.class = class_of(claim.waiting.demand.class);
                    }
                    SlotState::Running(running) | SlotState::Preempting { running, .. } => {
                        running.waiting.demand.class = class_of(running.waiting.demand.class);
                    }
                    _ => {}
                }
            }
        }
        let mut next_gen = vec![(DEFAULT_EXPECTED_GENERATION, false); config.classes.len()];
        for (old_idx, &(tokens, observed)) in self.class_expected_generation.iter().enumerate() {
            if !observed {
                continue;
            }
            let new_idx = usize::from(class_of(ClassId(old_idx as u16)).0);
            if let Some(slot) = next_gen.get_mut(new_idx) {
                *slot = (tokens, true);
            }
        }
        self.class_expected_generation = next_gen;
        self.config = config;
    }

    /// The backend's shape, once it has been announced.
    pub fn shape(&self, backend: BackendId) -> Option<Shape> {
        self.backend(backend)
            .filter(|backend| backend.known)
            .map(Backend::shape)
    }

    pub fn is_online(&self, backend: BackendId) -> bool {
        self.backend(backend).is_some_and(|backend| backend.online)
    }

    /// Stops saving contexts on a backend whose server cannot save slots.
    /// Its contexts are discarded from now on; its existing snapshots can
    /// still be restored.
    pub fn disable_swap(&mut self, backend: BackendId) {
        if let Some(backend) = self.backend_mut(backend) {
            backend.swap = false;
        }
    }

    pub fn swap_enabled(&self, backend: BackendId) -> bool {
        self.backend(backend).is_some_and(|backend| backend.swap)
    }

    /// Sets an optional per-backend partial prefix reuse override (`None` defers
    /// to [`EvictionPolicy::partial`]).
    pub fn set_partial_reuse(&mut self, backend: BackendId, enabled: Option<bool>) {
        let index = usize::from(backend.0);
        if self.backends.len() <= index {
            self.backends.resize_with(index + 1, Backend::unknown);
        }
        self.backends[index].partial_override = enabled;
    }

    pub fn snapshots(&self, backend: BackendId) -> Option<&SnapshotIndex> {
        self.backend(backend).map(|backend| &backend.snapshots)
    }

    pub fn classes(&self) -> &[Class] {
        &self.config.classes
    }

    /// The service the queue policy counts for `client`, for status pages.
    pub fn service(&self, client: ClientId) -> Option<f64> {
        self.order.service(client)
    }

    /// Reserved and resident tokens over every backend. Never exceeds the
    /// sum of the unified capacities.
    pub fn usage(&self) -> Tokens {
        self.backends.iter().map(Backend::usage).sum()
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    // ---------------------------------------------------------------- events

    fn arrive(&mut self, ticket: TicketId, demand: Demand, now: Millis, out: &mut Vec<Command>) {
        let rejection = if self.closing {
            Some(Rejection::ShuttingDown)
        } else if let Some(class) = self.config.classes.get(usize::from(demand.class.0)) {
            let queued = self
                .waiting
                .iter()
                .filter(|waiting| waiting.demand.client == demand.client)
                .count();
            // A prompt no server of its model could ever hold is refused at
            // once rather than when it reaches the head of the line.
            let limit = self.limit(demand.model);
            let min_prompt = demand.min_prompt();
            if let Some(limit) =
                limit.filter(|limit| min_prompt.saturating_add(demand.min_generation) > *limit)
            {
                Some(Rejection::TooLarge {
                    prompt: min_prompt,
                    limit,
                })
            } else {
                class
                    .max_queued_per_client
                    .filter(|max| queued >= *max)
                    .map(|_| Rejection::QueueFull { queued })
            }
        } else {
            Some(Rejection::UnknownClass)
        };
        if let Some(rejection) = rejection {
            out.push(Command::Reject { ticket, rejection });
            return;
        }
        self.sequence += 1;
        self.enqueue(Waiting {
            ticket,
            demand,
            arrived: now,
            sequence: self.sequence,
            bumped: 0,
            paused: false,
            charged: false,
        });
    }

    fn withdraw(
        &mut self,
        ticket: TicketId,
        relayed: Option<Tokens>,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        if let Some(index) = self.position(ticket) {
            // A paused request may still be stopping; its slot completes on
            // its own.
            self.take_waiting(index);
            return;
        }
        let Some(slot) = self.find_ticket(ticket) else {
            return;
        };
        match self.slot_mut(slot) {
            Some(SlotState::Preparing(claim)) => claim.abandoned = true,
            Some(SlotState::Running(running)) => {
                let charged = relayed.unwrap_or(running.waiting.demand.generation);
                self.finish(
                    Finish {
                        ticket,
                        resident: None,
                        generated: Some(charged),
                        cached: None,
                        now,
                        record_telemetry: false,
                    },
                    out,
                );
            }
            _ => {}
        }
    }

    fn started(&mut self, ticket: TicketId, now: Millis) {
        let Some(slot) = self.find_ticket(ticket) else {
            return;
        };
        let (uncached, elapsed, record) = {
            let Some(SlotState::Running(running)) = self.slot_mut(slot) else {
                return;
            };
            running.started = true;
            if running.started_at.is_some() {
                return;
            }
            running.started_at = Some(now);
            let uncached = running
                .waiting
                .demand
                .prompt
                .saturating_sub(running.reuse.tokens);
            let elapsed = now.saturating_sub(running.since);
            (uncached, elapsed, running.telemetry)
        };
        if record && let Some(backend) = self.backend_mut(slot.backend) {
            backend.observe_prefill(uncached, elapsed);
        }
    }

    fn finish(&mut self, finish: Finish, out: &mut Vec<Command>) {
        let Finish {
            ticket,
            resident,
            generated,
            cached,
            now,
            record_telemetry,
        } = finish;
        let Some(slot) = self.find_ticket(ticket) else {
            // Paused just as it completed: it is done, not waiting.
            if let Some(index) = self
                .waiting
                .iter()
                .position(|waiting| waiting.ticket == ticket && waiting.paused)
            {
                let waiting = self.take_waiting(index);
                self.charge_generation(&waiting.demand, generated);
                if record_telemetry && let Some(generated_tokens) = generated {
                    self.observe_generation(waiting.demand.class, generated_tokens);
                }
            }
            return;
        };
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        let running = match std::mem::replace(state, SlotState::Empty) {
            SlotState::Running(running) => running,
            SlotState::Preparing(mut claim) => {
                claim.abandoned = true;
                *state = SlotState::Preparing(claim);
                return;
            }
            other => {
                *state = other;
                return;
            }
        };
        // Without a report the slot may hold anything up to its reservation.
        let tokens = resident.unwrap_or(running.reserved);
        let demand = &running.waiting.demand;
        if demand.pinned && !demand.exclusive {
            *state = SlotState::Idle(Resident {
                tokens,
                prefix: demand.prefix.clone(),
                last_used: now,
            });
        } else {
            // The server chose its slots: an unpinned request's context is in
            // one of them, and several prompts or answers at once (`n`, a
            // prompt list) left a context in each slot they ran in. Until those
            // slots are erased, the pool may hold all it reserved.
            let debt = if demand.exclusive {
                running.reserved.max(tokens)
            } else {
                tokens
            };
            self.strayed(slot, debt, now, out);
        }
        if let Some(resident) = resident {
            self.settle(slot.backend, ticket, running.reserved, resident, out);
        }
        if record_telemetry && let Some(generated_tokens) = generated {
            self.observe_generation(running.waiting.demand.class, generated_tokens);
            if running.telemetry
                && let Some(started_at) = running.started_at
                && let Some(backend) = self.backend_mut(slot.backend)
            {
                backend.observe_decode(generated_tokens, now.saturating_sub(started_at));
            }
        }
        self.charge_generation(&running.waiting.demand, generated);
        self.learn(slot.backend, running.reuse, cached, out);
    }

    /// Compares a finished context with its reservation: an excess becomes a
    /// margin on every later reservation (and a notice), a fit decays it.
    fn settle(
        &mut self,
        id: BackendId,
        ticket: TicketId,
        reserved: Tokens,
        resident: Tokens,
        out: &mut Vec<Command>,
    ) {
        let Some(backend) = self.backend_mut(id) else {
            return;
        };
        if resident > reserved {
            // One wild report must not cost the pool more than an eighth.
            let ceiling = backend.pool.capacity() / 8;
            backend.overrun = backend.overrun.max((resident - reserved).min(ceiling));
            out.push(Command::Notice(Notice::Overran {
                backend: id,
                ticket,
                reserved,
                resident,
            }));
        } else {
            backend.overrun = backend.overrun.saturating_sub(backend.overrun.div_ceil(64));
        }
    }

    /// An unpinned request in `slot` finished; its context is in whichever
    /// slot the server chose. In a split pool that slot's share bounds it.
    /// A unified pool ran it alone, so any empty slot may hold it: it is
    /// counted once, and every such slot is erased, after which it is gone.
    fn strayed(&mut self, slot: SlotId, tokens: Tokens, now: Millis, out: &mut Vec<Command>) {
        let unified = self
            .backend(slot.backend)
            .is_some_and(|backend| matches!(backend.pool.layout, crate::Layout::Unified { .. }));
        if !unified {
            self.set(
                slot,
                SlotState::Idle(Resident {
                    tokens,
                    prefix: Prefix::opaque(tokens),
                    last_used: now,
                }),
            );
            return;
        }
        self.set(slot, SlotState::Empty);
        let empty: Vec<usize> = self
            .backend(slot.backend)
            .map(|backend| {
                backend
                    .pool
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, state)| matches!(state, SlotState::Empty))
                    .map(|(index, _)| index)
                    .collect()
            })
            .unwrap_or_default();
        self.sweep(slot.backend, empty, tokens, now, out);
    }

    /// Up to `debt` cells the gate did not place may be in any of `slots`
    /// of a unified pool: they are counted once, as part of the pool, and
    /// every one of those slots is erased, after which they are gone.
    fn sweep(
        &mut self,
        backend: BackendId,
        slots: Vec<usize>,
        debt: Tokens,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let ops: Vec<OpId> = slots.iter().map(|_| self.next_op()).collect();
        let Some(state) = self.backend_mut(backend) else {
            return;
        };
        state.pool.stray = state.pool.stray.max(debt);
        for (index, op) in slots.into_iter().zip(ops) {
            state.pool.strays.insert(index);
            state.pool.slots[index] = SlotState::Evicting {
                resident: Resident {
                    tokens: 0,
                    prefix: Prefix::opaque(0),
                    last_used: now,
                },
                save: None,
                op,
                op_started_at: now,
                op_telemetry: true,
            };
            out.push(Command::Evict {
                slot: SlotId { backend, index },
                save: None,
                op,
            });
        }
    }

    fn bounced(&mut self, ticket: TicketId, now: Millis) {
        let Some(slot) = self.find_ticket(ticket) else {
            return;
        };
        let Some(backend) = self.backend_mut(slot.backend) else {
            return;
        };
        let Some(state) = backend.pool.slots.get_mut(slot.index) else {
            return;
        };
        let running = match std::mem::replace(state, SlotState::Empty) {
            SlotState::Running(running) => running,
            other => {
                *state = other;
                return;
            }
        };
        // Nothing reached the server, so the slot holds what it held before,
        // which the reservation covers; what exactly is no longer known. It
        // is erased as soon as its server is back: no failed erase to wait
        // out, unlike an ordinary fault.
        *state = SlotState::Faulted {
            holding: running.reserved,
            retry_at: now,
        };
        backend.online = false;
        self.enqueue(running.waiting);
    }

    fn evicted(
        &mut self,
        slot: SlotId,
        op: OpId,
        outcome: EvictOutcome,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let retry_at = now.saturating_add(self.config.eviction.retry_after);
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        let current = match state {
            SlotState::Evicting { op, .. } => Some(*op),
            SlotState::Preparing(claim) => Some(claim.op),
            _ => None,
        };
        if current != Some(op) {
            return;
        }
        if outcome != EvictOutcome::Failed
            && let Some(backend) = self.backend_mut(slot.backend)
        {
            backend.pool.erased(slot.index);
        }
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        match std::mem::replace(state, SlotState::Empty) {
            SlotState::Evicting {
                resident,
                save,
                op_started_at,
                op_telemetry,
                ..
            } => match outcome {
                EvictOutcome::Failed => {
                    *state = SlotState::Faulted {
                        holding: resident.tokens,
                        retry_at,
                    };
                }
                EvictOutcome::Saved { bytes, tokens } => {
                    if op_telemetry
                        && save.is_some()
                        && let Some(backend) = self.backend_mut(slot.backend)
                    {
                        backend.observe_save(now.saturating_sub(op_started_at));
                    }
                    if let Some(id) = save {
                        let tokens = known_or(tokens, resident.tokens);
                        self.remember(slot.backend, id, resident.prefix, tokens, bytes, out);
                    }
                }
                EvictOutcome::Erased => {}
            },
            SlotState::Preparing(mut claim) => {
                let Preparation::Clearing {
                    previous,
                    save,
                    restore,
                } = claim.preparation.clone()
                else {
                    *state = SlotState::Preparing(claim);
                    return;
                };
                match outcome {
                    EvictOutcome::Failed => {
                        *state = SlotState::Faulted {
                            holding: claim.holding,
                            retry_at,
                        };
                        if !claim.abandoned {
                            self.enqueue(claim.waiting);
                        }
                    }
                    EvictOutcome::Saved { .. } | EvictOutcome::Erased => {
                        if let (EvictOutcome::Saved { bytes, tokens }, Some(id)) = (outcome, save) {
                            if claim.op_telemetry
                                && let Some(backend) = self.backend_mut(slot.backend)
                            {
                                backend.observe_save(now.saturating_sub(claim.op_started_at));
                            }
                            let tokens = known_or(tokens, previous.tokens);
                            self.remember(slot.backend, id, previous.prefix, tokens, bytes, out);
                        }
                        claim.holding = 0;
                        if claim.abandoned {
                            return;
                        }
                        let restore = restore.filter(|snapshot| {
                            self.snapshots(slot.backend)
                                .is_some_and(|index| index.get(*snapshot).is_some())
                        });
                        match restore {
                            Some(snapshot) => {
                                let op = self.next_op();
                                claim.preparation = Preparation::Restoring { snapshot };
                                claim.op = op;
                                claim.op_started_at = now;
                                claim.op_telemetry = true;
                                self.set(slot, SlotState::Preparing(claim));
                                out.push(Command::Restore { slot, snapshot, op });
                            }
                            None => {
                                let reserved = claim.reserved.max(claim.holding);
                                self.start(
                                    Launch {
                                        slot,
                                        waiting: claim.waiting,
                                        generation: claim.generation,
                                        reserved,
                                        reuse: Reuse::default(),
                                    },
                                    now,
                                    out,
                                );
                            }
                        }
                    }
                }
            }
            other => *state = other,
        }
    }

    fn saved(
        &mut self,
        slot: SlotId,
        op: OpId,
        outcome: SaveOutcome,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        let matches = matches!(
            state,
            SlotState::Preparing(claim)
                if claim.op == op && matches!(claim.preparation, Preparation::Saving { .. })
        );
        if !matches {
            return;
        }
        let SlotState::Preparing(claim) = std::mem::replace(state, SlotState::Empty) else {
            return;
        };
        let Preparation::Saving { previous, save } = claim.preparation.clone() else {
            return;
        };
        if let SaveOutcome::Saved { bytes, tokens } = outcome {
            if claim.op_telemetry
                && let Some(backend) = self.backend_mut(slot.backend)
            {
                backend.observe_save(now.saturating_sub(claim.op_started_at));
            }
            let tokens = known_or(tokens, previous.tokens);
            self.remember(
                slot.backend,
                save,
                previous.prefix.clone(),
                tokens,
                bytes,
                out,
            );
        }
        if claim.abandoned {
            // The context stays where it was.
            self.set(slot, SlotState::Idle(previous));
            return;
        }
        let reserved = claim.reserved.max(claim.holding);
        self.start(
            Launch {
                slot,
                waiting: claim.waiting,
                generation: claim.generation,
                reserved,
                reuse: claim.reuse,
            },
            now,
            out,
        );
    }

    fn restored(
        &mut self,
        slot: SlotId,
        op: OpId,
        outcome: RestoreOutcome,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        if !matches!(state, SlotState::Preparing(claim) if claim.op == op) {
            return;
        }
        let SlotState::Preparing(mut claim) = std::mem::replace(state, SlotState::Empty) else {
            return;
        };
        let Preparation::Restoring { snapshot } = claim.preparation else {
            *state = SlotState::Preparing(claim);
            return;
        };
        match outcome {
            RestoreOutcome::Restored { tokens } => {
                let (prefix, tokens) = match self.backend_mut(slot.backend) {
                    Some(backend) => {
                        if claim.op_telemetry {
                            backend.observe_restore(now.saturating_sub(claim.op_started_at));
                        }
                        backend.snapshots.touch(snapshot);
                        backend.snapshots.get(snapshot).map_or_else(
                            || (Prefix::opaque(tokens), tokens),
                            |meta| (meta.prefix.clone(), known_or(tokens, meta.tokens)),
                        )
                    }
                    None => (Prefix::opaque(tokens), tokens),
                };
                out.push(Command::IndexChanged {
                    backend: slot.backend,
                });
                claim.holding = tokens;
                if claim.abandoned {
                    self.set(
                        slot,
                        SlotState::Idle(Resident {
                            tokens,
                            prefix,
                            last_used: now,
                        }),
                    );
                } else {
                    let reserved = claim.reserved.max(claim.holding);
                    self.start(
                        Launch {
                            slot,
                            waiting: claim.waiting,
                            generation: claim.generation,
                            reserved,
                            reuse: claim.reuse,
                        },
                        now,
                        out,
                    );
                }
            }
            RestoreOutcome::Failed => {
                // The file is unusable and the slot's content unknown: forget
                // the snapshot and erase the slot. The request chooses again,
                // keeping its place: another snapshot may hold its context.
                let tokens = self
                    .snapshots(slot.backend)
                    .and_then(|index| index.get(snapshot))
                    .map_or(0, |meta| meta.tokens);
                self.forget(slot.backend, snapshot, out);
                let holding = claim.holding.max(tokens);
                let op = self.next_op();
                self.set(
                    slot,
                    SlotState::Evicting {
                        resident: Resident {
                            tokens: holding,
                            prefix: Prefix::opaque(holding),
                            last_used: now,
                        },
                        save: None,
                        op,
                        op_started_at: now,
                        op_telemetry: true,
                    },
                );
                out.push(Command::Evict {
                    slot,
                    save: None,
                    op,
                });
                if !claim.abandoned {
                    self.enqueue(claim.waiting);
                }
            }
        }
    }

    fn preempted(
        &mut self,
        slot: SlotId,
        op: OpId,
        outcome: PreemptOutcome,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let retry_at = now.saturating_add(self.config.eviction.retry_after);
        let Some(state) = self.slot_mut(slot) else {
            return;
        };
        if !matches!(state, SlotState::Preempting { op: current, .. } if *current == op) {
            return;
        }
        let SlotState::Preempting { running, save, .. } =
            std::mem::replace(state, SlotState::Empty)
        else {
            return;
        };
        let ticket = running.waiting.ticket;
        match outcome {
            PreemptOutcome::Declined => match self.position(ticket) {
                Some(index) => {
                    self.take_waiting(index);
                    let mut running = running;
                    running.started = true;
                    if running.started_at.is_none() {
                        running.telemetry = false;
                    }
                    self.set(slot, SlotState::Running(running));
                }
                None => {
                    // Its client left meanwhile, so the request is over.
                    self.set(
                        slot,
                        SlotState::Idle(Resident {
                            tokens: running.reserved,
                            prefix: running.waiting.demand.prefix.clone(),
                            last_used: now,
                        }),
                    );
                }
            },
            PreemptOutcome::Stopped(outcome) => {
                if let Some(waiting) = self
                    .waiting
                    .iter_mut()
                    .find(|waiting| waiting.ticket == ticket)
                {
                    waiting.paused = false;
                }
                match outcome {
                    EvictOutcome::Failed => self.set(
                        slot,
                        SlotState::Faulted {
                            holding: running.reserved,
                            retry_at,
                        },
                    ),
                    EvictOutcome::Saved { bytes, tokens } => {
                        if let Some(id) = save {
                            // It may have been stopped partway through its
                            // prompt: address only what was processed.
                            let tokens = known_or(tokens, running.reserved);
                            let prefix = running.waiting.demand.prefix.truncate(tokens);
                            self.remember(slot.backend, id, prefix, tokens, bytes, out);
                        }
                    }
                    EvictOutcome::Erased => {}
                }
            }
        }
    }

    /// Reconciles the server's view of its slots with the ledger. A report
    /// never lowers what the ledger holds: it leaves out answers.
    fn observe(&mut self, observations: &[Observation], now: Millis, out: &mut Vec<Command>) {
        let retry_at = now.saturating_add(self.config.eviction.retry_after);
        let mut foreign: BTreeMap<BackendId, Vec<usize>> = BTreeMap::new();
        for observation in observations {
            let Some(backend) = self.backend_mut(observation.slot.backend) else {
                continue;
            };
            let limit = backend.pool.layout.request_limit();
            let Some(state) = backend.pool.slots.get_mut(observation.slot.index) else {
                continue;
            };
            match state {
                SlotState::Empty if observation.busy => {
                    // Work the engine did not start: assume the worst until
                    // the slot can be erased.
                    *state = SlotState::Faulted {
                        holding: limit,
                        retry_at,
                    };
                }
                // Content the gate did not place, of a size the report
                // understates by its answer: erased.
                SlotState::Empty if observation.tokens.is_some_and(|tokens| tokens > 0) => {
                    foreign
                        .entry(observation.slot.backend)
                        .or_default()
                        .push(observation.slot.index);
                }
                _ => {}
            }
        }
        for (backend, slots) in foreign {
            // Until those slots are erased, the rest of the pool may be
            // theirs.
            let debt = self.backend(backend).map_or(0, |state| {
                let held: Tokens = state.pool.slots.iter().map(SlotState::usage).sum();
                state.pool.capacity().saturating_sub(held)
            });
            self.sweep(backend, slots, debt, now, out);
        }
    }

    fn backend_up(
        &mut self,
        id: BackendId,
        shape: Shape,
        restarted: bool,
        snapshots: Option<SnapshotIndex>,
        now: Millis,
        out: &mut Vec<Command>,
    ) {
        let index = usize::from(id.0);
        if self.backends.len() <= index {
            self.backends.resize_with(index + 1, Backend::unknown);
        }
        let backend = &mut self.backends[index];
        let first = !backend.known;
        let changed = first || backend.shape() != shape;
        let mut requeue = Vec::new();
        let mut resumed = Vec::new();
        if changed || restarted {
            let previous = std::mem::replace(
                &mut backend.pool,
                Pool::new(shape.layout, shape.slots.max(1)),
            );
            backend.known = true;
            backend.model = shape.model;
            backend.swap = shape.swap;
            // A restarted or reshaped server (including a same-slot-count model
            // swap) may have completely different overrun, rewind, and speed
            // characteristics: clear all learned state and learn afresh.
            backend.reset_learned_state();
            for (slot, state) in previous.slots.into_iter().enumerate() {
                match state {
                    // Its finish (or failure) will still be reported, and if
                    // it had not been sent yet it runs on the new server.
                    SlotState::Running(mut running) if slot < backend.pool.slots.len() => {
                        running.telemetry = false;
                        backend.pool.slots[slot] = SlotState::Running(running);
                    }
                    SlotState::Preparing(claim) if !claim.abandoned => requeue.push(claim.waiting),
                    // The server stopping it is gone: it waits in line already.
                    SlotState::Preempting { running, .. } => resumed.push(running.waiting.ticket),
                    _ => {}
                }
            }
        }
        if let Some(snapshots) = snapshots {
            backend.snapshots = snapshots;
        }
        backend.online = true;
        for waiting in requeue {
            self.enqueue(waiting);
        }
        for ticket in resumed {
            if let Some(waiting) = self
                .waiting
                .iter_mut()
                .find(|waiting| waiting.ticket == ticket)
            {
                waiting.paused = false;
            }
        }
        // A server met for the first time may hold contexts from before the
        // gate, of a size it cannot report (it gives a slot's last prompt,
        // not the answer after it): every slot is erased before use.
        if first && !restarted {
            let pool = &self.backends[index].pool;
            let (slots, debt) = ((0..pool.slots.len()).collect(), pool.capacity());
            self.sweep(id, slots, debt, now, out);
        }
    }

    fn tick(&mut self, now: Millis, out: &mut Vec<Command>) {
        let mut index = 0;
        while index < self.waiting.len() {
            let waiting = &self.waiting[index];
            let waited = now.saturating_sub(waiting.arrived);
            let model = waiting.demand.model;
            // A request paused for more urgent work was admitted already.
            let expired = waiting.bumped == 0
                && self
                    .config
                    .classes
                    .get(usize::from(waiting.demand.class.0))
                    .and_then(|class| class.max_wait)
                    .is_some_and(|max| waited > max);
            let stranded = !waiting.paused
                && self
                    .config
                    .unavailable_after
                    .is_some_and(|max| waited > max)
                && !self.backends.iter().any(|backend| backend.serves(model));
            let rejection = if expired {
                Some(Rejection::Timeout { waited })
            } else if stranded {
                Some(Rejection::Unavailable { waited })
            } else {
                None
            };
            match rejection {
                Some(rejection) => {
                    let waiting = self.take_waiting(index);
                    out.push(Command::Reject {
                        ticket: waiting.ticket,
                        rejection,
                    });
                }
                None => index += 1,
            }
        }
        let mut retries = Vec::new();
        for (backend_index, backend) in self.backends.iter().enumerate() {
            if !backend.online {
                continue;
            }
            for (slot, state) in backend.pool.slots.iter().enumerate() {
                if let SlotState::Faulted { holding, retry_at } = *state
                    && now >= retry_at
                {
                    retries.push((SlotId::new(backend_index as u16, slot), holding));
                }
            }
        }
        for (slot, holding) in retries {
            let op = self.next_op();
            self.set(
                slot,
                SlotState::Evicting {
                    resident: Resident {
                        tokens: holding,
                        prefix: Prefix::opaque(holding),
                        last_used: now,
                    },
                    save: None,
                    op,
                    op_started_at: now,
                    op_telemetry: true,
                },
            );
            out.push(Command::Evict {
                slot,
                save: None,
                op,
            });
        }
    }

    fn shutdown(&mut self, out: &mut Vec<Command>) {
        self.closing = true;
        for waiting in self.waiting.drain(..) {
            out.push(Command::Reject {
                ticket: waiting.ticket,
                rejection: Rejection::ShuttingDown,
            });
        }
    }

    // --------------------------------------------------------------- helpers

    /// The most one request of `model` may hold: its largest backend's limit,
    /// once any is announced.
    fn limit(&self, model: crate::ModelId) -> Option<Tokens> {
        self.backends
            .iter()
            .filter(|backend| backend.known && backend.model == model)
            .map(|backend| backend.pool.layout.request_limit())
            .max()
    }

    fn backend(&self, id: BackendId) -> Option<&Backend> {
        self.backends.get(usize::from(id.0))
    }

    fn backend_mut(&mut self, id: BackendId) -> Option<&mut Backend> {
        self.backends.get_mut(usize::from(id.0))
    }

    fn slot_mut(&mut self, slot: SlotId) -> Option<&mut SlotState> {
        self.backend_mut(slot.backend)?
            .pool
            .slots
            .get_mut(slot.index)
    }

    fn set(&mut self, slot: SlotId, state: SlotState) {
        if let Some(current) = self.slot_mut(slot) {
            *current = state;
        }
    }

    fn find_ticket(&self, ticket: TicketId) -> Option<SlotId> {
        self.backends
            .iter()
            .enumerate()
            .find_map(|(backend, state)| {
                state
                    .pool
                    .find_ticket(ticket)
                    .map(|index| SlotId::new(backend as u16, index))
            })
    }

    fn position(&self, ticket: TicketId) -> Option<usize> {
        self.waiting
            .iter()
            .position(|waiting| waiting.ticket == ticket)
    }

    /// Puts a request in line, telling the queue policy when its client
    /// starts waiting.
    fn enqueue(&mut self, waiting: Waiting) {
        let client = waiting.demand.client;
        if !self
            .waiting
            .iter()
            .any(|other| other.demand.client == client)
        {
            let backlogged: Vec<ClientId> = self
                .waiting
                .iter()
                .map(|other| other.demand.client)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            self.order.activated(client, &backlogged);
        }
        self.waiting.push(waiting);
    }

    /// Removes a waiting request, telling the queue policy when its client
    /// has nothing left waiting.
    fn take_waiting(&mut self, index: usize) -> Waiting {
        let waiting = self.waiting.remove(index);
        let client = waiting.demand.client;
        if !self
            .waiting
            .iter()
            .any(|other| other.demand.client == client)
        {
            self.order.deactivated(client);
        }
        waiting
    }

    fn backend_down(&mut self, id: BackendId) {
        let Some(backend) = self.backend_mut(id) else {
            return;
        };
        backend.online = false;
        for state in &mut backend.pool.slots {
            match state {
                SlotState::Running(running) => running.telemetry = false,
                SlotState::Preparing(claim) => claim.op_telemetry = false,
                SlotState::Evicting { op_telemetry, .. } => *op_telemetry = false,
                _ => {}
            }
        }
    }

    fn charge_generation(&mut self, demand: &Demand, generated: Option<Tokens>) {
        if let Some(class) = self.config.classes.get(usize::from(demand.class.0)) {
            self.order
                .served_generation(demand.client, class, generated.unwrap_or(0));
        }
    }

    fn observe_generation(&mut self, class: ClassId, generated: Tokens) {
        let Some((current, observed)) =
            self.class_expected_generation.get_mut(usize::from(class.0))
        else {
            return;
        };
        if *observed {
            *current = ewma_u64(*current, generated);
        } else {
            *current = generated;
            *observed = true;
        }
    }

    pub(super) fn expected_generation(&self, class: ClassId, limit: Tokens) -> Tokens {
        self.class_expected_generation
            .get(usize::from(class.0))
            .map_or(DEFAULT_EXPECTED_GENERATION, |(tokens, _)| *tokens)
            .min(limit)
    }

    /// Learns from what the server actually reused whether partial reuse
    /// works on this backend.
    fn learn(
        &mut self,
        id: BackendId,
        reuse: Reuse,
        cached: Option<Tokens>,
        out: &mut Vec<Command>,
    ) {
        let Some(cached) = cached else {
            return;
        };
        if !reuse.partial || reuse.tokens == 0 {
            return;
        }
        let Some(backend) = self.backend_mut(id) else {
            return;
        };
        if !backend.partial {
            return;
        }
        if cached.saturating_mul(2) >= reuse.tokens {
            backend.partial_hits += 1;
        } else {
            backend.partial_misses += 1;
        }
        if backend.partial_hits == 0 && backend.partial_misses >= PARTIAL_TRIALS {
            backend.partial = false;
            out.push(Command::Notice(Notice::PartialReuseIneffective {
                backend: id,
            }));
        }
    }

    fn next_op(&mut self) -> OpId {
        self.ops += 1;
        OpId(self.ops)
    }

    fn remember(
        &mut self,
        backend: BackendId,
        id: SnapshotId,
        prefix: Prefix,
        tokens: Tokens,
        bytes: u64,
        out: &mut Vec<Command>,
    ) {
        let budget = self.config.eviction.snapshot_budget;
        let pinned = self.pinned(backend);
        let Some(state) = self.backend_mut(backend) else {
            return;
        };
        state.snapshots.insert(id, prefix, tokens, bytes);
        let doomed: Vec<SnapshotId> = state
            .snapshots
            .over_budget(budget)
            .into_iter()
            .filter(|doomed| !pinned.contains(doomed))
            .collect();
        for snapshot in doomed {
            state.snapshots.remove(snapshot);
            out.push(Command::Forget { backend, snapshot });
        }
        out.push(Command::IndexChanged { backend });
    }

    fn forget(&mut self, backend: BackendId, snapshot: SnapshotId, out: &mut Vec<Command>) {
        let removed = self
            .backend_mut(backend)
            .and_then(|state| state.snapshots.remove(snapshot));
        if removed.is_some() {
            out.push(Command::Forget { backend, snapshot });
            out.push(Command::IndexChanged { backend });
        }
    }

    /// Snapshots an in-flight preparation on `backend` is about to restore.
    fn pinned(&self, backend: BackendId) -> BTreeSet<SnapshotId> {
        let Some(backend) = self.backend(backend) else {
            return BTreeSet::new();
        };
        backend
            .pool
            .slots
            .iter()
            .filter_map(|state| match state {
                SlotState::Preparing(claim) => match claim.preparation {
                    Preparation::Clearing { restore, .. } => restore,
                    Preparation::Restoring { snapshot } => Some(snapshot),
                    Preparation::Saving { .. } => None,
                },
                _ => None,
            })
            .collect()
    }
}

/// A reported token count, or `fallback` when the server reported none.
fn known_or(reported: Tokens, fallback: Tokens) -> Tokens {
    if reported > 0 { reported } else { fallback }
}

/// Whether an idle context is worth saving before it is cleared.
fn worth_saving(policy: &EvictionPolicy, swap: bool, resident: &Resident) -> bool {
    swap && !resident.prefix.is_opaque() && resident.tokens >= policy.min_snapshot_tokens
}
