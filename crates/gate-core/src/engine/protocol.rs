//! The scheduler's public protocol: configuration, events in, commands out.
use crate::backend::Shape;
use crate::{
    BackendId, Class, Demand, Millis, OpId, Rejection, SlotId, SnapshotId, SnapshotIndex, TicketId,
    Tokens,
};

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Indexed by [`crate::ClassId`]. Must not be empty.
    pub classes: Vec<Class>,
    pub backfill: Option<Backfill>,
    pub eviction: EvictionPolicy,
    /// How often one request may be paused for more urgent work; after that
    /// it runs undisturbed.
    pub max_preemptions: u32,
    /// Refuse a request that has waited this long while no server of its
    /// model was online. `None` waits indefinitely.
    pub unavailable_after: Option<Millis>,
}

/// Lets small requests run ahead of a large one that is waiting for running
/// work to finish, without letting them delay it indefinitely (a simplified
/// form of HPC "EASY" backfilling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backfill {
    /// Only requests needing at most this many tokens may run ahead.
    pub max_tokens: Tokens,
    /// Backfilling stops once the blocked request has waited this long.
    pub window: Millis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictionPolicy {
    /// Reuse contexts that share only the start of a prompt (a common system
    /// prompt, a rewound conversation), not just exact continuations. Turned
    /// off per backend when its server turns out unable to rewind to them.
    pub partial: bool,
    /// Contexts smaller than this are erased rather than saved.
    pub min_snapshot_tokens: Tokens,
    /// Restore a snapshot only if it covers at least this many more tokens
    /// than the slot would reuse anyway; also the least sharing worth a
    /// partial reuse.
    pub min_restore_gain: Tokens,
    /// Bytes of snapshots each backend keeps; the least recently used are
    /// forgotten.
    pub snapshot_budget: u64,
    /// How long a faulted slot rests before its erase is retried.
    pub retry_after: Millis,
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self {
            partial: true,
            min_snapshot_tokens: 4096,
            min_restore_gain: 2048,
            snapshot_budget: 32 << 30,
            retry_after: 5_000,
        }
    }
}

/// Something that happened, reported by the caller.
#[derive(Clone, Debug)]
pub enum Event {
    /// A request arrived and was measured.
    Arrived {
        ticket: TicketId,
        demand: Demand,
        now: Millis,
    },
    /// The request left: its client went away, or it failed. `relayed` is
    /// the output its client was sent, when the caller counted it; a running
    /// request is charged that (or, uncounted, its whole grant) so that
    /// hanging up cannot buy a client more than its share.
    Withdrawn {
        ticket: TicketId,
        relayed: Option<Tokens>,
        now: Millis,
    },
    /// A dispatched request's output began reaching its client, so it can no
    /// longer be paused.
    Started { ticket: TicketId, now: Millis },
    /// A dispatched request completed. `resident` is the tokens the slot now
    /// holds (prompt plus generated), `generated` the new tokens, and
    /// `cached` the prompt tokens the server reused, when reported.
    Finished {
        ticket: TicketId,
        resident: Option<Tokens>,
        generated: Option<Tokens>,
        cached: Option<Tokens>,
        now: Millis,
    },
    /// A dispatched request never reached its server (the connection was
    /// refused). The backend is taken offline and the request placed again.
    Bounced { ticket: TicketId, now: Millis },
    /// A [`Command::Evict`] completed.
    Evicted {
        slot: SlotId,
        op: OpId,
        outcome: EvictOutcome,
        now: Millis,
    },
    /// A [`Command::Save`] completed.
    Saved {
        slot: SlotId,
        op: OpId,
        outcome: SaveOutcome,
        now: Millis,
    },
    /// A [`Command::Restore`] completed.
    Restored {
        slot: SlotId,
        op: OpId,
        outcome: RestoreOutcome,
        now: Millis,
    },
    /// A [`Command::Preempt`] completed.
    Preempted {
        slot: SlotId,
        op: OpId,
        outcome: PreemptOutcome,
        now: Millis,
    },
    /// What servers report their slots to hold. Used to adopt contexts the
    /// engine does not know about, such as those present at startup.
    Observed {
        slots: Vec<Observation>,
        now: Millis,
    },
    /// A backend is ready. The first report announces it; later ones bring
    /// it back online. With `restarted`, or a different shape, every context
    /// it held is gone. `snapshots`, when given, replaces its index of saved
    /// contexts (for example after loading it from disk).
    BackendUp {
        backend: BackendId,
        shape: Shape,
        restarted: bool,
        snapshots: Option<SnapshotIndex>,
        now: Millis,
    },
    /// A backend stopped answering. Nothing is placed on it until it is up.
    BackendDown { backend: BackendId, now: Millis },
    /// Time passed. Drives queue timeouts and retries.
    Tick { now: Millis },
    /// Stop admitting work and refuse everything waiting.
    Shutdown { now: Millis },
}

impl Event {
    pub fn now(&self) -> Millis {
        match *self {
            Event::Arrived { now, .. }
            | Event::Withdrawn { now, .. }
            | Event::Started { now, .. }
            | Event::Finished { now, .. }
            | Event::Bounced { now, .. }
            | Event::Evicted { now, .. }
            | Event::Saved { now, .. }
            | Event::Restored { now, .. }
            | Event::Preempted { now, .. }
            | Event::Observed { now, .. }
            | Event::BackendUp { now, .. }
            | Event::BackendDown { now, .. }
            | Event::Tick { now }
            | Event::Shutdown { now } => now,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictOutcome {
    /// Saved to the requested snapshot (`tokens` long, 0 if unreported),
    /// then erased.
    Saved { bytes: u64, tokens: Tokens },
    /// Erased without saving (no save requested, or the save failed).
    Erased,
    /// The slot could not be erased; its content is unknown.
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveOutcome {
    Saved { bytes: u64, tokens: Tokens },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreOutcome {
    Restored { tokens: Tokens },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptOutcome {
    /// The request was stopped and the slot saved (if asked) and erased.
    Stopped(EvictOutcome),
    /// Its output had already begun reaching the client; it runs on.
    Declined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    pub slot: SlotId,
    pub busy: bool,
    /// What the server says the slot holds, if it says: llama-server
    /// reports the prompt a slot last read, but not the answer after it, so
    /// this is a lower bound.
    pub tokens: Option<Tokens>,
}

/// Something the caller must do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Forward the request to `slot`'s backend pinned to that slot, limiting
    /// its generation to `generation` tokens. An `exclusive` request is not
    /// pinned: the server spreads it over every slot. `reuse` is how much of
    /// the prompt the server is expected to find in its cache.
    Dispatch {
        ticket: TicketId,
        slot: SlotId,
        generation: Tokens,
        exclusive: bool,
        reuse: Tokens,
    },
    /// Save the slot to `save` (if set), then erase it. Report
    /// [`Event::Evicted`] with the same `op`.
    Evict {
        slot: SlotId,
        save: Option<SnapshotId>,
        op: OpId,
    },
    /// Save the slot to `snapshot` and leave it as it is. Report
    /// [`Event::Saved`] with the same `op`.
    Save {
        slot: SlotId,
        snapshot: SnapshotId,
        op: OpId,
    },
    /// Load `snapshot` into the empty slot. Report [`Event::Restored`] with
    /// the same `op`.
    Restore {
        slot: SlotId,
        snapshot: SnapshotId,
        op: OpId,
    },
    /// Stop the request without answering its client, which keeps waiting:
    /// the request is back in line. Then save the slot to `save` (if set) and
    /// erase it. If the request's output has already begun reaching its
    /// client, leave it running instead. Report [`Event::Preempted`] with the
    /// same `op`.
    Preempt {
        ticket: TicketId,
        slot: SlotId,
        save: Option<SnapshotId>,
        op: OpId,
    },
    /// Answer the request with this refusal.
    Reject {
        ticket: TicketId,
        rejection: Rejection,
    },
    /// Delete the snapshot's file; it is no longer indexed.
    Forget {
        backend: BackendId,
        snapshot: SnapshotId,
    },
    /// The backend's snapshot index changed; persist it if snapshots should
    /// outlive the process.
    IndexChanged { backend: BackendId },
    /// Something worth telling an operator.
    Notice(Notice),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    /// The backend's server did not reuse contexts that shared only part of
    /// a prompt (its model cannot rewind to them), so they are no longer
    /// offered there.
    PartialReuseIneffective { backend: BackendId },
    /// A finished context was larger than the gate had reserved for it: the
    /// pool may have been overfilled while it ran. Reservations on this
    /// backend now carry the excess as a margin.
    Overran {
        backend: BackendId,
        ticket: TicketId,
        reserved: Tokens,
        resident: Tokens,
    },
}
