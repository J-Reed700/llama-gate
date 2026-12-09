//! Carrying out the scheduler's commands: grants and refusals reach their
//! handlers, and slot operations run in tasks that report their outcomes
//! back as events.

use super::report::{rejection_reason, rejection_status};
use super::*;

impl Engine {
    pub(super) fn execute(&mut self, command: Command) -> Option<Event> {
        let now = self.clock.now();
        match command {
            Command::Dispatch {
                ticket,
                slot,
                generation,
                exclusive,
                reuse,
            } => self.exec_dispatch(ticket, slot, generation, exclusive, reuse, now),
            Command::Reject { ticket, rejection } => {
                self.exec_reject(ticket, rejection);
                None
            }
            Command::Evict { slot, save, op } => {
                self.exec_evict(slot, save, op);
                None
            }
            Command::Save { slot, snapshot, op } => {
                self.exec_save(slot, snapshot, op);
                None
            }
            Command::Restore { slot, snapshot, op } => {
                self.exec_restore(slot, snapshot, op);
                None
            }
            Command::Preempt {
                ticket,
                slot,
                save,
                op,
            } => self.exec_preempt(ticket, slot, save, op),
            Command::Forget { backend, snapshot } => {
                self.exec_forget(backend, snapshot);
                None
            }
            Command::IndexChanged { backend } => {
                self.dirty.insert(backend);
                None
            }
            Command::Notice(notice) => {
                self.exec_notice(notice);
                None
            }
        }
    }

    fn exec_dispatch(
        &mut self,
        ticket: TicketId,
        slot: SlotId,
        generation: Tokens,
        exclusive: bool,
        reuse: Tokens,
        now: Millis,
    ) -> Option<Event> {
        let Some(waiter) = self.waiting.remove(&ticket) else {
            return Some(Event::Withdrawn {
                ticket,
                relayed: Some(0),
                now,
            });
        };
        let waited = waiter.since.elapsed();
        self.metrics.count(
            "llama_gate_dispatches_total",
            labels(&[("class", &waiter.class)]),
            1,
        );
        let backend = self.name(slot.backend);
        info!(
            %ticket,
            client = %waiter.client,
            class = %waiter.class,
            dialect = waiter.dialect,
            backend,
            slot = slot.index,
            need = waiter.need,
            generation,
            reuse,
            waited_ms = waited.as_millis() as u64,
            "dispatch"
        );
        self.emit(json!({
            "type": "dispatch", "ticket": ticket, "client": waiter.client,
            "class": waiter.class, "model": self.model_of(slot.backend),
            "backend": backend, "slot": slot.index,
            "need": waiter.need, "generation": generation, "reuse": reuse,
            "waited_ms": waited.as_millis() as u64,
        }));
        waiter.control.dispatched();
        let grant = Grant::Run {
            slot,
            generation,
            exclusive,
        };
        if waiter.reply.send(grant).is_err() {
            // The client left between being scheduled and being told.
            return Some(Event::Withdrawn {
                ticket,
                relayed: Some(0),
                now,
            });
        }
        self.running.insert(
            ticket,
            Runner {
                client: waiter.client,
                client_id: waiter.client_id,
                class: waiter.class,
                dialect: waiter.dialect,
                need: waiter.need,
                control: waiter.control,
            },
        );
        None
    }

    fn exec_reject(&mut self, ticket: TicketId, rejection: Rejection) {
        let Some(waiter) = self.waiting.remove(&ticket) else {
            return;
        };
        let reason = rejection_reason(&rejection);
        self.metrics.count(
            "llama_gate_rejections_total",
            labels(&[("class", &waiter.class), ("reason", reason)]),
            1,
        );
        warn!(%ticket, client = %waiter.client, class = %waiter.class, reason, "request refused");
        self.emit(json!({
            "type": "reject", "ticket": ticket, "client": waiter.client,
            "class": waiter.class, "reason": reason,
            "status": rejection_status(&rejection).as_u16(),
        }));
        let _ = waiter.reply.send(Grant::Refused(rejection));
    }

    fn exec_evict(&self, slot: SlotId, save: Option<SnapshotId>, op: gate_core::OpId) {
        let Some(tools) = self.tools(slot.backend) else {
            return;
        };
        let backend = self.name(slot.backend);
        let isolated_slots = self.has_isolated_slots(slot.backend);
        tokio::spawn(async move {
            let (outcome, detail) = evict(
                &tools.server,
                &tools.store,
                tools.namespace.as_deref(),
                &tools.sender,
                &backend,
                slot,
                save,
                isolated_slots,
            )
            .await;
            let _ = tools.sender.send(Message::Outcome {
                event: Event::Evicted {
                    slot,
                    op,
                    outcome,
                    now: tools.clock.now(),
                },
                detail: Some(detail),
            });
        });
    }

    fn exec_save(&self, slot: SlotId, snapshot: SnapshotId, op: gate_core::OpId) {
        let Some(tools) = self.tools(slot.backend) else {
            return;
        };
        let backend = self.name(slot.backend);
        let filename =
            snapshot_filename(tools.store.as_ref(), tools.namespace.as_deref(), snapshot);
        tokio::spawn(async move {
            let started = Instant::now();
            let outcome = match tools.server.save(slot.index, &filename).await {
                Ok(report) if report.tokens == Some(0) => {
                    let _ = tools.sender.send(Message::ClearedBehind(slot.backend));
                    if let Some(store) = tools.store {
                        let ns = tools.namespace;
                        tokio::task::spawn_blocking(move || {
                            store.delete_in(ns.as_deref(), snapshot)
                        });
                    }
                    SaveOutcome::Failed
                }
                Ok(report) => SaveOutcome::Saved {
                    bytes: report.bytes.max(1),
                    tokens: report.tokens.unwrap_or(0),
                },
                Err(ServerError::Unsupported(reason)) => {
                    let _ = tools
                        .sender
                        .send(Message::SwapUnsupported(slot.backend, reason));
                    SaveOutcome::Failed
                }
                Err(error) => {
                    warn!(backend, slot = slot.index, %error, "saving the shared context failed; its unshared part will be lost");
                    SaveOutcome::Failed
                }
            };
            let millis = started.elapsed().as_millis() as u64;
            let detail = match outcome {
                SaveOutcome::Saved { bytes, tokens } => {
                    info!(
                        backend,
                        slot = slot.index,
                        snapshot = snapshot.0,
                        tokens,
                        bytes,
                        millis,
                        "saved a context before reusing its shared part"
                    );
                    json!({"type": "save", "backend": backend, "slot": slot.index, "outcome": "saved", "tokens": tokens, "bytes": bytes, "ms": millis})
                }
                SaveOutcome::Failed => {
                    json!({"type": "save", "backend": backend, "slot": slot.index, "outcome": "failed", "ms": millis})
                }
            };
            let _ = tools.sender.send(Message::Outcome {
                event: Event::Saved {
                    slot,
                    op,
                    outcome,
                    now: tools.clock.now(),
                },
                detail: Some(detail),
            });
        });
    }

    fn exec_restore(&self, slot: SlotId, snapshot: SnapshotId, op: gate_core::OpId) {
        let Some(tools) = self.tools(slot.backend) else {
            return;
        };
        let backend = self.name(slot.backend);
        let filename =
            snapshot_filename(tools.store.as_ref(), tools.namespace.as_deref(), snapshot);
        tokio::spawn(async move {
            let started = Instant::now();
            let result = tools.server.restore(slot.index, &filename).await;
            let millis = started.elapsed().as_millis() as u64;
            let (outcome, detail) = match result {
                Ok(report) if report.tokens == Some(0) => {
                    warn!(
                        backend,
                        slot = slot.index,
                        snapshot = snapshot.0,
                        "the snapshot held nothing; it is forgotten"
                    );
                    (
                        RestoreOutcome::Failed,
                        json!({"type": "restore", "backend": backend, "slot": slot.index, "outcome": "failed", "ms": millis}),
                    )
                }
                Ok(report) => {
                    let tokens = report.tokens.unwrap_or(0);
                    info!(
                        backend,
                        slot = slot.index,
                        snapshot = snapshot.0,
                        tokens,
                        millis,
                        "restored context"
                    );
                    (
                        RestoreOutcome::Restored { tokens },
                        json!({"type": "restore", "backend": backend, "slot": slot.index, "outcome": "restored", "tokens": tokens, "ms": millis}),
                    )
                }
                Err(error) => {
                    warn!(backend, slot = slot.index, snapshot = snapshot.0, %error, "restore failed; the slot will be cleared and the context recomputed");
                    (
                        RestoreOutcome::Failed,
                        json!({"type": "restore", "backend": backend, "slot": slot.index, "outcome": "failed", "ms": millis}),
                    )
                }
            };
            let _ = tools.sender.send(Message::Outcome {
                event: Event::Restored {
                    slot,
                    op,
                    outcome,
                    now: tools.clock.now(),
                },
                detail: Some(detail),
            });
        });
    }

    /// Pauses a running request: it goes back in line with a fresh grant
    /// channel, and a task stops it on the server and saves its progress.
    fn exec_preempt(
        &mut self,
        ticket: TicketId,
        slot: SlotId,
        save: Option<SnapshotId>,
        op: gate_core::OpId,
    ) -> Option<Event> {
        let now = self.clock.now();
        let backend = self.name(slot.backend);
        if let Some(runner) = self.running.get(&ticket) {
            let (reply, receiver) = oneshot::channel();
            if !runner.control.pause(receiver) {
                self.metrics.count(
                    "llama_gate_preemptions_total",
                    labels(&[("outcome", "declined")]),
                    1,
                );
                self.emit(json!({"type": "preempt", "ticket": ticket, "client": runner.client, "backend": backend, "slot": slot.index, "outcome": "declined"}));
                return Some(Event::Preempted {
                    slot,
                    op,
                    outcome: PreemptOutcome::Declined,
                    now,
                });
            }
            if let Some(runner) = self.running.remove(&ticket) {
                info!(%ticket, client = %runner.client, backend, slot = slot.index, "paused to make room for more urgent work; it resumes where it stopped");
                self.emit(json!({"type": "preempt", "ticket": ticket, "client": runner.client, "backend": backend, "slot": slot.index, "outcome": "paused"}));
                self.metrics.count(
                    "llama_gate_preemptions_total",
                    labels(&[("outcome", "paused")]),
                    1,
                );
                self.waiting.insert(ticket, runner.waiter(reply));
            }
        }
        let tools = self.tools(slot.backend)?;
        let isolated_slots = self.has_isolated_slots(slot.backend);
        tokio::spawn(async move {
            // The handler drops its connection; the server then stops the
            // request and runs the save, which it defers until it has.
            let (outcome, detail) = evict(
                &tools.server,
                &tools.store,
                tools.namespace.as_deref(),
                &tools.sender,
                &backend,
                slot,
                save,
                isolated_slots,
            )
            .await;
            let _ = tools.sender.send(Message::Outcome {
                event: Event::Preempted {
                    slot,
                    op,
                    outcome: PreemptOutcome::Stopped(outcome),
                    now: tools.clock.now(),
                },
                detail: Some(detail),
            });
        });
        None
    }

    fn exec_forget(&self, backend: BackendId, snapshot: SnapshotId) {
        if let Some(state) = self.backends.get(usize::from(backend.0))
            && let Some(store) = state.store.clone()
        {
            let namespace = state.namespace.clone();
            tokio::task::spawn_blocking(move || store.delete_in(namespace.as_deref(), snapshot));
        }
    }

    fn exec_notice(&self, notice: Notice) {
        match notice {
            Notice::PartialReuseIneffective { backend } => {
                let message = format!(
                    "backend {}: its model did not reuse contexts that share only part of a prompt (it cannot rewind to them), so they are no longer offered there",
                    self.name(backend)
                );
                warn!("{message}");
                self.emit(json!({"type": "notice", "message": message}));
            }
            Notice::Overran {
                backend,
                ticket,
                reserved,
                resident,
            } => {
                let name = self.name(backend);
                warn!(
                    backend = name,
                    %ticket,
                    reserved,
                    resident,
                    "a context finished larger than its reservation; later reservations on this backend carry the excess"
                );
                self.metrics.count(
                    "llama_gate_overruns_total",
                    labels(&[("backend", &name)]),
                    1,
                );
                self.emit(json!({
                    "type": "notice",
                    "message": format!("backend {name}: request {ticket} held {resident} tokens against {reserved} reserved"),
                }));
            }
        }
    }

    /// True when each slot on `backend` owns its own KV budget (either split
    /// across slots or single-slot), so an unsupported erase cannot leak KV
    /// cells into another slot's unified pool.
    fn has_isolated_slots(&self, backend: BackendId) -> bool {
        self.backends
            .get(usize::from(backend.0))
            .is_some_and(|state| {
                matches!(state.active_layout, LayoutKind::Split)
                    || state.info.as_ref().is_some_and(|info| info.slots <= 1)
            })
    }

    fn tools(&self, backend: BackendId) -> Option<BackendTools> {
        let state = self.backends.get(usize::from(backend.0))?;
        Some(BackendTools {
            server: state.link.server.clone(),
            store: state.store.clone(),
            namespace: state.namespace.clone(),
            sender: self.sender.clone(),
            clock: self.clock,
        })
    }
}

struct BackendTools {
    server: Server,
    store: Option<SnapshotStore>,
    namespace: Option<String>,
    sender: mpsc::UnboundedSender<Message>,
    clock: Clock,
}

fn snapshot_filename(
    store: Option<&SnapshotStore>,
    namespace: Option<&str>,
    snapshot: SnapshotId,
) -> String {
    match store {
        Some(store) => store.filename_for(namespace, snapshot),
        None => SnapshotStore::filename(snapshot),
    }
}

/// Saves (when asked) and erases a slot, for an eviction or a pause.
#[allow(clippy::too_many_arguments)]
async fn evict(
    server: &Server,
    store: &Option<SnapshotStore>,
    namespace: Option<&str>,
    sender: &mpsc::UnboundedSender<Message>,
    backend: &str,
    slot: SlotId,
    save: Option<SnapshotId>,
    isolated_slots: bool,
) -> (EvictOutcome, Value) {
    let started = Instant::now();
    let mut saved = None;
    if let Some(snapshot) = save {
        let filename = snapshot_filename(store.as_ref(), namespace, snapshot);
        match server.save(slot.index, &filename).await {
            Ok(report) if report.tokens == Some(0) => {
                let _ = sender.send(Message::ClearedBehind(slot.backend));
                if let Some(store) = store.clone() {
                    let ns = namespace.map(str::to_owned);
                    tokio::task::spawn_blocking(move || store.delete_in(ns.as_deref(), snapshot));
                }
            }
            Ok(report) => saved = Some((snapshot, report)),
            Err(ServerError::Unsupported(reason)) => {
                let _ = sender.send(Message::SwapUnsupported(slot.backend, reason));
            }
            Err(error) => {
                warn!(backend, slot = slot.index, %error, "saving the context failed; it will be discarded")
            }
        }
    }
    let millis = || started.elapsed().as_millis() as u64;
    match server.erase(slot.index).await {
        Ok(_) => match saved {
            Some((snapshot, report)) => {
                info!(
                    backend,
                    slot = slot.index,
                    snapshot = snapshot.0,
                    tokens = report.tokens.unwrap_or(0),
                    bytes = report.bytes,
                    millis = millis(),
                    "saved and cleared context"
                );
                (
                    EvictOutcome::Saved {
                        bytes: report.bytes.max(1),
                        tokens: report.tokens.unwrap_or(0),
                    },
                    json!({"type": "evict", "backend": backend, "slot": slot.index, "outcome": "saved", "tokens": report.tokens, "bytes": report.bytes, "ms": millis()}),
                )
            }
            None => {
                debug!(backend, slot = slot.index, "cleared context");
                (
                    EvictOutcome::Erased,
                    json!({"type": "evict", "backend": backend, "slot": slot.index, "outcome": "erased", "ms": millis()}),
                )
            }
        },
        Err(ServerError::Unsupported(_)) if saved.is_none() && isolated_slots => {
            debug!(
                backend,
                slot = slot.index,
                "server does not support slot erase; isolated slot will overwrite on next dispatch"
            );
            (
                EvictOutcome::Erased,
                json!({"type": "evict", "backend": backend, "slot": slot.index, "outcome": "erased_unsupported", "ms": millis()}),
            )
        }
        Err(error) => {
            warn!(backend, slot = slot.index, %error, "clearing the slot failed; it will be retried");
            if let Some((snapshot, _)) = saved
                && let Some(store) = store.clone()
            {
                let ns = namespace.map(str::to_owned);
                tokio::task::spawn_blocking(move || store.delete_in(ns.as_deref(), snapshot));
            }
            (
                EvictOutcome::Failed,
                json!({"type": "evict", "backend": backend, "slot": slot.index, "outcome": "failed", "ms": millis()}),
            )
        }
    }
}
