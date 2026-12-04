'use strict';
(() => {
function Demo(seed, sink) {
  let s = seed >>> 0 || 7, t = 11460000, tk = 2310, flips = 0;
  const T0 = t, W = [], REC = [], C = {}, KB = 36500, PRI = {interactive: 3, standard: 2, batch: 1}; // ~36.5 KB of KV cache per token
  const R = () => { let x = s = s + 0x6D2B79F5 | 0; x = Math.imul(x ^ x >>> 15, x | 1); x ^= x + Math.imul(x ^ x >>> 7, x | 61); return ((x ^ x >>> 14) >>> 0) / 4294967296; };
  const ri = (a, b) => a + Math.floor(R() * (b - a + 1)), MA = 'qwen3.8-27b', MB = 'qwen3-coder-30b';
  // client: class, model, seconds between requests, prompt range, generation limit, output range, chance it continues a conversation, API
  const P = {openwebui: ['interactive', MA, 8, 2500, 36000, 8192, 160, 1300, .75, 'openai_chat'], 'desktop-app': ['standard', MA, 13, 1500, 22000, 8192, 120, 1000, .6, 'anthropic_messages'],
    builder: ['standard', MB, 11, 6000, 24000, 6144, 250, 2000, .7, 'llama_infill'], 'batch-jobs': ['batch', MA, 30, 18000, 52000, 16384, 900, 3200, .1, 'openai_completions']};
  for (const name in P) { // totals so far
    const [, , every, lo, hi, , o1, o2, cont] = P[name], requests = Math.round(8000 / every), p = requests * (lo + hi) / 2, c = Math.round(p * cont * .9), g = requests * (o1 + o2) / 2;
    C[name] = {name, requests, prompt_tokens: p, cached_tokens: c, generated_tokens: g, service: p - c + 2 * g};
  }
  const empty = () => ({st: 'empty', tok: 0, ctx: null, rq: null, until: 0});
  const bk = (id, name, host, model, layout, capacity, swap, build, n, pp) => ({id, name, url: `http://${host}:8080`, model, layout, capacity, swap, partial_reuse: swap, incremental: true,
    build, up: true, stray: 0, pp, slots: Array.from({length: n}, empty), sn: swap ? [{client: 'desktop-app', tok: 18240}, {client: 'openwebui', tok: 9050}] : []});
  const BK = [bk(0, 'default', 'llama', MA, {kind: 'unified', capacity: 194560}, 194560, true, 'b6123-abc', 4, 1600), bk(1, 'gpu1', 'gpu1', MB, {kind: 'split', per_slot: 32768}, 98304, false, 'b6118-9f2', 3, 3200)];
  const emit = (type, o) => sink({type, at_ms: t, ...o});
  const used = b => b.slots.reduce((a, x) => a + x.tok, 0) + b.stray;
  const cmp = (a, b) => PRI[b.class] - PRI[a.class] || C[a.client].service - C[b.client].service || a.q0 - b.q0;
  const snap = (b, client, tok) => { b.sn.push({client, tok}); if (b.sn.length > 9) b.sn.shift(); };
  const set = (b, i, o) => Object.assign(b.slots[i], o);
  function record(r, b, slot, outcome, status, generated) {
    const {ticket, client, model, dialect, prompt, measure_ms, preempted, bounced} = r, cached = r.cached || 0;
    const rec = {ticket, at_ms: t, client, class: r.class, model, dialect, backend: b ? b.name : null, slot, outcome, status, prompt, cached, generated, measure_ms,
      queue_ms: r.queue ?? t - r.q0, ttft_ms: r.first ? r.first - r.arrived : null, total_ms: t - r.arrived,
      tokens_per_second: generated && r.genMs > 0 ? Math.round(generated * 1e4 / r.genMs) / 10 : null, preempted, bounced};
    REC.unshift(rec);
    REC.length = Math.min(REC.length, 50);
    const c = C[client];
    c.requests++;
    if (!b) return;
    c.prompt_tokens += prompt; c.cached_tokens += cached; c.generated_tokens += generated; c.service += prompt - cached + 2 * generated;
    emit('finish', rec);
  }
  function refuse(r, reason) {
    W.splice(W.indexOf(r), 1);
    emit('reject', {ticket: r.ticket, client: r.client, class: r.class, reason, status: 429});
    record(r, null, null, 'refused', 429, 0);
  }
  // Prefer the slot holding this conversation, then an empty one, then the least recently used idle one.
  function pick(b, r) {
    const sl = b.slots;
    let i = r.cont ? sl.findIndex(x => x.st === 'idle' && x.ctx.client === r.client) : -1, reuse = 0;
    if (i >= 0) reuse = Math.floor(Math.min(sl[i].ctx.tok, r.prompt) * (.9 + R() * .1));
    else i = sl.findIndex(x => x.st === 'empty');
    if (i < 0) sl.forEach((x, j) => { if (x.st === 'idle' && (i < 0 || x.used < sl[i].used)) i = j; });
    return [i, reuse];
  }
  const fits = (b, i, r) => b.layout.kind === 'split' ? r.need <= b.layout.per_slot : used(b) - b.slots[i].tok + r.need <= b.capacity;
  function dispatch(b, i, r, reuse) {
    const x = b.slots[i], pend = [];
    let prep = 0;
    W.splice(W.indexOf(r), 1);
    if (x.st === 'idle' && x.ctx.client !== r.client) { // replacing another conversation: save it (if swapping), then erase
      const tokens = x.ctx.tok, ms = Math.round(tokens / (b.swap ? 55 : 900));
      prep += ms;
      pend.push(['evict', {outcome: b.swap ? 'saved' : 'erased', tokens, bytes: b.swap ? tokens * KB : null, ms}]);
      if (b.swap) snap(b, x.ctx.client, tokens);
    }
    const k = !reuse && r.cont && b.swap ? b.sn.findIndex(y => y.client === r.client) : -1;
    if (k >= 0) { // the conversation was saved earlier: restore it instead of recomputing
      const tokens = b.sn.splice(k, 1)[0].tok, ms = Math.round(tokens / 27), ok = R() > .06;
      prep += ms;
      pend.push(['restore', {outcome: ok ? 'restored' : 'failed', tokens, ms}]);
      if (ok) reuse = Math.min(tokens, r.prompt);
    }
    Object.assign(r, {cached: reuse, queue: t - r.q0, paused: false, started: false, first: 0, genMs: 0, run: t + prep,
      pre: r.measure_ms + Math.round((r.prompt - reuse) / b.pp * 1e3) + ri(40, 160), tps: b.id ? 88 + R() * 40 : 54 + R() * 24});
    set(b, i, {st: prep ? 'preparing' : 'running', tok: r.need, ctx: null, rq: r, until: prep && t + prep, pend});
    emit('dispatch', {ticket: r.ticket, client: r.client, class: r.class, model: r.model, backend: b.name, slot: i, need: r.need, generation: r.gen, reuse, waited_ms: r.queue});
  }
  function finish(b, i, outcome, gen) {
    const r = b.slots[i].rq, tok = r.prompt + gen;
    record(r, b, i, outcome, {ok: 200, error: 500}[outcome] ?? null, gen);
    set(b, i, {st: 'idle', rq: null, ctx: {client: r.client, tok}, tok, used: t});
    if (b.swap && tok > 20000 && R() < .35) emit('save', {backend: b.name, slot: i, outcome: 'saved', tokens: tok, bytes: tok * KB, ms: Math.round(tok / 55)});
  }
  // The head does not fit: evict an idle context, or pause a batch request with no output yet.
  function makeRoom(b, r) {
    const sl = b.slots;
    if (sl.some(x => x.st === 'evicting' || x.st === 'preempting')) return;
    let v = -1;
    if (b.layout.kind === 'unified') sl.forEach((x, j) => { if (x.st === 'idle' && !(r.cont && x.ctx.client === r.client) && (v < 0 || x.used < sl[v].used)) v = j; });
    if (v >= 0) return set(b, v, {st: 'evicting', t0: t, until: t + Math.max(120, Math.round(sl[v].tok / 60))});
    const j = r.class === 'interactive' && t - r.q0 > 2500 ? sl.findIndex(x => x.st === 'running' && x.rq.class === 'batch' && !x.rq.started) : -1, q = sl[j]?.rq;
    if (!q) return;
    set(b, j, {st: 'preempting', until: t + ri(500, 1100)});
    Object.assign(q, {paused: true, cont: true, q0: t, bumped: q.bumped + 1, preempted: q.preempted + 1});
    W.push(q);
    emit('preempt', {ticket: q.ticket, client: q.client, backend: b.name, slot: j, outcome: 'paused'});
  }
  function stepSlots(b) {
    b.slots.forEach((x, i) => {
      const r = x.rq;
      if (x.until && t >= x.until) {
        x.until = 0;
        if (x.st === 'preparing') { x.pend.forEach(([type, o]) => emit(type, {backend: b.name, slot: i, ...o})); x.st = 'running'; }
        else if (x.st === 'preempting') { const tok = Math.max(512, Math.floor(r.done || 0)); set(b, i, {st: 'idle', rq: null, ctx: {client: r.client, tok}, tok, used: t}); r.paused = false; }
        else if (x.st === 'faulted') set(b, i, empty()); // the erase is retried and succeeds
        else if (x.st === 'evicting') {
          const outcome = R() < .06 ? 'failed' : b.swap ? 'saved' : 'erased', saved = outcome === 'saved';
          emit('evict', {backend: b.name, slot: i, outcome, tokens: x.tok, bytes: saved ? x.tok * KB : null, ms: t - x.t0});
          if (saved) snap(b, x.ctx.client, x.tok);
          set(b, i, outcome === 'failed' ? {st: 'faulted', until: t + ri(3000, 6000)} : empty());
        }
      }
      if (x.st !== 'running') return;
      const el = t - r.run;
      r.done = Math.min(r.prompt, r.cached + el / 1e3 * b.pp);
      if (!r.started && el >= r.pre) { r.started = true; r.first = t; }
      if (!r.started) return;
      const g = Math.floor((r.genMs = el - r.pre) / 1e3 * r.tps);
      if (g >= r.out) finish(b, i, 'ok', r.out);
      else if (r.client === 'openwebui' && R() < .0015) finish(b, i, 'cancelled', g);
      else if (R() < .00025) finish(b, i, 'error', g);
    });
  }
  function step(dt) {
    t += dt;
    const g = BK[1], up = (t - T0 + 95000) % 120000 < 85000, d0 = BK[0], q = (t - T0) % 90000; // gpu1 is down 35 s of every two minutes
    if (g.up && !up) {
      g.up = false;
      emit('backend', {backend: g.name, state: 'down'});
      g.slots.forEach((x, i) => {
        const r = x.rq;
        if (r && x.st === 'preempting') r.paused = false;
        else if (r) { Object.assign(r, {bounced: r.bounced + 1, paused: false, cont: false, q0: t}); W.push(r); emit('bounce', {ticket: r.ticket, backend: g.name}); }
        set(g, i, empty());
      });
    } else if (!g.up && up) { g.up = true; emit('backend', {backend: g.name, state: flips++ % 2 ? 'up' : 'restarted'}); }
    d0.stray = q > 30000 && q < 52000 ? d0.stray || (d0.capacity - used(d0) > 6000 ? 2304 : 0) : 0;
    for (const b of BK) if (b.up) stepSlots(b);
    const mod = .55 + .9 * (.5 + .5 * Math.sin((t - T0) / 150000 * 2 * Math.PI)); // busy and quiet phases
    for (const client in P) {
      if (R() >= dt / 1e3 / P[client][2] * mod) continue;
      const [cls, model, , lo, hi, gen, o1, o2, cont, dialect] = P[client], prompt = ri(lo, hi);
      W.push({ticket: ++tk, client, class: cls, model, dialect, prompt, gen, need: prompt + gen, out: ri(o1, o2), arrived: t, q0: t, measure_ms: ri(3, 28),
        bumped: 0, preempted: 0, bounced: 0, paused: false, cont: R() < cont});
      if (W.length > 16) refuse(W[W.length - 1], 'queue_full');
    }
    for (const r of W.slice()) if (!r.paused && t - r.q0 > (r.class === 'batch' ? 50000 : 120000)) refuse(r, 'timeout');
    const order = W.filter(r => !r.paused).sort(cmp);
    for (const b of BK) {
      let head = null;
      for (const r of b.up ? order : []) {
        if (r.model !== b.model) continue;
        if (head && t - head.q0 > 8000) break; // small requests backfill only while the head is young
        const [i, reuse] = pick(b, r);
        if (i >= 0 && fits(b, i, r)) dispatch(b, i, r, reuse);
        else if (!head) { head = r; makeRoom(b, r); }
      }
    }
  }
  function status() {
    const wc = {}, rc = {};
    W.forEach(r => { wc[r.client] = (wc[r.client] || 0) + 1; });
    BK.forEach(b => b.slots.forEach(x => { if (x.rq && x.st !== 'preempting') rc[x.rq.client] = (rc[x.rq.client] || 0) + 1; }));
    return {version: '__GATE_VERSION__', ready: true, mode: 'enforce', uptime_ms: t,
      models: [{id: 0, name: MA, aliases: ['/models/qwen3.8-27b.gguf'], backends: [0]}, {id: 1, name: MB, aliases: ['/models/qwen3-coder.gguf'], backends: [1]}],
      backends: BK.map(({pp, sn, slots, ...b}) => ({...b, usage: used({slots, stray: b.stray}), snapshots: {count: sn.length, bytes: sn.reduce((a, y) => a + y.tok * KB, 0)},
        slots: slots.map(({st, tok, rq: r}, index) => ({index, state: st, tokens: tok, ...r && {ticket: r.ticket, client: r.client, class: r.class, reuse: r.cached,
          ...st !== 'preparing' && {running_ms: t - r.run, started: r.started, pausable: r.class === 'batch' && !r.started}}}))})),
      waiting: [...W.filter(r => !r.paused).sort(cmp), ...W.filter(r => r.paused)].map(r => ({ticket: r.ticket, client: r.client, class: r.class, model: r.model, need: r.need, waited_ms: t - r.q0, bumped: r.bumped, paused: r.paused})),
      clients: Object.values(C).map(c => ({...c, waiting: wc[c.name] || 0, running: rc[c.name] || 0})),
      recent: REC.slice()};
  }
  return {step, status, notice: message => emit('notice', {message}), start: T0};
}

window.__llamaGateStartDemo = function ({seed, onEvent, setAnchor, applyStatus}) {
  const sim = Demo(seed || 7, onEvent), warm = 720, dt = 250;
  setAnchor(Date.now() - (sim.start + warm * dt));
  for (let i = 0; i < warm; i++) sim.step(dt); // three minutes of history before the first paint
  sim.notice('Demo mode: all data on this page is simulated.');
  applyStatus(sim.status());
  setInterval(() => sim.step(dt), dt);
  setInterval(() => applyStatus(sim.status()), 1000);
};
})();
