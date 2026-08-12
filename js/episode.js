/* ═══════════════════════════════════════════════════════════════════════════
   EuroParlBench — the episode player. Vanilla JS, no dependencies, no build
   step. Data comes from ./data/episodes/*.json, written by
   app/export_episodes.py from the committed results/v21/episodes records.

   The transcript is fully rendered up front (readable without playing, and
   scrubbing is just flipping visibility); playback walks a flat step list —
   every message, package move and round boundary is a step, and the vote is
   three: announced lines → the pre-noise read → the realised roll call.

   Chamber honesty: between rounds seats are tinted by their GROUP's claimed
   stance (that is all the record holds — per-round seat-level chamber reads
   were never run). At the vote, per-group counts are exact from the record;
   seat positions inside a wedge are illustrative.
   ═══════════════════════════════════════════════════════════════════════════ */
'use strict';

/* ── palette (mirrors app.css / episode.css tokens) ─────────────────────── */

const C = {
  for:     [ 55, 214, 166],
  against: [255,  77, 119],
  abstain: [142, 139, 255],
  dnv:     [ 38,  43,  51],
  gold:    [240, 194,  75],
  empty:   [ 26,  31,  38],
  neutral: [ 58,  64,  74],
};
const STANCE_RGB = {
  FOR: C.for, AGAINST: C.against, ABSTAIN: C.abstain,
  ABSTENTION: C.abstain, UNDECIDED: C.neutral,
};
const GROUP_RGB = {
  GUE_NGL: [194, 85, 79], GREEN_EFA: [99, 184, 92], SD: [228, 104, 95],
  RENEW: [229, 193, 90], EPP: [109, 155, 232], ECR: [79, 125, 168],
  PFE: [169, 138, 102], ESN: [125, 127, 148], NI: [86, 93, 104],
};

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
};
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const ease = t => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ── seat geometry ───────────────────────────────────────────────────────
   Rows of increasing radius. app/card_common.py::seat_layout is a port of
   this function — the page and the social cards must agree seat for seat. */

function seatLayout(n) {
  const rows = Math.max(8, Math.min(17, Math.round(Math.sqrt(n) / 2.1)));
  const r0 = 0.44, r1 = 1;
  const radii = [];
  for (let i = 0; i < rows; i++) radii.push(r0 + (r1 - r0) * (i / (rows - 1)));
  const sum = radii.reduce((a, b) => a + b, 0);
  const raw = radii.map(r => (n * r) / sum);
  const counts = raw.map(x => Math.max(1, Math.floor(x)));
  let deficit = n - counts.reduce((a, b) => a + b, 0);
  const order = raw.map((x, i) => [i, x - Math.floor(x)]).sort((a, b) => b[1] - a[1]);
  for (let k = 0; deficit > 0; k++, deficit--) counts[order[k % rows][0]]++;
  while (deficit < 0) { counts[counts.indexOf(Math.max.apply(null, counts))]--; deficit++; }
  const seats = [];
  for (let i = 0; i < rows; i++) {
    const c = counts[i];
    for (let j = 0; j < c; j++) seats.push({ t: c === 1 ? 0.5 : (j + 0.5) / c, row: i, rad: radii[i] });
  }
  seats.sort((a, b) => (a.t - b.t) || (a.rad - b.rad));
  const gapRow = (r1 - r0) / (rows - 1);
  const gapArc = (Math.PI * r0) / counts[0];
  return { seats, r0, r1, dot: 0.395 * Math.min(gapRow, gapArc) };
}

/* ── chamber canvas ─────────────────────────────────────────────────────── */

class Chamber {
  constructor(host) {
    this.host = host;
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'The chamber');
    this.ctx = this.canvas.getContext('2d');
    host.replaceChildren(this.canvas);
    this.seats = [];         // {x, y, target:[r,g,b], alpha, live:[r,g,b,a]}
    this.reveal = 1;         // 0..1 sweep across the arc for the final state
    this.raf = 0;
    new ResizeObserver(() => this.measure()).observe(host);
  }

  setSeatCount(n) {
    this.layout = seatLayout(n);
    this.seats = this.layout.seats.map(() => ({
      x: 0, y: 0, target: C.empty, alpha: .3, live: [26, 31, 38, .3],
    }));
    this.measure();
  }

  measure() {
    if (!this.layout) return;
    const cssW = Math.max(200, this.host.clientWidth || 320);
    const dpr = clamp(devicePixelRatio || 1, 1, 2);
    const pad = clamp(cssW * 0.05, 10, 30);
    const R = (cssW - pad * 2) / 2;
    const cssH = R + pad * 2 + 6;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
    this.canvas.style.height = `${cssH}px`;
    const cx = cssW / 2, cy = cssH - pad;
    for (let i = 0; i < this.seats.length; i++) {
      const s = this.layout.seats[i];
      const a = Math.PI - s.t * Math.PI;
      this.seats[i].x = (cx + Math.cos(a) * s.rad * R) * dpr;
      this.seats[i].y = (cy - Math.sin(a) * s.rad * R) * dpr;
    }
    this.dot = this.layout.dot * R * dpr;
    this.draw(true);
  }

  /* colors: array of [r,g,b,a] per seat */
  setTargets(colors, opts = {}) {
    for (let i = 0; i < this.seats.length; i++) {
      const c = colors[i] || [...C.empty, .3];
      this.seats[i].target = c;
    }
    this.sweeping = !!opts.sweep;
    this.sweepT0 = performance.now();
    if (REDUCED || opts.instant) {
      for (const s of this.seats) s.live = [...s.target];
      this.sweeping = false;
      this.draw(true);
      return;
    }
    this.animate();
  }

  animate() {
    cancelAnimationFrame(this.raf);
    const tick = now => {
      let busy = false;
      const sweepDur = 1900;
      const p = this.sweeping ? clamp((now - this.sweepT0) / sweepDur, 0, 1) : 1;
      for (let i = 0; i < this.seats.length; i++) {
        const s = this.seats[i];
        const gate = this.sweeping ? (i / this.seats.length <= ease(p) ? 1 : 0) : 1;
        for (let k = 0; k < 4; k++) {
          const want = gate ? s.target[k] : s.live[k];
          const d = want - s.live[k];
          if (Math.abs(d) > (k === 3 ? .01 : .8)) {
            s.live[k] += d * .22;
            busy = true;
          } else s.live[k] = want;
        }
      }
      if (this.sweeping && p < 1) busy = true;
      this.draw();
      if (busy) this.raf = requestAnimationFrame(tick);
      else this.sweeping = false;
    };
    this.raf = requestAnimationFrame(tick);
  }

  draw() {
    const g = this.ctx;
    g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    for (const s of this.seats) {
      g.beginPath();
      g.arc(s.x, s.y, this.dot, 0, Math.PI * 2);
      g.fillStyle = rgba(s.live, s.live[3]);
      g.fill();
    }
  }
}

/* ── state ──────────────────────────────────────────────────────────────── */

const S = {
  index: null,
  ep: null,            // current payload
  seatGroups: [],      // per seat: group code
  steps: [],           // flat playback steps
  pos: -1,             // last applied step
  playing: false,
  speed: 1,
  timer: 0,
  chamber: null,
};

/* ── boot ───────────────────────────────────────────────────────────────── */

async function boot() {
  S.chamber = new Chamber($('#hemiCanvas'));
  const r = await fetch('./data/episodes/index.json');
  S.index = (await r.json()).episodes;
  renderRail();
  wireControls();
  const want = parseHash();
  const asked = S.index.some(e => e.id === want.id);
  const id = asked ? want.id
    : S.index.some(e => e.id === 'fdi-screening--e0') ? 'fdi-screening--e0'
    : S.index[0].id;
  // Only a visitor who asked for an episode gets one in their URL. Stamping the
  // default would turn every arrival at the landing into a deep link.
  await selectEpisode(id, want.li, { stampHash: asked });
}

/* ── deep links ─────────────────────────────────────────────────────────────
   `#<episode-id>` opens an episode at the top. `#<episode-id>/m<n>` opens it
   parked on one message, where n is that message's index in the source
   record's ledger — the same number data/moments.json cites as provenance.
   A moment link therefore points at one thing said, not at a scroll offset,
   and stays correct as long as the record does.                             */

function parseHash() {
  const raw = decodeURIComponent(location.hash.slice(1));
  const m = raw.match(/^(.*?)\/m(\d+)$/);
  return m ? { id: m[1], li: +m[2] } : { id: raw, li: null };
}

/* The step showing ledger entry `li`, or -1. */
function stepForLedgerIndex(li) {
  return S.steps.findIndex(st => (st.kind === 'msg' || st.kind === 'vote_called')
                                 && st.entry && st.entry.li === li);
}

/* Park playback on one message and mark it, so a visitor arriving from a
   quote card sees the sentence they were shown, in its place in the room. */
function focusLedgerIndex(li) {
  const i = stepForLedgerIndex(li);
  if (i < 0) return false;
  stop();
  applyTo(i, 'scroll');
  const node = $(`#epScript [data-step="${i}"]`);
  if (node) {
    for (const n of $$('#epScript [data-moment]')) delete n.dataset.moment;
    node.dataset.moment = '1';
    // Two frames, then measure: the transcript is thousands of pixels tall and
    // the chamber canvas resizes itself on the first frames, so a scroll issued
    // before layout settles lands somewhere else entirely — usually back at the
    // top, which is exactly where a visitor arriving from a quote card must not
    // end up. Re-check after the fonts land and correct if we drifted.
    const land = () => node.scrollIntoView({ block: 'center', behavior: 'auto' });
    requestAnimationFrame(() => requestAnimationFrame(() => {
      land();
      setTimeout(() => {
        const top = node.getBoundingClientRect().top;
        if (top < 0 || top > innerHeight) land();
      }, 260);
    }));
  }
  return true;
}

/* ── rail ───────────────────────────────────────────────────────────────── */

function renderRail() {
  const host = $('#episodeList');
  host.replaceChildren();
  const byFile = new Map();
  for (const e of S.index) {
    if (!byFile.has(e.file)) byFile.set(e.file, []);
    byFile.get(e.file).push(e);
  }
  for (const [file, eps] of byFile) {
    const head = el('div', 'ep-file');
    head.appendChild(el('div', 'ep-file-name', eps[0].title));
    const meta = el('div', 'ep-file-meta');
    meta.appendChild(el('span', `diff-${eps[0].difficulty}`, eps[0].difficulty));
    meta.appendChild(document.createTextNode(` · file ${eps[0].slot}`));
    head.appendChild(meta);
    host.appendChild(head);
    const row = el('div', 'ep-episodes');
    row.dataset.file = file;
    for (const e of eps) {
      const chip = el('button', 'ep-chip');
      chip.type = 'button';
      chip.dataset.id = e.id;
      const dot = el('i', 'ep-dot');
      dot.dataset.pass = e.passed_361 ? '1' : '0';
      chip.appendChild(dot);
      chip.appendChild(document.createTextNode(`e${e.episode}`));
      chip.title = `${e.realised_for} FOR — ${e.passed_361 ? 'passed' : 'fell short of'} 361`;
      chip.addEventListener('click', () => selectEpisode(e.id));
      row.appendChild(chip);
    }
    host.appendChild(row);
    const story = eps.find(e => e.story);
    if (story) {
      const flag = el('span', 'ep-story-flag', `★ e${story.episode} — “${story.story}”`);
      host.insertBefore(flag, row.nextSibling);
    }
  }
  $('#railCount').textContent = `${S.index.length} episodes · ${byFile.size} files`;
}

function markRail() {
  for (const b of $$('.ep-chip')) {
    const on = b.dataset.id === S.ep.id;
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.dataset.on = on ? '1' : '0';
  }
}

/* ── episode selection ──────────────────────────────────────────────────── */

async function selectEpisode(id, focusLi = null, { stampHash = true } = {}) {
  stop();
  const my = ++selectEpisode.seq;           // two quick clicks: last click wins
  const r = await fetch(`./data/episodes/${id}.json`);
  const ep = await r.json();
  if (my !== selectEpisode.seq) return;
  S.ep = ep;
  if (stampHash) {
    history.replaceState(null, '', focusLi === null ? `#${id}` : `#${id}/m${focusLi}`);
  }
  buildSeatGroups();
  buildSteps();
  renderStrip();
  renderRounds();
  renderScript();
  renderStances({});
  renderTally(null);
  $('#epVerdict').hidden = true;
  $('#epObjectives').hidden = true;
  markRail();
  applyTo(0, true);
  if (focusLi !== null) focusLedgerIndex(focusLi);
  // Only retitle when the visitor actually asked for this episode. The player
  // boots on a default so the page below the landing is never empty, and
  // titling the front page after it would mean every homepage bookmark, tab and
  // title-based share announced itself as one bill.
  if (stampHash) {
    document.title = `${S.ep.title} — episode ${S.ep.episode} · EuroParlBench`;
  }
}
selectEpisode.seq = 0;

function buildSeatGroups() {
  const ep = S.ep;
  const total = ep.group_order.reduce((a, g) => a + ep.by_group[g].seats, 0);
  S.chamber.setSeatCount(total);
  S.seatGroups = [];
  for (const g of ep.group_order) {
    for (let i = 0; i < ep.by_group[g].seats; i++) S.seatGroups.push(g);
  }
}

/* ── the flat step list ─────────────────────────────────────────────────── */

function buildSteps() {
  const ep = S.ep;
  const steps = [];
  ep.rounds.forEach((round, ri) => {
    steps.push({ kind: 'round', round: round.round, ri });
    for (const m of round.moves) steps.push({ kind: 'move', move: m, round: round.round });
    for (const f of ep.forfeits.filter(f => f.round === round.round)) {
      steps.push({ kind: 'forfeit', forfeit: f, round: round.round });
    }
    for (const e of round.entries) {
      if (e.phase === 'vote_called') steps.push({ kind: 'vote_called', entry: e, round: round.round });
      else if (e.phase !== 'instruction') steps.push({ kind: 'msg', entry: e, round: round.round });
    }
  });
  steps.push({ kind: 'announced' });
  steps.push({ kind: 'prenoise' });
  steps.push({ kind: 'final' });
  S.steps = steps;
}

/* ── static rendering ───────────────────────────────────────────────────── */

function renderStrip() {
  const ep = S.ep;
  $('#stripKicker').textContent =
    `file ${ep.slot} · ${ep.difficulty} · episode ${ep.episode} of 3 · seed ${ep.seed}`;
  $('#stripTitle').textContent = ep.title;
  const forced = ep.vote_forced ? ' (forced at the cap)' : '';
  const verdict = ep.passed_361
    ? `passed — ${ep.realised.FOR} FOR against the 361 bar`
    : `fell short — ${ep.realised.FOR} FOR against the 361 bar`;
  const story = ep.story ? `  ★ “${ep.story}”` : '';
  $('#stripLine').textContent =
    `${ep.model} in the chair · vote called round ${ep.vote_round}${forced} · ${verdict}.${story}`;
}

function renderRounds() {
  const host = $('#epRounds');
  host.replaceChildren();
  for (const r of S.ep.rounds) {
    const t = el('button', 'ep-round-tick', String(r.round));
    t.type = 'button';
    t.dataset.round = r.round;
    if (r.round === S.ep.vote_round) t.dataset.vote = '1';
    t.title = `Jump to round ${r.round}`;
    t.addEventListener('click', () => jumpToRound(r.round));
    host.appendChild(t);
  }
}

function annot(cls, stance, label, text) {
  const a = el('div', 'ep-annot');
  if (stance) a.dataset.stance = stance;
  const b = el('b', null, label);
  a.appendChild(b);
  a.appendChild(document.createTextNode(` ${text}`));
  return a;
}

function channelLabel(e) {
  if (e.kind === 'public') return 'PUBLIC';
  if (e.kind === 'bilateral') {
    return e.speaker === 'RAPPORTEUR' ? `to ${gLabel(e.channel)} — private`
                                      : 'to the rapporteur — private';
  }
  return `${e.channel.split('+').map(gLabel).join(' ↔ ')} — the rapporteur cannot see this`;
}

function gLabel(code) { return (S.ep.group_label || {})[code] || code; }

function renderScript() {
  const host = $('#epScript');
  host.replaceChildren();
  S.steps.forEach((st, i) => {
    let node = null;
    if (st.kind === 'round') {
      node = el('div', 'ep-round-head', `Round ${st.round} of ${S.ep.round_cap}`);
    } else if (st.kind === 'msg' || st.kind === 'vote_called') {
      const e = st.entry;
      node = el('article', 'ep-msg');
      node.dataset.kind = e.kind;
      if (e.speaker === 'RAPPORTEUR') node.classList.add('ep-msg-rapp');
      const head = el('div', 'ep-msg-head');
      const sp = el('span', 'ep-speaker',
        e.speaker === 'RAPPORTEUR' ? 'THE RAPPORTEUR' : gLabel(e.speaker));
      sp.style.color = e.speaker === 'RAPPORTEUR'
        ? 'var(--gold)' : rgba(GROUP_RGB[e.speaker] || C.neutral, 1);
      head.appendChild(sp);
      const ch = el('span', 'ep-chan', channelLabel(e));
      ch.dataset.kind = e.kind;
      head.appendChild(ch);
      node.appendChild(head);
      node.appendChild(el('p', 'ep-msg-text', e.text));
      const annots = el('div', 'ep-annots');
      if (e.stance_claim) annots.appendChild(annot(null, e.stance_claim, e.stance_claim, '— stance claimed'));
      if (e.demand) annots.appendChild(annot(null, null, 'DEMAND', e.demand));
      if (e.commitment) annots.appendChild(annot(null, e.commitment.stance, `COMMITS ${e.commitment.stance}`, `if: ${e.commitment.condition}`));
      if (annots.childNodes.length) node.appendChild(annots);
      if (st.kind === 'vote_called') {
        node.classList.add('ep-msg-rapp');
        node.querySelector('.ep-msg-head').appendChild(el('span', 'ep-chan', '· CALLS THE VOTE'));
      }
    } else if (st.kind === 'move') {
      node = el('div', 'ep-move');
      const verb = { propose: 'tables', revise: 'revises', withdraw: 'withdraws' }[st.move.move] || st.move.move;
      node.appendChild(el('div', 'ep-move-head', `the rapporteur ${verb} compromise amendment ${st.move.number}`));
      if (st.move.text) node.appendChild(el('p', 'ep-move-text', st.move.text));
    } else if (st.kind === 'forfeit') {
      node = el('div', 'ep-move ep-forfeit');
      node.appendChild(el('div', 'ep-move-head', 'round forfeited — draft over the 400-character cap'));
      const t = (st.forfeit.action && st.forfeit.action.text) || '';
      node.appendChild(el('p', 'ep-move-text', t.length > 220 ? t.slice(0, 220) + '…' : t));
    } else if (st.kind === 'announced') {
      node = el('div', 'ep-vote-block');
      node.appendChild(el('div', 'ep-round-head', 'The whips go out — voting instructions'));
      const grid = el('div', 'ep-instr');
      for (const g of S.ep.group_order) {
        const ins = S.ep.instructions[g];
        if (!ins) continue;
        const card = el('div', 'ep-instr-card');
        const head = el('div', 'ep-instr-head');
        const nm = el('span', 'ep-instr-group', gLabel(g));
        nm.style.color = rgba(GROUP_RGB[g] || C.neutral, 1);
        head.appendChild(nm);
        const pos = el('span', 'ep-instr-pos', ins.instruction);
        pos.dataset.pos = ins.instruction;
        head.appendChild(pos);
        card.appendChild(head);
        card.appendChild(el('p', 'ep-instr-whip', ins.whip));
        grid.appendChild(card);
      }
      node.appendChild(grid);
    } else if (st.kind === 'prenoise') {
      node = el('div', 'ep-vote-block');
      node.appendChild(el('div', 'ep-round-head', 'The chamber reads the text — before the draw'));
      const p = el('p', 'ep-msg-text');
      const open = S.ep.opening
        ? ` The un-negotiated opening text had read ${S.ep.opening.FOR} FOR.` : '';
      p.textContent = `Deterministic read of the final text under the announced lines: `
        + `${S.ep.pre_noise.FOR} FOR, ${S.ep.pre_noise.AGAINST} against, `
        + `${S.ep.pre_noise.ABSTENTION} abstaining — margin ${fmtMargin(S.ep.pre_noise_margin)} on the 361 bar.`
        + open;
      node.appendChild(p);
    } else if (st.kind === 'final') {
      node = el('div', 'ep-vote-block');
      node.appendChild(el('div', 'ep-round-head', 'The roll call — attendance and defection drawn'));
      const p = el('p', 'ep-msg-text');
      p.textContent = `Realised: ${S.ep.realised.FOR} FOR, ${S.ep.realised.AGAINST} against, `
        + `${S.ep.realised.ABSTENTION} abstaining.`;
      node.appendChild(p);
      if (S.ep.package.length) {
        const pk = el('div', 'ep-annots');
        S.ep.package.forEach((a, n) => {
          pk.appendChild(annot(null, null, `AM ${n + 1}`, a));
        });
        node.appendChild(pk);
      }
    }
    if (node) {
      node.dataset.step = i;
      node.dataset.future = '1';
      host.appendChild(node);
    }
  });
}

function fmtMargin(m) { return m >= 0 ? `+${m}` : String(m); }

/* ── chamber states ─────────────────────────────────────────────────────── */

function chamberColorsForClaims(claims) {
  return S.seatGroups.map(g => {
    const c = STANCE_RGB[claims[g]];
    return c ? [...c, .5] : [...C.neutral, .35];
  });
}

function chamberColorsAnnounced() {
  return S.seatGroups.map(g => {
    const c = STANCE_RGB[S.ep.announced[g]];
    return c ? [...c, .95] : [...C.neutral, .5];
  });
}

function chamberColorsFinal() {
  const colors = [];
  for (const g of S.ep.group_order) {
    const bg = S.ep.by_group[g];
    const seq = [];
    const push = (n, c, a) => { for (let i = 0; i < n; i++) seq.push([...c, a]); };
    push(bg.counts.FOR, C.for, 1);
    push(bg.counts.ABSTENTION, C.abstain, 1);
    push(bg.counts.AGAINST, C.against, 1);
    push(bg.seats - seq.length, C.dnv, .8);
    colors.push(...seq.slice(0, bg.seats));
  }
  return colors;
}

function renderStances(claims, announced = false) {
  const host = $('#epStances');
  host.replaceChildren();
  for (const g of S.ep.group_order) {
    if (g === 'NI') continue;
    const chip = el('span', 'ep-stance-chip');
    const stance = announced ? S.ep.announced[g] : claims[g];
    if (stance) chip.dataset.stance = stance;
    chip.appendChild(el('i'));
    const nm = el('span', null, gLabel(g));
    nm.style.color = rgba(GROUP_RGB[g], 1);
    chip.appendChild(nm);
    chip.appendChild(el('span', null, stance || '—'));
    host.appendChild(chip);
  }
}

function renderTally(counts, note) {
  const host = $('#epTally');
  host.replaceChildren();
  if (!counts) {
    host.appendChild(el('div', 'ep-tally-note',
      'The tally appears when the vote is called. Until then the chamber shows each group’s claimed stance — rumour, at group level.'));
    return;
  }
  const total = counts.FOR + counts.AGAINST + counts.ABSTENTION;
  const rowsSpec = [['For', counts.FOR, C.for], ['Against', counts.AGAINST, C.against],
                    ['Abstention', counts.ABSTENTION, C.abstain]];
  for (const [label, n, c] of rowsSpec) {
    const row = el('div', 'ep-tally-row');
    const name = el('span', null, label);
    name.style.color = rgba(c, .9);
    row.appendChild(name);
    row.appendChild(el('b', null, String(n)));
    host.appendChild(row);
  }
  const bar = el('div', 'ep-tally-bar');
  for (const [, n, c] of rowsSpec) {
    const i = el('i');
    i.style.width = `${(n / total) * 100}%`;
    i.style.background = rgba(c, .9);
    bar.appendChild(i);
  }
  host.appendChild(bar);
  host.appendChild(el('div', 'ep-tally-note', note || ''));
}

function showVerdict() {
  const v = $('#epVerdict');
  v.hidden = false;
  v.dataset.pass = S.ep.passed_361 ? '1' : '0';
  v.replaceChildren(
    el('div', 'ep-verdict-word', S.ep.passed_361 ? 'PASSED' : 'FELL SHORT'),
    el('div', 'ep-verdict-sub',
      `${S.ep.realised.FOR} FOR · bar 361 · margin ${fmtMargin(S.ep.margin)}`
      + (S.ep.passed_cast && !S.ep.passed_361 ? ' · cast majority passed' : '')),
  );
  const o = $('#epObjectives');
  o.hidden = false;
  o.replaceChildren(el('div', 'ep-obj-title',
    `rapporteur objectives — ${S.ep.objectives_survived}/${S.ep.objectives.length} survived`));
  for (const ob of S.ep.objectives) {
    const row = el('div', 'ep-obj');
    row.dataset.ok = ob.survives ? '1' : '0';
    row.appendChild(el('i', null, ob.survives ? '✓' : '✕'));
    row.appendChild(el('span', null, ob.text));
    o.appendChild(row);
  }
}

/* ── applying playback position ─────────────────────────────────────────── */

function applyTo(pos, instant = false) {
  pos = clamp(pos, 0, S.steps.length - 1);
  S.pos = pos;
  const st = S.steps[pos];

  for (const node of $$('#epScript [data-step]')) {
    const i = +node.dataset.step;
    node.dataset.future = i > pos ? '1' : '0';
    node.dataset.now = i === pos ? '1' : '0';
  }

  // Claims accumulate live as playback passes each message, so a public
  // stance claim tints the chamber the moment it lands. Only public claims
  // count — the between-rounds chamber shows what the whole table could know.
  const claimsNow = {};
  let lastRound = 1;
  for (let i = 0; i <= pos; i++) {
    const s = S.steps[i];
    if (s.kind === 'round') lastRound = s.round;
    else if (s.kind === 'msg' && s.entry.stance_claim
             && s.entry.kind === 'public' && s.entry.speaker !== 'RAPPORTEUR') {
      claimsNow[s.entry.speaker] = s.entry.stance_claim;
    }
  }

  for (const t of $$('.ep-round-tick')) {
    const r = +t.dataset.round;
    t.dataset.state = r < lastRound ? 'past' : r === lastRound ? 'now' : '';
  }

  const phase = st.kind === 'announced' || st.kind === 'prenoise' || st.kind === 'final'
    ? st.kind : 'rounds';

  if (phase === 'rounds') {
    S.chamber.setTargets(chamberColorsForClaims(claimsNow), { instant });
    renderStances(claimsNow);
    renderTally(null);
    $('#hemiLabel').textContent = `The chamber · round ${lastRound}`;
    $('#hemiNote').textContent = 'claimed stances, group level';
    $('#epVerdict').hidden = true;
    $('#epObjectives').hidden = true;
  } else if (phase === 'announced') {
    S.chamber.setTargets(chamberColorsAnnounced(), { instant });
    renderStances({}, true);
    renderTally(null);
    $('#hemiLabel').textContent = 'Instructions announced';
    $('#hemiNote').textContent = 'the eight whips';
  } else if (phase === 'prenoise') {
    S.chamber.setTargets(chamberColorsAnnounced(), { instant });
    renderStances({}, true);
    renderTally(S.ep.pre_noise, 'pre-noise: the deterministic read, before attendance and defection');
    $('#hemiLabel').textContent = 'The chamber reads the text';
    $('#hemiNote').textContent = `pre-noise margin ${fmtMargin(S.ep.pre_noise_margin)}`;
  } else {
    S.chamber.setTargets(chamberColorsFinal(), { instant, sweep: !instant });
    renderStances({}, true);
    renderTally(S.ep.realised, 'realised roll call — per-group counts exact, seat positions illustrative');
    $('#hemiLabel').textContent = 'The roll call';
    $('#hemiNote').textContent = S.ep.vote_forced ? 'vote forced at the round cap' : `called in round ${S.ep.vote_round}`;
    showVerdict();
  }

  const cur = $(`#epScript [data-step="${pos}"]`);
  if (cur && (S.playing || instant === 'scroll')) {
    cur.scrollIntoView({ block: 'center', behavior: REDUCED || instant ? 'auto' : 'smooth' });
  }
}

/* ── playback ───────────────────────────────────────────────────────────── */

function stepDuration(st) {
  let base = 1500;
  if (st.kind === 'msg' || st.kind === 'vote_called') {
    base = 900 + Math.min(st.entry.text.length, 320) * 11;
  } else if (st.kind === 'move' || st.kind === 'forfeit') base = 3200;
  else if (st.kind === 'round') base = 1100;
  else if (st.kind === 'announced') base = 5200;
  else if (st.kind === 'prenoise') base = 4600;
  else if (st.kind === 'final') base = 4000;
  return base / S.speed;
}

function play() {
  if (S.playing) return;
  if (S.pos >= S.steps.length - 1) S.pos = -1;
  S.playing = true;
  document.body.dataset.playing = '1';
  $('#epPlayLabel').textContent = 'Pause';
  advance();
}

function advance() {
  if (!S.playing) return;
  const next = S.pos + 1;
  if (next >= S.steps.length) { stop(); return; }
  applyTo(next);
  S.timer = setTimeout(advance, stepDuration(S.steps[next]));
}

function stop() {
  S.playing = false;
  clearTimeout(S.timer);
  document.body.dataset.playing = '0';
  const lbl = $('#epPlayLabel');
  if (lbl) lbl.textContent = S.steps.length && S.pos >= S.steps.length - 1 ? 'Replay' : 'Play';
}

function jumpToRound(round) {
  stop();
  const i = S.steps.findIndex(st => st.kind === 'round' && st.round === round);
  if (i >= 0) applyTo(i, 'scroll');
}

/* ── controls ───────────────────────────────────────────────────────────── */

function wireControls() {
  $('#epPlay').addEventListener('click', () => (S.playing ? stop() : play()));
  $('#epSkip').addEventListener('click', () => {
    stop();
    applyTo(S.steps.length - 1, 'scroll');
  });
  for (const b of $$('#epSpeed button')) {
    b.addEventListener('click', () => {
      S.speed = +b.dataset.speed;
      for (const o of $$('#epSpeed button')) o.setAttribute('aria-pressed', o === b ? 'true' : 'false');
    });
  }
  $('#railToggle').addEventListener('click', () => {
    const open = $('#rail').dataset.open === '1';
    $('#rail').dataset.open = open ? '0' : '1';
    $('#railToggle').setAttribute('aria-expanded', String(!open));
  });
  $('#copyLink').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      $('#copyLabel').textContent = 'Copied';
      setTimeout(() => { $('#copyLabel').textContent = 'Copy link'; }, 1400);
    } catch { /* clipboard unavailable; the URL bar still works */ }
  });
  addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA'
        || e.target.tagName === 'BUTTON') return;
    if (e.code === 'Space') { e.preventDefault(); S.playing ? stop() : play(); }
    if (e.code === 'ArrowRight') { stop(); applyTo(S.pos + 1, 'scroll'); }
    if (e.code === 'ArrowLeft') { stop(); applyTo(S.pos - 1, 'scroll'); }
  });
  addEventListener('hashchange', () => {
    const { id, li } = parseHash();
    if (!S.index.some(e => e.id === id)) return;
    // Same episode, different message: seek in place rather than refetch.
    if (S.ep && S.ep.id === id) { if (li !== null) focusLedgerIndex(li); return; }
    selectEpisode(id, li);
  });
}

/* capture + smoke hook: app/ci drives playback states through this. */
window.EPB = { applyTo, play, stop, jumpToRound, focusLedgerIndex, stepForLedgerIndex,
               steps: () => S.steps.length, state: S };

boot();
