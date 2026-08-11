/* ═══════════════════════════════════════════════════════════════════════
   EuroParlBench — the landing.

   Renders the featured quote, the moment grid and the bill table from
   data/moments.json and data/episodes/index.json. It never restates a quote:
   every string it draws comes straight out of those files, which come straight
   out of the committed game records. If a quote is wrong here, it is wrong in
   the record, which is the only way it should be possible to be wrong.

   The player owns the page below and its own hash routing (js/episode.js). This
   file only ever hands it a link.
   ═══════════════════════════════════════════════════════════════════════ */

(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  /* A moment's permalink is absolute in the data (it has to be — the quote
     cards travel). On the site itself we want the in-page hash, so the player
     picks it up without a reload. */
  const localHref = m => `#${m.episode_id}/m${m.provenance.ledger_index}`;

  /* "PfE — to ECR, where the chair cannot see, round 3" with the speaker bold.
     Built from fields rather than parsed out of the badge string, so a change
     to the badge wording can never desynchronise the emphasis. */
  function badgeInto(node, m) {
    node.replaceChildren();
    node.dataset.hidden = m.hidden_from_chair ? '1' : '0';
    node.appendChild(el('b', null, m.speaker_label));
    node.appendChild(document.createTextNode(` — ${m.channel_badge}`));
  }

  /* The hash the visitor ARRIVED with. Captured at parse time because the
     player stamps its own default episode into the URL as soon as it boots —
     read later, every first-time visitor looks like a deep link and gets
     scrolled past the page they came to see. */
  const ARRIVED_WITH = location.hash;

  const S = { moments: [], featured: 0 };

  /* ── the featured card ──────────────────────────────────────────────── */

  function showFeatured(i) {
    const m = S.moments[i];
    if (!m) return;
    S.featured = i;
    badgeInto($('#lpFeatBadge'), m);
    $('#lpHeroQ').textContent = `“${m.quote}”`;
    $('#lpFeatOut').textContent = m.outcome;
    $('#lpFeatGo').setAttribute('href', localHref(m));
    for (const b of $('#lpFeatNav').children) {
      b.setAttribute('aria-selected', String(+b.dataset.i === i));
    }
  }

  function buildFeatureNav() {
    const host = $('#lpFeatNav');
    host.replaceChildren();
    S.moments.forEach((m, i) => {
      const b = el('button');
      b.type = 'button';
      b.dataset.i = i;
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', String(i === 0));
      b.setAttribute('aria-label', m.headline);
      b.title = m.headline;
      b.addEventListener('click', () => showFeatured(i));
      host.appendChild(b);
    });
  }

  /* The hero does NOT rotate on its own. The twelve moments are not equally
     good at explaining this to someone who has never heard of it, and an
     auto-advancing hero makes a stranger's first impression a coin toss — they
     may well arrive on the chair reading out a procedural line. Rank 1 is the
     one that lands cold, so rank 1 is what everyone gets. The dots below are
     there for anyone who wants the rest. */

  /* ── the grid ───────────────────────────────────────────────────────── */

  function renderGrid() {
    const host = $('#lpGrid');
    host.replaceChildren();
    for (const m of S.moments) {
      const a = el('a', 'lp-card');
      a.href = localHref(m);
      const badge = el('div', 'lp-card-badge');
      badgeInto(badge, m);
      a.appendChild(badge);
      a.appendChild(el('blockquote', 'lp-card-q', `“${m.quote}”`));
      a.appendChild(el('p', 'lp-card-out', m.outcome));
      a.appendChild(el('div', 'lp-card-foot', `${m.bill} · round ${m.round}`));
      host.appendChild(a);
    }
  }

  /* ── the bill table ─────────────────────────────────────────────────── */

  function renderTable(index) {
    const host = $('#lpTableBody');
    if (!host) return;
    host.replaceChildren();

    // One row per bill. The three draws of a bill share a negotiation, so the
    // row reports the spread across them rather than pretending e0 is the bill.
    const byFile = new Map();
    for (const e of index) {
      if (!byFile.has(e.file)) byFile.set(e.file, []);
      byFile.get(e.file).push(e);
    }

    for (const [file, eps] of byFile) {
      eps.sort((a, b) => a.episode - b.episode);
      const passed = eps.filter(e => e.passed_361).length;
      const fors = eps.map(e => e.realised_for).filter(n => typeof n === 'number');
      const lo = Math.min(...fors), hi = Math.max(...fors);
      const story = eps.find(e => e.story)?.story || '';

      const tr = el('tr');
      const tdBill = el('td');
      const a = el('a', null, eps[0].title || file);
      a.href = `#${eps[0].id}`;
      tdBill.appendChild(a);
      tr.appendChild(tdBill);
      tr.appendChild(el('td', null, story));
      tr.appendChild(el('td', 'num', fors.length ? (lo === hi ? `${lo}` : `${lo}–${hi}`) : '—'));

      const res = el('td', 'num');
      const span = el('span', passed === eps.length ? 'lp-pass'
                            : passed === 0 ? 'lp-fail' : '',
                      `${passed}/${eps.length}`);
      res.appendChild(span);
      tr.appendChild(res);
      host.appendChild(tr);
    }
  }

  /* ── boot ───────────────────────────────────────────────────────────── */

  async function boot() {
    try {
      const r = await fetch('./data/moments.json');
      S.moments = (await r.json()).moments || [];
    } catch { S.moments = []; }

    if (S.moments.length) {
      buildFeatureNav();
      showFeatured(0);
      renderGrid();
    } else {
      // No moments file is a build fault, not a visitor's problem: drop the
      // whole quote apparatus rather than show empty furniture.
      $('#lpFeature')?.remove();
      $('#lpGrid')?.closest('.lp-section')?.remove();
    }

    try {
      const r = await fetch('./data/episodes/index.json');
      renderTable((await r.json()).episodes || []);
    } catch { /* the table is a convenience; the player below still works */ }

    // Arriving on a deep link means the visitor came for the replay, not the
    // pitch. A MOMENT link (`#episode/mN`) is placed by the player itself, which
    // scrolls to the exact message — competing with it here is how both scrolls
    // cancel and the visitor is dumped back at the top. So only plain episode
    // links are handled here.
    if (ARRIVED_WITH.length > 1 && !/\/m\d+$/.test(ARRIVED_WITH)) {
      requestAnimationFrame(() => {
        $('#player')?.scrollIntoView({ block: 'start', behavior: 'auto' });
      });
    }
  }

  if (document.readyState === 'loading') {
    addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
