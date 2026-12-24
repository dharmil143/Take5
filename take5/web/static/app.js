// Take 5 front end. No build step, no dependencies. The server owns the rules.

const main = document.querySelector('#main');
const say = (text) => { document.querySelector('#say').textContent = text; };
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const sleep = (ms) => new Promise((r) => setTimeout(r, calm.matches ? 0 : ms));
const points = (n) => (n === 55 ? 7 : n % 11 === 0 ? 5 : n % 10 === 0 ? 3 : n % 5 === 0 ? 2 : 1);
const pts = (n) => `${n} ${n === 1 ? 'point' : 'points'}`;
const store = {
  get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
};

function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style') Object.entries(v).forEach(([p, x]) => el.style.setProperty(p, x));
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...kids.flat(Infinity).filter((x) => x != null && x !== false));
  return el;
}

const local = document.querySelector('meta[name="take5-engine"]').content === 'browser';

async function fromServer(path, body) {
  let res;
  try {
    res = await fetch(path, body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new Error('The game server is not answering. Check that it is still running, then try again.');
  }
  const data = await res.json();
  if (!res.ok) throw Object.assign(new Error(data.error), { status: res.status });
  return data;
}

// The same requests, answered by the engine in a background thread. The game
// is kept in this browser, so a reload picks it up again.
const engine = {
  waiting: new Map(), next: 0,
  ask(path, body) {
    if (!this.worker) {
      this.worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = ({ data }) => {
        const job = this.waiting.get(data.id);
        this.waiting.delete(data.id);
        if (data.error) job.reject(Object.assign(new Error(data.error), { status: data.status })); else job.resolve(JSON.parse(data.json));
      };
      this.worker.onerror = () => {
        this.waiting.forEach((job) => job.reject(new Error('The game engine could not start. Reload the page, or try a newer browser.')));
        this.waiting.clear();
        this.worker = null;
      };
      const save = store.get('take5.save');
      if (save) this.ask('/api/restore', save);
    }
    return new Promise((resolve, reject) => {
      const id = this.next++;
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ id, path, body });
    });
  },
};
async function fromBrowser(path, body) {
  const data = await engine.ask(path, body);
  if (data.save) store.set('take5.save', data.save);
  if (data.finished) store.set('take5.records', [...(store.get('take5.records') ?? []), data.finished]);
  return data;
}
const api = local ? fromBrowser : fromServer;

function downloadRecords() {
  const lines = store.get('take5.records').map((r) => `${JSON.stringify(r)}\n`);
  const link = h('a', { href: URL.createObjectURL(new Blob(lines, { type: 'application/x-ndjson' })), download: 'take5-games.jsonl' });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// Rendering replaces the page body; keyboard focus follows by data-key.
function show(...kids) {
  const key = main.contains(document.activeElement) && document.activeElement.dataset.key;
  main.replaceChildren(...kids.flat(Infinity).filter(Boolean));
  if (key) main.querySelector(`[data-key="${key}"]`)?.focus({ preventScroll: true });
}

/* Shared pieces */

const face = (n) => [h('b', {}, String(n)), h('small', {}, points(n) === 1 ? '1 pt' : `${points(n)} pts`)];
const card = (n, isNew) => h('span', { class: `card${isNew ? ' is-new' : ''}`, 'data-p': points(n), role: 'img', 'aria-label': `${n}, ${pts(points(n))}` }, face(n));
const total = (row) => row.reduce((a, n) => a + points(n), 0);

function landing(rows, n) {
  let row = -1;
  rows.forEach((r, i) => { const e = r.at(-1); if (e < n && (row < 0 || e > rows[row].at(-1))) row = i; });
  return { row, takes: row >= 0 && rows[row].length === 5 };
}

function matView({ rows, preview, newest, hit, choose, best, chooseLabel = (row) => `Take ${pts(total(row))}` }) {
  const land = preview ? landing(rows, preview) : null;
  return h('ol', { class: 'mat', 'aria-label': 'The four rows' }, rows.map((row, i) => {
    const here = land?.row === i;
    const slots = [];
    for (let s = 0; s < 5; s += 1) {
      if (row[s]) slots.push(card(row[s], row[s] === newest));
      else if (here && s === row.length) slots.push(h('span', { class: 'slot slot--ghost' }, String(preview)));
      else slots.push(h('span', { class: 'slot', 'aria-hidden': 'true' }));
    }
    const full = row.length === 5;
    slots.push(h('span', { class: `slot slot--sixth${here && full ? ' slot--ghost' : ''}`, 'aria-hidden': full ? null : 'true' },
      here && full ? String(preview) : full ? 'next takes it' : ''));
    const cls = ['row', here && 'is-target', ((here && land.takes) || hit === i) && 'is-hit', best === i && 'is-best'];
    return h('li', { class: cls.filter(Boolean).join(' ') },
      h('span', { class: 'row__name' }, `Row ${i + 1}`),
      h('div', { class: 'slots' }, slots),
      h('div', { class: 'row__end' }, choose
        ? h('button', { class: 'btn', type: 'button', 'data-key': `row${i}`, 'aria-label': `Row ${i + 1}: ${chooseLabel(row)}`, onclick: () => choose(i) }, chooseLabel(row))
        : [h('b', {}, pts(total(row))), here && h('span', {}, land.takes ? 'You would take this' : 'Lands here now')]));
  }));
}

function handView({ hand, selected, best, disabled, pick, play }) {
  return h('ul', { class: 'hand', 'aria-label': 'Your hand' }, hand.map((n) => h('li', {},
    h('button', {
      class: 'card', type: 'button', 'data-p': points(n), 'data-key': `card${n}`, disabled,
      'aria-pressed': String(n === selected), 'aria-label': `${n}, ${pts(points(n))}${n === best ? ', solver’s pick' : ''}`,
      onclick: () => pick(n), ondblclick: () => play?.(n),
    }, face(n)),
    n === best && h('span', { class: 'best', 'aria-hidden': 'true' }, 'Best'))));
}

function adviceView({ decision, loading, idle }) {
  const box = (...kids) => h('section', { class: 'panel advice', 'aria-label': 'Solver advice' }, h('h2', {}, 'Solver'), kids);
  if (loading) return box(h('p', { class: 'small' }, 'Playing out thousands of endings…'), [0, 1, 2, 3].map(() => h('div', { class: 'skeleton' })));
  if (!decision) return idle ? box(idle) : null;
  const isRow = decision.kind === 'row';
  const name = (a) => (isRow ? `Row ${a + 1}` : String(a));
  const [top, second] = decision.candidates;
  const close = second && second.behind < second.error;
  return box(
    h('div', { class: 'advice__pick' },
      isRow ? h('strong', { class: 'nowrap' }, `Take row ${top.action + 1}`) : card(top.action),
      h('p', { class: 'small' }, `Expect about ${top.now.toFixed(1)} points this turn and ${top.later.toFixed(1)} more by the end of the round.`)),
    second && h('p', { class: 'small' }, close
      ? `${isRow ? name(second.action) : `The ${second.action}`} is about as good: the gap is within the margin of error.`
      : `Next best is ${isRow ? name(second.action).toLowerCase() : `the ${second.action}`}, costing ${second.behind.toFixed(1)} more on average.`),
    h('table', {},
      h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, isRow ? 'Row' : 'Card'), h('th', { scope: 'col' }, 'This turn'), h('th', { scope: 'col' }, 'Later'), h('th', { scope: 'col' }, 'Total'))),
      h('tbody', {}, decision.candidates.map((c) => h('tr', {}, h('th', { scope: 'row' }, name(c.action)),
        h('td', {}, c.now.toFixed(1)), h('td', {}, c.later.toFixed(1)), h('td', {}, c.expected.toFixed(1)))))));
}

const segment = (name, legend, options, value, change) => h('fieldset', { class: 'seg' }, h('legend', {}, legend),
  h('div', {}, options.map(([v, label]) => h('span', {},
    h('input', { type: 'radio', name, id: `${name}-${v}`, value: v, checked: v === value, 'data-key': `${name}-${v}`, onchange: () => change(v) }),
    h('label', { for: `${name}-${v}` }, label)))));
const COUNTS = [2, 3, 4, 5, 6, 7, 8, 9, 10].map((n) => [n, String(n)]);
const errorView = (text) => text && h('p', { class: 'error', role: 'alert' }, text);

/* Play */

const LEVELS = { easy: 'Avoids the obvious mistakes, never thinks ahead.', medium: 'Quick, sensible play learned from the solver.', hard: 'The solver itself, thinking for a moment.' };
const play = {
  state: null, rows: [], setup: { players: 4, level: 'medium', record: false, ...store.get('take5.setup') },
  selected: null, decision: null, loading: false, busy: false, settingUp: true, error: '', anim: null,

  async open() {
    const id = store.get('take5.game');
    if (!this.state && id) {
      try { this.accept((await api(`/api/game/${id}`)).state); this.settingUp = false; } catch (e) {
        if (e.status === 404) store.set('take5.game', null); else this.error = e.message;
      }
    }
    render();
  },
  accept(state) {
    this.state = state;
    this.rows = state.rows.map((r) => r.cards.map((c) => c.n));
    this.selected = null;
    this.decision = null;
    this.anim = null;
  },
  async run(job) {
    if (this.busy) return;
    this.busy = true;
    this.error = '';
    render();
    try { await job(); } catch (e) {
      this.error = e.message;
      if (e.status === 404) { this.state = null; this.settingUp = true; store.set('take5.game', null); }
    }
    this.busy = false;
    this.loading = false;
    render();
  },
  start() {
    return this.run(async () => {
      store.set('take5.setup', this.setup);
      this.accept((await api('/api/game', this.setup)).state);
      store.set('take5.game', this.state.id);
      this.settingUp = false;
      say(`New game with ${this.state.players.length} players.`);
    });
  },
  playCard(n) {
    return this.run(async () => this.animate(await api(`/api/game/${this.state.id}/play`, { card: n }), true));
  },
  takeRow(i) {
    return this.run(async () => this.animate(await api(`/api/game/${this.state.id}/row`, { row: i }), false));
  },
  next() {
    return this.run(async () => this.accept((await api(`/api/game/${this.state.id}/next`, {})).state));
  },
  hint() {
    this.loading = true;
    return this.run(async () => { this.decision = (await api(`/api/game/${this.state.id}/hint`, {})).decision; say(this.decision.reasons.join(' ')); });
  },
  async animate({ state, turn }, reveal) {
    const names = this.state.players.map((p) => p.name);
    const pen = this.state.players.map((p) => p.round);
    this.decision = null;
    this.selected = null;
    this.state.hand = state.hand;
    this.anim = { cards: turn.cards, flip: reveal, seat: null, newest: null, hit: null, pen, took: new Set() };
    render();
    if (reveal) await sleep(620 + 40 * turn.cards.length);
    this.anim.flip = false;
    const beat = Math.max(230, Math.min(560, 3000 / turn.cards.length));
    const news = [];
    for (const s of turn.steps) {
      if (s.penalty) this.rows[s.row] = [s.card]; else this.rows[s.row].push(s.card);
      pen[s.seat] += s.penalty;
      if (s.penalty) { this.anim.took.add(s.seat); news.push(`${names[s.seat]} took row ${s.row + 1} for ${pts(s.penalty)}.`); }
      Object.assign(this.anim, { seat: s.seat, newest: s.card, hit: s.penalty ? s.row : null });
      render();
      await sleep(s.penalty ? beat * 1.7 : beat);
    }
    const { cards, took } = this.anim;
    this.accept(state);
    this.last = { cards, took };
    say(`${news.join(' ') || 'Nobody took a row.'} ${this.promptText()[0]}`);
  },
  promptText() {
    const s = this.state;
    if (s.phase === 'row') return [`Your ${s.played[0]} is lower than every row`, 'Choose a row to collect. Your card starts it again.'];
    if (this.busy && !this.loading && s.phase === 'card') return ['The others are choosing', 'Everyone reveals at once.'];
    if (s.phase === 'round') return [`Round ${s.round} is over`, `You took ${pts(s.players[0].round)}. The game ends when someone reaches ${s.limit}.`];
    if (s.phase === 'over') {
      const low = Math.min(...s.players.map((p) => p.score));
      const winners = s.players.filter((p) => p.score === low).map((p) => p.name);
      const place = 1 + s.players.filter((p) => p.score < s.players[0].score).length;
      if (winners[0] === 'You') return [winners.length > 1 ? `You share the win with ${winners.slice(1).join(' and ')}` : 'You win the game', `You finished with ${pts(low)}.`];
      return [`${winners.join(' and ')} ${winners.length > 1 ? 'win' : 'wins'} with ${low}`, `You came ${place} of ${s.players.length} with ${pts(s.players[0].score)}.`];
    }
    return [`Round ${s.round}, turn ${s.turn} of 10`, this.selected ? 'The rows may change before your card lands.' : 'Pick a card. Everyone reveals at once.'];
  },
  view() {
    if (this.settingUp || !this.state) return this.setupView();
    const s = this.state;
    const a = this.anim;
    const choosing = s.phase === 'row' && !a;
    const ended = (s.phase === 'round' || s.phase === 'over') && !a;
    const [title, sub] = a ? ['Cards on the table', 'Lowest goes first.'] : this.promptText();
    const canHint = !a && !ended;
    const best = this.decision?.kind === 'card' ? this.decision.action : null;
    const primary = ended
      ? h('button', { class: 'btn btn--primary', type: 'button', 'data-key': 'go', disabled: this.busy, onclick: () => (s.phase === 'round' ? this.next() : this.quit()) }, s.phase === 'round' ? `Deal round ${s.round + 1}` : 'New game')
      : !choosing && h('button', { class: 'btn btn--primary', type: 'button', 'data-key': 'go', disabled: this.busy || !this.selected, onclick: () => this.playCard(this.selected) }, this.selected ? `Play the ${this.selected}` : 'Play a card');
    const shown = a?.cards ?? (choosing ? s.played : this.last?.cards);
    return h('div', { class: 'game' },
      h('div', {},
        h('h1', { class: 'visually-hidden' }, 'Take 5 table'),
        matView({ rows: this.rows, preview: a ? null : this.selected, newest: a?.newest, hit: a?.hit, choose: choosing && !this.busy ? (i) => this.takeRow(i) : null, best: this.decision?.kind === 'row' ? this.decision.action : null }),
        h('div', { class: 'prompt' }, h('div', {}, h('h2', {}, title), h('p', {}, sub)),
          h('div', { class: 'actions' },
            canHint && h('button', { class: 'btn', type: 'button', 'data-key': 'hint', disabled: this.busy, 'aria-busy': String(this.loading), onclick: () => this.hint() }, 'Ask the solver'),
            primary)),
        errorView(this.error),
        s.hand.length > 0 && handView({ hand: s.hand.map((c) => c.n), selected: this.selected, best, disabled: this.busy || s.phase !== 'card', pick: (n) => { this.selected = this.selected === n ? null : n; render(); }, play: (n) => this.playCard(n) })),
      h('div', { class: 'stack' },
        this.playersView(s, a, shown),
        adviceView({ decision: this.decision, loading: this.loading }),
        !a && s.phase !== 'over' && h('div', {}, h('button', { class: 'btn', type: 'button', 'data-key': 'leave', onclick: () => { this.settingUp = true; render(); } }, 'Leave the table'))));
  },
  playersView(s, a, shown) {
    const took = a ? a.took : (this.last?.took ?? new Set());
    return h('section', { class: 'panel', 'aria-label': 'Players' }, h('table', { class: 'players' },
      h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Player'), h('th', { scope: 'col' }, 'Played'), h('th', { scope: 'col' }, 'Round'), h('th', { scope: 'col' }, 'Total'))),
      h('tbody', {}, s.players.map((p, i) => {
        const round = a ? a.pen[i] : p.round;
        return h('tr', { class: [i === 0 && 'is-you', a?.seat === i && 'is-turn', took.has(i) && 'took'].filter(Boolean).join(' ') || null },
          h('th', { scope: 'row' }, p.name),
          h('td', {}, shown && h('span', { class: `flip${a?.flip ? ' is-flipping' : ''}`, style: { '--i': i } }, h('span', {}, h('i'), card(shown[i])))),
          h('td', {}, String(round)), h('td', {}, String(p.score - p.round + round)));
      }))));
  },
  quit() { this.state = null; this.last = null; this.settingUp = true; store.set('take5.game', null); render(); },
  setupView() {
    const set = this.setup;
    const on = this.state && this.state.phase !== 'over';
    const saved = local ? (store.get('take5.records') ?? []).length : 0;
    return h('div', { class: 'setup' },
      h('form', { class: 'stack', onsubmit: (e) => { e.preventDefault(); this.last = null; this.start(); } },
        h('h1', {}, 'Collect as few points as you can'),
        segment('players', 'Players, including you', COUNTS, set.players, (v) => { set.players = v; }),
        segment('level', 'Opponents', [['easy', 'Easy'], ['medium', 'Medium'], ['hard', 'Hard']], set.level, (v) => { set.level = v; render(); }),
        h('p', { class: 'small quiet' }, LEVELS[set.level]),
        h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: set.record, onchange: (e) => { set.record = e.target.checked; } }),
          h('span', {}, local ? 'Save finished games in this browser' : 'Save finished games on this computer', h('br'), h('span', { class: 'small quiet' }, 'They show how the solver does against people. Nothing is sent anywhere.'))),
        errorView(this.error),
        h('div', { class: 'actions' },
          h('button', { class: 'btn btn--primary', type: 'submit', 'data-key': 'start', disabled: this.busy }, this.busy ? 'Dealing…' : 'Deal the cards'),
          on && h('button', { class: 'btn', type: 'button', onclick: () => { this.settingUp = false; render(); } }, 'Back to your game'),
          saved > 0 && h('button', { class: 'btn', type: 'button', onclick: downloadRecords }, `Download ${saved} saved ${saved === 1 ? 'game' : 'games'}`))),
      h('section', { class: 'panel stack' }, h('h2', {}, 'How it works'),
        h('ol', { class: 'rules' },
          h('li', {}, 'Everyone picks a card in secret, then all are revealed.'),
          h('li', {}, 'Lowest first, each card joins the row whose last card is closest below it.'),
          h('li', {}, 'If yours would be the sixth in a row, you collect the five already there.'),
          h('li', {}, 'If yours is lower than every row, you choose a row to collect.')),
        h('h2', {}, 'What each card costs'),
        h('ul', { class: 'legend' }, [12, 25, 40, 66, 55].map((n) => h('li', {}, card(n)))),
        h('p', { class: 'small' }, 'Fives cost 2, tens 3, doubles like 66 cost 5, and the 55 costs 7. Fewest points wins once anyone reaches 66.')));
  },
};

/* Advisor */

const BLANK = { players: 4, text: { row0: '', row1: '', row2: '', row3: '', hand: '', gone: '' }, turns: [], started: false };
const nums = (text) => (text.match(/\d+/g) ?? []).map(Number);
const advisor = {
  ...structuredClone(BLANK), ...store.get('take5.advisor'),
  active: 'row0', data: null, busy: false, error: '', mine: null, others: [], seq: 0,

  save() { store.set('take5.advisor', { players: this.players, text: this.text, turns: this.turns, started: this.started }); },
  open() { if (this.started && !this.data) this.ask(); render(); },
  body(turns = this.turns) {
    const t = this.text;
    return { players: this.players, rows: [0, 1, 2, 3].map((i) => nums(t[`row${i}`]).sort((a, b) => a - b)), hand: nums(t.hand), gone: nums(t.gone), turns };
  },
  async ask(turns = this.turns) {
    const seq = ++this.seq;
    this.busy = true;
    this.error = '';
    render();
    try {
      const data = await api('/api/advise', this.body(turns));
      if (seq !== this.seq) return;
      this.data = data;
      this.turns = turns;
      this.started = true;
      this.mine = data.decision?.kind === 'card' ? data.decision.action : null;
      this.others = Array(this.players - 1).fill('');
      this.active = 'p0';
      this.save();
      if (data.decision) say(data.decision.reasons.join(' '));
    } catch (e) {
      if (seq !== this.seq) return;
      this.error = e.message;
      if (!this.data) this.started = false;
    }
    this.busy = false;
    render();
  },
  record() {
    const cards = [this.mine, ...this.others.map((t) => nums(t)[0])];
    const gap = cards.findIndex((c) => !c);
    if (gap >= 0) {
      this.error = gap === 0 ? 'Pick the card you played.' : `Enter the card player ${gap + 1} played.`;
      if (gap) this.active = `p${gap - 1}`;
      render();
      if (gap) main.querySelector(`[data-key="p${gap - 1}"]`)?.focus();
      return;
    }
    this.ask([...this.turns, { cards, row: null }]);
  },
  chooseRow(i) { this.ask([...this.turns.slice(0, -1), { ...this.turns.at(-1), row: i }]); },
  undo() { this.ask(this.turns.slice(0, -1)); },
  edit() { this.seq += 1; this.busy = false; this.started = false; this.turns = []; this.data = null; this.error = ''; this.active = 'row0'; this.save(); render(); },
  clear() { this.text = structuredClone(BLANK.text); this.edit(); },

  field(key, label, value, change, props = {}) {
    return h('div', { class: `field${this.active === key ? ' is-active' : ''} ${props.wide ? 'wide' : ''}`.trim() },
      h('label', { for: `f-${key}` }, label),
      h('input', { id: `f-${key}`, 'data-key': key, inputmode: 'numeric', autocomplete: 'off', value, placeholder: props.hint, 'aria-describedby': props.by,
        onfocus: (e) => { if (this.active !== key) { this.active = key; e.target.closest('.stack').querySelectorAll('.field').forEach((f) => f.classList.toggle('is-active', f.contains(e.target))); this.paint(); } },
        oninput: (e) => { change(e.target.value); this.error = ''; main.querySelector('.error')?.remove(); this.paint(); } }));
  },
  // The board is repainted alone while typing, so the text cursor stays put.
  paint() { main.querySelector('.board')?.replaceWith(this.board()); },
  board() {
    const tracking = this.started;
    const held = {};
    if (tracking) {
      this.data.used.forEach((n) => { held[n] = 'on the table'; });
      this.data.hand.forEach((c) => { held[c.n] = 'hand'; });
      this.others.forEach((t, i) => nums(t).forEach((n) => { held[n] = `p${i}`; }));
    } else Object.entries(this.text).forEach(([k, t]) => nums(t).forEach((n) => { held[n] = k; }));
    return h('div', { class: 'board', role: 'group', 'aria-label': 'Card numbers for the highlighted box' },
      Array.from({ length: 104 }, (_, i) => i + 1).map((n) => {
        const mine = held[n] === this.active;
        return h('button', { type: 'button', 'data-key': `n${n}`, 'aria-pressed': String(mine), disabled: (held[n] && !mine) || this.busy, onclick: () => this.press(n, mine) }, String(n));
      }));
  },
  press(n, on) {
    this.error = '';
    if (this.started) {
      const i = Number(this.active.slice(1));
      this.others[i] = on ? '' : String(n);
      if (!on) { const next = this.others.findIndex((t) => !t); if (next >= 0) this.active = `p${next}`; }
    } else {
      const list = nums(this.text[this.active]);
      this.text[this.active] = (on ? list.filter((x) => x !== n) : [...list, n]).sort((a, b) => a - b).join(' ');
      this.save();
    }
    render();
  },
  view() { return this.started && this.data ? this.trackView() : this.started ? h('div', { class: 'panel' }, adviceView({ loading: true })) : this.setupView(); },
  setupView() {
    const text = (k) => [this.text[k], (v) => { this.text[k] = v; this.save(); }];
    return h('div', { class: 'setup' },
      h('form', { class: 'stack', onsubmit: (e) => { e.preventDefault(); this.ask([]); } },
        h('h1', {}, 'What should I play?'),
        h('p', {}, 'Copy your real game here. Start at the first deal and the advisor also learns from what others play.'),
        segment('advplayers', 'Players, including you', COUNTS, this.players, (v) => { this.players = v; this.save(); }),
        h('div', { class: 'fields' },
          [0, 1, 2, 3].map((i) => this.field(`row${i}`, `Row ${i + 1}`, ...text(`row${i}`), { hint: i ? '' : '12 14 15' })),
          this.field('hand', 'Your hand', ...text('hand'), { wide: true }),
          this.field('gone', 'Cards already collected this round', ...text('gone'), { wide: true, by: 'gone-help' })),
        h('p', { id: 'gone-help', class: 'small quiet' }, 'Leave this empty at the start of a round.'),
        errorView(this.error),
        h('div', { class: 'actions' },
          h('button', { class: 'btn btn--primary', type: 'submit', 'data-key': 'ask', disabled: this.busy }, this.busy ? 'Thinking…' : 'Get advice'),
          h('button', { class: 'btn', type: 'button', 'data-key': 'clear', onclick: () => this.clear() }, 'Clear'))),
      h('section', { class: 'stack', 'aria-label': 'Number board' }, h('h2', {}, 'Tap cards into the highlighted box'), this.board()));
  },
  trackView() {
    const d = this.data;
    const rows = d.rows.map((r) => r.cards.map((c) => c.n));
    const pickRow = d.phase === 'row';
    const mineToTake = d.waiting === 0;
    const last = d.last;
    const title = d.phase === 'done' ? 'The round is over'
      : pickRow ? (mineToTake ? `Your ${last[0]} is lower than every row` : `Player ${d.waiting + 1} played ${last[d.waiting]}, lower than every row`)
        : `Turn ${d.turn + 1} since you started`;
    const sub = d.phase === 'done' ? `You collected ${pts(d.penalty[0])} since you started tracking.`
      : pickRow ? (mineToTake ? 'Take the marked row, or choose the one you took.' : 'Which row did they collect?')
        : 'Play the best card, then enter what everyone revealed.';
    return h('div', { class: 'game' },
      h('div', { class: 'stack' },
        h('h1', { class: 'visually-hidden' }, 'Advisor'),
        matView({ rows, preview: d.phase === 'card' ? this.mine : null, choose: pickRow && !this.busy ? (i) => this.chooseRow(i) : null, chooseLabel: mineToTake ? undefined : () => 'They took this', best: d.decision?.kind === 'row' ? d.decision.action : null }),
        h('div', { class: 'prompt' }, h('div', {}, h('h2', {}, title), h('p', {}, sub)),
          h('div', { class: 'actions' },
            this.turns.length > 0 && h('button', { class: 'btn', type: 'button', 'data-key': 'undo', disabled: this.busy, onclick: () => this.undo() }, 'Undo turn'),
            d.phase === 'done' && h('button', { class: 'btn btn--primary', type: 'button', onclick: () => this.clear() }, 'Next round'))),
        errorView(this.error),
        d.phase === 'card' && [
          handView({ hand: d.hand.map((c) => c.n), selected: this.mine, best: d.decision?.action, disabled: this.busy, pick: (n) => { this.mine = n; render(); } }),
          h('form', { class: 'stack', onsubmit: (e) => { e.preventDefault(); this.record(); } },
            h('div', { class: 'seats' }, this.others.map((t, i) => this.field(`p${i}`, `Player ${i + 2}`, t, (v) => { this.others[i] = v; }))),
            h('div', { class: 'actions' }, h('button', { class: 'btn btn--primary', type: 'submit', 'data-key': 'rec', disabled: this.busy }, this.busy ? 'Thinking…' : 'Record this turn')),
            this.board())]),
      h('div', { class: 'stack' },
        d.phase !== 'done' && adviceView({ decision: d.decision, loading: this.busy, idle: h('p', { class: 'small' }, 'Advice returns once their row is chosen.') }),
        h('section', { class: 'panel', 'aria-label': 'Points collected' }, h('table', { class: 'players' },
          h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Player'), h('th', { scope: 'col' }, 'Last card'), h('th', { scope: 'col' }, 'Collected'))),
          h('tbody', {}, d.penalty.map((p, i) => h('tr', { class: i ? null : 'is-you' }, h('th', { scope: 'row' }, i ? `Player ${i + 1}` : 'You'), h('td', {}, last[i] ? String(last[i]) : ''), h('td', {}, String(p))))))),
        h('div', {}, h('button', { class: 'btn', type: 'button', 'data-key': 'edit', onclick: () => this.edit() }, 'Enter a new position'))));
  },
};

/* Routing */

const route = () => (location.hash === '#advisor' ? 'advisor' : 'play');
function render() {
  const at = route();
  document.querySelectorAll('[data-tab]').forEach((t) => (t.dataset.tab === at ? t.setAttribute('aria-current', 'page') : t.removeAttribute('aria-current')));
  show((at === 'advisor' ? advisor : play).view());
}
const open = () => (route() === 'advisor' ? advisor : play).open();
document.querySelector('.skip').addEventListener('click', (e) => { e.preventDefault(); main.focus(); });
addEventListener('hashchange', open);
open();
