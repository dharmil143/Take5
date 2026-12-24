// The Take 5 engine for the browser: a port of the Python packages in take5/.
// Python is the reference. tests/test_port.py checks that both make the same
// decisions with the same numbers, so change them together.
import { WEIGHTS } from './weights.js';

const DECK = 104, ROWS = 4, CAP = 5, HAND = 10;
export const bulls = (c) => (c === 55 ? 7 : c % 11 === 0 ? 5 : c % 10 === 0 ? 3 : c % 5 === 0 ? 2 : 1);
const BULLS = Int32Array.from({ length: DECK + 1 }, (_, c) => (c ? bulls(c) : 0));
const MEAN_BULLS = BULLS.reduce((a, b) => a + b, 0) / DECK;

/* Random numbers: splitmix64 on two 32-bit halves, matching game/rng.py */

const M64 = (1n << 64n) - 1n;
export function deriveSeed(...keys) {
  let x = 0x243F6A8885A308D3n;
  for (const k of keys) {
    x = ((x ^ (BigInt(k) & M64)) * 0xBF58476D1CE4E5B9n) & M64;
    x ^= x >> 31n;
    x = (x * 0x94D049BB133111EBn) & M64;
    x ^= x >> 29n;
  }
  return x;
}

class Rng {
  constructor(seed = 0n) { this.hi = 0; this.lo = 0; this.outHi = 0; this.outLo = 0; this.set(seed); }
  set(seed) { this.hi = Number(seed >> 32n); this.lo = Number(seed & 0xFFFFFFFFn); }
  // out = (hi, lo) * (bh, bl) mod 2^64
  mul(hi, lo, bh, bl) {
    const a0 = lo & 0xFFFF, a1 = lo >>> 16, b0 = bl & 0xFFFF, b1 = bl >>> 16;
    const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const mid = (p00 >>> 16) + (p01 & 0xFFFF) + (p10 & 0xFFFF);
    this.outLo = ((mid << 16) | (p00 & 0xFFFF)) >>> 0;
    const carry = a1 * b1 + (p01 >>> 16) + (p10 >>> 16) + (mid >>> 16);
    this.outHi = (carry + Math.imul(hi, bl) + Math.imul(lo, bh)) >>> 0;
  }
  next() {
    const low = this.lo + 0x7F4A7C15;
    this.lo = low >>> 0;
    this.hi = (this.hi + 0x9E3779B9 + (low > 0xFFFFFFFF ? 1 : 0)) >>> 0;
    let h = this.hi, l = this.lo;
    this.mul(h ^ (h >>> 30), (l ^ ((l >>> 30) | (h << 2))) >>> 0, 0xBF58476D, 0x1CE4E5B9);
    h = this.outHi; l = this.outLo;
    this.mul(h ^ (h >>> 27), (l ^ ((l >>> 27) | (h << 5))) >>> 0, 0x94D049BB, 0x133111EB);
    h = this.outHi; l = this.outLo;
    this.outHi = (h ^ (h >>> 31)) >>> 0;
    this.outLo = (l ^ ((l >>> 31) | (h << 1))) >>> 0;
  }
  below(n) { this.next(); return Math.floor((this.outHi * n) / 4294967296); }
  unit() { this.next(); return (this.outHi * 2097152 + (this.outLo >>> 11)) / 9007199254740992; }
}

/* Rules. A table is 12 integers: end card, length and points for each row. */

function targetRow(t, card) {
  let best = -1, end = 0;
  for (let j = 0; j < ROWS; j += 1) { const e = t[j * 3]; if (e > end && e < card) { best = j; end = e; } }
  return best;
}
function cheapestRow(t) {
  let b = 0;
  for (let j = 1; j < ROWS; j += 1) if (t[j * 3 + 2] < t[b * 3 + 2] || (t[j * 3 + 2] === t[b * 3 + 2] && t[j * 3] > t[b * 3])) b = j;
  return b;
}
function place(t, card, choice) {
  let j = targetRow(t, card);
  if (j >= 0 && t[j * 3 + 1] < CAP) { t[j * 3] = card; t[j * 3 + 1] += 1; t[j * 3 + 2] += BULLS[card]; return 0; }
  if (j < 0) j = choice >= 0 ? choice : cheapestRow(t);
  const cost = t[j * 3 + 2];
  t[j * 3] = card; t[j * 3 + 1] = 1; t[j * 3 + 2] = BULLS[card];
  return cost;
}
const toTable = (rows) => Int32Array.from(rows.flatMap((r) => [r.at(-1), r.length, r.reduce((a, c) => a + BULLS[c], 0)]));

/* Policies: opponents/policies.py, without the ones only tournaments use */

export const RANDOM = 0, GREEDY = 3, CAREFUL = 4, STRATEGIC = 6;

function publicCounts(seen, out) {
  out[0] = 0;
  for (let c = 1; c <= DECK; c += 1) out[c] = out[c - 1] + (seen[c] ? 0 : 1);
  return out;
}
function power(x, k) {
  let r = 1;
  for (; k > 0; k >>= 1) { if (k & 1) r *= x; x *= x; }
  return r;
}
function pmf(m, k, p) {
  if (k < 0 || k > m) return 0;
  let coef = 1;
  for (let i = 0; i < k; i += 1) coef *= (m - i) / (i + 1);
  return coef * power(p, k) * power(1 - p, m - k);
}

/** Index of the card a policy plays from hand[at .. at + n). */
export function select(policy, t, hand, at, n, pub, opponents, rng) {
  if (n === 1) return 0;
  if (policy === RANDOM) return rng.below(n);
  let best = 0, bestCost = 1e18, bestGap = 0;
  const cheap = t[cheapestRow(t) * 3 + 2], unseen = Math.max(1, pub[DECK] - n), w = n * 16;
  for (let i = 0; i < n; i += 1) {
    const c = hand[at + i], j = targetRow(t, c);
    const low = j >= 0 ? t[j * 3] : 0, len = j >= 0 ? t[j * 3 + 1] : 0, pen = j >= 0 ? t[j * 3 + 2] : 0;
    const dist = j >= 0 ? c - low : DECK + c;
    let cost;
    if (policy === GREEDY) cost = j < 0 ? cheap : len === CAP ? pen : 0;
    else {
      let gap = pub[c - 1] - pub[low], below = 0;
      for (let k = 0; k < n; k += 1) { const x = hand[at + k]; if (x < c) { below += 1; if (x > low) gap -= 1; } }
      const p = Math.min(1, Math.max(0, gap / unseen)), room = CAP - len;
      const risk = j < 0 ? pmf(opponents, 0, p) * cheap : pmf(opponents, room, p) * (pen + room * MEAN_BULLS);
      if (policy === CAREFUL) cost = risk;
      else {
        const x = c / DECK, crowd = opponents / 9, rivals = (opponents * gap) / unseen;
        cost = WEIGHTS[w] * risk + WEIGHTS[w + 1] * x + WEIGHTS[w + 2] * (x * x) + WEIGHTS[w + 3] * (x * crowd)
          + WEIGHTS[w + 4] * (x * x * crowd) + WEIGHTS[w + 5] * (below / (n - 1)) + WEIGHTS[w + 6] * BULLS[c];
        if (j < 0) cost = cost + WEIGHTS[w + 7] + WEIGHTS[w + 8] * cheap + WEIGHTS[w + 9] * Math.min(rivals, 3);
        else {
          const r6 = Math.min(rivals, 6);
          cost = cost + WEIGHTS[w + 10] * room + WEIGHTS[w + 11] * (room === 0 ? 1 : 0) + WEIGHTS[w + 12] * r6
            + WEIGHTS[w + 13] * (r6 * room) + WEIGHTS[w + 14] * pen + WEIGHTS[w + 15] * (room === 0 ? pen : 0);
        }
      }
    }
    if (cost < bestCost - 1e-12 || (cost < bestCost + 1e-12 && dist < bestGap)) { best = i; bestCost = cost; bestGap = dist; }
  }
  return best;
}

/* The rollout solver: belief/sampler.py and solver/rollout.py */

const MIX_IDS = [RANDOM, GREEDY, CAREFUL, STRATEGIC], MIX_CUM = [0.1, 0.1 + 0.2, 0.1 + 0.2 + 0.2, 1];
const GUESSES = 16, SLIP = 0.3, STAGES = 5, Z = 3;
const STEP_HI = 0xD1342543, STEP_LO = 0xDE82EF95;

class Worlds {
  constructor(obs, seed) {
    const { players, hand } = obs;
    this.players = players;
    this.hand = hand;
    this.table = toTable(obs.rows);
    this.seen = new Uint8Array(DECK + 1);
    for (const c of obs.seen) this.seen[c] = 1;
    this.pub = publicCounts(this.seen, new Int32Array(DECK + 1));
    this.pool = [];
    for (let c = 1; c <= DECK; c += 1) if (!this.seen[c] && !hand.includes(c)) this.pool.push(c);
    this.seedHi = Number(seed >> 32n); this.seedLo = Number(seed & 0xFFFFFFFFn);
    this.rng = new Rng();
    this.width = Math.max(hand.length, 1);
    this.hands = new Int32Array(players * this.width);
    this.work = new Int32Array(players * this.width);
    this.types = new Int32Array(players);
    this.cards = new Int32Array(players);
    this.order = new Int32Array(players);
    this.t = new Int32Array(12); this.sn = new Uint8Array(DECK + 1); this.pb = new Int32Array(DECK + 1);
    this.trial = new Int32Array(HAND + 1); this.p = new Int32Array(DECK);
    const past = obs.pastRows.length;
    this.pastTables = obs.pastRows.map(toTable);
    this.plays = obs.history.slice(0, past).map((turn) => [0, ...turn.slice(1)]); // seat 0 is always us
    this.pastPubs = [];
    const was = this.seen.slice();
    for (let k = past - 1; k >= 0; k -= 1) {
      for (const c of obs.history[k]) was[c] = 0;
      this.pastPubs[k] = publicCounts(was, new Int32Array(DECK + 1));
    }
  }

  begin(w) {
    const { rng } = this;
    rng.mul(0, w, STEP_HI, STEP_LO);
    const low = rng.outLo + this.seedLo;
    rng.hi = (rng.outHi + this.seedHi + (low > 0xFFFFFFFF ? 1 : 0)) >>> 0; rng.lo = low >>> 0;
    rng.next();
    rng.hi = rng.outHi; rng.lo = rng.outLo;
    this.sample();
  }
  type() {
    const u = this.rng.unit();
    let k = 0;
    while (k < MIX_IDS.length - 1 && u >= MIX_CUM[k]) k += 1;
    return MIX_IDS[k];
  }
  draw(start, n) {
    const { p, rng } = this, size = this.pool.length;
    for (let i = start; i < start + n; i += 1) { const r = i + rng.below(size - i), x = p[i]; p[i] = p[r]; p[r] = x; }
  }
  likelihood(policy, start, n, seat) {
    const { trial, p, plays } = this, turns = plays.length;
    for (let i = 0; i < n; i += 1) trial[i] = p[start + i];
    let like = 1;
    for (let back = 0; back < turns; back += 1) {
      const k = turns - 1 - back, size = n + back + 1;
      trial[size - 1] = plays[k][seat];
      if (policy === RANDOM) like /= size;
      else {
        const hit = select(policy, this.pastTables[k], trial, 0, size, this.pastPubs[k], this.players - 1, this.rng) === size - 1;
        like *= (hit ? 1 - SLIP : 0) + SLIP / size;
      }
    }
    return like;
  }
  sample() {
    const { p, hands, types, rng, width, players, order } = this, n = this.hand.length, opp = players - 1;
    for (let i = 0; i < this.pool.length; i += 1) p[i] = this.pool[i];
    if (!this.plays.length) {
      for (let s = 1; s <= opp; s += 1) { const at = (s - 1) * n; this.draw(at, n); for (let i = 0; i < n; i += 1) hands[s * width + i] = p[at + i]; }
      for (let s = 1; s <= opp; s += 1) types[s] = this.type();
      return;
    }
    for (let i = 0; i < opp; i += 1) order[i] = i + 1;
    for (let i = opp - 1; i > 0; i -= 1) { const r = rng.below(i + 1), x = order[i]; order[i] = order[r]; order[r] = x; }
    for (let q = 0, start = 0; q < opp; q += 1, start += n) {
      const s = order[q], at = s * width;
      let sum = 0;
      for (let g = 0; g < GUESSES; g += 1) {
        const kind = this.type();
        this.draw(start, n);
        const w = this.likelihood(kind, start, n, s);
        sum += w;
        if (rng.unit() * sum < w) { types[s] = kind; for (let i = 0; i < n; i += 1) hands[at + i] = p[start + i]; }
      }
      for (let i = 0; i < n; i += 1) {
        let k = start + i;
        while (p[k] !== hands[at + i]) k += 1;
        const x = p[start + i]; p[start + i] = p[k]; p[k] = x;
      }
    }
  }
  resolve(cards, count, mine, row) {
    const o = this.order;
    for (let i = 0; i < count; i += 1) { let k = i; const c = cards[i]; while (k > 0 && o[k - 1] > c) { o[k] = o[k - 1]; k -= 1; } o[k] = c; }
    let cost = 0;
    for (let i = 0; i < count; i += 1) { const got = place(this.t, o[i], o[i] === mine ? row : -1); if (o[i] === mine) cost = got; }
    return cost;
  }
  playout(n) {
    const { work, width, types, cards, sn, pb, players, rng, t } = this;
    let sum = 0;
    for (; n > 0; n -= 1) {
      publicCounts(sn, pb);
      for (let s = 0; s < players; s += 1) {
        const at = s * width, i = select(s ? types[s] : STRATEGIC, t, work, at, n, pb, players - 1, rng);
        cards[s] = work[at + i]; work[at + i] = work[at + n - 1];
      }
      for (let s = 0; s < players; s += 1) sn[cards[s]] = 1;
      sum += this.resolve(cards, players, cards[0], -1);
    }
    return sum;
  }

  evalCards(first, worlds, active) {
    const { hand, hands, work, cards, sn, players, width, rng } = this, n = hand.length;
    const out = new Float64Array(worlds * active.length * 2);
    const theirs = new Int32Array(players);
    for (let w = 0, z = 0; w < worlds; w += 1) {
      this.begin(first + w);
      for (let s = 1; s < players; s += 1) {
        const at = s * width, i = select(this.types[s], this.table, hands, at, n, this.pub, players - 1, rng);
        theirs[s] = hands[at + i]; hands[at + i] = hands[at + n - 1];
      }
      rng.next();
      const hi = rng.outHi, lo = rng.outLo;
      for (const a of active) {
        work.set(hands);
        for (let i = 0; i < n; i += 1) work[i] = hand[i];
        work[a] = hand[n - 1];
        cards.set(theirs); cards[0] = hand[a];
        this.t.set(this.table); sn.set(this.seen);
        for (let s = 0; s < players; s += 1) sn[cards[s]] = 1;
        rng.hi = hi; rng.lo = lo;
        out[z++] = this.resolve(cards, players, cards[0], -1);
        out[z++] = this.playout(n - 1);
      }
    }
    return out;
  }
  evalRows(card, pending, first, worlds, active) {
    const { hand, hands, work, sn, rng } = this, n = hand.length;
    const out = new Float64Array(worlds * active.length * 2);
    for (let w = 0, z = 0; w < worlds; w += 1) {
      this.begin(first + w);
      rng.next();
      const hi = rng.outHi, lo = rng.outLo;
      for (const a of active) {
        work.set(hands);
        for (let i = 0; i < n; i += 1) work[i] = hand[i];
        this.t.set(this.table); sn.set(this.seen);
        rng.hi = hi; rng.lo = lo;
        out[z++] = place(this.t, card, a);
        this.resolve(pending, pending.length, -1, -1);
        out[z++] = this.playout(n);
      }
    }
    return out;
  }
}

function search(kind, actions, rollouts, run) {
  const tally = actions.map(() => ({ n: 0, now: 0, later: 0, takes: 0, cost: [] }));
  const mean = (i) => (tally[i].now + tally[i].later) / tally[i].n;
  const leader = (list) => list.reduce((b, i) => (mean(i) < mean(b) ? i : b));
  const gap = (i, best) => {
    if (i === best) return [0, 0];
    const x = tally[i].cost, y = tally[best].cost, n = x.length;
    let m = 0, v = 0;
    for (let k = 0; k < n; k += 1) m += x[k] - y[k];
    m /= n;
    for (let k = 0; k < n; k += 1) v += (x[k] - y[k] - m) ** 2;
    return [m, n > 1 ? Math.sqrt(v / (n - 1)) / Math.sqrt(n) : Infinity];
  };
  let active = actions.map((_, i) => i), first = 0;
  for (let stage = 0; stage < STAGES; stage += 1) {
    const worlds = Math.max(2, Math.floor(Math.floor(rollouts / STAGES) / active.length));
    const out = run(first, worlds, active);
    first += worlds;
    for (let w = 0, z = 0; w < worlds; w += 1) for (const i of active) {
      const now = out[z++], later = out[z++], a = tally[i];
      a.n += 1; a.now += now; a.later += later; a.takes += now ? 1 : 0; a.cost.push(now + later);
    }
    const best = leader(active);
    active = active.filter((i) => { const [m, se] = gap(i, best); return m <= Z * se; });
    if (active.length === 1) break;
  }
  const best = leader(active);
  const candidates = actions.map((action, i) => {
    const a = tally[i], [behind, se] = gap(i, best);
    return { action, expected: (a.now + a.later) / a.n, now: a.now / a.n, later: a.later / a.n, risk: a.takes / a.n, behind, error: 1.96 * se, worlds: a.n };
  }).sort((a, b) => (a.action !== actions[best]) - (b.action !== actions[best]) || a.behind - b.behind);
  const d = { kind, action: actions[best], candidates };
  return { ...d, reasons: reasons(d) };
}

export function decideCard(obs, rollouts, roundSeed) {
  const worlds = new Worlds(obs, deriveSeed(roundSeed, obs.hand.length, 0));
  return search('card', obs.hand, rollouts, (f, w, a) => worlds.evalCards(f, w, a));
}
export function decideRow(obs, card, pending, rollouts, roundSeed) {
  const worlds = new Worlds(obs, deriveSeed(roundSeed, obs.hand.length, 1));
  const rest = Int32Array.from(pending).sort();
  return search('row', [0, 1, 2, 3], rollouts, (f, w, a) => worlds.evalRows(card, rest, f, w, a));
}

function reasons({ kind, candidates: [best, alt] }) {
  const label = (a) => (kind === 'row' ? `row ${a + 1}` : `card ${a}`);
  const lines = [`Choose ${label(best.action)}: expected penalty ${best.expected.toFixed(2)} for the rest of the round (${best.now.toFixed(2)} this turn, ${best.later.toFixed(2)} later).`];
  if (kind === 'card') lines.push(`Chance of collecting a row this turn: ${Math.round(best.risk * 100)}%.`);
  if (alt) {
    lines.push(`The closest alternative, ${label(alt.action)}, is ${alt.behind.toFixed(2)} worse.`);
    if (alt.behind < alt.error) lines.push('That margin is within sampling error: treat them as near-equal.');
  }
  return lines;
}

/* Interactive play and tracking: web/session.py */

const LIMIT = 66, ADVICE = 10000;
const LEVELS = { easy: 'greedy', medium: 'strategic', hard: 'rollout-1000' };
const NAMES = ['Pip', 'Juno', 'Moss', 'Wren', 'Otto', 'Fern', 'Bix', 'Lark', 'Odd'];
const cardJson = (n) => ({ n, points: BULLS[n] });
const rowJson = (r) => ({ cards: r.map(cardJson), points: r.reduce((a, c) => a + BULLS[c], 0) });
const sum = (a) => a.reduce((x, y) => x + y, 0);
const ascending = (a) => [...a].sort((x, y) => x - y);

class Table {
  constructor(rows, players, gone = []) {
    this.rows = rows.map((r) => [...r]);
    this.players = players;
    this.seen = [...rows.flat(), ...gone];
    this.history = [];
    this.pastRows = [];
    this.penalty = Array(players).fill(0);
    this.queue = [];
  }
  reveal(cards) {
    this.pastRows.push(this.rows.map((r) => [...r]));
    this.history.push([...cards]);
    this.seen.push(...cards);
    this.queue = cards.map((_, s) => s).sort((a, b) => cards[a] - cards[b]);
  }
  needsRow() {
    if (!this.queue.length) return null;
    const card = this.history.at(-1)[this.queue[0]];
    return this.rows.every((r) => r.at(-1) > card) ? this.queue[0] : null;
  }
  pending() { return this.queue.slice(1).map((s) => this.history.at(-1)[s]); }
  placeNext(choice) {
    const seat = this.queue.shift(), card = this.history.at(-1)[seat];
    let row = targetRow(toTable(this.rows), card);
    const low = row < 0;
    if (low) row = choice;
    const taken = low || this.rows[row].length === CAP ? this.rows[row] : [];
    if (taken.length) this.rows[row] = [card]; else this.rows[row].push(card);
    const penalty = sum(taken.map((c) => BULLS[c]));
    this.penalty[seat] += penalty;
    return { seat, card, row, penalty, taken };
  }
  // Seen from one seat, moved to the front as the solver expects.
  observe(hand, seat = 0) {
    const turn = (cards) => [cards[seat], ...cards.filter((_, s) => s !== seat)];
    return { rows: this.rows, hand: ascending(hand), seen: this.seen, players: this.players, history: this.history.map(turn), pastRows: this.pastRows };
  }
}

const isInt = Number.isInteger;

export class Game {
  static create(players, level, record, seed) {
    if (!isInt(players) || players < 2 || players > 10) throw new Error('Choose between 2 and 10 players.');
    if (!Object.hasOwn(LEVELS, level)) throw new Error('Unknown level.');
    const g = new Game();
    if (seed == null) { const r = crypto.getRandomValues(new Uint32Array(2)); seed = ((BigInt(r[0]) << 32n) | BigInt(r[1])).toString(); }
    Object.assign(g, { id: `g${deriveSeed(seed, 9).toString(36)}`, players, level, record: record === true, seed: String(seed), totals: Array(players).fill(0), round: 0, log: [] });
    g.deal();
    return g;
  }
  static restore(saved) {
    const g = Object.assign(new Game(), structuredClone(saved));
    g.table = Object.assign(Object.create(Table.prototype), g.table);
    return g;
  }
  roundSeed(...keys) { return deriveSeed(deriveSeed(this.seed, 2, this.round), ...keys); }
  deal() {
    const rng = new Rng(this.roundSeed(0)), deck = Array.from({ length: DECK }, (_, i) => i + 1);
    for (let i = DECK - 1; i > 0; i -= 1) { const r = rng.below(i + 1); [deck[i], deck[r]] = [deck[r], deck[i]]; }
    this.hands = Array.from({ length: this.players }, (_, s) => ascending(deck.slice(s * HAND, (s + 1) * HAND)));
    const rows = deck.slice(this.players * HAND, this.players * HAND + ROWS).map((c) => [c]);
    this.table = new Table(rows, this.players);
    this.hinted = false;
    this.log.push({ rows, hands: this.hands.map((x) => [...x]), turns: [] });
  }
  get phase() {
    if (this.table.needsRow() === 0) return 'row';
    if (this.hands[0].length) return 'card';
    return Math.max(...this.scores()) >= LIMIT ? 'over' : 'round';
  }
  scores() { return this.totals.map((t, s) => t + this.table.penalty[s]); }
  botCard(s) {
    const obs = this.table.observe(this.hands[s], s);
    if (this.level === 'hard') return obs.hand.length === 1 ? obs.hand[0] : decideCard(obs, 1000, this.roundSeed(1, s)).action;
    const seen = new Uint8Array(DECK + 1);
    for (const c of obs.seen) seen[c] = 1;
    const kind = this.level === 'easy' ? GREEDY : STRATEGIC;
    return obs.hand[select(kind, toTable(obs.rows), obs.hand, 0, obs.hand.length, publicCounts(seen, new Int32Array(DECK + 1)), this.players - 1, null)];
  }
  botRow(s) {
    if (this.level !== 'hard') return cheapestRow(toTable(this.table.rows));
    return decideRow(this.table.observe(this.hands[s], s), this.table.history.at(-1)[s], this.table.pending(), 1000, this.roundSeed(1, s)).action;
  }
  play(card) {
    if (this.phase !== 'card') throw new Error('It is not time to play a card.');
    if (!this.hands[0].includes(card)) throw new Error('That card is not in your hand.');
    const cards = this.hands.map((_, s) => (s ? this.botCard(s) : card));
    this.hands = this.hands.map((x, s) => x.filter((c) => c !== cards[s]));
    this.table.reveal(cards);
    this.log.at(-1).turns.push({ cards, row: null, hinted: this.hinted });
    this.hinted = false;
    return this.advance(null);
  }
  chooseRow(row) {
    if (this.phase !== 'row') throw new Error('There is no row to choose.');
    if (!isInt(row) || row < 0 || row > 3) throw new Error('Choose one of the four rows.');
    return this.advance(row);
  }
  advance(row) {
    const steps = [];
    while (this.table.queue.length) {
      const seat = this.table.needsRow();
      if (seat === 0 && row === null) break;
      if (seat) row = this.botRow(seat);
      if (seat !== null) this.log.at(-1).turns.at(-1).row = row;
      steps.push(this.table.placeNext(row));
    }
    if (this.phase === 'round' || this.phase === 'over') this.log.at(-1).penalty = [...this.table.penalty];
    return { cards: this.table.history.at(-1), steps };
  }
  nextRound() {
    if (this.phase !== 'round') throw new Error('This round is not finished.');
    this.totals = this.scores();
    this.round += 1;
    this.deal();
  }
  hint() {
    const obs = this.table.observe(this.hands[0]);
    let d;
    if (this.phase === 'card') d = decideCard(obs, ADVICE, this.roundSeed(4));
    else if (this.phase === 'row') d = decideRow(obs, this.table.history.at(-1)[0], this.table.pending(), ADVICE, this.roundSeed(4));
    else throw new Error('There is nothing to decide right now.');
    this.hinted = true;
    return d;
  }
  finished() {
    return this.record && this.phase === 'over' ? { finished: Math.floor(Date.now() / 1000), players: this.players, level: this.level, agent: LEVELS[this.level], engine: 'browser', scores: this.scores(), rounds: this.log } : null;
  }
  state() {
    const scores = this.scores(), { table } = this;
    return {
      id: this.id, phase: this.phase, level: this.level, round: this.round + 1,
      turn: Math.min(table.history.length + (this.phase === 'card' ? 1 : 0), HAND), limit: LIMIT, recording: this.record,
      rows: table.rows.map(rowJson), hand: this.hands[0].map(cardJson),
      played: table.queue.length ? table.history.at(-1) : [], waiting: table.queue,
      players: scores.map((score, s) => ({ name: s ? NAMES[s - 1] : 'You', score, round: table.penalty[s] })),
    };
  }
}

function numbers(value, what) {
  if (!Array.isArray(value) || !value.every(isInt)) throw new Error(`${what} must be a list of card numbers.`);
  for (const c of value) if (c < 1 || c > DECK) throw new Error(`${what}: ${c} is not a card. Cards run from 1 to ${DECK}.`);
  return value;
}

export function advise({ players, rows, hand, gone = [], turns = [] }, rollouts = ADVICE) {
  if (!isInt(players) || players < 2 || players > 10) throw new Error('Choose between 2 and 10 players.');
  if (!Array.isArray(rows) || rows.length !== 4 || !Array.isArray(turns)) throw new Error('Enter all four rows.');
  rows.forEach((r, i) => {
    numbers(r, `Row ${i + 1}`);
    if (r.length < 1 || r.length > 5) throw new Error(`Row ${i + 1} needs between 1 and 5 cards.`);
    if (r.some((c, k) => k && c <= r[k - 1])) throw new Error(`Row ${i + 1} must go from low to high, left to right.`);
  });
  hand = [...numbers(hand, 'Your hand')];
  numbers(gone, 'Collected cards');
  if (hand.length < 1 || hand.length > HAND) throw new Error('Your hand needs between 1 and 10 cards.');
  const every = ascending([...rows.flat(), ...hand, ...gone]);
  const twice = every.find((c, i) => c === every[i - 1]);
  if (twice) throw new Error(`Card ${twice} is entered twice.`);
  if ((players - 1) * hand.length > DECK - every.length) throw new Error('Too many cards are used up for that many players.');

  const table = new Table(rows, players, gone);
  let steps = [], waiting = null;
  turns.forEach((turn, i) => {
    const t = i + 1, cards = numbers(turn?.cards, `Turn ${t}`);
    if (cards.length !== players) throw new Error(`Turn ${t} needs one card from each of the ${players} players.`);
    if (waiting !== null) throw new Error(`Turn ${t - 1} still needs a row.`);
    if (!hand.includes(cards[0])) throw new Error(`Turn ${t}: ${cards[0]} is not in your hand.`);
    hand = hand.filter((c) => c !== cards[0]);
    for (const c of cards.slice(1)) if (table.seen.includes(c) || hand.includes(c) || cards.filter((x) => x === c).length > 1) throw new Error(`Turn ${t}: card ${c} is already accounted for.`);
    table.reveal(cards);
    steps = [];
    while (table.queue.length) {
      const seat = table.needsRow();
      if (seat !== null && ![0, 1, 2, 3].includes(turn.row)) { waiting = seat; break; }
      steps.push(table.placeNext(turn.row));
    }
  });

  const seed = deriveSeed(5, ...every), obs = table.observe(hand);
  let decision = null;
  if (waiting === null && hand.length) decision = decideCard(obs, rollouts, seed);
  else if (waiting === 0) decision = decideRow(obs, table.history.at(-1)[0], table.pending(), rollouts, seed);
  return {
    phase: waiting !== null ? 'row' : hand.length ? 'card' : 'done', waiting, players, rows: table.rows.map(rowJson),
    hand: ascending(hand).map(cardJson), used: ascending(table.seen), penalty: table.penalty, steps,
    turn: turns.length, last: turns.length ? table.history.at(-1) : [], decision,
  };
}
