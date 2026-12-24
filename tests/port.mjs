// Answers test cases from tests/test_port.py with the browser engine.
import { readFileSync } from 'node:fs';
import { Game, advise, decideCard, select } from '../take5/web/static/engine.js';

const { selects, advice, bots, games } = JSON.parse(readFileSync(0, 'utf8'));
const attempt = (job) => { try { return job(); } catch (e) { return { error: e.message }; } };
const timed = performance.now();
const out = {
  selects: selects.map((c) => select(c.policy, c.table, c.hand, 0, c.hand.length, c.public, c.opponents, null)),
  advice: advice.map((c) => attempt(() => advise(c.body, c.rollouts))),
  bots: bots.map((c) => decideCard(c.obs, c.rollouts, BigInt(c.seed)).action),
};
out.ms = performance.now() - timed;
out.games = games.map(({ players, level, seed }) => {
  let g = Game.create(players, level, true, seed), k = seed;
  const pick = (n) => { k = (k * 1103515245 + 12345) % 2147483648; return Math.floor((k / 2147483648) * n); };
  while (g.phase !== 'over') {
    if (g.phase === 'card') g.play(g.hands[0][pick(g.hands[0].length)]);
    else if (g.phase === 'row') g.chooseRow(pick(4));
    else g.nextRound();
    g = Game.restore(JSON.parse(JSON.stringify(g))); // what a page reload does
  }
  return g.finished();
});
console.log(JSON.stringify(out));
