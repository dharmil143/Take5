// Runs the engine off the main thread. Answers the same requests as server.py.
import { Game, advise } from './engine.js';

let game = null;

function handle(path, body) {
  if (path === '/api/restore') {
    try { game = Game.restore(body); game.state(); } catch { game = null; }
    return {};
  }
  if (path === '/api/advise') return advise(body);
  if (path === '/api/game') {
    game = Game.create(body.players, body.level, body.record);
    return { state: game.state(), save: game };
  }
  const [, , , id, verb] = path.split('/');
  if (!game || game.id !== id) throw Object.assign(new Error('That game has ended. Start a new one.'), { status: 404 });
  if (verb === 'hint') { const decision = game.hint(); return { decision, save: game }; }
  let turn = null;
  if (verb === 'play') turn = game.play(body.card);
  else if (verb === 'row') turn = game.chooseRow(body.row);
  else if (verb === 'next') game.nextRound();
  return { state: game.state(), turn, save: game, finished: verb ? game.finished() : null };
}

onmessage = ({ data: { id, path, body } }) => {
  try { postMessage({ id, json: JSON.stringify(handle(path, body)) }); } catch (e) { postMessage({ id, error: e.message, status: e.status ?? 400 }); }
};
