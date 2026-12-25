// シミュレータを画面とは別スレッドで回す。画面から「仮想時刻をここまで進めて」と頼まれたら、
// 進めた結果 (座標、バッチの記録、統計) を返す。1 往復ずつなので、遅い端末でも処理が溜まらない。
import { loadCore } from './core.js';

let core, ready;
const loaded = new Promise(ok => { ready = ok; });

function layout(k) {
  const { x } = core, n = x.session_count(k), begin = core.i32(x.session_begin(k), n + 1).slice();
  const names = core.text(x.names(k)).split('\n'), box = core.f32(x.boxes(k), 6 * n);
  return {
    sessions: Array.from({ length: n }, (_, i) => ({ name: names[i], n: begin[i + 1] - begin[i], begin: begin[i], box: [...box.slice(6 * i, 6 * i + 6)] })),
    species: core.u8(x.species(k), begin[n]).slice(),
  };
}

function snapshot(k) {
  const { x } = core, n = x.session_count(k), atoms = core.i32(x.session_begin(k), n + 1)[n];
  const m = x.batch_count(k), rec = core.f64(x.batch_data(k), 10 * m), items = m ? x.item_data(k) : 0;
  const batches = [];
  for (let i = 0; i < m; i++) {
    const [id, dev, t0, t1, overhead, oom, at, ed, first, cnt] = rec.subarray(10 * i, 10 * i + 10);
    const q = core.i32(items + 12 * first, 3 * cnt);
    batches.push({ id, dev, t0, t1, overhead, oom: !!oom, atoms: at, edges: ed, items: Array.from({ length: cnt }, (_, j) => [q[3 * j], q[3 * j + 1], q[3 * j + 2]]) });
  }
  const s = core.f64(x.stats(k), 12);
  return {
    pos: core.f32(x.positions(k), 3 * atoms).slice(), state: core.i32(x.states(k), 2 * n).slice(), batches,
    lat: core.f32(x.latency_data(k), x.latency_count(k)).slice(),
    stats: { now: s[0], atomSteps: s[1], requests: s[2], batches: s[3], ooms: s[4], busy: s[5], overhead: s[6], queued: s[7], alpha: s[8], nsPerEdge: s[9], gap: s[10], groups: s[11] },
  };
}

// ---- 大きい系の分割 (split.js)
const big = {};
function bigFrame() {
  const { x } = core, m = x.big_copy_count(), k = x.big_link_count(), z = core.f64(x.big_zones(), 14 * big.zones), l = core.i32(x.big_links(), 3 * k);
  const upto = q => ({ early: q[0], own: q[1], inner: q[2], all: q[3] });
  return {
    pos: core.f32(x.big_pos(), 3 * big.atoms).slice(), meta: core.u8(x.big_meta(), 2 * big.atoms).slice(),
    copies: core.f32(x.big_copies(), 6 * m).slice(), about: core.u8(x.big_about(), 2 * m).slice(), cuts: x.big_cuts(),
    zones: Array.from({ length: big.zones }, (_, i) => { const q = [...z.subarray(14 * i, 14 * i + 14)]; return { n: upto(q), edges: upto(q.slice(4)), lo: q.slice(8, 11), hi: q.slice(11) }; }),
    links: Array.from({ length: k }, (_, i) => ({ to: l[3 * i], from: l[3 * i + 1], n: l[3 * i + 2] })),
  };
}
function bigSend(epoch, fresh) { const f = bigFrame(); postMessage({ type: 'big', epoch, fresh, frame: f }, [f.pos.buffer, f.meta.buffer, f.copies.buffer, f.about.buffer]); }

const conf = (k, c) => core.x.configure(k, c.policy, c.count, c.capMs, c.resident ? 1 : 0, c.devices, c.alphaMs, c.nsPerEdge, c.memEdges, c.gapMs);

onmessage = async ({ data: m }) => {
  try {
    if (m.type !== 'init') await loaded;   // 読み込みが終わる前に操作されても、順番どおりに後から効かせる
    if (m.type === 'init') {
      core = await loadCore(m.wasm, m.weights);
      ready();
      postMessage({ type: 'ready' });
    } else if (m.type === 'reset') {
      m.conf.forEach((c, k) => { conf(k, c); core.x.reset(k, m.mix, m.sessions, m.seed); });
      postMessage({ type: 'layout', epoch: m.epoch, panels: m.conf.map((_, k) => ({ ...layout(k), ...snapshot(k) })) });
    } else if (m.type === 'configure') {
      conf(m.slot, m.conf);
    } else if (m.type === 'advance') {
      const t = performance.now();
      // 2 枚を同じ仮想時刻まで進める。間に合わなければ両方とも手前で止める
      let until = m.until;
      const frames = [];
      for (let k = 0; k < 2; k++) until = Math.min(until, core.x.advance(k, until, m.wallMs));
      for (let k = 0; k < 2; k++) frames.push(snapshot(k));
      postMessage({ type: 'frame', epoch: m.epoch, now: until, cpu: performance.now() - t, frames }, frames.flatMap(f => [f.pos.buffer, f.state.buffer, f.lat.buffer]));
    } else if (m.type === 'big-set') {
      if (m.scene !== big.scene) big.atoms = core.x.big_reset(m.scene);
      big.scene = m.scene; big.zones = m.zones;
      core.x.big_split(m.zones, m.halo === 'thick' ? 1 : 0, m.cut); core.x.big_step(1);
      bigSend(m.epoch, true);
    } else if (m.type === 'big-step') {
      core.x.big_step(1);
      bigSend(m.epoch, false);
    } else if (m.type === 'big-check') {
      postMessage({ type: 'big-check', epoch: m.epoch, value: core.x.big_check() });
    } else if (m.type === 'bench') {
      postMessage({ type: 'bench', id: m.id, value: core.x.bench(m.kernel, m.cells, m.ms) });
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e?.message ?? e) });
  }
};
