// 左右の比較画面。同じ利用者、同じ GPU で、バッチの組み方だけを変えて同時に走らせる。
import { $, el, segmented, slider, num, sig, palette, tip } from './ui.js';
import { Wall } from './wall.js';
import { Timeline } from './timeline.js';

const EDGES = 48;   // 結晶中の 1 原子が持つ近傍の数の目安。us/原子 と ns/辺 の換算に使う
const POLICIES = [['fifo', '1件ずつ'], ['count', '件数'], ['cost', '計算量'], ['resident', '常駐']];
const COUNTS = [4, 8, 16, 32];

export const DEFAULTS = {
  mix: 0, sessions: 32, devices: 2, alphaMs: 10, usPerAtom: 30, gapMs: 7, memAtoms: 2500, speed: 1,
  side: [{ policy: 'fifo', count: 8 }, { policy: 'cost', count: 8 }],
};

export const conf = (s, side) => ({
  policy: { fifo: 0, count: 1, cost: 2, resident: 2 }[side.policy], resident: side.policy === 'resident', count: side.count, capMs: 500,
  devices: s.devices, alphaMs: s.alphaMs, nsPerEdge: s.usPerAtom * 1000 / EDGES, memEdges: s.memAtoms * EDGES, gapMs: s.gapMs,
});

/** 直近の記録から速さや待ち時間を出す */
export class Meter {
  constructor() { this.clear(); }
  clear() { this.samples = []; this.lat = []; this.batches = []; this.fresh = false; }   // fresh: いまの設定で測った数字が画面に出ているか
  push(now, stats, lat, batches) {
    this.samples.push([now, stats.requests, stats.atomSteps]);
    while (this.samples.length > 2 && this.samples[1][0] < now - 2000) this.samples.shift();
    for (const v of lat) this.lat.push(v);
    if (this.lat.length > 1500) this.lat.splice(0, this.lat.length - 1500);
    this.batches.push(...batches);
    this.batches = this.batches.filter(b => b.t1 > now - 2000);
    this.now = now; this.stats = stats;
  }
  read(sessions, devices) {
    const a = this.samples[0], b = this.samples.at(-1);
    if (!a || b[0] - a[0] < 250) return null;
    const s = (b[0] - a[0]) / 1000, sorted = [...this.lat].sort((x, y) => x - y), q = p => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
    const from = Math.max(a[0], this.now - 2000), T = (this.now - from) * devices;
    let work = 0, fixed = 0, lost = 0, jobs = 0, n = 0;
    for (const k of this.batches) {
      if (k.dev >= devices) continue;
      const clip = (x, y) => Math.max(0, Math.min(y, this.now) - Math.max(x, from));
      if (k.oom) lost += clip(k.t0, k.t1);
      else { fixed += clip(k.t0, k.t0 + k.overhead); work += clip(k.t0 + k.overhead, k.t1); }
      jobs += k.items.length; n++;
    }
    return { perUser: (b[1] - a[1]) / s / sessions, atoms: (b[2] - a[2]) / s, p50: q(.5), p99: q(.99), work: work / T, fixed: fixed / T, lost: lost / T,
             size: n ? jobs / n : 0, groups: this.stats.groups };
  }
}

export class Panel {
  constructor(root, k, side, onChange, policies = POLICIES) {
    this.k = k; this.side = side; this.root = root;
    root.append($('panel-body').content.cloneNode(true));
    this.wall = new Wall(root.querySelector('.wall')); this.time = new Timeline(root.querySelector('.time')); this.meter = new Meter();
    this.set = segmented(root.querySelector('.policy'), `policy-${k}`, policies, side.policy, v => { side.policy = v; this.sync(); onChange(); });
    segmented(root.querySelector('.count'), `count-${k}`, COUNTS.map(c => [c, `${c}件`]), side.count, v => { side.count = v; onChange(); });
    this.sync();
    const wall = root.querySelector('.wall'), time = root.querySelector('.time');
    if (!this.wall.ok) { wall.hidden = true; wall.after(el('p', { class: 'quiet' }, 'このブラウザではWebGL2が使えないので、粒子を描けない。数字と下の帯は動いている。')); }
    wall.addEventListener('pointermove', e => {
      const r = wall.getBoundingClientRect(), i = this.wall.hit(e.clientX - r.left, e.clientY - r.top), s = this.wall.sessions[i];
      tip(e, s && this.state && [s.name.replace(/ (\d+)$/, ''), `${s.n}原子`, `${num(this.state[2 * i + 1])}ステップ完了`, ['応答待ちなし', 'GPU待ち', '計算中'][this.state[2 * i]]]);
    });
    time.addEventListener('pointermove', e => {
      const r = time.getBoundingClientRect(), b = this.time.hit(e.clientX - r.left, e.clientY - r.top);
      tip(e, b && (b.oom ? ['メモリ不足', `${b.items.length}件 ${num(b.atoms)}原子`, `${num(b.t1 - b.t0, 1)} msが無駄`, '半分に割って再実行']
        : [`${b.items.length}件をまとめた1バッチ`, `${num(b.items.reduce((s, i) => s + i[1], 0))}原子`, `固定費 ${num(b.overhead, 1)} ms`, `計算 ${num(b.t1 - b.t0 - b.overhead, 1)} ms`]));
    });
    for (const c of [wall, time]) c.addEventListener('pointerleave', () => tip());
  }
  sync() {
    this.root.querySelector('.count').hidden = this.side.policy !== 'count'; this.set?.(this.side.policy);
    // 片方だけ件数の行が出ても左右の高さがずれないように、もう片方にも場所を空ける
    const ab = this.root.parentElement;
    ab.classList.toggle('has-count', [...ab.querySelectorAll('.count')].some(c => !c.hidden));
  }
  layout(l) { this.wall.layout(l); this.time.reset(); this.meter.clear(); this.pos = l.pos; this.state = l.state; }
  // 遅い端末では左右の時計が少しずれることがある。速さは、それぞれの時計で測る
  frame(now, f) { this.pos = f.pos; this.state = f.state; this.time.add(f.batches, now); this.meter.push(f.stats.now ?? now, f.stats, f.lat, f.batches); }
  text(sel, v) { const e = this.root.querySelector(sel); if (e.textContent !== v) e.textContent = v; }
  /** 前の設定で測った数字を消す */
  blank() {
    for (const c of ['.big b', '.p50', '.p99', '.atoms', '.size']) this.text(c, '–');
    for (const c of ['.v-work', '.v-fixed', '.v-idle', '.note', '.ratio']) this.text(c, '');
    for (const c of ['work', 'fixed', 'lost', 'idle']) this.root.querySelector(`.split .${c}`).style.flexGrow = 0;
    this.root.querySelector('.lost-label').hidden = true;
  }
  report(sessions, devices) {
    const m = this.meter.read(sessions, devices);
    if (!m) {
      // 設定を変えたあと、新しい数字がなかなか出ないとき (スロー再生など) は、前の数字を引っこめる
      if (performance.now() - (this.since ??= performance.now()) > 700) this.blank();
      return null;
    }
    this.since = null; this.meter.fresh = true;
    this.text('.big b', sig(m.perUser));
    this.text('.p50', `${sig(m.p50)} ms`); this.text('.p99', `${sig(m.p99)} ms`); this.text('.atoms', num(m.atoms / 1000, 1) + '千'); this.text('.size', num(m.size, 1) + '件');
    const idle = Math.max(0, 1 - m.work - m.fixed - m.lost), pct = v => `${Math.round(v * 100)}%`;
    for (const [c, v] of [['work', m.work], ['fixed', m.fixed], ['lost', m.lost], ['idle', idle]]) this.root.querySelector(`.split .${c}`).style.flexGrow = Math.max(0, v);
    this.text('.v-work', pct(m.work)); this.text('.v-fixed', pct(m.fixed)); this.text('.v-idle', pct(idle));
    this.root.querySelector('.lost-label').hidden = m.lost < 0.005; this.text('.v-lost', pct(m.lost));
    this.text('.note', this.side.policy === 'cost' || this.side.policy === 'resident' ? `いま${m.groups}組に分けて回している` : this.side.policy === 'count' ? `${this.side.count}件そろうか2 ms待ったら発射` : '届いた順に1件ずつ');
    return m;
  }
}

export class Stage {
  constructor(state, files) {
    this.s = state; this.epoch = 0; this.now = 0; this.played = 0; this.playing = !matchMedia('(prefers-reduced-motion: reduce)').matches; this.visible = true; this.waiting = {};
    this.worker = new Worker(new URL('./sim-worker.js', import.meta.url), { type: 'module' });
    this.worker.onerror = e => this.fail(e.message || 'Worker を起動できませんでした');
    this.worker.onmessage = ({ data }) => this.on(data);
    files.then(([wasm, weights]) => this.worker.postMessage({ type: 'init', wasm, weights }, [wasm]), e => this.fail(e.message));
    this.panels = [$('panel-a'), $('panel-b')].map((r, k) => new Panel(r, k, state.side[k], () => this.configure(k)));
    this.controls();
    this.colors = palette();
    const recolor = () => { this.colors = palette(); this.panels.forEach(p => { p.time.view = null; }); };
    new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', recolor);
    let width = 0;
    this.resizer = new ResizeObserver(() => { const w = $('ab').clientWidth; if (w !== width) { width = w; this.panels.forEach(p => { p.wall.place(); p.time.view = null; }); } });
    this.resizer.observe($('ab'));
    this.watcher = new IntersectionObserver(es => { for (const e of es) this.visible = e.isIntersecting; }, { rootMargin: '80px' });
    this.watcher.observe($('ab'));
    requestAnimationFrame(t => this.loop(t));
  }

  fail(message) { $('stage-msg').hidden = false; $('stage-msg').textContent = `シミュレータを動かせませんでした: ${message}`; }

  controls() {
    const s = this.s, all = () => { this.configure(0); this.configure(1); };
    segmented($('mix'), 'mix', [[0, '混在'], [1, '小さい系だけ'], [2, '大きい系だけ']], s.mix, v => { s.mix = v; this.reset(); });
    segmented($('devices'), 'devices', [[1, '1台'], [2, '2台'], [4, '4台']], s.devices, v => { s.devices = v; this.lanes(); all(); });
    segmented($('speed'), 'speed', [[1, '実時間'], [0.1, '1/10スロー']], s.speed, v => { s.speed = v; $('pace').textContent = ''; this.panels.forEach(p => { p.time.view = null; }); this.save(); });
    slider('sessions', { value: s.sessions, fmt: v => `${v}人`, onInput: v => { s.sessions = v; clearTimeout(this.rt); this.rt = setTimeout(() => this.reset(), 250); } });
    this.setAlpha = slider('alpha', { map: x => +(0.2 * 200 ** (x / 100)).toPrecision(2), inv: v => 100 * Math.log(v / 0.2) / Math.log(200), fmt: v => `${v} ms`, value: s.alphaMs, onInput: v => { s.alphaMs = v; all(); } });
    this.setCost = slider('cost', { map: x => +(0.1 * 2000 ** (x / 100)).toPrecision(2), inv: v => 100 * Math.log(v / 0.1) / Math.log(2000), fmt: v => `${v} µs`, value: s.usPerAtom, onInput: v => { s.usPerAtom = v; all(); } });
    slider('gap', { value: s.gapMs, fmt: v => `${v} ms`, onInput: v => { s.gapMs = v; all(); } });
    slider('mem', { value: s.memAtoms, fmt: v => `${num(v)}原子`, onInput: v => { s.memAtoms = v; all(); } });
    const play = $('play'), label = () => { play.textContent = this.playing ? '止める' : '動かす'; play.setAttribute('aria-pressed', String(!this.playing)); };
    play.addEventListener('click', () => { this.playing = !this.playing; label(); this.unread(); });
    label(); this.lanes();
  }
  /** 計算が追いつかない端末や設定では、選んだ速さより遅く進む。そのときは実際の速さを出す */
  pace(t) {
    const q = this.paced;
    if (q?.speed !== this.s.speed) { this.paced = { t, speed: this.s.speed }; this.played = 0; return; }
    if (t - q.t < 1500) return;
    const v = this.played / (t - q.t), slow = v < 0.85 * this.s.speed;
    $('pace').textContent = slow ? ` (この端末では${v >= 0.1 ? num(v, 1) : num(v, 2)}倍速)` : '';
    this.paced = { t, speed: this.s.speed }; this.played = 0;
  }
  lanes() { for (const p of this.panels) p.time.canvas.style.height = `${this.s.devices * 34 + 20}px`; }

  /** 手元の GPU で測った値を入れる */
  adopt({ alpha_ms, ns_per_edge }) {
    this.s.alphaMs = Math.max(0.2, Math.min(40, +alpha_ms.toPrecision(2))); this.s.usPerAtom = Math.max(0.1, Math.min(200, +(ns_per_edge * EDGES / 1000).toPrecision(2)));
    this.setAlpha(this.s.alphaMs); this.setCost(this.s.usPerAtom); this.configure(0); this.configure(1);
  }

  /** 計測のあいだ止めておく。返り値を呼ぶと再開する。計測が重なっても、全部終わるまで止まったまま */
  hold() { this.holds = (this.holds ?? 0) + 1; this.unread(); let held = true; return () => { if (held) { held = false; this.holds--; } }; }

  save() { this.onsave?.(this.s); }
  configure(k) { this.worker.postMessage({ type: 'configure', slot: k, conf: conf(this.s, this.s.side[k]) }); this.panels[k].meter.clear(); this.stale(k); this.save(); }
  /** 止まっているあいだは新しい数字が出ないので、すぐ消す。比は、どちらか片方を変えただけでも古くなる */
  stale(k) { if (!this.playing || this.holds) { this.panels[k].blank(); this.panels[1].text('.ratio', ''); } }
  /** 設定を変えた直後に止まると、前の設定の数字が残ったままになるので消す */
  unread() { this.panels.forEach((p, k) => { if (!p.meter.fresh) this.stale(k); }); }
  reset() {
    this.epoch++; this.busy = true; this.now = 0; this.stale(0); this.stale(1);
    this.worker.postMessage({ type: 'reset', epoch: this.epoch, mix: this.s.mix, sessions: this.s.sessions, seed: 1, conf: this.s.side.map(x => conf(this.s, x)) });
    this.save();
  }
  bench(kernel, cells, ms) { const id = Math.random(); return new Promise(ok => { this.waiting[id] = ok; this.worker.postMessage({ type: 'bench', id, kernel, cells, ms }); }); }

  on(m) {
    if (m.type === 'ready') { this.ready = true; this.onready?.(); this.reset(); }
    else if (m.type === 'error') this.fail(m.message);
    else if (m.type === 'bench') { this.waiting[m.id]?.(m.value); delete this.waiting[m.id]; }
    else if (m.epoch !== this.epoch) return;
    else if (m.type === 'layout') { m.panels.forEach((l, k) => this.panels[k].layout(l)); $('stage-msg').hidden = true; this.busy = false; }
    else if (m.type === 'frame') { this.played += m.now - this.now; this.now = m.now; m.frames.forEach((f, k) => this.panels[k].frame(m.now, f)); this.busy = false; }
  }

  loop(t) {
    requestAnimationFrame(u => this.loop(u));
    const dt = Math.min(0.1, (t - (this.prev ?? t)) / 1000);
    if (t - (this.prev ?? t) > 1000) this.paced = null;   // タブが裏にあるあいだは、ここが呼ばれない
    this.prev = t;
    const running = this.playing && !this.holds;
    if (!running || !this.visible || document.hidden) this.paced = null;   // 止まっていた時間を、遅さに数えない
    if (!this.visible || document.hidden) return;
    if (running && this.ready && !this.busy) {
      // Worker の往復に数フレームかかっても仮想時刻が遅れないように、前回の依頼からの経過ぶん進める
      const step = Math.min(120, t - (this.asked ?? t - 16)) * this.s.speed;
      this.asked = t; this.busy = true;
      this.worker.postMessage({ type: 'advance', epoch: this.epoch, until: this.now + step, wallMs: 60 });
    } else if (!running) this.asked = t;
    const live = this.s.speed < 1;
    for (const p of this.panels) {
      if (p.pos) p.wall.draw({ pos: p.pos, state: p.state, dt: running ? dt : 0, colors: this.colors });
      p.time.draw({ now: this.now, devices: this.s.devices, span: 300, live, wall: t, colors: this.colors });
    }
    if (t - (this.told ?? 0) > 400 && running) {
      this.told = t;
      this.pace(t);
      const [a, b] = this.panels.map(p => p.report(this.panels[0].wall.sessions.length || 1, this.s.devices));
      const r = a && b ? b.perUser / a.perUser : NaN;
      this.panels[1].text('.ratio', Number.isFinite(r) ? `${innerWidth > 640 ? '左' : '上'}の${num(r, 1)}倍` : '');
    }
  }
}
