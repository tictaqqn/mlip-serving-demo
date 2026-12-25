// C++ サーバに直接つながっているときの画面。Server-Sent Events で流れてくる座標とバッチの記録を描く。
import { $, segmented, palette } from './ui.js';
import { Panel } from './stage.js';

const SPANS = [5, 10, 20, 40, 100, 300, 1000];   // 帯に表示する長さの候補 [ms]
const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));

export async function connect() {
  if (location.protocol !== 'http:') return null;   // C++ サーバが配るのは http だけ。https の公開ページでは探しに行かない
  const r = await fetch('/api/info').catch(() => null);
  if (!r?.ok || !r.headers.get('content-type')?.includes('json')) return null;
  return new Live(await r.json());
}

class Live {
  constructor(info) {
    this.info = info; this.emulate = info.emulate_gpu ?? { alpha_ms: 10, ns_per_edge: 600 };
    $('live').hidden = false;
    const side = { policy: info.policy, count: info.max_count };
    this.panel = new Panel($('panel-live'), 'live', side, () => this.control({ policy: side.policy, max_count: side.count }), [['fifo', '1件ずつ'], ['count', '件数'], ['cost', '計算量']]);
    this.cpu = info.kernel === 'cuda-f32' ? 'table-f32' : info.kernel;   // CPU に戻すときのカーネル
    segmented($('live-kernel'), 'live-kernel', [['ref-f64', '式のまま'], ['simd-f32', '融合+SIMD'], ['table-f32', '表引き']], this.cpu, v => { this.cpu = v; this.control({ kernel: v }); });
    segmented($('live-neighbor'), 'live-neighbor', [['brute', '総当たり'], ['cells', '毎回作る'], ['skin', '使い回す']], info.neighbor, v => this.control({ neighbor: v }));
    // CUDA つきでビルドしたサーバなら、本物の GPU も選べる。近傍リストも推論も GPU の中で済むので、CPU 用の 2 つの選択肢は隠す
    segmented($('live-device'), 'live-device', [['cpu', 'このCPU'], ['gpu', 'GPUのまね'], ...(info.gpus?.length ? [['cuda', 'CUDA']] : [])], info.kernel === 'cuda-f32' ? 'cuda' : info.emulate_gpu ? 'gpu' : 'cpu',
      v => this.control({ kernel: v === 'cuda' ? 'cuda-f32' : this.cpu, emulate_gpu: v === 'gpu' ? this.emulate : null }));
    this.about();
    this.colors = palette();
    const recolor = () => { this.colors = palette(); this.panel.time.view = null; };
    new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', recolor);
    this.panel.time.canvas.style.height = `${info.devices * 34 + 20}px`;
    let width = 0;
    this.resizer = new ResizeObserver(() => { const w = $('panel-live').clientWidth; if (w !== width) { width = w; this.panel.wall.place(); this.panel.time.view = null; } });
    this.resizer.observe($('panel-live'));
    const es = new EventSource('/events');
    es.addEventListener('layout', e => this.layout(JSON.parse(e.data)));
    es.addEventListener('frame', e => this.frame(JSON.parse(e.data)));
    es.onerror = () => { this.lost = true; this.users = 0; $('live-info').textContent = 'サーバとの接続が切れた。再接続を待っている'; };
    es.onopen = () => { if (this.lost) location.reload(); };   // 別の設定で起動し直されたかもしれないので、最初から読み直す
    requestAnimationFrame(t => this.loop(t));
  }

  about() {
    const i = this.info, shown = this.panel.wall.sessions.length, cuda = i.kernel === 'cuda-f32';
    this.gear = cuda ? 500 : 20;
    for (const id of ['live-kernel', 'live-neighbor']) $(id).parentElement.hidden = cuda;
    $('live-info').textContent = `${i.name}、${cuda ? `${i.gpus[0]}${i.devices > 1 ? `、並行${i.devices}本` : ''}` : `${i.simd}、デバイス${i.devices}台 × ${i.lanes}レーン`}。粒子は${this.gear}ステップで1.6度回る${this.users > shown ? `。利用者${this.users}人のうち${shown}人を描いている` : ''}`;
  }

  async control(body) {
    const r = await fetch('/api/control', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    if (r.ok) this.info = await r.json();
    this.panel.meter.clear(); this.typical = 0;
    this.about();
  }

  layout(l) {
    let begin = 0;
    const sessions = l.sessions.map(s => { const q = { name: s.name, n: s.n, begin, box: [...s.box, ...s.pbc] }; begin += s.n; return q; });
    this.rev = l.rev; this.turn = this.last = null;
    this.panel.layout({ sessions, species: bytes(l.species), pos: null, state: null });
    this.users = sessions.length;
    $('live-empty').hidden = this.users > 0;
    this.about();
  }

  frame(f) {
    if (f.rev !== this.rev) return;
    const b = bytes(f.pos), q = new Int16Array(b.buffer, 0, b.length >> 1), pos = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) pos[i] = q[i] / 64;
    // 実サーバは CPU でも 1 秒に何百ステップ、GPU なら何千ステップも進む。目で追えるように、壁に描く回転だけ遅くする
    const state = Int32Array.from(f.state);
    // 縮尺が変わっても向きが飛ばないように、割った値でなく増えた分を積む
    this.turn ??= new Float64Array(state.length);
    state.forEach((v, i) => { this.turn[i] = i % 2 ? this.turn[i] + (v - (this.last?.[i] ?? v)) / this.gear : v; });
    this.last = state;
    const st = f.stats;
    this.now = f.now;
    // バッチの長さは CPU で数 ms、GPU のまねで数十 ms、本物の GPU では 1 ms を切る。帯に 25 個ほど並ぶ範囲を選ぶ
    if (f.batches.length) {
      const ms = f.batches.reduce((a, b) => a + b.t1 - b.t0, 0) / f.batches.length;
      this.typical = this.typical ? 0.9 * this.typical + 0.1 * ms : ms;
      const want = 25 * this.typical;
      if (!this.span || want > 1.3 * this.span || want < this.span / 5) this.span = SPANS.find(x => x >= want) ?? SPANS.at(-1);
    }
    this.panel.frame(f.now, { pos, state, batches: f.batches.map(x => ({ ...x, oom: !!x.oom })), lat: f.lat, stats: { requests: st.requests, atomSteps: st.atom_steps, groups: st.groups } });
  }

  loop(t) {
    requestAnimationFrame(u => this.loop(u));
    const dt = Math.min(0.1, (t - (this.prev ?? t)) / 1000), p = this.panel;
    this.prev = t;
    if (document.hidden || !p.pos) return;
    p.wall.draw({ pos: p.pos, state: this.turn, dt, colors: this.colors });
    p.time.draw({ now: this.now, devices: this.info.devices, span: this.span ?? 40, live: false, hold: 1.5, wall: t, colors: this.colors });
    if (t - (this.told ?? 0) > 500) { this.told = t; this.users ? p.report(this.users, this.info.devices) : p.blank(); }
  }
}
