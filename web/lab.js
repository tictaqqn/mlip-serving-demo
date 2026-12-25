// 下段の図表。数値は results/ に保存した実測値 (JSON) から読む。
import { $, el, segmented, num, sig } from './ui.js';
import { bars, lines, legend, table } from './charts.js';
import { loadCore } from './core.js';

const PARTS = [['近傍探索と距離', 'var(--s1)', u => u.neighbor + u.geometry], ['フィルタ', 'var(--s2)', u => u.filter], ['ネットワーク', 'var(--s3)', u => u.network], ['力', 'var(--s4)', u => u.force]];

/** 0 から始まる切りのいい目盛り */
function nice(max) {
  const raw = max / 4, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(k => k * p).find(k => k >= raw * 0.999), n = Math.ceil(max / step * 1.02);
  return { hi: n * step, ticks: Array.from({ length: n + 1 }, (_, i) => +(i * step).toPrecision(6)) };
}

export function kernels(d) {
  const at = n => d.sizes.find(s => s.atoms === n);
  const show = n => {
    const rows = at(n).rows, top = rows[0].total;
    bars($('ladder'), rows.map(r => ({ label: r.label, note: r.note, parts: PARTS.map(([name, color, f]) => ({ name, color, value: f(r.us) })), text: `${sig(r.total)} µs`, sub: r === rows[0] ? '' : `${num(top / r.total, top / r.total < 10 ? 1 : 0)}倍` })), { max: top, unit: 'µs/原子', fmt: sig });
    table($('ladder-table'), ['µs/原子', ...PARTS.map(p => p[0]), '合計'], rows.map(r => [r.label, ...PARTS.map(p => num(p[2](r.us), 3)), num(r.total, 2)]), [1, 2, 3, 4, 5]);
  };
  const sizes = d.sizes.filter(s => s.rows[0].id === 'naive').map(s => s.atoms);
  segmented($('ladder-size'), 'ladder-size', sizes.map(n => [n, `${num(n)}原子`]), 500, show);
  legend($('ladder-key'), PARTS.map(p => [p[0], p[1]]));
  $('ladder-src').textContent = `1原子1ステップあたりの時間。${d.cpu}、${d.simd}、1スレッド。各版を交互に何周も測り、速いほうの2割を平均した。同じ重みをJAX (XLA、FP32、1コア) で動かすと、「+ FP32」の段とほぼ同じ速さだった。`;
  show(500);
}

export function browserBench(stage) {
  const b = $('bench-run'), out = $('bench-out');
  b.addEventListener('click', async () => {
    if (!stage.ready) { out.textContent = 'まだC++のコアを読み込めていない。'; return; }
    b.disabled = true;
    const resume = stage.hold();           // 左右の比較と CPU を取り合わないように止めておく
    const r = [];
    for (const [k, name] of [[0, '式をそのまま書いた版'], [2, '融合とSIMD'], [4, '表引き']]) {
      out.textContent = `測っている: ${name}`;
      r.push([name, await stage.bench(k, 5, 700)]);
    }
    out.replaceChildren(...r.map(([n, v]) => el('span', { style: 'display:block' }, `${n} `, el('b', {}, `${sig(v)} µs/原子`))), el('span', { class: 'quiet' }, `500原子の銅、近傍探索は含まない。表引きは最初の版の${num(r[0][1] / r[2][1])}倍の速さ。`));
    resume(); b.disabled = false;
  });
}

export function drift(d) {
  const by = id => d.runs.find(r => r.id === id), C = { f64: 'var(--fixed)', f32: 'var(--s1)', 'f32-coarse': 'var(--s3)', mixed: 'var(--s2)', f16: 'var(--s4)', stale: 'var(--s5)' };
  const end = d.runs[0].series.at(-1)[0], ys = d.runs.flatMap(r => r.series.map(p => p[1])), lo = Math.floor(Math.min(...ys, 0)), hi = Math.ceil(Math.max(...ys, 0));
  const step = hi - lo > 6 ? 2 : hi - lo > 3 ? 1 : 0.5, ticks = [];
  for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(v);
  const order = ['f64', 'f32-coarse', 'f32', 'mixed', 'f16', 'stale'].map(by).filter(Boolean);
  lines($('nve'), order.map(r => ({ name: r.label, color: C[r.id], width: r.id === 'f64' ? 6 : 2, pts: r.series })), {
    height: 320, x: { min: 0, max: end, ticks: [0, 10, 20, 30, 40, 50].filter(t => t <= end), fmt: v => num(v, v % 1 ? 1 : 0), title: '時間 [ps]', unit: 'ps' },
    y: { min: lo, max: hi, ticks, fmt: v => (v > 0 ? '+' : '') + num(v, step < 1 ? 1 : 0), tip: v => `${v > 0 ? '+' : ''}${num(v, 3)}`, title: '全エネルギーのずれ [meV/原子]' } });
  legend($('nve-key'), order.map(r => [r.label, C[r.id]]), true);
  const e = v => { const [m, x] = v.toExponential(1).split('e'); return `${m}×10${[...String(+x)].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c] ?? '⁻').join('')}`; };
  table($('nve-table'), ['版', '最大のずれ [meV/原子]', '力の最大誤差 [eV/Å]'], d.runs.map(r => [r.label, num(r.max_dev, 2), e(r.force_err)]), [1, 2]);
}

export function lanes(d) {
  const L = [...new Set(d.rows.map(r => r.lanes))], col = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
  const series = L.map((l, i) => ({ name: `${l}レーン`, color: col[i], dots: true, pts: d.rows.filter(r => r.lanes === l).map(r => [r.systems, d.atoms_per_system * r.systems / r.us]) }));
  const { hi, ticks } = nice(Math.max(...series.flatMap(s => s.pts.map(p => p[1]))));
  lines($('lanes'), series, { height: 270, x: { log: true, min: 1, max: 128, ticks: [1, 2, 4, 8, 16, 32, 64, 128], fmt: v => String(v), title: '1バッチの系の数 (55原子)', unit: '系' }, y: { min: 0, max: hi, ticks, fmt: v => num(v, 1), tip: v => `${num(v, 2)} M`, title: '百万原子ステップ/秒' } });
  legend($('lanes-key'), series.map(q => [q.name, q.color]), true);
}

/** 大きい系の分割を、CPU の 1 コアを 1 台に見立てて測ったもの */
export function split(d) {
  const sizes = [...new Set(d.scaling.map(r => r.atoms))], most = Math.max(...d.scaling.map(r => r.devices));
  const at = (atoms, devices, halo) => d.scaling.find(r => r.atoms === atoms && r.devices === devices && r.halo === halo), one = n => at(n, 1, 'swap').ms;
  const series = [['受け渡しを省いた場合 (上限の目安)', 'var(--fixed)', 'swap', 'alone_ms'], ['パスごとにもらう', 'var(--s1)', 'swap', 'ms'], ['もらわない', 'var(--s2)', 'thick', 'ms']]
    .map(([name, color, halo, key]) => ({ name, color, dots: true, pts: sizes.map(n => [n, 100 * one(n) / (most * at(n, most, halo)[key])]) }));
  lines($('split-chart'), series, { height: 280, x: { log: true, min: sizes[0], max: sizes.at(-1), right: 34, ticks: sizes, fmt: v => num(v), title: '原子の数', unit: '原子' }, y: { min: 0, max: 100, ticks: [0, 25, 50, 75, 100], fmt: v => `${v}%`, tip: v => `${num(v)}%`, title: `${most}台に分けたときの並列の効率` } });
  const range = (v, digits = 0) => [...new Set([Math.min(...v), Math.max(...v)].map(q => num(q, digits)))].join('〜'), [free, swap] = series.map(q => q.pts.map(p => p[1]));
  $('split-text').textContent = `${most}台に分けると、1台のときの${range(sizes.map(n => one(n) / at(n, most, 'swap').ms), 1)}倍の速さになった。並列の効率は${range(swap)}%。灰色の線は、受け渡しを省いて${most}区画を同時に計算した場合。答えは合わないが、このマシンの${most}コアで出せる上限の目安になる。受け渡しで失うのは、そことの差の${range(free.map((v, k) => v - swap[k]))}ポイント。「もらわない」は、のりしろを厚く持つ分の余分な計算で遅くなる。`;
  legend($('split-key'), series.map(q => [q.name, q.color]), true);
  $('split-src').textContent = `銅の結晶。1コアを1台に見立てた。${d.cpu}、${d.cores}コア。1台で測った時間 ÷ (台数 × 分けて測った時間)。`;
  table($('split-table'), ['構成', '1ステップ [ms]', '速さ', '並列の効率', '写し / 自分の原子', '受け渡し', '待ち'], d.scaling.map(r => [`${num(r.atoms)}原子、${r.devices}台${r.halo === 'thick' ? '、もらわない' : ''}`, sig(r.ms), `${num(one(r.atoms) / r.ms, 2)}倍`, `${num(100 * one(r.atoms) / r.ms / r.devices)}%`, num(r.copies / r.atoms, 2), `${num(100 * r.copy, 1)}%`, `${num(100 * r.wait, 1)}%`]), [1, 2, 3, 4, 5, 6]);
}

export function server(d) {
  const man = v => v / 1e4, top = Math.max(...[...d.percore, ...d.shared].map(r => r.atom_steps_per_s));
  const draw = (id, rows, color) => bars($(id), rows.map(r => {
    const x = r.atom_steps_per_s / rows[0].atom_steps_per_s;
    return { label: r.label, note: r.note, parts: [{ name: '', color, value: man(r.atom_steps_per_s) }], text: `${sig(man(r.atom_steps_per_s))}万`, sub: r === rows[0] ? '' : `${num(x, x < 10 ? 1 : 0)}倍` };
  }), { max: man(top), unit: '万 原子ステップ/秒', fmt: sig });
  draw('srv-core', d.percore, 'var(--work)'); draw('srv-shared', d.shared, 'var(--work)');
  $('srv-src').textContent = `1秒あたりの原子ステップ数。${d.cpu}、${d.cores}コア。推論にはどの構成でも${d.threads}スレッドを使う。クライアントも同じマシンで動いている。${d.rounds}回測った中央値。`;
  table($('srv-table'), ['構成', '原子ステップ/秒', 'ステップ/秒 (1人)', 'p50 [ms]', 'p99 [ms]', '1バッチ平均'],
    [...d.percore.map(r => ['1コアに1件: ', r]), ...d.shared.map(r => ['分担: ', r])].map(([g, r]) => [g + r.label, num(r.atom_steps_per_s), sig(r.steps_per_s_per_client), sig(r.p50_ms), r.p99_ms ? sig(r.p99_ms) : '–', num(r.mean_batch, 1)]), [1, 2, 3, 4, 5]);
  table($('srv-gpu'), ['方式', '実サーバ', 'シミュレータ'], d.gpu.rows.map(r => [r.label, num(r.steps_per_s_per_client, 1), num(r.simulated, 1)]), [1, 2]);
}

export function gpu(stage, files) {
  const run = $('gpu-run'), msg = $('gpu-msg'), adopt = $('gpu-adopt');
  if (!navigator.gpu) { run.disabled = true; msg.textContent = isSecureContext ? 'このブラウザではWebGPUが使えない。Chrome、Edge、Safari 26以降などで開くと測れる。' : 'WebGPUは、httpsかlocalhostで開いたページでしか使えない。'; return; }
  let stop, fit;
  run.addEventListener('click', async () => {
    if (stop) { stop.abort(); msg.textContent = '計測を止めている'; return; }
    stop = new AbortController(); run.textContent = 'やめる'; adopt.hidden = true;
    const resume = stage.hold();
    let dev;
    try {
      const { GpuMlip, measure } = await import('./gpu.js');
      const [wasm, weights] = await files(), core = await loadCore(wasm, weights);
      msg.textContent = 'シェーダを準備している';
      dev = await GpuMlip.create({ core });
      if (stop.signal.aborted) { msg.textContent = '計測をやめた。'; return; }
      const m = await measure(dev, { template: platinum55(), signal: stop.signal, onProgress: p => { if (!stop.signal.aborted) msg.textContent = `測っている (${{ single: '1個ずつ', batched: 'まとめて', resident: 'GPUに常駐' }[p.phase] ?? '準備'}、${Math.round(100 * (p.fraction ?? 0))}%)`; } });
      if (stop.signal.aborted) { msg.textContent = '計測をやめた。'; return; }
      const best = m.batched.reduce((a, b) => b.atom_steps_per_s > a.atom_steps_per_s ? b : a), one = m.atomsPerSystem / m.single.ms_per_system * 1000;
      const name = [dev.info.vendor, dev.info.architecture, dev.info.description].filter(Boolean).join(' ') || 'GPU名は非公開';
      msg.textContent = `${name}。${m.atomsPerSystem}原子の粒子、WebGPU、FP32。${dev.info.fallback ? 'ソフトウェア実装のため、GPUの性能ではない。' : ''}${m.stopped === 'lost' ? '途中でGPUとの接続が切れたので、そこまでの値。' : ''}${m.overflow ? '近傍の数が上限を超えたため、この値は使えない。' : ''}`;
      const f = (v, t) => el('div', {}, el('b', {}, v), el('span', {}, t));
      $('gpu-fig').replaceChildren(f(`${sig(m.single.ms_per_system)} ms`, '1個ずつ頼んだときの1個あたり'), f(`${sig(best.ms / best.systems)} ms`, `${best.systems}個まとめたときの1個あたり`), f(`${num(best.atom_steps_per_s / one, best.atom_steps_per_s / one < 10 ? 1 : 0)}倍`, 'まとめた効果'),
        ...(m.resident ? [f(`${num(m.resident.atom_steps_per_s / one)}倍`, 'MDごとGPUに常駐させた効果')] : []));
      const pts = m.batched.map(b => [b.systems, b.atom_steps_per_s / 1e6]), { hi, ticks } = nice(Math.max(...pts.map(p => p[1]), one / 1e6)), mx = Math.max(2, m.batched.at(-1).systems);
      lines($('gpu-chart'), [{ name: 'まとめて', color: 'var(--work)', dots: true, pts, label: 'まとめて' }, { name: '1個ずつ', color: 'var(--fixed)', pts: [[1, one / 1e6], [mx, one / 1e6]], label: '1個ずつ' }], {
        height: 280, x: { log: true, min: 1, max: mx, right: 78, ticks: m.batched.map(b => b.systems), fmt: v => String(v), title: '1バッチの粒子の数', unit: '個' }, y: { min: 0, max: hi, ticks, fmt: v => v ? String(+v.toPrecision(3)) : '0', title: '百万原子ステップ/秒' } });
      fit = m.overflow ? null : m.fit; adopt.hidden = !(fit?.ns_per_edge > 0);
    } catch (e) {
      msg.textContent = stop.signal.aborted ? '計測をやめた。' : `測れなかった: ${e.message ?? e}`;
    } finally {
      dev?.destroy(); stop = null; run.textContent = 'もう一度測る'; resume();
    }
  });
  adopt.addEventListener('click', () => { stage.adopt(fit); $('conds').open = true; $('stage').scrollIntoView({ behavior: 'smooth' }); });
}

/** 32 スレッドが読む 128 バイトの行を並べる。1 行 = 4 バイト x 32 */
export function cacheLines() {
  const strip = lit => el('div', { class: 'strip' }, ...Array.from({ length: 32 }, (_, k) => el('i', { class: lit(k) ? 'on' : '' })));
  // 1 スレッドが 1 原子: 1 つの命令で、32 スレッドが別々の行から 16 バイトずつ読む (置き場所は見た目のための適当な並び)
  const apart = Array.from({ length: 32 }, (_, t) => strip(k => k >> 2 === (t * 5 + (t >> 2)) % 8));
  const whole = [['辺 (全員で同じ16バイト)', k => k < 4], ...Array.from({ length: 4 }, (_, k) => [`表の係数 ${k + 1}/4`, () => true]), ['送信側の特徴', () => true]];
  $('lines').replaceChildren(
    el('div', {}, el('p', {}, el('b', {}, '1スレッドに1原子: 29〜35本'), el('small', {}, '下は1つの命令で触る行の例。最大32本に触り、1本から使うのは1/8。近傍1つにつき、こういう読み出しが41回いる。本数は、300 Kで動いている500原子の銅で数えた')), el('div', { class: 'strips tight' }, ...apart)),
    el('div', {}, el('p', {}, el('b', {}, '1ワープに1原子: 6本'), el('small', {}, '読み出しは3回。触る行はこれで全部。近傍4つぶんの読み出しをまとめて出し、届くまでの待ち時間を重ねている')), el('div', { class: 'strips' }, ...whole.flatMap(([name, lit]) => [strip(lit), el('span', {}, name)]))));
}

/** make bench-cuda の結果。まだなければ、web/data/cuda.json の gpu は null のまま */
export function cuda(d) {
  cacheLines();
  if (!d.gpu || d.emulated) return;
  const span = ms => ms < 0.1 ? `${sig(ms * 1e3)} µs` : `${sig(ms)} ms`;
  const f = (v, t) => el('div', {}, el('b', {}, v), el('span', {}, t)), speed = r => r.atoms / r.ms / 1e3, one = d.batched[0], best = d.batched.reduce((a, b) => speed(b) > speed(a) ? b : a);
  const cpu = best.ms * 1e3 / best.atoms;
  $('cuda-msg').textContent = `${d.gpu}。${d.atoms_per_system}原子の粒子、FP32。座標の詰め替えと転送も含む時間。1バッチの固定費は${span(d.fit.alpha_ms)}、近傍1つあたり${sig(d.fit.ns_per_edge)} ns。`;
  $('cuda-fig').replaceChildren(f(span(one.ms), '1個ずつ頼んだときの1個あたり'), f(span(best.ms / best.systems), `${num(best.systems)}個まとめたときの1個あたり`), f(`${num(speed(best) / speed(one))}倍`, 'まとめた効果'), f(`${num(d.cpu_us_per_atom / cpu)}倍`, `CPU版1スレッド (${d.cpu}) との比`));
  const pts = d.batched.map(b => [b.systems, speed(b)]), { hi, ticks } = nice(Math.max(...pts.map(p => p[1])));
  lines($('cuda-chart'), [{ name: 'まとめて', color: 'var(--work)', dots: true, pts }], { height: 280, x: { log: true, min: 1, max: d.batched.at(-1).systems, ticks: d.batched.map(b => b.systems), fmt: v => String(v), title: '1バッチの粒子の数', unit: '個' }, y: { min: 0, max: hi, ticks, fmt: v => v ? String(+v.toPrecision(3)) : '0', title: '百万原子ステップ/秒' } });
}

/** 55 原子の二十面体 (C++ 側の icosahedron(2, a) と同じ形) */
function platinum55() {
  const phi = (1 + 5 ** .5) / 2, r = Math.hypot(1, phi), v = [], d = 3.92 / 2 ** .5, pos = [0, 0, 0];
  for (const p of [-1, 1]) for (const q of [-1, 1]) v.push([0, p / r, q * phi / r], [p / r, q * phi / r, 0], [q * phi / r, 0, p / r]);
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]), edge = Math.min(...v.slice(1).map(q => dist(v[0], q)));
  for (const q of v) pos.push(...q.map(c => c * d));                                         // 1 殻目の 12 原子
  for (const q of v) pos.push(...q.map(c => c * 2 * d));                                     // 2 殻目の頂点
  v.forEach((a, i) => v.forEach((b, j) => { if (j > i && Math.abs(dist(a, b) - edge) < 1e-6) pos.push(...a.map((c, k) => (c + b[k]) * d)); }));   // 2 殻目の辺の中点
  return { pos: Float32Array.from(pos), z: new Uint8Array(pos.length / 3).fill(4), box: [0, 0, 0], periodic: [0, 0, 0] };
}
