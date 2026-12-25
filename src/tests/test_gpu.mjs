// web/gpu.js の検証。ヘッドレスの Chromium を起動し、本物のシェーダをソフトウェア実装の WebGPU (SwiftShader) で走らせる。
//   node src/tests/test_gpu.mjs [重みと参照値のディレクトリ]      省略時は model
//   NATIVE_GPU=1 を付けると SwiftShader を指定せず、手元の Chrome と GPU で走らせる
//  1. JAX (FP64) の参照値と一致するか
//  2. まとめて評価しても 1 系ずつと同じ値か。大きさや周期の違う系を混ぜても C++ のコアと一致するか
//  3. GPU の中だけで回した NVE が、C++ のコアの力で回した速度 Verlet と同じ軌道になるか
//  4. あふれ、短い箱、WebGPU のない環境、検証エラー、デバイスの消失を黙って通さないか
//  5. measure() が決めた形の結果を返すか。辺の数は C++ の NeighborList と同じか。途中で止められるか
// SwiftShader は CPU で動くので、measure() の時間の値は見ない。
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const model = path.resolve(process.argv[2] ?? path.join(root, 'model'));

let pass = 0, fail = 0;
function check(what, got, lim = 0) {
  const ok = got <= lim;  // NaN は失敗になる
  ok ? pass++ : fail++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${what}  ${Number(got).toExponential(2)} (許容 ${lim.toExponential(1)})`);
}
const expect = (what, ok) => {
  ok ? pass++ : fail++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${what}`);
};

// 形式は src/tests/test_core.cpp の load_cases() と同じ
function loadCases(file) {
  const word = fs.readFileSync(file, 'utf8').split(/\s+/)[Symbol.iterator](), next = () => word.next().value, num = () => +next();
  return Array.from({ length: num() }, () => {
    const name = next(), n = num(), periodic = [num(), num(), num()], box = [num(), num(), num()], energy = num();
    const c = { name, periodic, box, energy, z: [], pos: [], force: [] };
    for (let i = 0; i < n; i++) c.z.push(num()), c.pos.push(num(), num(), num()), c.force.push(num(), num(), num());
    return c;
  });
}

// ---------------------------------------------------------------- サーバとブラウザ
const mime = { '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  if (url === '/') return res.writeHead(200, { 'content-type': 'text/html' }).end('<!doctype html><title>test_gpu</title>');
  const [base, rest] = url.startsWith('/model/') ? [model, url.slice(7)] : [root, url.slice(1)];
  const file = path.resolve(base, rest);
  if (!file.startsWith(base + path.sep) || !fs.existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': mime[path.extname(file)] ?? 'application/octet-stream' }).end(fs.readFileSync(file));
});
async function listen() {
  for (let port = 9100 + Math.floor(Math.random() * 700); port < 9900; port++) {
    const ok = await new Promise((done) => server.once('error', () => done(false)).listen(port, '127.0.0.1', () => done(true)));
    if (ok) return port;
  }
  throw new Error('9100 から 9900 に空いているポートがありません');
}

// Playwright はグローバルに入っているものを使う
function playwright() {
  try {
    return createRequire(import.meta.url)('playwright');  // NODE_PATH があればここで見つかる
  } catch {
    return createRequire(path.join(execSync('npm root -g', { encoding: 'utf8' }).trim(), 'x'))('playwright');
  }
}
const swiftshader = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader', '--use-vulkan=swiftshader', '--ignore-gpu-blocklist'];

const port = await listen();
const browser = await playwright().chromium.launch(process.env.NATIVE_GPU ? { channel: 'chrome', args: ['--enable-unsafe-webgpu'] } : { args: swiftshader });
try {
  const page = await browser.newPage();
  const noise = [];  // ブラウザが出した警告とエラー
  page.on('console', (m) => { if (['warning', 'error'].includes(m.type())) noise.push(m.text()); });
  page.on('pageerror', (e) => noise.push(e.message));
  const quiet = (what) => {
    expect(`${what}: ブラウザの警告もエラーもなし`, !noise.length);
    for (const text of noise.splice(0)) console.log(`       ${text.slice(0, 300)}`);
  };
  await page.goto(`http://127.0.0.1:${port}/`);
  await page.exposeFunction('check', check);
  await page.exposeFunction('expect', expect);

  const cases = loadCases(path.join(model, 'reference.txt')).filter((c) => c.box.every((L, d) => !c.periodic[d] || L >= 10));
  // 定数は C++ のソースから読む。web/gpu.js に書き写した値の間違いも見つけるため
  const types = fs.readFileSync(path.join(root, 'src/core/types.hpp'), 'utf8');
  const mass = types.match(/kMass\[kSpecies\] = \{(.*?)\}/)[1].split(',').map(Number), acc = +types.match(/kAcc = ([\d.e-]+)/)[1];

  const info = await page.evaluate(async ({ cases, mass, acc }) => {
    Object.assign(window, await import('/web/gpu.js'), await import('/web/core.js'), { cases, mass, acc });
    const bin = async (url) => (await fetch(url)).arrayBuffer();
    window.core = await loadCore(await bin('/web/core.wasm'), await bin('/model/weights.bin'));
    window.gpu = await GpuMlip.create({ core });
    window.diff = (a, b) => (a.length === b.length ? a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0) : Infinity);
    window.alone = async (s) => {
      const batch = gpu.prepare([s]), r = await gpu.evaluate(batch);
      gpu.release(batch);
      return r;
    };
    window.stray = [];  // だれも受け取らなかった promise の失敗
    addEventListener('unhandledrejection', (e) => { stray.push(String(e.reason?.message ?? e.reason)); });
    // fn のあいだに GPU の呼び出しが何回あったか
    window.count = async (fn) => {
      const n = {}, spots = [[GPUQueue, 'submit'], [GPUComputePassEncoder, 'dispatchWorkgroups'], [GPUBuffer, 'mapAsync']];
      const undo = spots.map(([{ prototype: p }, f]) => {
        const real = p[f];
        n[f] = 0;
        p[f] = function (...a) { n[f]++; return real.apply(this, a); };
        return () => { p[f] = real; };
      });
      try { await fn(); } finally { undo.forEach((u) => u()); }
      return Object.values(n).join(', ');
    };
    let seed = 7;
    window.rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
    window.gauss = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
    // 乱れた FCC の塊。元素はばらばら
    window.fcc = (nx, ny, nz, a, periodic, { keep = Infinity, shift = [0, 0, 0], noise = 0.1 } = {}) => {
      const s = { pos: [], z: [], box: [nx * a, ny * a, nz * a], periodic };
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
        for (const b of [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]) {
          if (s.z.length >= keep) continue;
          s.z.push(Math.floor(rand() * 6));
          s.pos.push(...[i, j, k].map((c, d) => (c + b[d]) * a + shift[d] + noise * gauss()));
        }
      }
      return s;
    };
    return gpu.info;
  }, { cases, mass, acc });
  console.log(`WebGPU: ${info.vendor} ${info.architecture} ${info.description}${info.fallback ? ' (ソフトウェア実装)' : ''}`);

  console.log('\n[1] JAX の自動微分との比較');
  await page.evaluate(async () => {
    let worst = 0;
    for (const c of cases) {
      const r = await alone(c);
      worst = Math.max(worst, Math.abs(r.energy[0] - c.energy) / c.z.length);
      await check(`${c.name} (${c.z.length} 原子) 力の最大差 [eV/A]`, r.overflow ? NaN : diff(r.force, c.force), 2e-4);
    }
    await check('エネルギー/原子の最大差 [eV]', worst, 5e-6);
  });

  console.log('\n[2] 大きさも周期もばらばらのバッチ');
  await page.evaluate(async () => {
    const all = [
      ...cases.map((c) => ({ ...c })), ...cases.map((c) => ({ ...c })),
      { pos: [1, 2, 3], z: [4], box: [0, 0, 0], periodic: [0, 0, 0] },                 // 孤立原子
      { pos: [0, 0, 0, 6, 0, 0], z: [0, 5], box: [0, 0, 0], periodic: [0, 0, 0] },     // カットオフの外の 2 原子
      ...[3, 31, 63, 64, 65, 129].map((keep) => fcc(4, 3, 3, 3.9, [0, 0, 0], { keep })),  // ワークグループ (64) の端数
      fcc(3, 2, 2, 3.9, [1, 0, 0]), fcc(3, 3, 2, 3.7, [1, 1, 0]), fcc(4, 4, 4, 3.8, [1, 1, 1]),
      fcc(3, 3, 3, 3.6, [1, 1, 1], { shift: [40, -57, 9] }),                           // 箱の外にはみ出した座標
    ];
    // GPU に渡る座標は FP32。原点から 57 A 離れると、座標を丸めただけで力が 3e-4 eV/A 変わる (C++ の FP64 で確かめた)。
    // 見たいのは計算の誤差なので、C++ にも丸めた座標を渡す
    for (const s of all) s.pos = Float32Array.from(s.pos);
    for (let i = all.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [all[i], all[j]] = [all[j], all[i]];
    }
    const batch = gpu.prepare(all), r = await gpu.evaluate(batch);
    const part = (k) => r.force.slice(3 * batch.begin[k], 3 * batch.begin[k + 1]);
    let single = r.overflow ? NaN : 0, df = 0, de = 0;
    for (const [k, s] of all.entries()) {
      const a = await alone(s), c = core.evaluate(3, s);
      single = Math.max(single, diff(a.force, part(k)), Math.abs(a.energy[0] - r.energy[k]));
      df = Math.max(df, diff(c.force, part(k)));
      de = Math.max(de, Math.abs(c.energy - r.energy[k]) / s.z.length);
    }
    await check(`${all.length} 系 (${batch.n} 原子) の一括 = 1 系ずつ (1 ビットも違わない)`, single, 0);
    const calls = await count(() => gpu.evaluate(batch));
    await expect(`それでも GPU の呼び出しは 1 系のときと同じ: submit, dispatch, mapAsync = ${calls} 回`, calls === '1, 6, 1');
    await check('C++ のコア (table-f64) との力の最大差 [eV/A]', df, 2e-4);
    await check('C++ のコア (table-f64) とのエネルギー/原子の最大差 [eV]', de, 5e-6);
    // 座標を書き換えて同じバッチを使い回す
    batch.pos.forEach((x, i) => { batch.pos[i] = x + 0.05 * gauss(); });
    const moved = all.map((s, k) => ({ ...s, pos: batch.pos.slice(3 * batch.begin[k], 3 * batch.begin[k + 1]) })), again = await gpu.evaluate(batch);
    await check('座標を動かして再評価しても C++ のコアと一致 [eV/A]', diff(again.force, moved.flatMap((s) => [...core.evaluate(3, s).force])), 2e-4);
    gpu.release(batch);
  });

  console.log('\n[3] NVE (20 歩, 2 fs, 600 K)');
  await page.evaluate(async () => {
    const steps = 20, dt = 2;
    const systems = cases.map((c) => ({ ...c, vel: c.z.flatMap((z) => [0, 0, 0].map(() => Math.sqrt((8.617333e-5 * 600 * acc) / mass[z]) * gauss())) }));
    // 答え合わせの相手: 力だけを C++ のコア (FP64) に頼み、積分は JS の FP64 で回す
    const verlet = (s) => {
      const q = { ...s, pos: [...s.pos] }, v = [...s.vel], c = s.z.map((z) => (0.5 * dt * acc) / mass[z]);
      let r = core.evaluate(3, q);
      const kick = () => r.force.forEach((f, i) => { v[i] += c[Math.floor(i / 3)] * f; });
      for (let k = 0; k < steps; k++) {
        kick();
        v.forEach((x, i) => { q.pos[i] += dt * x; });
        r = core.evaluate(3, q);
        kick();
      }
      return { pos: q.pos, vel: v, energy: r.energy };
    };
    const want = systems.map(verlet), batch = gpu.prepare(systems), got = await gpu.md(batch, { steps, dt });
    await check('座標の最大差 [A]', got.overflow ? NaN : diff(got.pos, want.flatMap((w) => w.pos)), 1e-4);
    await check('速度の最大差 [A/fs]', diff(got.vel, want.flatMap((w) => w.vel)), 1e-6);
    await check('ポテンシャルエネルギー/原子の最大差 [eV]', Math.max(...want.map((w, k) => Math.abs(w.energy - got.energy[k]) / systems[k].z.length)), 5e-6);
    await check('原子は実際に動いている (1/最大変位 [1/A])', 1 / diff(got.pos, systems.flatMap((s) => s.pos)), 20);

    // submit の区切り方を変えても、途中で読み戻して続けても、同じ計算なので 1 ビットも違わないはず
    for (const [what, chunk, runs] of [['1 submit に 3 歩ずつ', 3, [20]], ['7 歩 + 13 歩に分けて呼ぶ', 16, [7, 13]]]) {
      const b = gpu.prepare(systems);
      b.chunk = chunk;
      let r;
      for (const k of runs) r = await gpu.md(b, { steps: k, dt });
      await check(`${what}と同じ軌道`, Math.max(diff(r.pos, got.pos), diff(r.vel, got.vel), diff(r.energy, got.energy)), 0);
      gpu.release(b);
    }
    const r = await gpu.evaluate(batch);
    await check('md() の後の evaluate() は最後の座標を使う [eV]', diff(r.energy, got.energy), 0);
    batch.chunk = 5;
    const calls = (await count(() => gpu.md(batch, { steps, dt }))).split(', ').map(Number);
    await expect(`20 歩を ${calls[0]} 回の submit に割っても、読み戻しは ${calls[2]} 回だけ`, calls[0] > 1 && calls[1] === 20 * 7 + 6 && calls[2] === 1);
    gpu.release(batch);
  });
  quiet('[1] から [3]');

  console.log('\n[4] 黙って通さない');
  await page.evaluate(async () => {
    const fails = async (what, pattern, fn) => {
      let text = '(エラーにならない)';
      try { await fn(); } catch (e) { text = e.message; }
      await expect(`${what}: ${text.slice(0, 90)}`, pattern.test(text));
    };
    // 200 原子を格子定数 2.7 A に押し込むと、中心の原子の近傍は 80 個を超える
    const dense = fcc(4, 4, 4, 2.7, [0, 0, 0], { keep: 200, noise: 0.02 }), ok = cases[1];
    const mixed = gpu.prepare([ok, dense, ok]), r = await gpu.evaluate(mixed), a = await alone(ok);
    await expect('近傍が 80 個を超えたら overflow', r.overflow && !a.overflow);
    await check('あふれた系と同じバッチの、ほかの系の力は変わらない', Math.max(diff(a.force, r.force.slice(0, a.force.length)), diff(a.force, r.force.slice(-a.force.length))), 0);
    gpu.release(mixed);
    // 膨らみながら飛び散る系: 最初はあふれているが、最後の座標ではあふれていない
    const mid = [0, 1, 2].map((d) => dense.pos.reduce((m, x, i) => m + (i % 3 === d ? x : 0), 0) / dense.z.length);
    const burst = gpu.prepare([{ ...dense, vel: dense.pos.map((x, i) => 0.05 * (x - mid[i % 3])) }]);
    const flown = await gpu.md(burst, { steps: 40, dt: 1 }), after = await gpu.evaluate(burst);
    await expect('MD の途中だけのあふれも overflow に残る', flown.overflow && !after.overflow);
    await fails('同じバッチを同時に 2 回', /計算中/, () => Promise.all([gpu.evaluate(burst), gpu.evaluate(burst)]));
    gpu.release(burst);
    await fails('解放したバッチ', /release/, () => gpu.evaluate(burst));

    await fails('短い周期の箱', /カットオフの 2 倍/, () => gpu.prepare([fcc(2, 3, 3, 3.9, [1, 1, 1])]));
    await fails('知らない元素', /元素/, () => gpu.prepare([{ ...ok, z: ok.z.map(() => 6) }]));
    await fails('大きすぎるバッチ', /載りません/, () => gpu.prepare(Array(2000).fill(ok)));
    Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true });
    await expect('WebGPU がなければ gpuAvailable() は false', !gpuAvailable());
    await fails('WebGPU がない', /WebGPU を使えません/, () => GpuMlip.create({ core }));
    delete navigator.gpu;
    await fails('GPU が見つからない', /見つかりません/, async () => {
      navigator.gpu.requestAdapter = async () => null;
      try { await GpuMlip.create({ core }); } finally { delete navigator.gpu.requestAdapter; }
    });
    await fails('シェーダのコンパイルエラー', /WGSL.*INV_H|WGSL.*broken/, () => GpuMlip.create({ blob: { ...core.gpuBlob(), invH: 'broken' }, device: gpu.device }));

    const bad = gpu.prepare([ok]);
    bad.buf.nbr.destroy();
    await fails('壊れたバッファでの submit', /検証エラー/, () => gpu.evaluate(bad));
    gpu.release(bad);
    gpu.device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.STORAGE });
    await fails('よそで起きた GPU のエラーも知らせる', /GPU のエラー/, () => alone(ok));
    await check('エラーの後も計算を続けられる', diff((await alone(ok)).force, a.force), 0);

    const doomed = await GpuMlip.create({ core }), batch = doomed.prepare([ok]);
    const pending = doomed.evaluate(batch);
    doomed.device.destroy();
    await fails('計算中にデバイスを失う', /接続が切れました/, () => pending);
    await fails('失った後の呼び出し', /接続が切れました/, () => doomed.evaluate(batch));
    const closed = await GpuMlip.create({ core });
    closed.destroy();
    await fails('destroy() の後', /destroy/, () => closed.prepare([ok]));
  });
  noise.length = 0;  // ここまでの警告はわざと起こしたもの

  console.log('\n[5] measure()');
  await page.evaluate(async () => {
    // C++ の NeighborList が数えた辺の数は、シミュレータの依頼の記録から取れる (最初の依頼は初期座標のもの)
    const { x } = core, sessions = 24, edges = new Map();
    x.configure(0, 0, 1, 1e9, 0, 1, 1, 100, 1e12, 0);
    x.reset(0, 0, sessions, 3);
    const begin = core.i32(x.session_begin(0), sessions + 1).slice(), pos = core.f32(x.positions(0), 3 * begin[sessions]).slice(), box = core.f32(x.boxes(0), 6 * sessions).slice();
    for (let t = 20; edges.size < sessions && t < 1e5; t += 20) {
      x.advance(0, t, 1e9);
      const m = x.batch_count(0), rec = core.f64(x.batch_data(0), 10 * m).slice(), items = core.i32(x.item_data(0), m ? 3 * (rec[10 * m - 2] + rec[10 * m - 1]) : 0);
      for (let k = 0; k < items.length; k += 3) if (!edges.has(items[k])) edges.set(items[k], items[k + 2]);
    }
    let wrong = 0, total = 0;
    for (let k = 0; k < sessions; k++) {
      const s = { pos: pos.slice(3 * begin[k], 3 * begin[k + 1]), z: Array(begin[k + 1] - begin[k]), box: box.slice(6 * k, 6 * k + 3), periodic: box.slice(6 * k + 3, 6 * k + 6) };
      wrong += Math.abs(countEdges(s, 5.5) - edges.get(k)), total += edges.get(k);
    }
    await check(`${sessions} 系の辺の数が NeighborList と同じ (${total} 本)`, wrong, 0);

    // 箱が 11 A より短いと同じ相手を 2 つの像で数えることがある。結晶では起きないので、でたらめな配置で像の総当たりと比べる
    const L = 10.2, gas = { pos: Array.from({ length: 180 }, () => L * rand()), z: Array(60), box: [L, L, L], periodic: [1, 1, 0] }, im = [-L, 0, L];
    let brute = 0;
    for (let i = 0; i < 60; i++) for (let j = 0; j < 60; j++) for (const a of im) for (const b of im) {
      const [dx, dy, dz] = [a, b, 0].map((o, d) => gas.pos[3 * j + d] + o - gas.pos[3 * i + d]);
      brute += (i !== j || a !== 0 || b !== 0) && dx * dx + dy * dy + dz * dz < 5.5 ** 2;
    }
    await check(`短い箱でも総当たりと同じ (${brute} 本)`, Math.abs(countEdges(gas, 5.5) - brute), 0);

    const line = fitLine([1, 4, 16, 64].map((k) => ({ edges: 1000 * k, ms: 2 + 0.05 * k })));
    await check('直線の当てはめ: 誤差のない点を再現する', Math.max(Math.abs(line.alpha_ms - 2), Math.abs(line.ns_per_edge - 50)), 1e-9);
    const down = fitLine([{ edges: 1, ms: 3 }, { edges: 2, ms: 1 }]), steep = fitLine([{ edges: 1, ms: 1 }, { edges: 2, ms: 4 }]);
    await expect('係数はどちらも負にならない', down.ns_per_edge === 0 && down.alpha_ms > 0 && steep.alpha_ms === 0 && steep.ns_per_edge > 0);

    // バッファの作りっぱなしがないか数える
    let live = 0;
    const make = gpu.device.createBuffer;
    gpu.device.createBuffer = function (d) {
      const b = make.call(this, d), destroy = b.destroy;
      live++;
      b.destroy = function () { live--, destroy.call(this); };
      return b;
    };
    const template = cases[1], n = template.z.length, sizes = [1, 2, 4, 8], phases = [];
    const from = performance.now();
    const m = await measure(gpu, { template, sizes, budgetMs: 4000, onProgress: (p) => { phases.push(p); } });
    const took = performance.now() - from, num = (...v) => v.every((q) => Number.isFinite(q) && q > 0);
    await expect('atomsPerSystem と edgesPerSystem', m.atomsPerSystem === n && m.edgesPerSystem === countEdges(template, 5.5) && m.edgesPerSystem > 0);
    await expect('single', num(m.single.ms_per_system));
    await expect(`batched (${m.batched.map((b) => b.systems)} 系)`, m.batched.length > 1 && m.batched.every((b, k) => b.systems === sizes[k] && b.atoms === n * b.systems && b.edges === m.edgesPerSystem * b.systems
      && num(b.ms) && Math.abs(b.atom_steps_per_s / (b.atoms / b.ms * 1000) - 1) < 1e-9));
    await expect('resident', sizes.includes(m.resident.systems) && num(m.resident.steps, m.resident.ms_per_step, m.resident.atom_steps_per_s));
    await expect('fit', Object.values(m.fit).every((q) => Number.isFinite(q) && q >= 0) && Object.keys(m.fit).join() === 'alpha_ms,ns_per_edge');
    await expect('最後まで測り、あふれもない', m.stopped === null && m.overflow === false);
    await expect('進み具合は warmup, single, batched, resident, done の順', [...new Set(phases.map((p) => p.phase))].join() === 'warmup,single,batched,resident,done'
      && phases.every((p, k) => p.fraction <= 1 && p.fraction >= (phases[k - 1]?.fraction ?? 0)));
    await check('予算の 1.5 倍以内に終わる (かかった時間/予算)', took / 4000, 1.5);
    await expect('バッファを全部返した', live === 0);

    const stop = new AbortController();
    const cut = await measure(gpu, { template, sizes, signal: stop.signal, onProgress: (p) => { if (p.result.batched.length === 1) stop.abort(); } });
    await expect('中断すると、測れたところまでを返す', cut.stopped === 'abort' && cut.single !== null && cut.batched.length === 1 && cut.resident === null && live === 0);

    // batched を points 点測ったところでデバイスを壊す
    const lose = async (points) => {
      const doomed = await GpuMlip.create({ core });
      const broken = (p) => { if (p.phase === 'batched' && p.result.batched.length === points) doomed.device.destroy(); };
      return measure(doomed, { template, sizes, onProgress: broken }).catch((e) => ({ error: e.message }));
    };
    const some = await lose(2), none = await lose(0);
    await expect('デバイスを失っても、測れたところまでを返す', some.stopped === 'lost' && some.single !== null && some.batched.length === 2 && some.fit !== null && some.resident === null);
    await expect(`1 点も測れていなければ理由を付けて失敗する: ${none.error}`, /接続が切れました/.test(none.error));
  });
  quiet('[5]');
  const stray = await page.evaluate(() => stray);
  expect(`受け取り手のない promise の失敗はない ${stray.slice(0, 3)}`, !stray.length);
} catch (e) {
  fail++;
  console.log(`  FAIL 途中で止まった: ${e.message}`);
} finally {
  await browser.close();
  server.close();
}
console.log(`\n${pass} 件成功, ${fail} 件失敗`);
process.exitCode = fail ? 1 : 0;
