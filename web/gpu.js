// バッチ推論と NVE の MD を、ページを見ている人の GPU で動かす (WebGPU)。
// 式と手順は src/core/engine.hpp の FusedEngine<..., true> と同じで、フィルタは表引き、力は解析的な逆伝播で求める。
//
// バッチはグラフの直和で作る。大きさの違う系も詰め物をせずに原子を 1 本の配列につなげ、辺は系の中だけに張る。
// 系がいくつあっても 1 つのパスは dispatch 1 回なので、submit と読み戻しの固定費は 1 バッチに 1 回しか払わない。
//
// パスは「近傍の原子が書いた値を読む直前」で切る。1 回の dispatch の中では、ほかの原子の計算がどこまで進んだか
// 分からない。dispatch の境目には WebGPU がバリアを入れるので、次のパスからは前のパスの書き込みが全部見える。
//
//   neighbor    近傍を探して詰める
//   pass1       1 段目のメッセージ → 更新                              x1 (2 段目で送る特徴) を書く
//     バリア    pass2 は近傍の x1 を読む
//   pass2       2 段目のメッセージ → 更新 → 読み出し → 2 段目の逆伝播    a1 と原子ごとのエネルギーを書く
//     バリア    pass3 は近傍の a1 を読む
//   pass3       逆向きのメッセージ → 1 段目の逆伝播                     a0 を書く
//     バリア    pass4 は近傍の a0 を読む
//   pass4       力。自分の近傍から集めるだけなので書き込み先が重ならず、アトミック演算は要らない
//   reduce      系ごとのエネルギーの和
//
// neighbor と pass1 の間は自分の行しか読まないので、バリアなしでつなげることもできる。それでも分けるのは、距離の判定で
// 落ちる相手が多いから。先に詰めておけば、束で動くスレッドが重い表引きのあいだ空回りしない。
// MD は kick_drift → neighbor から pass4 → kick を繰り返す。neighbor は相手が動いた後の座標を読むので、kick_drift の後にも
// バリアが要る。kick は自分の力しか読まないが、pass4 は evaluate() と共用なので別のパスにした。

const CAP = 80;           // 1 原子の近傍の上限。FCC 金属なら 5 A 以内は 60 個くらいまで
const GROUP = 64;         // ワークグループの大きさ
const SUBMIT_MS = 100;    // MD の 1 submit の目安。長いとページの描画まで止まり、数秒になると OS に打ち切られることがある
const ACC = 9.648533e-3;  // (eV/A/amu) -> A/fs^2
const MASS = [58.693, 63.546, 106.42, 107.868, 195.084, 196.967];  // Ni Cu Pd Ag Pt Au

// ---------------------------------------------------------------- WGSL

// 重みの並びと行数。src/wasm/bindings.cpp の gpu_blob と同じ順で、1 行は特徴量 32 個 = vec4 が 8 本
const ROWS = { X0: 6, H0: 6, G0: 6, U1_0: 32, C0: 1, U2_0: 32, V1: 32, G1: 6, U1_1: 32, C1: 1, U2_1: 32, R: 32, RB: 1, RW: 1, E0: 0.25 };
const OFFSET = {};
let weightVecs = 0;
for (const [name, rows] of Object.entries(ROWS)) OFFSET[name] = weightVecs, weightVecs += 8 * rows;

// storage バッファは既定の上限だと 1 シェーダに 8 本まで。パスごとの出力を 1 本にまとめ、重みを uniform に置いて収めている
const BUFFERS = {
  params: 'Params',
  weights: `array<vec4f, ${weightVecs}>`,
  table: 'array<vec4f>',     // [層][節点][値 8 本, 傾き 8 本]
  atoms: 'array<Atom>',
  systems: 'array<System>',
  pos: 'array<f32>',
  vel: 'array<f32>',
  nbr: 'array<vec4u>',       // [k][原子]。k = 0 は近傍の数、k >= 1 は (r_ij のビット列, j)
  crowded: 'atomic<u32>',    // CAP からあふれた原子の近傍の数。なければ 0。アトミックを使うのはここだけ
  feat1: 'array<vec4f>',     // pass1 の出力 [原子][t0, h1, x1]
  feat2: 'array<vec4f>',     // pass2 の出力 [原子][g1, a1]
  feat3: 'array<vec4f>',     // pass3 の出力 [原子][a0]
  result: 'array<f32>',      // [力 3N][系ごとのエネルギー][原子ごとのエネルギー N]
};
const UNIFORM = ['params', 'weights'];

// Row の 8 本ぶんを書き下す。v のループにすると配列を変数の添字で引くことになり、レジスタではなくメモリに置かれることがある
const each = (code) => Array.from({ length: 8 }, (_, v) => `{ const v = ${v}u; ${code} }`).join('\n  ');

const MLP = `
fn act(x: vec4f) -> vec4f { return 0.5 * (x + sqrt(x * x + 4.0)) - 1.0; }
fn dact(x: vec4f) -> vec4f { return 0.5 * (1.0 + x / sqrt(x * x + 4.0)); }
// 32 x 32 の重みから 4 x 4 の小行列を取り出す。左から掛けるか右から掛けるかで転置を兼ねるので、逆伝播用の写しは持たない
fn block(m: u32, b: u32, c: u32) -> mat4x4f {
  let k = m + 32u * b + c;
  return mat4x4f(weights[k], weights[k + 8u], weights[k + 16u], weights[k + 24u]);
}
fn times(m: u32, x: ptr<function, Row>, y: ptr<function, Row>) {  // y += x M
  for (var b = 0u; b < 8u; b++) {
    let q = (*x)[b];
    ${each('(*y)[v] += block(m, b, v) * q;')}
  }
}
fn times_t(m: u32, x: ptr<function, Row>, y: ptr<function, Row>) {  // y += x M^T
  for (var b = 0u; b < 8u; b++) {
    var q = (*y)[b];
    ${each('q += (*x)[v] * block(m, b, v);')}
    (*y)[b] = q;
  }
}`;

const TABLE = `
// フィルタは u = r^2 の等間隔表 + 3 次エルミート補間。1 区間に触るのは連続した 4 行 (値, 傾き, 次の値, 次の傾き) だけ
struct Cubic { at: u32, c: vec4f }
fn locate(u: f32) -> vec2f {
  let t = max(0.0, (u - U_MIN) * INV_H);
  return vec2f(floor(t), t - floor(t));
}
fn value(l: u32, u: f32) -> Cubic {  // s_l
  let p = locate(u);
  let f = p.y;
  let g = 1.0 - f;
  return Cubic(l * LAYER + 16u * u32(p.x), vec4f((1.0 + 2.0 * f) * g * g, f * g * g, f * f * (3.0 - 2.0 * f), -f * f * g));
}
fn slope(l: u32, u: f32) -> Cubic {  // ds_l/du を INV_H で割ったもの
  let p = locate(u);
  let f = p.y;
  let d = 6.0 * f * (f - 1.0);
  return Cubic(l * LAYER + 16u * u32(p.x), vec4f(d, (3.0 * f - 4.0) * f + 1.0, -d, (3.0 * f - 2.0) * f));
}
fn look(s: Cubic, v: u32) -> vec4f {
  let k = s.at + v;
  return mat4x4f(table[k], table[k + 8u], table[k + 16u], table[k + 24u]) * s.c;
}`;

// m = sum_j s_l(r_ij) * x_j。送信側の行 x_j の置き場所だけがパスごとに違う
const gather = (l, from, row) => `
  var m: Row;
  let count = nbr[i].x;
  for (var e = 1u; e <= count; e++) {
    let q = nbr[e * params.n + i];
    let j = q.w;
    let r = bitcast<vec3f>(q.xyz);
    let s = value(${l}u, dot(r, r));
    let row = ${row};
    ${each(`m[v] += look(s, v) * ${from}[row + v];`)}
  }`;

// 更新 MLP: t = c + (G[z] * m) U1, h += act(t) U2
const forward = (l) => `
  var t: Row;
  ${each(`m[v] *= weights[G${l} + 8u * z + v]; t[v] = weights[C${l} + v];`)}
  times(U1_${l}, &m, &t);
  var a: Row;
  ${each('a[v] = act(t[v]);')}
  times(U2_${l}, &a, &h);`;

// その逆向き: ga = G[z] * ((g U2^T * act'(t)) U1^T)
const backward = (l) => `
  var gt: Row;
  times_t(U2_${l}, &g, &gt);
  ${each('gt[v] *= dact(t[v]);')}
  var ga: Row;
  times_t(U1_${l}, &gt, &ga);
  ${each(`ga[v] *= weights[G${l} + 8u * z + v];`)}`;

// 1 スレッドが 1 原子 (reduce だけは 1 系) を受け持つ。read と write に挙げたバッファがそのまま束縛の一覧になる
const PASSES = {
  neighbor: {
    read: ['atoms', 'systems', 'pos'], write: ['nbr', 'crowded'],
    body: `
  let s = systems[atoms[i].sys];
  let here = vec3f(pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u]);
  var found = 0u;
  for (var j = s.begin; j < s.end; j++) {
    var r = vec3f(pos[3u * j], pos[3u * j + 1u], pos[3u * j + 2u]) - here;
    r -= s.box * round(r * s.inv);  // 一番近い周期像。箱がカットオフの 2 倍以上あれば、ほかの像は届かない
    if (j == i || dot(r, r) >= CUT2) { continue; }
    if (found < CAP) { nbr[(found + 1u) * params.n + i] = vec4u(bitcast<vec3u>(r), j); }
    found++;
  }
  nbr[i].x = min(found, CAP);
  if (found > CAP) { atomicMax(&crowded, found); }`,
  },
  pass1: {
    read: ['weights', 'table', 'atoms', 'nbr'], write: ['feat1'],
    body: `
  let z = atoms[i].z;
  ${gather(0, 'weights', 'X0 + 8u * atoms[j].z')}
  var h: Row;
  ${each('h[v] = weights[H0 + 8u * z + v];')}
  ${forward(0)}
  var x: Row;
  times(V1, &h, &x);
  let o = 24u * i;
  ${each('feat1[o + v] = t[v]; feat1[o + 8u + v] = h[v]; feat1[o + 16u + v] = x[v];')}`,
  },
  pass2: {
    read: ['weights', 'table', 'atoms', 'nbr', 'feat1'], write: ['feat2', 'result'],
    body: `
  let z = atoms[i].z;
  ${gather(1, 'feat1', '24u * j + 16u')}
  var h: Row;
  ${each('h[v] = feat1[24u * i + 8u + v];')}
  ${forward(1)}
  // 読み出し: E_i = w . act(h R + r) - (孤立原子の値)
  var q: Row;
  ${each('q[v] = weights[RB + v];')}
  times(R, &h, &q);
  var energy = -weights[E0 + z / 4u][z % 4u];
  ${each('let w = weights[RW + v]; energy += dot(act(q[v]), w); q[v] = dact(q[v]) * w;')}
  result[3u * params.n + params.nsys + i] = energy;
  var g: Row;
  times_t(R, &q, &g);
  ${backward(1)}
  let o = 16u * i;
  ${each('feat2[o + v] = g[v]; feat2[o + 8u + v] = ga[v];')}`,
  },
  pass3: {
    read: ['weights', 'table', 'atoms', 'nbr', 'feat1', 'feat2'], write: ['feat3'],
    body: `
  let z = atoms[i].z;
  ${gather(1, 'feat2', '16u * j + 8u')}
  var g: Row;
  var t: Row;
  ${each('g[v] = feat2[16u * i + v]; t[v] = feat1[24u * i + v];')}
  times_t(V1, &m, &g);
  ${backward(0)}
  ${each('feat3[8u * i + v] = ga[v];')}`,
  },
  pass4: {
    read: ['weights', 'table', 'atoms', 'nbr', 'feat1', 'feat2', 'feat3'], write: ['result'],
    body: `
  var a0: Row;
  var x0: Row;
  var a1: Row;
  var x1: Row;
  let zi = X0 + 8u * atoms[i].z;
  ${each('a0[v] = feat3[8u * i + v]; x0[v] = weights[zi + v]; a1[v] = feat2[16u * i + 8u + v]; x1[v] = feat1[24u * i + 16u + v];')}
  var force = vec3f();
  let count = nbr[i].x;
  for (var e = 1u; e <= count; e++) {
    let q = nbr[e * params.n + i];
    let j = q.w;
    let r = bitcast<vec3f>(q.xyz);
    let d0 = slope(0u, dot(r, r));
    let d1 = slope(1u, dot(r, r));
    let zj = X0 + 8u * atoms[j].z;
    var c = 0.0;
    ${each(`
      c += dot(look(d0, v), a0[v] * weights[zj + v] + feat3[8u * j + v] * x0[v]);
      c += dot(look(d1, v), a1[v] * feat1[24u * j + 16u + v] + feat2[16u * j + 8u + v] * x1[v]);
    `)}
    force += c * r;
  }
  force *= 2.0 * INV_H;
  result[3u * i] = force.x;
  result[3u * i + 1u] = force.y;
  result[3u * i + 2u] = force.z;`,
  },
  reduce: {
    read: ['systems'], write: ['result'], over: 'nsys',
    body: `
  let s = systems[i];
  var energy = 0.0;
  for (var k = s.begin; k < s.end; k++) { energy += result[3u * params.n + params.nsys + k]; }
  result[3u * params.n + i] = energy;`,
  },
  // 速度 Verlet の前半 (半分蹴って動かす) と後半 (新しい力でもう半分蹴る)
  kick_drift: {
    read: ['atoms', 'result'], write: ['pos', 'vel'],
    body: `
  let c = 0.5 * params.dt * atoms[i].acc;
  for (var k = 3u * i; k < 3u * i + 3u; k++) {
    vel[k] += c * result[k];
    pos[k] += params.dt * vel[k];
  }`,
  },
  kick: {
    read: ['atoms', 'result'], write: ['vel'],
    body: `
  let c = 0.5 * params.dt * atoms[i].acc;
  for (var k = 3u * i; k < 3u * i + 3u; k++) { vel[k] += c * result[k]; }`,
  },
};
const FORCE = ['neighbor', 'pass1', 'pass2', 'pass3', 'pass4'];

const buffersOf = ({ read, write }) => ['params', ...read, ...write];

function shader(pass, { knots, invH, uMin, cutoff }) {
  const space = (b) => (UNIFORM.includes(b) ? 'uniform' : pass.write.includes(b) ? 'storage, read_write' : 'storage, read');
  return `
alias Row = array<vec4f, 8>;
struct Params { n: u32, nsys: u32, dt: f32 }
struct Atom { z: u32, sys: u32, acc: f32 }                      // 元素, 系の番号, 力から加速度への係数
struct System { box: vec3f, begin: u32, inv: vec3f, end: u32 }  // inv = 1/box。周期でない軸はどちらも 0
const CAP = ${CAP}u;
const CUT2: f32 = ${cutoff * cutoff};
const U_MIN: f32 = ${uMin};
const INV_H: f32 = ${invH};
const LAYER = ${(knots + 1) * 16}u;
${Object.entries(OFFSET).map(([k, o]) => `const ${k} = ${o}u;`).join(' ')}
${buffersOf(pass).map((b, k) => `@group(0) @binding(${k}) var<${space(b)}> ${b}: ${BUFFERS[b]};`).join('\n')}
${pass.read.includes('weights') ? MLP : ''}
${pass.read.includes('table') ? TABLE : ''}
@compute @workgroup_size(${GROUP}) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.${pass.over ?? 'n'}) { return; }
${pass.body}
}`;
}

// ---------------------------------------------------------------- 実行

/** navigator.gpu があるか。true でも GPU が見つかるとは限らない (それは create() で分かる) */
export function gpuAvailable() {
  return typeof navigator !== 'undefined' && !!navigator.gpu;
}

export class GpuMlip {
  #own; #lost = null; #stray = null;
  #shared = {};             // どのバッチでも同じバッファ (重みと表)
  #pipes = {};              // パス名 -> { layout, buffers, pipeline }
  #batches = new Set();
  #waiting = new Set();     // 答えを待っている promise の reject

  /**
   * @param {{core?: object, blob?: object, device?: GPUDevice}} o
   *   core は loadCore() の戻り値。core を Worker に置いているなら、core.gpuBlob() の戻り値だけを blob で渡してもよい
   */
  static async create({ core, blob = core.gpuBlob(), device }) {
    const own = !device;
    let adapter;
    if (own) {
      if (!gpuAvailable()) throw new Error('このブラウザでは WebGPU を使えません。新しい版の Chrome、Edge、Safari、Firefox で、https か localhost から開いてください。');
      adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('WebGPU で使える GPU が見つかりません。ブラウザの設定でハードウェア アクセラレーションが切れていないか確かめてください。');
      device = await adapter.requestDevice().catch((e) => { throw new Error(`GPU を開けません: ${e.message}`); });
    }
    const gpu = new GpuMlip(device, own, blob);
    const a = adapter?.info ?? device.adapterInfo ?? {};
    /** ブラウザが教えてくれる範囲の GPU の情報。fallback が true なら CPU による代替実装 */
    gpu.info = { vendor: a.vendor ?? '', architecture: a.architecture ?? '', description: a.description ?? '', fallback: !!(a.isFallbackAdapter ?? adapter?.isFallbackAdapter) };
    await gpu.#build(blob);
    return gpu;
  }

  constructor(device, own, blob) {
    this.device = device;
    this.#own = own;
    this.cutoff = blob.cutoff;
    const { maxStorageBufferBindingSize: a, maxBufferSize: b } = device.limits;
    /** 1 バッチに載る原子数の上限。一番大きい近傍表で決まる */
    this.maxAtoms = Math.floor(Math.min(a, b) / (16 * (CAP + 1)));
    device.lost.then((e) => this.#fail(new Error(`GPU との接続が切れました (${e.message || e.reason})`)));
    // 自分の submit の検証エラーは #submit が拾う。ここに来るのは、それ以外で起きたエラー
    device.addEventListener('uncapturederror', (e) => { this.#stray ??= new Error(`GPU のエラー: ${e.error.message}`); });
  }

  get lost() { return !!this.#lost; }

  #fail(error) {
    this.#lost ??= error;
    for (const reject of this.#waiting) reject(this.#lost);
  }

  async #build(blob) {
    const { device } = this, head = 4 * weightVecs - 2;  // 末尾の e0 は 6 個なので、vec4 の境界まで 2 個あまる
    if (blob.head !== head || blob.data.length !== head + 2 * (blob.knots + 1) * 64) throw new Error('重みの並びが web/gpu.js の想定と違います');
    device.pushErrorScope('validation');
    this.#shared.weights = device.createBuffer({ label: 'weights', size: 16 * weightVecs, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#shared.table = device.createBuffer({ label: 'table', size: 4 * (blob.data.length - head), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.#shared.weights, 0, blob.data, 0, head);
    device.queue.writeBuffer(this.#shared.table, 0, blob.data, head);
    const modules = Object.entries(PASSES).map(([name, pass]) => {
      const buffers = buffersOf(pass);
      const layout = device.createBindGroupLayout({
        label: name,
        entries: buffers.map((b, binding) => ({
          binding, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: UNIFORM.includes(b) ? 'uniform' : pass.write.includes(b) ? 'storage' : 'read-only-storage' },
        })),
      });
      this.#pipes[name] = { layout, buffers };
      return [name, device.createShaderModule({ label: name, code: shader(pass, blob) })];
    });
    const scope = device.popErrorScope();
    await Promise.all(modules.map(async ([name, module]) => {
      const { messages } = await module.getCompilationInfo();
      const bad = messages.filter((m) => m.type === 'error').map((m) => `${m.lineNum}:${m.linePos} ${m.message}`);
      if (bad.length) throw new Error(`WGSL をコンパイルできません (${name}): ${bad.join(' / ')}`);
      const pipe = this.#pipes[name];
      pipe.pipeline = await device.createComputePipelineAsync({
        label: name, layout: device.createPipelineLayout({ bindGroupLayouts: [pipe.layout] }), compute: { module, entryPoint: 'main' },
      });
    }));
    const error = await scope;
    if (error) throw new Error(`GPU の準備に失敗しました: ${error.message}`);
  }

  /**
   * 系をまとめて 1 つのバッチにし、GPU 側のバッファを確保する。使い終わったら release() に渡すこと。
   * 戻り値の begin[k] から begin[k + 1] の手前までが系 k の原子。pos と vel (Float32Array) は evaluate() と md() の入力で、
   * 中身を書き換えて使い回せる。座標は箱の外にあってもよいが、FP32 なので原点から 50 A 離れると力が 3e-4 eV/A ほど狂う。
   * @param {{pos: ArrayLike<number>, z: ArrayLike<number>, box: number[], periodic: number[], vel?: ArrayLike<number>}[]} systems
   */
  prepare(systems) {
    if (this.#lost) throw this.#lost;
    const nsys = systems.length, begin = new Uint32Array(nsys + 1), need = 2 * this.cutoff;
    systems.forEach(({ pos, z, box, periodic, vel }, k) => {
      if (!z.length || pos.length !== 3 * z.length || (vel && vel.length !== pos.length)) throw new Error(`系 ${k}: 座標、速度、元素の個数が合いません`);
      for (const q of z) if (!(q in MASS)) throw new Error(`系 ${k}: 元素の番号 ${q} は使えません (0 から 5)`);
      for (let d = 0; d < 3; d++) {
        if (periodic[d] && !(box[d] >= need)) throw new Error(`系 ${k}: 周期方向の箱が ${box[d]} A しかありません。GPU 版は一番近い周期像だけを数えるので、カットオフの 2 倍 (${need} A) 以上が必要です`);
      }
      begin[k + 1] = begin[k] + z.length;
    });
    const n = begin[nsys];
    if (!n) throw new Error('系が 1 つもありません');
    if (n > this.maxAtoms) throw new Error(`${n} 原子は 1 バッチに載りません (この GPU では ${this.maxAtoms} 原子まで)`);

    const pos = new Float32Array(3 * n), vel = new Float32Array(3 * n);
    const atoms = new ArrayBuffer(12 * n), au = new Uint32Array(atoms), af = new Float32Array(atoms);
    const boxes = new ArrayBuffer(32 * nsys), bu = new Uint32Array(boxes), bf = new Float32Array(boxes);
    systems.forEach((s, k) => {
      pos.set(s.pos, 3 * begin[k]);
      if (s.vel) vel.set(s.vel, 3 * begin[k]);
      for (let i = 0; i < s.z.length; i++) {
        const o = 3 * (begin[k] + i);
        au[o] = s.z[i], au[o + 1] = k, af[o + 2] = ACC / MASS[s.z[i]];
      }
      for (let d = 0; d < 3; d++) if (s.periodic[d]) bf[8 * k + d] = s.box[d], bf[8 * k + 4 + d] = 1 / s.box[d];
      bu[8 * k + 3] = begin[k], bu[8 * k + 7] = begin[k + 1];
    });

    const { device } = this, U = GPUBufferUsage;
    const size = {
      params: 16, atoms: 12 * n, systems: 32 * nsys, pos: 12 * n, vel: 12 * n, nbr: 16 * (CAP + 1) * n, crowded: 4,
      feat1: 384 * n, feat2: 256 * n, feat3: 128 * n, result: 16 * n + 4 * nsys, staging: 36 * n + 4 * nsys + 4,
    };
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    const buf = {}, bind = {};
    for (const [b, bytes] of Object.entries(size)) {
      const usage = b === 'staging' ? U.MAP_READ | U.COPY_DST : (b === 'params' ? U.UNIFORM : U.STORAGE | U.COPY_SRC) | U.COPY_DST;
      buf[b] = device.createBuffer({ label: b, size: bytes, usage });
    }
    device.queue.writeBuffer(buf.params, 0, new Uint32Array([n, nsys]));
    device.queue.writeBuffer(buf.atoms, 0, atoms);
    device.queue.writeBuffer(buf.systems, 0, boxes);
    for (const [name, { layout, buffers }] of Object.entries(this.#pipes)) {
      bind[name] = device.createBindGroup({ label: name, layout, entries: buffers.map((b, binding) => ({ binding, resource: { buffer: this.#shared[b] ?? buf[b] } })) });
    }
    // 確保に失敗したかどうかは後からしか分からない。最初の evaluate() か md() で待って、だめならそこで投げる
    const ready = Promise.all([device.popErrorScope(), device.popErrorScope()]).then(([memory, invalid]) => {
      if (memory) throw Object.assign(new Error(`GPU のメモリが足りません (${n} 原子)`), { code: 'memory' });
      if (invalid) throw new Error(`バッチを用意できません: ${invalid.message}`);
    });
    ready.catch(() => {});
    // chunk は 1 submit に入れる MD の歩数。最初は控えめにして、実際の速さを見ながら増やす
    const batch = { n, nsys, begin, pos, vel, buf, bind, ready, chunk: Math.min(16, Math.ceil(2000 / n)), busy: false };
    this.#batches.add(batch);
    return batch;
  }

  /** batch.pos での系ごとのエネルギー [eV] と全原子の力 [eV/A]。overflow なら近傍があふれていて、値は信用できない */
  evaluate(batch) {
    return this.#exclusive(batch, async () => {
      const { queue } = this.device, { buf, n, nsys } = batch;
      const done = this.#submit((enc) => {
        queue.writeBuffer(buf.pos, 0, batch.pos);
        enc.clearBuffer(buf.crowded);
        this.#run(enc, batch, [...FORCE, 'reduce']);
        this.#stage(enc, buf, [['result', 4 * (3 * n + nsys)], ['crowded', 4]]);
      });
      const [result, crowded] = await this.#fetch(batch, done, [3 * n + nsys, 1]);
      return { energy: result.slice(3 * n), force: result.slice(0, 3 * n), overflow: crowded[0] !== 0 };
    });
  }

  /**
   * batch.pos, batch.vel から NVE の速度 Verlet で steps 歩進める。座標も速度も GPU に置いたままで、読み戻すのは最後の 1 回だけ。
   * 終わったら batch.pos, batch.vel も最後の状態になるので、続けて呼べばそのまま先へ進む。energy は最後のポテンシャルエネルギー [eV]。
   * @param {{steps: number, dt: number, signal?: AbortSignal}} o dt は fs
   */
  md(batch, { steps, dt, signal }) {
    return this.#exclusive(batch, async () => {
      const { queue } = this.device, { buf, n, nsys } = batch;
      const step = ['kick_drift', ...FORCE, 'kick'];
      let left = steps, first = true, done;
      for (;;) {
        const k = Math.min(left, batch.chunk), from = performance.now();
        left -= k;
        done = this.#submit((enc) => {
          if (first) {
            queue.writeBuffer(buf.pos, 0, batch.pos);
            queue.writeBuffer(buf.vel, 0, batch.vel);
            queue.writeBuffer(buf.params, 8, new Float32Array([dt]));
            enc.clearBuffer(buf.crowded);  // 消すのはここだけ。途中の 1 歩であふれても最後まで残る
          }
          this.#run(enc, batch, [...(first ? FORCE : []), ...Array(k).fill(step).flat(), ...(left ? [] : ['reduce'])]);
          if (!left) this.#stage(enc, buf, [['pos', 12 * n], ['vel', 12 * n], ['result', 4 * (3 * n + nsys)], ['crowded', 4]]);
        });
        first = false;
        if (!left) break;
        await this.#settle(Promise.all([done, queue.onSubmittedWorkDone()]));
        signal?.throwIfAborted();
        const scale = SUBMIT_MS / Math.max(1, performance.now() - from);
        batch.chunk = Math.min(256, Math.max(1, Math.floor(k * Math.min(4, scale))));
      }
      const [pos, vel, result, crowded] = await this.#fetch(batch, done, [3 * n, 3 * n, 3 * n + nsys, 1]);
      batch.pos.set(pos), batch.vel.set(vel);
      return { pos, vel, energy: result.slice(3 * n), overflow: crowded[0] !== 0 };
    });
  }

  release(batch) {
    for (const b of Object.values(batch.buf ?? {})) b.destroy();
    batch.buf = null;
    this.#batches.delete(batch);
  }

  destroy() {
    for (const batch of [...this.#batches]) this.release(batch);
    for (const b of Object.values(this.#shared)) b.destroy();
    this.#fail(new Error('この GpuMlip は destroy() 済みです'));
    if (this.#own) this.device.destroy();
  }

  // 読み戻し用のバッファはバッチに 1 本しかないので、同じバッチの計算は重ねられない
  async #exclusive(batch, fn) {
    if (this.#lost) throw this.#lost;
    if (!batch.buf) throw new Error('このバッチは release() 済みです');
    if (batch.busy) throw new Error('このバッチは計算中です。前の結果を await してから呼んでください');
    batch.busy = true;
    try {
      await this.#settle(batch.ready);
      return await fn();
    } catch (e) {
      // デバイスを失うと、device.lost より先に別のエラーが届くことがある。少しだけ待って本当の理由を確かめる
      if (!this.#lost) await Promise.race([this.device.lost, new Promise((r) => setTimeout(r, 250))]);
      throw this.#lost ?? e;
    } finally {
      batch.busy = false;
    }
  }

  // 1 回の submit。検証エラーで計算が捨てられても mapAsync は成功して 0 が読めてしまうので、必ずエラースコープで包む。
  // uncapturederror だけに頼ると、そのイベントがない Safari 26 で見逃す
  #submit(record) {
    const { device } = this;
    let scope;
    device.pushErrorScope('validation');
    try {
      const enc = device.createCommandEncoder();
      record(enc);
      device.queue.submit([enc.finish()]);
    } finally {
      scope = device.popErrorScope();
    }
    return scope.then((e) => { if (e) throw new Error(`GPU の検証エラー: ${e.message}`); });
  }

  // パスを順に積む。1 つの compute pass の中でも、dispatch ごとに前の書き込みを待つことは WebGPU が保証する
  #run(enc, batch, names) {
    const p = enc.beginComputePass();
    for (const name of names) {
      p.setPipeline(this.#pipes[name].pipeline);
      p.setBindGroup(0, batch.bind[name]);
      p.dispatchWorkgroups(Math.ceil(batch[PASSES[name].over ?? 'n'] / GROUP));
    }
    p.end();
  }

  // 読み戻すものを staging に詰める。1 本にまとめるのは mapAsync の往復を 1 回で済ませるため。
  // crowded は u32 だが、見るのは 0 かどうかだけなので、f32 として読んで構わない
  #stage(enc, buf, parts) {
    let o = 0;
    for (const [b, bytes] of parts) enc.copyBufferToBuffer(buf[b], 0, buf.staging, o, bytes), o += bytes;
  }

  async #fetch({ buf }, done, lengths) {
    const { staging } = buf, bytes = 4 * lengths.reduce((a, b) => a + b);
    try {
      await this.#settle(Promise.all([done, staging.mapAsync(GPUMapMode.READ, 0, bytes)]));
      const all = new Float32Array(staging.getMappedRange(0, bytes).slice(0));
      let o = 0;
      return lengths.map((k) => all.slice(o, o += k));
    } finally {
      staging.unmap();  // 失敗したときも戻しておかないと、次の submit で使えない
    }
  }

  // GPU の完了を待つ。デバイスが失われたら、答えの来ない promise を待ち続けずにその理由で失敗させる
  async #settle(promise) {
    let fail;
    const lost = new Promise((_, reject) => { fail = reject; });
    this.#waiting.add(fail);
    if (this.#lost) fail(this.#lost);
    // Firefox は GPU の完了を 100 ms に 1 回しか見に行かないので、何を測っても 100 ms になってしまう。
    // submit のたびにも見に行く実装なので、待つあいだ空の submit で急かす。
    const nudge = /Firefox/.test(globalThis.navigator?.userAgent ?? '') ? setInterval(() => this.device.queue.submit([]), 1) : 0;
    try {
      const value = await Promise.race([promise, lost]);
      if (this.#stray) throw this.#stray;
      return value;
    } finally {
      clearInterval(nudge);
      this.#waiting.delete(fail);
      this.#stray = null;
    }
  }
}

// ---------------------------------------------------------------- 計測

/** NeighborList と同じ数え方の辺の数: i→j と j→i を別に数え、周期像も数える。箱は 2 * cutoff 以上とする */
export function countEdges({ pos, z, box, periodic }, range) {
  const n = z.length, r2 = range * range;
  let m = 0;
  const images = (d, k) => {  // 1 軸ぶんの距離の 2 乗。周期軸では、一番近い像とその反対側の像だけが届きうる
    if (!periodic[k]) return [d * d];
    d = Math.abs(d - box[k] * Math.round(d / box[k]));
    return [d * d, (box[k] - d) ** 2];
  };
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const [x, y, w] = [0, 1, 2].map((k) => images(pos[3 * j + k] - pos[3 * i + k], k));
      for (const a of x) for (const b of y) for (const c of w) m += a + b + c < r2 ? 2 : 0;
    }
  }
  return m;
}

const median = (a) => {
  const s = [...a].sort((x, y) => x - y), h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};

// ms = alpha + ns_per_edge * edges * 1e-6 を、どちらの係数も負にしないで合わせる。
// 計測のばらつきは時間の長さに比例するので、重みは 1/ms^2 (相対誤差の最小二乗)。等しい重みだと大きいバッチの揺れが
// alpha に乗る。模擬データでは、200 ms の点が 8% 揺れると、2 ms のはずの alpha が 0 から 4 ms に散らばった
export function fitLine(points) {
  if (points.length < 2) return null;
  let w = 0, x = 0, y = 0, xx = 0, xy = 0;
  for (const { edges, ms } of points) {
    const q = 1 / (ms * ms);
    w += q, x += q * edges, y += q * ms, xx += q * edges * edges, xy += q * edges * ms;
  }
  const det = w * xx - x * x;
  let slope = det > 1e-9 * w * xx ? (w * xy - x * y) / det : 0, alpha = (y - slope * x) / w;
  if (slope < 0) slope = 0, alpha = y / w;
  if (alpha < 0) alpha = 0, slope = xy / xx;
  return { alpha_ms: alpha, ns_per_edge: slope * 1e6 };
}

/**
 * この端末の GPU で、まとめて計算すると何が変わるかを測る。計測中はページのほかの描画を止めておくこと。
 *   single    1 系ずつ submit して結果を待つ、を繰り返す (バッチを組まないサーバと同じ)
 *   batched   まとめて 1 回 submit し、結果を 1 回待つ
 *   resident  系を GPU に置いたまま MD を続け、最後に 1 回だけ読み戻す
 * signal で止めると、測れたところまでを返す (まだの項目は null、batched は短い配列)。途中でデバイスを失ったときも、
 * batched が 1 点でも測れていれば同じように返し、1 点もなければその理由のエラーで失敗する。
 * @param {GpuMlip} gpu
 * @param {{template: object, sizes?: number[], budgetMs?: number, onProgress?: Function, signal?: AbortSignal}} o
 *   template は prepare() に渡す系 1 つ。onProgress は { phase, fraction, result } を受け取る。result は途中までの戻り値
 * @returns {Promise<{
 *   atomsPerSystem: number, edgesPerSystem: number,
 *   single: {ms_per_system: number}?,
 *   batched: {systems: number, atoms: number, edges: number, ms: number, atom_steps_per_s: number}[],
 *   resident: {systems: number, steps: number, ms_per_step: number, atom_steps_per_s: number}?,
 *   fit: {alpha_ms: number, ns_per_edge: number}?,
 *   overflow: boolean, stopped: 'abort'|'lost'|null,
 * }>} 辺の数はどれも NeighborList と同じ数え方 (カットオフ + スキン 0.5 A) なので、fit はそのままシミュレータに渡せる
 */
export async function measure(gpu, { template, sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256], budgetMs = 6000, onProgress, signal }) {
  const now = () => performance.now(), start = now(), at = (part) => start + part * budgetMs;
  const atoms = template.z.length, edges = countEdges(template, gpu.cutoff + 0.5);
  const result = { atomsPerSystem: atoms, edgesPerSystem: edges, single: null, batched: [], resident: null, fit: null, overflow: false, stopped: null };
  const report = (phase) => onProgress?.({ phase, fraction: Math.min(1, (now() - start) / budgetMs), result });
  const live = new Set();
  let seed = 1;
  const rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;  // 毎回同じ配置で測るため Math.random は使わない
  const copies = (k) => {
    const batch = gpu.prepare(Array.from({ length: k }, () => ({ ...template, pos: Float32Array.from(template.pos, (x) => x + 0.04 * (rand() - 0.5)) })));
    live.add(batch);
    return batch;
  };
  const drop = (batch) => { live.delete(batch), gpu.release(batch); };
  const evaluate = async (batch) => {
    const { overflow } = await gpu.evaluate(batch);
    result.overflow ||= overflow;
  };

  // fn 1 回の時間 [ms]。タイマーが 1 ms 刻みのブラウザがあるので、20 ms 以上になる回数をまとめて測り、その中央値をとる
  const time = async (fn, until) => {
    const lap = async (reps) => {
      const t = now();
      for (let r = 0; r < reps; r++) signal?.throwIfAborted(), await fn();
      return (now() - t) / reps;
    };
    await lap(1);  // 初回はバッファのゼロ埋めが混ざるので捨てる
    const first = await lap(1), reps = Math.ceil(20 / Math.max(first, 0.2)), laps = reps > 1 ? [] : [first];
    while (laps.length < 7 && (!laps.length || now() + reps * first < until)) laps.push(await lap(reps));
    return median(laps);
  };

  try {
    // 準備運転。最初の数回は、ドライバによるシェーダの最終コンパイルや GPU のクロックの立ち上がりで遅い
    report('warmup');
    const one = copies(1);
    let once = 0;
    for (let k = 0; k < 3 || now() < at(0.05); k++) {
      const t = now();
      signal?.throwIfAborted();
      await evaluate(one);
      once = now() - t;
    }
    drop(one);

    report('single');
    const queue = Array.from({ length: Math.min(16, Math.max(1, Math.floor((0.03 * budgetMs) / Math.max(once, 0.2)))) }, () => copies(1));
    const all = await time(async () => { for (const batch of queue) await evaluate(batch); }, at(0.2));
    queue.forEach(drop);
    result.single = { ms_per_system: all / queue.length };

    let last = { systems: 1, ms: result.single.ms_per_system };
    for (const [k, systems] of sizes.entries()) {
      report('batched');
      const guess = (last.ms * systems) / last.systems;  // 前の大きさから比例で見積もる。実際はこれより速い
      if (systems * atoms > gpu.maxAtoms || (k && now() + 2 * guess > at(0.8))) break;
      const batch = copies(systems);
      let ms;
      try {
        ms = await time(() => evaluate(batch), now() + (at(0.75) - now()) / (sizes.length - k));
      } catch (e) {
        if (e.code === 'memory' && k) break;  // GPU のメモリに載るところまでで打ち切る
        throw e;
      } finally {
        drop(batch);
      }
      last = { systems, atoms: systems * atoms, edges: systems * edges, ms, atom_steps_per_s: (systems * atoms * 1000) / ms };
      result.batched.push(last);
      result.fit = fitLine(result.batched);
      if (ms > 400) break;
    }

    report('resident');
    const pick = result.batched.filter((b) => b.ms <= 50).at(-1) ?? result.batched[0];
    if (pick) {
      const batch = copies(pick.systems);
      const run = async (steps) => {
        const t = now(), { overflow } = await gpu.md(batch, { steps, dt: 1, signal });
        result.overflow ||= overflow;
        return (now() - t) / (steps + 1);  // md() は出発点の力も計算するので、力の計算は steps + 1 回
      };
      const guess = await run(Math.max(2, Math.ceil(100 / pick.ms)));  // 準備運転。1 submit に入れる歩数もここで決まる
      const steps = Math.min(2000, Math.max(2, Math.floor((at(1) - now()) / 3.3 / guess))), laps = [];
      do laps.push(await run(steps)), report('resident'); while (laps.length < 3 && now() + steps * guess < at(1));
      const ms = median(laps);
      result.resident = { systems: pick.systems, steps, ms_per_step: ms, atom_steps_per_s: (pick.systems * atoms * 1000) / ms };
    }
  } catch (e) {
    if (signal?.aborted) result.stopped = 'abort';
    else if (gpu.lost && result.batched.length) result.stopped = 'lost';
    else throw e;
  } finally {
    for (const batch of live) gpu.release(batch);
  }
  report('done');
  return result;
}
