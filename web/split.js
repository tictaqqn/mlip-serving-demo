// 大きい系の分割を見せる節。区画を離して描く 3D の図と、1 ステップの帯。
// 原子の計算は Worker の中の C++ (src/core/split.hpp)。所要時間だけは、ここで「全部の台が同時に動いたら」と計算し直す。
import { $, el, segmented, num, sig, palette, cssColor, tip } from './ui.js';

const EDGES = 54;                               // 銅の結晶の 1 原子の近傍の数 (余白込み)
const SHARE = [0.28, 0.235, 0.155, 0.33];       // 近傍 1 つにかかる時間の、パスごとの割合 (CPU 版で測った)
const LINK = { ms: 0.02, bytesPerMs: 2.5e7 };   // デバイスどうしの通信。1 回 20 us、1 台の出入り口が 25 GB/s (PCIe 4.0 x16 ほど)
const XYZ = 3 * 4;                              // 座標や力を送る量 [バイト/原子]
// 固定費 [ms]、1 原子の計算 [us]、写し 1 つが 1 ステップに受け取る特徴 [バイト]。重いほうの固定費は仮の値。ほかは、公表されている
// モデルに近い値 (README の「1台に載らない系」)
const MODELS = { heavy: { fixed: 10, us: 30, row: 32768 }, light: { fixed: 1, us: 0.5, row: 4608 } };
const ROWS = ['1段目の特徴', '2段目の勾配', '1段目の勾配'];   // パス 1〜3 が書き、隣の区画が次のパスで読む行

const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const bytes = b => b >= 1e6 ? `${sig(b / 1e6)} MB` : `${sig(b / 1e3)} kB`;

/**
 * 1 ステップの予定表 [ms]。どの台も、次のパスで読む行が全部届くまで先へ進めない。
 * halo: thick = 厚く持って写しの分も計算する、swap = パスが終わるたびにもらう、early = 境目を先に計算し、残りの計算と並行してもらう
 */
export function schedule(f, halo, { fixed, us, row }) {
  const D = f.zones.length, ms = us / EDGES * 1e-3, bars = f.zones.map(() => []), t = new Array(D).fill(0), phases = [];
  let moved = 0;
  const add = (d, kind, t0, t1, more) => { if (t1 > t0) bars[d].push({ kind, t0, t1, ...more }); };
  const put = (d, kind, end, more) => { add(d, kind, t[d], end, more); t[d] = Math.max(t[d], end); };
  // 台 d が、相手 (peers) の全員が ready になってから、まとめて受け取る。戻り値は [始まり, 届く時刻]
  const send = (peers, ready, size) => {
    const n = peers.reduce((s, l) => s + l.n, 0) * size;
    moved += n;
    const from = Math.max(0, ...peers.map(l => ready[l.peer]));
    return [from, from + LINK.ms + n / LINK.bytesPerMs, n];
  };
  const lent = d => f.links.filter(l => l.to === d).map(l => ({ peer: l.from, n: l.n })), back = d => f.links.filter(l => l.from === d).map(l => ({ peer: l.to, n: l.n }));
  // パスとパスの間の受け渡し
  const swap = (what, size, peersOf = lent) => {
    const t0 = Math.max(...t), done = [...t];
    for (let d = 0; d < D; d++) {
      const peers = peersOf(d);
      if (!peers.length) continue;
      const [from, to, n] = send(peers, done, size);
      put(d, 'wait', from); put(d, 'link', Math.max(t[d], from) + to - from, { what, bytes: n });
    }
    if (D > 1) phases.push({ link: true, what, back: peersOf === back, t0, t1: Math.max(...t) });
  };
  swap('座標', XYZ);
  for (let p = 0; p < 4; p++) {
    const t0 = Math.max(...t), over = halo === 'early' && p < 3 && D > 1, ready = [];
    f.zones.forEach((z, d) => {
      if (z.n.own) put(d, 'fixed', t[d] + fixed / 4);
      const own = z.edges.own, early = over ? z.edges.early : 0, run = halo === 'thick' ? [z.edges.inner, own, z.edges.inner, z.edges.all][p] : own, at = n => n * ms * SHARE[p];
      put(d, 'work', t[d] + at(early), { pass: p + 1, early: true }); ready[d] = t[d];
      put(d, 'work', t[d] + at(own - early), { pass: p + 1 }); put(d, 'extra', t[d] + at(run - own), { pass: p + 1 });
    });
    if (over) for (let d = 0; d < D; d++) {
      const peers = lent(d);
      if (!peers.length) continue;
      const [from, to, n] = send(peers, ready, row / 3);
      add(d, 'link', from, to, { what: ROWS[p], bytes: n, under: true });
      put(d, 'wait', to);
    }
    phases.push({ pass: p + 1, over, what: over ? ROWS[p] : null, t0, mid: Math.max(...ready), t1: Math.max(...t) });
    if (halo === 'swap' && p < 3) swap(ROWS[p], row / 3);
  }
  if (halo === 'thick') swap('写しにかかる力', XYZ, back);
  const total = Math.max(...t), alone = fixed + f.zones.reduce((s, z) => s + z.edges.own, 0) * ms, share = {};
  for (let d = 0; d < D; d++) put(d, 'wait', total);
  for (const b of bars.flat()) share[b.kind] = (share[b.kind] ?? 0) + (b.t1 - b.t0) / (D * total);
  return { bars, phases, total, alone, speedup: alone / total, share, moved };
}

/** 予定表の中の順番を、ゆっくり繰り返して見せる。時計の進みは帯の長さに比例しない (受け渡しは短すぎて見えないので) */
class Loop {
  constructor() { this.t = 0; }
  static span(q) { return q.link ? 1.1 : q.over ? 1.7 : 1; }
  tick(dt, phases) {
    const whole = phases.reduce((s, q) => s + Loop.span(q), 0);
    this.t = (this.t + dt) % whole;
    let k = 0, u = this.t;
    while (k < phases.length - 1 && u >= Loop.span(phases[k])) u -= Loop.span(phases[k++]);
    const q = phases[k], next = phases[(k + 1) % phases.length], x = u / Loop.span(q), bump = v => v <= 0 || v >= 1 ? 0 : Math.sin(Math.PI * v) ** 0.7;
    const now = { head: q.t0 + (q.t1 - q.t0) * x, fly: 1, size: 1, glow: [0, 0], text: q.link ? q.back ? `${q.what}を持ち主へ返す` : `${q.what}を配る` : `パス${q.pass}` };
    if (q.link) now.fly = q.back ? 1 - x : x;
    else if (q.over) {   // 前半は境目の原子、後半は残りの原子。境目の行は、後半のあいだに飛んでいく
      now.glow = [bump(x / 0.35), bump((x - 0.35) / 0.65)];
      now.size = x < 0.35 ? 1 - Math.max(0, x - 0.2) / 0.15 : 1; now.fly = x < 0.35 ? 1 : Math.min(1, (x - 0.35) / 0.6);
      now.head = x < 0.35 ? q.t0 + (q.mid - q.t0) * x / 0.35 : q.mid + (q.t1 - q.mid) * (x - 0.35) / 0.65;
      now.text = x < 0.35 ? `パス${q.pass}: 境目の原子` : `パス${q.pass}: 残りの原子。${q.what}も配る`;
    } else {
      now.glow = [bump(x), bump(x)];
      if (next.link && !next.back) now.size = 1 - Math.max(0, x - 0.75) / 0.25;
    }
    return now;
  }
}

// ---------------------------------------------------------------- 3D
const VS = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aSrc; layout(location=2) in uint aOwner; layout(location=3) in uint aAt;
uniform mat3 uRot; uniform vec3 uMid, uOff[8], uCol[8], uBg; uniform vec2 uView, uAt, uGlow; uniform float uPx, uRad, uDim[8], uFly, uCopy, uPale;
flat out vec3 vCol; flat out float vPx; flat out float vZ; flat out float vDz;
void main() {
  vec3 p; float r = uRad, g = 0.; uint at = aOwner;
  if (uCopy > 0.) {   // 写し: 持ち主の場所 (aSrc) から、借りている区画の場所 (aPos) へ飛ぶ。1 つずつ少しずらして出発する
    float h = fract(sin(float(gl_VertexID) * 12.9898) * 43758.5453), u = clamp(uFly * 1.6 - h * .6, 0., 1.);
    at = aAt;
    p = mix(aSrc + uOff[aOwner], aPos + uOff[aAt], u * u * (3. - 2. * u));
    r *= smoothstep(0., .12, u);
  } else {
    p = aPos + uOff[aOwner];
    g = aAt == 1u ? uGlow.x : uGlow.y;
  }
  p = uRot * (p - uMid);
  gl_Position = vec4((p.xy - uAt) * uPx * 2. / uView, 0., 1.);
  vPx = r * uPx; gl_PointSize = 2. * vPx + 1.;
  vCol = mix(mix(uCol[aOwner], vec3(1.), .38 * g), uBg, max(uDim[at], uPale * uCopy));
  vZ = .5 - p.z / 900.; vDz = r / 900.;
}`;
const FS = `#version 300 es
precision highp float; flat in vec3 vCol; flat in float vPx; flat in float vZ; flat in float vDz; uniform float uRim; out vec4 o;
void main() {
  if (vPx < .05) discard;
  vec2 p = (gl_PointCoord * 2. - 1.) * (vPx + .5) / vPx; float r2 = dot(p, p);
  if (r2 > 1.) discard;
  float z = sqrt(1. - r2); vec3 n = vec3(p.x, -p.y, z);
  float d = max(dot(n, vec3(-.48, .62, .62)), 0.);
  vec3 c = vCol * (.48 + .62 * d) + vec3(.35) * pow(max(dot(n, vec3(-.27, .35, .9)), 0.), 40.);
  c *= mix(uRim, 1., smoothstep(0., .42, z));
  o = vec4(c, 1.); gl_FragDepth = clamp(vZ - z * vDz, 0., .999);
}`;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

class Scene {
  constructor(canvas, labels) {
    this.canvas = canvas; this.labels = labels;
    this.gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true });
    this.yaw = 0.65; this.pitch = 0.42; this.open = 0; this.dim = new Float32Array(8);
    if (this.gl) this.setup();
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.lost = true; });
    canvas.addEventListener('webglcontextrestored', () => { this.setup(); this.lost = false; });
    canvas.addEventListener('pointerdown', e => { this.drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', e => {
      if (!this.drag) return;
      this.yaw += (e.clientX - this.drag[0]) * 0.008; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - this.drag[1]) * 0.008));
      this.drag = [e.clientX, e.clientY]; this.held = performance.now();
    });
    for (const k of ['pointerup', 'pointercancel']) canvas.addEventListener(k, () => { this.drag = null; });
  }
  setup() {
    const gl = this.gl, p = this.p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const h = gl.createShader(t);
      gl.shaderSource(h, s); gl.compileShader(h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(h));
      gl.attachShader(p, h);
    }
    gl.linkProgram(p);
    this.u = Object.fromEntries(['uRot', 'uMid', 'uOff', 'uCol', 'uView', 'uAt', 'uGlow', 'uPx', 'uRad', 'uDim', 'uBg', 'uRim', 'uFly', 'uCopy', 'uPale'].map(n => [n, gl.getUniformLocation(p, n)]));
    // 自分の原子は [座標], [受け持ち, 境目か]。写しは [座標, 持ち主の座標], [持ち主, 借り手]
    this.sets = [12, 24].map(stride => {
      const vao = gl.createVertexArray(), pos = gl.createBuffer(), tag = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, pos);
      for (let k = 0; k < stride / 12; k++) { gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, 3, gl.FLOAT, false, stride, 12 * k); }
      gl.bindBuffer(gl.ARRAY_BUFFER, tag);
      for (let k = 0; k < 2; k++) { gl.enableVertexAttribArray(2 + k); gl.vertexAttribIPointer(2 + k, 1, gl.UNSIGNED_BYTE, 2, k); }
      return { vao, pos, tag };
    });
    if (this.f) this.put(this.f);
  }
  // 区画どうしの間に、両側ののりしろが収まるだけのすき間をあける
  layout(f, reach, fresh) {
    const z = f.zones, mid = !fresh ? this.mid : [0, 1, 2].map(d => (Math.min(...z.map(q => q.lo[d])) + Math.max(...z.map(q => q.hi[d]))) / 2);
    const c = z.map(q => [0, 1, 2].map(d => (q.lo[d] + q.hi[d]) / 2));
    let k = 0;
    for (let a = 0; a < z.length; a++) for (let b = 0; b < a; b++) for (let d = 0; d < 3; d++) {
      const gap = Math.max(z[a].lo[d] - z[b].hi[d], z[b].lo[d] - z[a].hi[d]), apart = Math.abs(c[a][d] - c[b][d]);
      const facing = [0, 1, 2].every(e => e === d || (z[a].lo[e] < z[b].hi[e] && z[b].lo[e] < z[a].hi[e]));
      if (facing && gap > -1 && apart > 1) k = Math.max(k, (2 * reach + 4) / apart);
    }
    this.mid = mid; this.spread = c.map(q => q.map((v, d) => (v - mid[d]) * k)); this.reach = z.length > 1 ? reach : 0;
    if (fresh) this.shift = new Float32Array(24);   // 区画をいまどれだけ離しているか。切り直しで目標が少し変わっても、なめらかに動かす
    // 区画ごとに、26 の向きで一番外にある原子 (縮尺と重なりの判定用) と、上の面の真ん中に一番近い原子 (番号を付ける場所)
    this.shape = z.map(q => ({ far: DIRS.map(() => -1e9), rim: DIRS.map(() => null), near: 1e9, tag: null, goal: [(q.lo[0] + q.hi[0]) / 2, (q.lo[1] + q.hi[1]) / 2, q.hi[2]] }));
    for (let i = 0; i < f.pos.length / 3; i++) {
      const s = this.shape[f.meta[2 * i]], p = f.pos.subarray(3 * i, 3 * i + 3), away = Math.hypot(p[0] - s.goal[0], p[1] - s.goal[1], p[2] - s.goal[2]);
      DIRS.forEach((n, j) => { const v = dot(n, p); if (v > s.far[j]) { s.far[j] = v; s.rim[j] = [...p]; } });
      if (away < s.near) { s.near = away; s.tag = [...p]; }
    }
    this.shape.forEach(s => { s.rim = s.rim.filter(Boolean); });
  }
  put(f) {
    this.f = f;
    if (!this.gl) return;
    const gl = this.gl;
    [[f.pos, f.meta], [f.copies, f.about]].forEach(([pos, tag], i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sets[i].pos); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sets[i].tag); gl.bufferData(gl.ARRAY_BUFFER, tag, gl.DYNAMIC_DRAW);
    });
  }
  draw(dt, now, { colors, picked, still }) {
    const c = this.canvas, dpr = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight;
    if (!this.f || !W) return;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    if (!still && !this.drag && performance.now() - (this.held ?? -1e9) > 1500) this.yaw += dt * 0.1;
    const ease = (v, goal, s) => v + (1 - Math.exp(-dt / s)) * (goal - v);
    this.open = still ? 1 : ease(this.open, 1, 0.35);
    // z 軸を縦にして回し、少し上から見下ろす
    const [sy, cy, sp, cp] = [Math.sin(this.yaw), Math.cos(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch)];
    const X = [cy, sy, 0], Y = [-sy * sp, cy * sp, cp], Z = [sy * cp, -cy * cp, sp], off = this.shift;
    this.spread.forEach((s, k) => s.forEach((v, d) => { off[3 * k + d] = still ? v : ease(off[3 * k + d], v, 0.35); }));
    // 外側の原子を画面に投影し、のりしろも含めて全部が収まる縮尺と位置にする
    const seen = this.shape.map((s, k) => {
      const put = p => { const q = p.map((v, d) => v + off[3 * k + d] - this.mid[d]); return [dot(X, q), dot(Y, q), dot(Z, q)]; };
      return { rim: s.rim.map(put), tag: s.tag && put(s.tag) };
    });
    const all = seen.flatMap(s => s.rim), r = this.reach + 1.5, ends = [0, 1].map(i => [Math.min(...all.map(q => q[i])) - r, Math.max(...all.map(q => q[i])) + r]);
    const fit = Math.min(W / (ends[0][1] - ends[0][0]), H / (ends[1][1] - ends[1][0])), at = ends.map(e => (e[0] + e[1]) / 2);
    this.px = this.px && !still ? ease(this.px, fit, 0.2) : fit;
    this.at = this.at && !still ? this.at.map((v, i) => ease(v, at[i], 0.2)) : at;
    for (let k = 0; k < 8; k++) this.dim[k] = ease(this.dim[k], picked == null || picked === k ? 0 : 0.78, 0.1);
    this.labels.hidden = !this.gl || !!this.lost;
    this.label(seen, W, H, picked);
    if (!this.gl || this.lost) return;
    const gl = this.gl, u = this.u;
    gl.viewport(0, 0, c.width, c.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.useProgram(this.p);
    gl.uniformMatrix3fv(u.uRot, false, [X[0], Y[0], Z[0], X[1], Y[1], Z[1], X[2], Y[2], Z[2]]);
    gl.uniform3fv(u.uMid, this.mid); gl.uniform3fv(u.uOff, off); gl.uniform3fv(u.uCol, colors.zones.flatMap(rgb)); gl.uniform3fv(u.uBg, rgb(colors.bg));
    gl.uniform2f(u.uView, c.width, c.height); gl.uniform2fv(u.uAt, this.at); gl.uniform1f(u.uPx, this.px * dpr); gl.uniform1f(u.uRim, colors.rim); gl.uniform1fv(u.uDim, this.dim);
    gl.uniform2fv(u.uGlow, now.glow); gl.uniform1f(u.uFly, now.fly); gl.uniform1f(u.uPale, now.pale ?? 0);
    gl.uniform1f(u.uCopy, 0); gl.uniform1f(u.uRad, 1.28); gl.bindVertexArray(this.sets[0].vao); gl.drawArrays(gl.POINTS, 0, this.f.pos.length / 3);
    if (this.f.about.length && now.size > 0) { gl.uniform1f(u.uCopy, 1); gl.uniform1f(u.uRad, 0.62 * now.size); gl.bindVertexArray(this.sets[1].vao); gl.drawArrays(gl.POINTS, 0, this.f.about.length / 2); }
  }
  // 色だけに頼らないように、区画の上の面に台の番号を出す。手前の区画に隠れているものは出さない
  label(seen, W, H, picked) {
    if (this.labels.children.length !== seen.length) this.labels.replaceChildren(...seen.map((_, k) => el('b', { '--c': `var(--z${k + 1})` }, `${k + 1}`)));
    const depth = s => s.rim.reduce((a, q) => a + q[2], 0) / s.rim.length;
    seen.forEach((s, k) => {
      const e = this.labels.children[k], hidden = !s.tag || seen.some((o, j) => j !== k && o.rim.length && depth(o) > depth(s) && inside(s.tag, o.rim));
      e.style.opacity = seen.length < 2 || hidden ? 0 : picked == null || picked === k ? 1 : 0.25;
      if (s.tag) e.style.transform = `translate(${W / 2 + (s.tag[0] - this.at[0]) * this.px}px, ${H / 2 - (s.tag[1] - this.at[1]) * this.px}px) translate(-50%, -50%)`;
    });
  }
}
const DIRS = [-1, 0, 1].flatMap(x => [-1, 0, 1].flatMap(y => [-1, 0, 1].map(z => [x, y, z]))).filter(v => v.some(Boolean)).map(v => v.map(c => c / Math.hypot(...v)));
/** 画面上の点 p が、点 q の集まりの凸包に入っているか */
function inside(p, q) {
  const a = q.map(c => Math.atan2(c[1] - p[1], c[0] - p[0])).sort((x, y) => x - y);
  return a.every((x, i) => (i ? x - a[i - 1] : x + 2 * Math.PI - a.at(-1)) < Math.PI);   // 180 度より広くあいた向きがなければ、点は中にある
}

// ---------------------------------------------------------------- 1 ステップの帯
class Bars {
  constructor(canvas) { this.canvas = canvas; }
  draw(plan, { colors, picked }) {
    const c = this.canvas, D = plan.bars.length, dpr = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, left = 34, axis = 20, lane = D > 4 ? 26 : 34, H = D * lane + axis;
    if (!W) return;
    if (c.style.height !== `${H}px`) c.style.height = `${H}px`;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = c.getContext('2d'), X = t => left + t / plan.total * (W - left), h = lane - 8, over = plan.bars.some(b => b.some(q => q.under)), thin = over ? 5 : 0;
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    g.font = `700 14px ${colors.font}`; g.textBaseline = 'middle';
    this.geo = { left, lane, W, total: plan.total, D, X, split: h - thin - 1 };
    plan.bars.forEach((bars, d) => {
      const y = d * lane;
      g.globalAlpha = picked == null || picked === d ? 1 : 0.35;
      g.fillStyle = colors.zones[d]; g.beginPath(); g.arc(12, y + h / 2, 9, 0, 7); g.fill();
      g.fillStyle = colors.bg; g.textAlign = 'center'; g.fillText(d + 1, 12, y + h / 2 + 1);
      g.fillStyle = colors.tile; g.fillRect(left, y, W - left, h);
      for (const b of bars) {
        if (b.kind === 'wait') continue;
        const a = X(b.t0), w = Math.max(b.kind === 'link' ? 2 : 0, X(b.t1) - a);   // 受け渡しは、短くても場所が分かるように 2 px は描く
        // 計算と並行する受け渡しは、帯の下の細い段に描く
        const [top, tall] = b.under ? [y + h - thin, thin] : [y, over ? h - thin - 1 : h];
        g.fillStyle = colors[b.kind]; g.fillRect(a, top, w, tall);
        if (b.early) { g.fillStyle = colors.bg; g.globalAlpha *= 0.28; g.fillRect(a, top, w, tall); g.globalAlpha /= 0.28; }   // 境目の原子の分は薄く
        if (b.kind === 'extra') {   // 余分な計算には斜線を入れて、色だけに頼らない
          g.save(); g.beginPath(); g.rect(a, top, w, tall); g.clip(); g.strokeStyle = colors.bg; g.lineWidth = 1.5; g.beginPath();
          for (let x = a - tall; x < a + w; x += 7) { g.moveTo(x, top + tall); g.lineTo(x + tall, top); }
          g.stroke(); g.restore();
        }
      }
      g.globalAlpha = 1;
    });
    g.font = `13px ${colors.font}`; g.fillStyle = colors.sub;
    const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].find(q => plan.total / q <= 6) ?? 200;
    for (let t = 0; t <= plan.total * 0.97; t += step) { g.textAlign = t ? 'center' : 'left'; g.fillText(t ? +t.toFixed(3) : '0 ms', X(t), H - axis / 2 + 2); }
  }
  /** 指している棒 */
  hit(e, plan) {
    const r = this.canvas.getBoundingClientRect(), g = this.geo, y = e.clientY - r.top, x = e.clientX - r.left;
    const d = g ? Math.floor(y / g.lane) : -1;
    if (d < 0 || d >= g.D) return null;
    const at = plan.bars[d].filter(q => x >= g.X(q.t0) - 1 && x <= g.X(q.t1) + 1), low = y - d * g.lane > g.split;
    return { d, b: at.find(q => !!q.under === low) ?? at[0] };
  }
}

export class SplitView {
  constructor(files) {
    this.s = { scene: 1, zones: 4, cut: 0, halo: 'early', model: 'heavy' };
    this.epoch = 0; this.picked = null;
    this.scene = new Scene($('big'), $('big-labels')); this.bars = new Bars($('big-time')); this.clock = new Loop();
    $('big-msg').textContent = this.scene.gl ? '読み込み中' : 'このブラウザではWebGL2が使えないので、原子を描けない。数字と下の帯は動いている。';
    this.worker = new Worker(new URL('./sim-worker.js', import.meta.url), { type: 'module' });
    this.worker.onerror = e => this.fail(e.message || 'Worker を起動できませんでした');
    this.worker.onmessage = ({ data }) => this.on(data);
    files().then(([wasm, weights]) => this.worker.postMessage({ type: 'init', wasm, weights }, [wasm]), e => this.fail(e.message));
    const s = this.s, set = (k, again) => v => { const was = s.halo === 'thick'; s[k] = v; again || was !== (s.halo === 'thick') ? this.ask() : this.report(); };
    const cut = $('big-cut-box');   // 結晶はどこも同じ密度なので、どちらの切り方でも変わらない
    segmented($('big-scene'), 'big-scene', [[1, '表面に載った粒子'], [0, '結晶']], s.scene, v => { cut.hidden = !v; set('scene', true)(v); });
    segmented($('big-zones'), 'big-zones', [[1, '1台'], [2, '2台'], [4, '4台'], [8, '8台']], s.zones, set('zones', true));
    segmented($('big-cut'), 'big-cut', [[0, '計算量で等分'], [1, '体積で等分']], s.cut, set('cut', true));
    segmented($('big-halo'), 'big-halo', [['thick', 'もらわない'], ['swap', 'パスごと'], ['early', '計算と並行']], s.halo, set('halo'));
    segmented($('big-model'), 'big-model', [['heavy', '重い'], ['light', '軽い']], s.model, set('model'));
    const pick = d => { if (this.picked !== d) { this.picked = d; this.report(); } };
    const time = $('big-time');
    for (const k of ['pointermove', 'click']) time.addEventListener(k, e => {   // 指で触れたときは pointermove が来ないので、click でも選ぶ
      const h = this.plan && this.bars.hit(e, this.plan), b = h?.b;
      pick(h && this.frame.zones.length > 1 ? h.d : null);
      tip(e, b && [`デバイス${h.d + 1}`, { wait: 'ほかの台を待っている', link: `${b.what}をもらう (${b.bytes ? bytes(b.bytes) : ''})`, fixed: 'カーネルの起動などの固定費', work: `パス${b.pass}${b.early ? 'の、境目の原子' : ''}`, extra: `パス${b.pass}のうち、写しの分` }[b.kind], `${sig(b.t1 - b.t0)} ms`]);
    });
    time.addEventListener('pointerleave', () => { pick(null); tip(); });
    addEventListener('pointerdown', e => { if (e.target !== time) { pick(null); tip(); } });
    time.tabIndex = 0;
    time.addEventListener('keydown', e => { const D = this.frame?.zones.length, k = { ArrowUp: -1, ArrowDown: 1 }[e.key]; if (k && D > 1) { e.preventDefault(); pick(((this.picked ?? (k > 0 ? -1 : D)) + k + D) % D); } });
    time.addEventListener('blur', () => pick(null));
    this.colors = this.palette();
    const recolor = () => { this.colors = this.palette(); this.report(); };
    new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', recolor);
    new ResizeObserver(() => this.report()).observe(time.parentElement);
    const near = new Set(), io = new IntersectionObserver(es => { for (const e of es) near[e.isIntersecting ? 'add' : 'delete'](e.target); this.visible = near.size > 0; }, { rootMargin: '80px' });
    for (const id of ['split-stage', 'big-bars']) io.observe($(id));
    this.still = matchMedia('(prefers-reduced-motion: reduce)');
    requestAnimationFrame(t => this.loop(t));
  }
  palette() {
    const p = palette();
    return { ...p, link: p.s1, extra: p.work, zones: Array.from({ length: 8 }, (_, k) => cssColor(`z${k + 1}`)) };
  }
  fail(m) { $('big-msg').hidden = false; $('big-msg').textContent = `分割の図を動かせませんでした: ${m}`; }

  /** 条件を変えて切り直す。計算が終わるまでは前の図のまま */
  ask() { this.epoch++; this.busy = this.stale = true; this.check = null; this.worker.postMessage({ type: 'big-set', epoch: this.epoch, ...this.s }); }
  on(m) {
    if (m.type === 'ready') { this.ready = true; this.ask(); return; }
    if (m.type === 'error') { this.fail(m.message); return; }
    if (m.epoch !== this.epoch) return;
    this.busy = false;
    if (m.type === 'big-check') this.check = m.value;
    if (m.type === 'big') {
      const f = this.frame = m.frame;
      if (m.fresh) { this.stale = false; if (this.picked >= m.frame.zones.length) this.picked = null; this.scene.open = 0; this.checked = 0; this.clock.t = 0; $('big-msg').hidden = !!this.scene.gl; }
      if (m.fresh || f.cuts !== this.cuts) this.scene.layout(f, this.s.halo === 'thick' ? 10.5 : 5.5, m.fresh);   // のりしろの厚さ [A]。余白 0.5 A を含む
      this.cuts = f.cuts;
      this.scene.put(f);
    }
    this.report();
  }

  report() {
    if (!this.frame || this.stale) return;   // 切り直しを待つあいだは、前の条件の図と数字のままにする
    const f = this.frame, D = f.zones.length, halo = this.s.halo, model = MODELS[this.s.model], plan = this.plan = schedule(f, halo, model), set = (id, v) => { if ($(id).textContent !== v) $(id).textContent = v; };
    this.bars.draw(plan, { colors: this.colors, picked: this.picked });
    set('big-speed', D > 1 ? `${num(plan.speedup, plan.speedup < 10 ? 1 : 0)}倍` : '1倍');
    const atoms = f.pos.length / 3, held = Math.max(...f.zones.map(q => q.n.all));
    set('big-what', D > 1 ? `1台のときとの速さの比 (${D}台)` : '1台で計算している'); set('big-ms', `1ステップ${sig(plan.total)} ms`);
    set('big-eff', `${Math.round(100 * plan.speedup / D)}%`); set('big-hold', `${num(held)} (${Math.round(100 * held / atoms)}%)`);
    set('big-moved', plan.moved ? bytes(plan.moved) : 'なし');
    set('big-diff', this.check == null ? '計算中' : this.check === 0 ? '0' : `${this.check.toExponential(0)} eV/Å`);
    const over = halo === 'early' && D > 1, names = { work: over ? '計算 (薄い所は境目の原子)' : '計算', extra: '写しの分の計算', fixed: '固定費', link: over ? '受け渡し (計算と並行)' : '受け渡し', wait: '待ち' };
    $('big-key').replaceChildren(...Object.entries(names).filter(([k]) => k !== 'extra' || halo === 'thick').map(([k, n]) => {
      const v = 100 * (plan.share[k] ?? 0);
      return el('span', { class: k === 'extra' ? 'hatch' : '', '--c': `var(--${{ link: 's1', wait: 'tile', extra: 'work' }[k] ?? k})` }, `${n} `, el('b', {}, v > 0 && v < 1 ? '1%未満' : `${Math.round(v)}%`));
    }));
    const k = D > 1 ? this.picked : null, z = f.zones[k], lent = z && z.n.all - z.n.own;
    const note = $('big-note');   // 1 台を選んでいるあいだは、文が短くなっても高さを変えない。変えると、下の帯が指の下から動いてしまう
    note.style.minHeight = z ? note.style.minHeight || getComputedStyle(note).height : '';
    set('big-note', D < 2 ? `${num(atoms)}原子。1台がすべて受け持つ。` : z ? `デバイス${k + 1}: 自分の原子${num(z.n.own)}個、写し${num(lent)}個 (自分の${num(lent / z.n.own, 1)}倍)`
      : `${num(atoms)}原子。小さい粒は隣の区画から借りた写しで、色は持ち主の台を表す。${this.still.matches ? '' : '動きは1ステップの中の順番だけを表し、かかる時間は下の帯で読む。'}帯に触れると、その台だけを見られる。`);
    set('big-cond', `帯の時間は式による見積もり: 固定費${model.fixed} ms${this.s.model === 'heavy' ? ' (仮の値)' : ''}、結晶中の1原子${model.us} µs (近傍の数に比例)、${halo === 'thick' ? '' : `写し1つが受け取る特徴${sig(model.row / 1000)} kB、`}通信は1回${LINK.ms * 1000} µsと${LINK.bytesPerMs / 1e6} GB/s。公表されているモデルの規模に合わせてあり、このデモの小さなモデルの値ではない。`
      + (halo === 'thick' ? 'このモデルは隣の原子の情報を2段たどるので、のりしろはカットオフの2倍で済んでいる。5段なら5倍要る。' : ''));
  }

  loop(t) {
    requestAnimationFrame(u => this.loop(u));
    const dt = Math.min(0.1, (t - (this.prev ?? t)) / 1000), still = this.still.matches;
    this.prev = t;
    if (!this.visible || document.hidden || !this.frame) return;
    // 原子を動かすのは毎秒 8 ステップまで。動きを減らす設定なら動かさない
    if (this.ready && !this.busy && (this.check == null || (!still && t - this.asked > 125))) {
      this.busy = true; this.asked = t;
      // 1.5 秒に 1 度、分割しない計算と力を比べる
      const check = t - (this.checked ?? -1e9) > (this.check == null ? 300 : 1500);
      if (check) this.checked = t;
      this.worker.postMessage({ type: check ? 'big-check' : 'big-step', epoch: this.epoch });
    }
    const now = this.clock.tick(still || this.scene.open < 0.9 ? 0 : dt, this.plan.phases), head = $('big-head'), g = this.bars.geo;
    head.hidden = still || !g;
    if (g && !still) {
      const x = g.X(now.head), text = head.firstElementChild;
      head.style.transform = `translateX(${x}px)`;
      if (text.textContent !== now.text) text.textContent = now.text;
      text.style.transform = `translateX(${Math.max(-x, Math.min(g.W - x - text.offsetWidth, -text.offsetWidth / 2))}px)`;
    }
    this.scene.draw(dt, still ? { fly: 1, size: 1, glow: [0, 0], pale: 0.65 } : now, { colors: this.colors, picked: this.picked, still });
  }
}
