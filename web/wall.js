// 利用者ごとのシミュレーションを並べて描く壁 (WebGL2)。
// 全原子を 1 回の描画命令で出す。球は点スプライトの中で陰影を計算している。

export const ELEMENTS = ['Ni', 'Cu', 'Pd', 'Ag', 'Pt', 'Au'];
// 金属の実際の色に寄せつつ、6 種が見分けられるように色みを足したもの
export const ELEMENT_COLOR = ['#6f9f7e', '#c8652f', '#3d8b9c', '#c6ccd3', '#7c84ab', '#e2ae2b'];
const RADIUS = [1.24, 1.28, 1.37, 1.44, 1.39, 1.44];
const MAX = 64;                    // 1 枚に並べられる系の数
const STEP_ANGLE = 1.6 * Math.PI / 180;   // 1 ステップ進むたびに回す角度

const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);

const VS_TILE = `#version 300 es
uniform vec4 uTile[${MAX}]; uniform float uAct[${MAX}]; uniform vec2 uView;
out float vAct; out vec2 vP; flat out vec2 vHalf;
const vec2 Q[6] = vec2[6](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(-1,1),vec2(1,-1),vec2(1,1));
void main() {
  vec4 t = uTile[gl_VertexID / 6]; vec2 q = Q[gl_VertexID % 6];
  vec2 p = t.xy + q * t.z;
  vAct = uAct[gl_VertexID / 6]; vP = q * t.z; vHalf = vec2(t.z);
  gl_Position = vec4(p / uView * 2. - 1., 0.999, 1.); gl_Position.y = -gl_Position.y;
}`;
const FS_TILE = `#version 300 es
precision highp float; in float vAct; in vec2 vP; flat in vec2 vHalf; uniform vec3 uBase, uHot; uniform float uR; out vec4 o;
void main() {
  vec2 d = abs(vP) - (vHalf - uR); float s = length(max(d, 0.)) - uR;
  float a = clamp(.5 - s, 0., 1.); o = vec4(mix(uBase, uHot, vAct) * a, a);
}`;
const VS_ATOM = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in uvec2 aMeta;
uniform vec4 uTile[${MAX}], uMid[${MAX}]; uniform vec2 uView; uniform float uRad[6]; uniform vec3 uCol[6];
flat out vec3 vCol; flat out float vPx; flat out float vZ; flat out float vDz; flat out vec4 vBox;
void main() {
  int s = int(aMeta.y); vec4 t = uTile[s], m = uMid[s];
  vec3 p = aPos - m.xyz; float c = cos(m.w), n = sin(m.w);
  p = vec3(c * p.x + n * p.y, p.z, -n * p.x + c * p.y);           // z 軸を縦にして回す
  const float ct = .94, st = .342; p = vec3(p.x, ct * p.y - st * p.z, st * p.y + ct * p.z);
  float r = uRad[aMeta.x] * t.w; vec2 q = t.xy + vec2(p.x, -p.y) * t.w;
  gl_Position = vec4(q / uView * 2. - 1., 0., 1.); gl_Position.y = -gl_Position.y;
  gl_PointSize = 2. * r + 1.; vPx = r; vCol = uCol[aMeta.x];
  vZ = .5 - p.z / 120.; vDz = uRad[aMeta.x] / 120.;
  vBox = vec4(t.x - t.z, uView.y - t.y - t.z, t.x + t.z, uView.y - t.y + t.z);
}`;
const FS_ATOM = `#version 300 es
precision highp float; flat in vec3 vCol; flat in float vPx; flat in float vZ; flat in float vDz; flat in vec4 vBox; uniform float uRim; out vec4 o;
void main() {
  if (any(lessThan(gl_FragCoord.xy, vBox.xy)) || any(greaterThan(gl_FragCoord.xy, vBox.zw))) discard;   // 隣のマスにはみ出さない
  vec2 p = (gl_PointCoord * 2. - 1.) * (vPx + .5) / vPx; float r2 = dot(p, p);
  if (r2 > 1.) discard;
  float z = sqrt(1. - r2); vec3 n = vec3(p.x, -p.y, z);
  float d = max(dot(n, vec3(-.48, .62, .62)), 0.);
  vec3 c = vCol * (.42 + .68 * d) + vec3(.55) * pow(max(dot(n, vec3(-.27, .35, .9)), 0.), 40.);
  c *= mix(uRim, 1., smoothstep(0., .42, z));                    // 縁を落として隣の球と分ける
  o = vec4(c, 1.); gl_FragDepth = clamp(vZ - z * vDz, 0., .998);
}`;

function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const h = gl.createShader(t);
    gl.shaderSource(h, s); gl.compileShader(h);
    if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h));
    gl.attachShader(p, h);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

export class Wall {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true });
    this.ok = !!this.gl;
    this.sessions = [];
    if (!this.ok) return;
    try { this.setup(); } catch (e) { console.warn(e); this.ok = false; return; }
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.ok = false; });
    canvas.addEventListener('webglcontextrestored', () => { this.setup(); this.ok = true; if (this.last) this.layout(this.last); });
  }

  setup() {
    const gl = this.gl;
    this.pt = program(gl, VS_TILE, FS_TILE);
    this.pa = program(gl, VS_ATOM, FS_ATOM);
    const u = (p, n) => gl.getUniformLocation(p, n);
    this.ut = Object.fromEntries(['uTile', 'uAct', 'uView', 'uBase', 'uHot', 'uR'].map(n => [n, u(this.pt, n)]));
    this.ua = Object.fromEntries(['uTile', 'uMid', 'uView', 'uRad', 'uCol', 'uRim'].map(n => [n, u(this.pa, n)]));
    this.empty = gl.createVertexArray();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.bp = gl.createBuffer(); this.bm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bp);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bm);
    gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 2, gl.UNSIGNED_BYTE, 0, 0);
    gl.useProgram(this.pa);
    gl.uniform1fv(this.ua.uRad, RADIUS);
    gl.uniform3fv(this.ua.uCol, ELEMENT_COLOR.flatMap(rgb));
  }

  /** layout: { sessions: [{name, n, begin, box:[Lx,Ly,Lz,px,py,pz]}], species: Uint8Array } */
  layout(l) {
    this.last = l;
    this.sessions = l.sessions.slice(0, MAX);
    const k = this.sessions.length;
    this.act = new Float32Array(MAX);
    this.angle = Float32Array.from({ length: k }, (_, i) => i * 0.9);
    this.mid = null;
    this.total = this.sessions.reduce((a, s) => a + s.n, 0);
    const meta = new Uint8Array(2 * this.total);
    this.sessions.forEach((s, i) => { for (let a = 0; a < s.n; a++) { meta[2 * (s.begin + a)] = l.species[s.begin + a]; meta[2 * (s.begin + a) + 1] = i; } });
    if (this.ok) {
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.bm);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, meta, this.gl.STATIC_DRAW);
    }
    this.place();
  }

  // 大きい系には 2x2 マス、ほかは 1 マス。幅いっぱいに並べ、高さが上限に収まる一番大きいマスを選ぶ。
  place() {
    const dpr = Math.min(2, devicePixelRatio || 1), W = this.canvas.clientWidth;
    if (!W || !this.sessions.length) return;
    const H = innerWidth > 640 ? Math.max(240, Math.min(400, innerWidth * 0.29)) : 250;
    const order = this.sessions.map((s, i) => i).sort((a, b) => this.sessions[b].n - this.sessions[a].n);
    const span = i => this.sessions[i].n >= 300 ? 2 : 1;
    const pack = cols => {
      const used = [], at = [];
      let rows = 0;
      for (const i of order) {
        const w = span(i);
        for (let r = 0, hit = false; !hit; r++)
          for (let c = 0; c + w <= cols && !hit; c++) {
            let free = true;
            for (let y = r; y < r + w; y++) for (let x = c; x < c + w; x++) free &&= !used[y * cols + x];
            if (!free) continue;
            for (let y = r; y < r + w; y++) for (let x = c; x < c + w; x++) used[y * cols + x] = 1;
            at[i] = [c, r, w]; rows = Math.max(rows, r + w); hit = true;
          }
      }
      return { at, rows, cols };
    };
    let best = null;
    for (let cols = 2; cols <= 24; cols++) {
      const p = pack(cols), cell = W / cols;
      best = { ...p, cell };
      if (cell * p.rows <= H) break;
    }
    const gap = 3, ox = 0, h = best.cell * best.rows;
    this.canvas.style.height = `${h}px`;
    this.canvas.width = Math.round(W * dpr); this.canvas.height = Math.round(h * dpr);
    this.tiles = new Float32Array(4 * MAX);
    this.rects = [];
    this.sessions.forEach((s, i) => {
      const [c, r, w] = best.at[i], half = best.cell * w / 2 - gap / 2;
      const cx = ox + (c + w / 2) * best.cell, cy = (r + w / 2) * best.cell;
      this.rects[i] = [cx - half, cy - half, cx + half, cy + half];
      this.tiles.set([cx * dpr, cy * dpr, half * dpr, 0], 4 * i);
    });
    this.dpr = dpr; this.mid = null;
  }

  // 中心と大きさは最初の座標から決めて、粒子が流れたときだけゆっくり追いかける
  frame(pos) {
    const first = !this.mid;
    if (first) this.mid = new Float32Array(4 * MAX);
    this.sessions.forEach((s, i) => {
      let c = [0, 0, 0];
      const per = s.box.slice(3);
      for (let a = s.begin; a < s.begin + s.n; a++) for (let d = 0; d < 3; d++) c[d] += pos[3 * a + d];
      c = c.map((v, d) => per[d] ? s.box[d] / 2 : v / s.n);
      const k = first ? 1 : 0.05;
      for (let d = 0; d < 3; d++) this.mid[4 * i + d] += k * (c[d] - this.mid[4 * i + d]);
      if (first) {
        let r = 0;
        for (let a = s.begin; a < s.begin + s.n; a++)
          r = Math.max(r, Math.hypot(pos[3 * a] - c[0], pos[3 * a + 1] - c[1], (pos[3 * a + 2] - c[2])));
        const half = this.tiles[4 * i + 2];
        this.tiles[4 * i + 3] = half * 0.96 / Math.max(r + 1.5, 5.6);
      }
    });
  }

  /** state: [phase, steps] x 系。dt は実時間の経過 [s]。 */
  draw({ pos, state, dt, colors }) {
    if (!this.sessions.length) return;
    if (!this.tiles) this.place();
    if (!this.tiles) return;
    this.frame(pos);
    // 点滅させないように、計算中の割合を時間方向にならしてから色にする
    const k = 1 - Math.exp(-dt / 0.28);
    this.sessions.forEach((s, i) => {
      this.act[i] += k * ((state[2 * i] === 2 ? 1 : 0) - this.act[i]);
      const target = i * 0.9 + state[2 * i + 1] * STEP_ANGLE;
      this.angle[i] += (1 - Math.exp(-dt / 0.12)) * (target - this.angle[i]);
      this.mid[4 * i + 3] = this.angle[i];
    });
    if (!this.ok) return;
    const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.pt); gl.bindVertexArray(this.empty);
    gl.uniform4fv(this.ut.uTile, this.tiles); gl.uniform1fv(this.ut.uAct, this.act);
    gl.uniform2f(this.ut.uView, W, H); gl.uniform1f(this.ut.uR, 5 * this.dpr);
    gl.uniform3fv(this.ut.uBase, rgb(colors.tile)); gl.uniform3fv(this.ut.uHot, rgb(colors.hot));
    gl.drawArrays(gl.TRIANGLES, 0, 6 * this.sessions.length);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.useProgram(this.pa); gl.bindVertexArray(this.vao);
    gl.uniform4fv(this.ua.uTile, this.tiles); gl.uniform4fv(this.ua.uMid, this.mid);
    gl.uniform2f(this.ua.uView, W, H); gl.uniform1f(this.ua.uRim, colors.rim);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bp); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.POINTS, 0, this.total);
  }

  /** 画面座標 (canvas 左上基準の CSS px) にある系の番号。なければ -1 */
  hit(x, y) { return this.rects ? this.rects.findIndex(r => x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]) : -1; }
}
