// WASM にした C++ コアの読み込み。スケジューラ、シミュレータ、推論エンジンはネイティブ版と同じソース。
// ブラウザの Worker からも、Node (検証スクリプト) からも使う。

/** @param {BufferSource|Response|Promise<Response>} wasm  @param {ArrayBuffer} weights  @param {number} intervals フィルタ表の区間数 */
export async function loadCore(wasm, weights, intervals = 512) {
  let mem;
  const view = () => new DataView(mem.buffer);
  const wasi = {
    clock_time_get: (_id, _prec, out) => (view().setBigUint64(out, BigInt(Math.round(performance.now() * 1e6)), true), 0),
    fd_write: () => 0, fd_seek: () => 0, fd_close: () => 0,
  };
  const imports = { wasi_snapshot_preview1: new Proxy(wasi, { get: (t, k) => t[k] ?? (() => 0) }) };
  const src = await wasm;
  const bytes = src instanceof ArrayBuffer || ArrayBuffer.isView(src) ? src : await src.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  const x = instance.exports;
  mem = x.memory;
  x._initialize?.();

  const put = (Type, data) => {
    const p = x.wasm_alloc(data.length * Type.BYTES_PER_ELEMENT);
    new Type(mem.buffer, p, data.length).set(data);
    return p;
  };
  const p = put(Uint8Array, new Uint8Array(weights));
  const ok = x.init(p, weights.byteLength, intervals);
  x.wasm_free(p);
  if (!ok) throw new Error('重みファイルの形式が違います');

  return {
    x,
    // メモリは伸びると ArrayBuffer が差し替わるので、毎回作り直して返す
    f32: (ptr, n) => new Float32Array(mem.buffer, ptr, n),
    f64: (ptr, n) => new Float64Array(mem.buffer, ptr, n),
    i32: (ptr, n) => new Int32Array(mem.buffer, ptr, n),
    u8: (ptr, n) => new Uint8Array(mem.buffer, ptr, n),
    text(ptr) {
      const b = new Uint8Array(mem.buffer);
      let e = ptr;
      while (b[e]) e++;
      return new TextDecoder().decode(b.slice(ptr, e));
    },
    /** 1 系を評価する (検証用)。kernel: 0 ref-f64, 1 ref-f32, 2 simd-f32, 3 table-f64, 4 table-f32 */
    evaluate(kernel, { pos, z, box, periodic }) {
      const n = z.length;
      const a = put(Float64Array, pos), b = put(Uint8Array, z), c = put(Float64Array, box), d = put(Int32Array, periodic);
      const f = x.wasm_alloc(24 * n);
      const energy = x.evaluate(kernel, n, a, b, c, d, f);
      const force = new Float64Array(mem.buffer, f, 3 * n).slice();
      for (const q of [a, b, c, d, f]) x.wasm_free(q);
      return { energy, force };
    },
    /** WebGPU 版に渡す重みと表。並びは src/wasm/bindings.cpp の gpu_blob を参照 */
    gpuBlob(k = intervals) {
      const n = x.gpu_blob(k, 0, 0);
      const o = x.wasm_alloc(4 * n), m = x.wasm_alloc(40);
      x.gpu_blob(k, o, m);
      const data = new Float32Array(mem.buffer, o, n).slice();
      const [head, knots, invH, uMin, cutoff] = new Float64Array(mem.buffer, m, 5);
      x.wasm_free(o), x.wasm_free(m);
      return { data, head, knots, invH, uMin, cutoff };
    },
  };
}
