// GPU ごとの時間の使い方を帯で描く。灰色が起動の固定費、銅色が計算、赤がメモリ不足での無駄。

export class Timeline {
  constructor(canvas) { this.canvas = canvas; this.reset(); }

  reset() { this.batches = []; this.view = null; this.from = null; }

  add(list, now) {
    this.from ??= now;
    this.batches.push(...list);
    const cut = now - 4000;
    if (this.batches.length > 3000 || (this.batches[0]?.t1 ?? 0) < cut - 2000) this.batches = this.batches.filter(b => b.t1 > cut);
  }

  /** span: 表示する長さ [ms]。live なら流し続け、そうでなければ hold 秒ごとに切り出し直す (記録が span ぶんたまるまでは流す) */
  draw({ now, devices, span, live, hold = 2, wall, colors }) {
    const c = this.canvas, dpr = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); this.view = null; }
    const key = `${devices}|${span}|${colors.ink}`;
    const full = this.from != null && now - this.from >= span;
    if (!live && full && this.view?.full && this.view.key === key && wall - this.view.wall < hold * 1000 && now >= this.view.end) return;
    this.view = { end: now, wall, key, full };
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const axis = 18, lane = (H - axis) / devices, bar = Math.min(24, lane - 6), t0 = now - span, X = t => (t - t0) / span * W;
    g.font = `13px ${colors.font}`; g.textBaseline = 'middle';
    this.geo = { t0, span, W, lane, bar, devices };
    for (let d = 0; d < devices; d++) {
      const y = d * lane + (lane - bar) / 2;
      g.fillStyle = colors.tile; g.fillRect(0, y, W, bar);
      for (const b of this.batches) {
        if (b.dev !== d || b.t1 < t0 || b.t0 > now) continue;
        const a = Math.max(0, X(b.t0)), e = Math.min(W, X(Math.min(b.t1, now)));
        if (b.oom) { g.fillStyle = colors.bad; g.fillRect(a, y, Math.max(1, e - a - 1), bar); continue; }
        const m = Math.min(e, Math.max(a, X(b.t0 + b.overhead)));
        g.fillStyle = colors.fixed; g.fillRect(a, y, Math.max(0, m - a), bar);
        // 計算の部分は、依頼ごとの分量で区切る
        g.fillStyle = colors.work; g.fillRect(m, y, Math.max(0, e - m), bar);
        const x0 = X(b.t0 + b.overhead), w = X(b.t1) - x0, total = b.items.reduce((s, i) => s + i[2], 0) || 1;
        g.fillStyle = colors.bg; g.globalAlpha = 0.6;
        let x = x0;
        for (const it of b.items.slice(0, -1)) {
          const q = w * it[2] / total;
          x += q;
          if (q > 2 && x > m && x < e) g.fillRect(x - 0.5, y, 1, bar);
        }
        g.globalAlpha = 1;
        if (e - a > 4) g.clearRect(e - 1, y, 1.5, bar);   // バッチの切れ目。短いバッチで入れると帯が消えてしまう
      }
    }
    g.fillStyle = colors.sub;
    const step = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(q => span / q <= 5) ?? 1000;
    for (let t = 0; t <= span; t += step) {
      const x = W - t / span * W, s = t ? `-${t}` : '0 ms';
      g.textAlign = t === 0 ? 'right' : t === span ? 'left' : 'center';
      g.fillText(s, x, H - axis / 2 + 2);
    }
  }

  hit(x, y) {
    const v = this.geo;
    if (!v) return null;
    const d = Math.floor(y / v.lane), t = v.t0 + x / v.W * v.span;
    return this.batches.find(b => b.dev === d && t >= b.t0 && t <= b.t1) ?? null;
  }
}
