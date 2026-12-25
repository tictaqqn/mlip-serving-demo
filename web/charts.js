// 図表の部品。横棒は HTML、折れ線は SVG で描く。
import { el, num, tip } from './ui.js';

const NS = 'http://www.w3.org/2000/svg';
const s = (tag, a = {}, text) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); if (text != null) e.textContent = text; return e; };

/** 積み上げ横棒。rows: [{label, note, parts:[{name, value, color}], text, sub}] */
export function bars(host, rows, { max, unit, fmt }) {
  host.classList.add('rows');
  host.replaceChildren(...rows.map(r => {
    const total = r.parts.reduce((a, p) => a + p.value, 0), box = el('div', { tabIndex: 0, role: 'img', ariaLabel: `${r.label} ${fmt(total)} ${unit}` });
    box.style.width = `calc((100% - 9.5em) * ${Math.min(1, total / max)})`;
    for (const p of r.parts) if (p.value > 0) { const i = el('i'); i.style.background = p.color; i.style.flex = `${p.value} 1 0`; box.append(i); }
    const lines = [`${fmt(total)} ${unit}`, r.label, ...(r.parts.length > 1 ? r.parts.map(p => `${p.name} ${fmt(p.value)}`) : [])];
    const show = e => tip(e, lines);
    box.addEventListener('pointermove', show); box.addEventListener('pointerleave', () => tip());
    box.addEventListener('focus', () => { const q = box.getBoundingClientRect(); show({ clientX: q.left, clientY: q.bottom }); }); box.addEventListener('blur', () => tip());
    return el('div', { class: 'row' }, el('p', {}, r.label, r.note ? el('small', {}, r.note) : null),
      el('div', { class: 'track' }, box, el('b', {}, r.text, r.sub ? el('small', {}, ` ${r.sub}`) : null)));
  }));
}

/** 折れ線。series: [{name, color, width?, label?, pts:[[x, y]]}] */
export function lines(host, series, { height = 300, x, y }) {
  host.replaceChildren();
  const svg = s('svg', { class: 'chart', height, role: 'img', 'aria-label': `${y.title} (横軸 ${x.title})` });
  host.append(svg);
  const lx = x.log ? Math.log2 : v => v;
  const draw = () => {
    const W = svg.clientWidth || 600, m = { l: 52, r: x.right ?? 16, t: 26, b: 44 }, w = W - m.l - m.r, h = height - m.t - m.b;
    svg.setAttribute('viewBox', `0 0 ${W} ${height}`);
    svg.replaceChildren();
    const X = v => m.l + (lx(v) - lx(x.min)) / (lx(x.max) - lx(x.min)) * w, Y = v => m.t + (1 - (v - y.min) / (y.max - y.min)) * h;
    for (const t of y.ticks) {
      svg.append(s('line', { x1: m.l, x2: m.l + w, y1: Y(t), y2: Y(t), stroke: t === 0 && y.min < 0 ? 'var(--sub)' : 'var(--line)' }));
      svg.append(s('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end' }, y.fmt(t)));
    }
    const every = Math.ceil(x.ticks.length / Math.max(3, Math.floor(w / 58)));
    x.ticks.forEach((t, i) => { if (i % every === 0) svg.append(s('text', { x: X(t), y: height - m.b + 20, 'text-anchor': 'middle' }, x.fmt(t))); });
    svg.append(s('text', { x: m.l + w, y: height - 6, 'text-anchor': 'end' }, x.title), s('text', { x: 0, y: 13 }, y.title));
    for (const q of series) {
      svg.append(s('polyline', { points: q.pts.map(p => `${X(p[0]).toFixed(1)},${Y(Math.max(y.min, Math.min(y.max, p[1]))).toFixed(1)}`).join(' '), fill: 'none', stroke: q.color, 'stroke-width': q.width ?? 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      if (q.dots) for (const p of q.pts) svg.append(s('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: q.color, stroke: 'var(--bg)', 'stroke-width': 2 }));
      if (q.label) { const p = q.pts.at(-1); svg.append(s('text', { x: X(p[0]) + 8, y: Y(Math.max(y.min, Math.min(y.max, p[1]))) + 4 + (q.dy ?? 0), class: 'ink' }, q.label)); }
    }
    const cross = s('line', { y1: m.t, y2: m.t + h, stroke: 'var(--sub)', visibility: 'hidden' }), pad = s('rect', { x: m.l, y: m.t, width: w, height: h, fill: 'transparent' });
    svg.append(cross, pad);
    const all = [...new Set(series.flatMap(q => q.pts.map(p => p[0])))].sort((a, b) => a - b);
    pad.addEventListener('pointermove', e => {
      const px = e.clientX - svg.getBoundingClientRect().left, v = all.reduce((a, b) => Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a);
      cross.setAttribute('x1', X(v)); cross.setAttribute('x2', X(v)); cross.setAttribute('visibility', 'visible');
      const at = q => q.pts.reduce((a, b) => Math.abs(b[0] - v) < Math.abs(a[0] - v) ? b : a)[1];
      tip(e, [`${x.fmt(v)} ${x.unit ?? ''}`, ...series.map(q => `${q.name} ${y.tip ? y.tip(at(q)) : y.fmt(at(q))}`)]);
    });
    pad.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip(); });
  };
  const ro = new ResizeObserver(draw);
  ro.observe(svg);
}

export function legend(host, items, line = false) {
  host.className = line ? 'legend lines' : 'legend';
  host.replaceChildren(...items.map(([name, color]) => el('span', { '--c': color }, name)));
}

export function table(host, head, rows, numeric = []) {
  const cls = i => numeric.includes(i) ? 'n' : '';
  host.classList.add('scroll');
  host.replaceChildren(el('table', { class: 'stackt' },
    el('thead', {}, el('tr', {}, ...head.map((t, i) => el('th', { class: cls(i) }, t)))),
    el('tbody', {}, ...rows.map(r => el('tr', {}, ...r.map((t, i) => { const c = el('td', { class: cls(i) }, t); c.dataset.l = head[i]; return c; }))))));
}
export { num };
