// 画面の小さな部品

export const $ = id => document.getElementById(id);

export function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === 'class' ? (e.className = v) : k.startsWith('--') ? e.style.setProperty(k, v) : k in e && k !== 'list' ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids.filter(k => k != null));
  return e;
}

/** ラジオボタンでできた切り替え。options: [[値, 表示]] */
export function segmented(host, name, options, value, onChange) {
  host.classList.add('seg');
  host.setAttribute('role', 'radiogroup');
  host.replaceChildren(...options.map(([v, text]) => {
    const input = el('input', { type: 'radio', name, id: `${name}-${v}`, value: String(v), checked: v === value });
    input.addEventListener('change', () => input.checked && onChange(v));
    return el('label', {}, input, el('span', {}, text));
  }));
  return v => { const i = $(`${name}-${v}`); if (i) i.checked = true; };
}

/** スライダー。map で目盛りを実際の値に変換する (対数目盛り用) */
export function slider(id, { map = x => x, inv = x => x, fmt = String, value, onInput }) {
  const input = $(id), out = $(`${id}-out`);
  const show = () => { out.textContent = fmt(map(+input.value)); };
  const set = v => { input.value = inv(v); show(); };
  input.addEventListener('input', () => { show(); onInput(map(+input.value)); });
  set(value);
  return set;
}

export const num = (v, d = 0) => Number.isFinite(v) ? v.toLocaleString('ja-JP', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–';
/** 桁数を自動で決める */
export const sig = v => !Number.isFinite(v) ? '–' : v >= 100 ? num(v) : v >= 10 ? num(v, 1) : num(v, 2);

/** CSS 変数の色を #rrggbb で返す。light-dark() を解決した値がほしいので、一度要素に当てて読む */
export function cssColor(name) {
  probe.style.color = `var(--${name})`;
  const m = getComputedStyle(probe).color.match(/[\d.]+/g).map(Number);
  return '#' + m.slice(0, 3).map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
}
export function palette() {
  const s = getComputedStyle(document.documentElement), g = cssColor;
  const dark = parseInt(g('bg').slice(1, 3), 16) < 128;
  return { ink: g('ink'), sub: g('sub'), line: g('line'), bg: g('bg'), tile: g('tile'), hot: g('hot'), work: g('work'), fixed: g('fixed'), bad: g('bad'),
           s1: g('s1'), s2: g('s2'), s3: g('s3'), s4: g('s4'), rim: dark ? 0.5 : 0.42, dark, font: s.getPropertyValue('--font') || 'sans-serif' };
}
const probe = el('span', { hidden: false });
probe.style.display = 'none';
document.documentElement.append(probe);

/** 画面共通の吹き出し */
const tipBox = el('div', { id: 'tip', role: 'status' });
document.body.append(tipBox);
export function tip(ev, lines) {
  if (!lines) { tipBox.classList.remove('on'); return; }
  tipBox.replaceChildren(...lines.map((l, i) => el(i ? 'span' : 'b', {}, l)));
  tipBox.classList.add('on');
  const w = tipBox.offsetWidth, h = tipBox.offsetHeight;
  tipBox.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, ev.clientX + 14))}px`;
  tipBox.style.top = `${ev.clientY + 18 + h > innerHeight ? ev.clientY - h - 12 : ev.clientY + 18}px`;
}
