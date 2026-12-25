import { Stage, DEFAULTS } from './stage.js';
import { $ } from './ui.js';
import * as lab from './lab.js';
import { SplitView } from './split.js';
import { connect } from './live.js';

const get = async (url, kind) => {
  const r = await fetch(new URL(url, import.meta.url));
  if (!r.ok) throw new Error(`${url} を読めません (${r.status})`);
  return r[kind]();
};
// 重みは base64 の JSON で配る (公開先が .bin を配信してくれないため)
const weights = async () => Uint8Array.from(atob((await get('./weights.json', 'json')).data), c => c.charCodeAt(0)).buffer;
const files = () => Promise.all([get('./core.wasm', 'arrayBuffer'), weights()]);

// 前回の設定を思い出す。壊れていたり、いまのつまみで選べない値だったりしたら、既定値に戻す。
const KEY = 'mlip-demo-2';
const among = (...v) => x => v.includes(x), within = (a, b) => x => x >= a && x <= b;
const VALID = { mix: among(0, 1, 2), devices: among(1, 2, 4), speed: among(1, 0.1), sessions: x => x >= 4 && x <= 64 && x % 4 === 0,
                alphaMs: within(0.2, 40), usPerAtom: within(0.1, 200), gapMs: within(0, 50), memAtoms: within(600, 8000) };
function restore(saved) {
  const s = structuredClone(DEFAULTS);
  try {
    const q = saved ?? JSON.parse(localStorage.getItem(KEY) ?? 'null');
    for (const k of Object.keys(VALID)) if (typeof q?.[k] === 'number' && VALID[k](q[k])) s[k] = q[k];
    q?.side?.forEach((x, i) => { if (['fifo', 'count', 'cost', 'resident'].includes(x?.policy) && s.side[i]) s.side[i] = { policy: x.policy, count: [4, 8, 16, 32].includes(x.count) ? x.count : 8 }; });
  } catch { /* 保存できない環境では既定値のまま */ }
  return s;
}

function start(saved) {
  // 狭い画面では表の見出しを隠すので、各マスに見出しを持たせておく
  const map = $('map'), head = [...map.querySelectorAll('th')].map(h => h.textContent);
  for (const r of map.tBodies[0].rows) [...r.cells].forEach((c, i) => { c.dataset.l = head[i]; });
  // 実測の図は、シミュレータが動かない環境でも見られるように先に描く
  for (const [name, draw, host] of [['kernel', lab.kernels, 'ladder'], ['nve', lab.drift, 'nve'], ['lanes', lab.lanes, 'lanes'], ['split', lab.split, 'split-chart'], ['server', lab.server, 'srv-core'], ['cuda', lab.cuda, 'cuda-msg']])
    get(`./data/${name}.json`, 'json').then(draw).catch(e => { console.warn(e); $(host).textContent = '測定値を読み込めなかった。再読み込みすると直ることがある。'; });
  connect().catch(e => console.warn(e));
  const state = restore(saved?.state);
  let stage;
  try { stage = new Stage(state, files()); } catch (e) {
    $('stage-msg').textContent = `シミュレータを動かせませんでした: ${e.message ?? e}`;
    $('bench-run').disabled = $('gpu-run').disabled = true;
    return;
  }
  stage.onsave = s => { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* 保存できなくても動く */ } };
  window.claude?.hot?.snapshot?.(() => ({ state }));
  new SplitView(files);
  lab.browserBench(stage);
  lab.gpu(stage, files);
}

const hot = window.claude?.hot;
hot?.ready ? hot.ready(start) : start(hot?.data);
