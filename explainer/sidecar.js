// The geometry sidecar explainer (#sx in post_template.html), played live in the page, in the style of geometry.js.
//
// One story on one stage, a piece at a time:
// 1. one training GPU: the generator, the sample it has just made, and what getting g needs (the decoder and
//    VGGT-Omega, run forwards and then backwards), which would share this GPU's memory with training;
// 2. the decoder and VGGT-Omega move to a second GPU, the sidecar, and only the finished sample crosses over;
// 3. the sidecar scores the sample (the compass of geometry.js: the video's camera against the head's), runs
//    backwards, and sends back only g;
// 4. the same update as a two-lane timeline with one playhead: the training GPU trains on four data batches while the
//    sidecar scores, then re-runs its drawn step with g and updates theta;
// 5. eight training GPUs, eight workers.
//
// Every visual is a pure function of the story time t (render(t)); the controls only move t. The story's lines are the
// .gx-lede elements of #sx: each has an id (data-id) and a length in seconds (data-dur), and the choreography below
// refers to them by id and by seconds into the line. The controls are geometry.js's: the arrows step a line back or
// forward (a step plays that line and holds), the seek bar has one segment per line grouped into the .gx-part
// buttons, and it plays only while on screen, loops after a pause, and starts paused for readers who ask for reduced
// motion. ?sx=<seconds> opens it paused at that time; window.sxSeek(seconds) does the same from a test.
(() => {
    'use strict';
    const root = document.getElementById('sx');
    if (!root || !window.katex) return;
    const NS = 'http://www.w3.org/2000/svg';
    const W = 960, H = 380;
    const COL = { video: '#1d4ed8', motion: '#047857', model: '#6d28d9', grad: '#dc2626', ink: '#1f2328',
        muted: '#6b7280', rule: '#cbd5e1', faint: '#e5e7eb', side: '#475569', warn: '#d97706' };
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // ---------- helpers ----------
    const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
    const lerp = (a, b, p) => a + (b - a) * p;
    const ease = p => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
    const rad = d => d * Math.PI / 180;

    // ---------- the story's lines and their times ----------
    const LINES = [...root.querySelectorAll('.gx-lede')].map(el => ({ id: el.dataset.id, dur: +el.dataset.dur, el, beat: el.closest('.gx-beat') }));
    const S = {}, IDX = {};
    let total = 0;
    LINES.forEach((l, i) => { l.t0 = total; S[l.id] = total; IDX[l.id] = i; total += l.dur; l.t1 = total; });
    const TOTAL = total, LOOP_HOLD = 4;
    const at = (id, a = 0) => S[id] + a;                                        // story time of line id's second a
    const P = (t, id, a, b) => clamp((t - S[id] - a) / (b - a));               // progress through line id's seconds a..b
    const lineAt = t => { let i = 0; while (i < LINES.length - 1 && t >= LINES[i].t1) i++; return i; };

    // ---------- the stage ----------
    const stage = root.querySelector('.gx-stage');
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('aria-hidden', 'true');
    stage.appendChild(svg);
    const mathLayer = document.createElement('div');
    mathLayer.className = 'gx-math';
    mathLayer.setAttribute('aria-hidden', 'true');
    stage.appendChild(mathLayer);
    const fit = () => { mathLayer.style.transform = `scale(${stage.clientWidth / W})`; };
    new ResizeObserver(fit).observe(stage);
    fit();

    const el = (tag, attrs = {}, parent = svg) => {
        const e = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
        parent.appendChild(e);
        return e;
    };
    const set = (e, attrs) => { for (const [k, v] of Object.entries(attrs)) { const s = typeof v === 'number' ? v.toFixed(2) : v; if (e._a?.[k] !== s) { e.setAttribute(k, s); (e._a ||= {})[k] = s; } } };
    const op = (e, o) => set(e, { opacity: clamp(o), display: o <= 0.001 ? 'none' : 'inline' });
    const move = (e, x, y) => set(e, { transform: `translate(${x.toFixed(2)},${y.toFixed(2)})` });
    const text = (parent, x, y, s, { size = 13, fill = COL.ink, anchor = 'middle', weight = 400 } = {}) => {
        const e = el('text', { x, y, 'font-size': size, fill, 'text-anchor': anchor, 'dominant-baseline': 'central', 'font-weight': weight }, parent);
        e.textContent = s;
        return e;
    };
    const defs = el('defs');
    for (const [name, c] of Object.entries(COL)) {
        const m = el('marker', { id: `sx-ah-${name}`, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 3.6, markerHeight: 3.6, orient: 'auto-start-reverse' }, defs);
        el('path', { d: 'M1,1 L9,5 L1,9 Z', fill: c, stroke: c, 'stroke-width': 1, 'stroke-linejoin': 'round' }, m);
    }
    const arrow = (parent, name, { width = 1.8, dash } = {}) => el('line', { stroke: COL[name], 'stroke-width': width, 'marker-end': `url(#sx-ah-${name})`, ...(dash ? { 'stroke-dasharray': dash } : {}) }, parent);
    const grow = (e, x1, y1, x2, y2, p, o = 1) => { op(e, p > 0.01 ? o : 0); set(e, { x1, y1, x2: lerp(x1, x2, p), y2: lerp(y1, y2, p) }); };

    // KaTeX labels, in a layer over the SVG in the same units.
    const tex = s => katex.renderToString(s, { throwOnError: false });
    const label = (html, size = 16, color = COL.ink, cls = '', layer = mathLayer) => {
        const d = document.createElement('div');
        d.className = `gx-m ${cls}`;
        d.style.fontSize = `${size}px`;
        d.style.color = color;
        d.innerHTML = html;
        layer.appendChild(d);
        return d;
    };
    const place = (d, x, y, o) => {
        const show = o > 0.001;
        if (d._show !== show) { d.style.display = show ? '' : 'none'; d._show = show; }
        if (!show) return;
        const key = `${x.toFixed(2)},${y.toFixed(2)}`;
        if (d._key !== key) { d.style.transform = `translate(${x.toFixed(2)}px, ${y.toFixed(2)}px) translate(-50%, -50%)`; d._key = key; }
        const o2 = clamp(o).toFixed(3);
        if (d._o !== o2) { d.style.opacity = o2; d._o = o2; }
    };

    // ---------- scene A: the training GPU and the sidecar ----------
    const TG = { x: 36, y: 56, w: 392, h: 262 }, SG = { x: 532, y: 56, w: 392, h: 262 };
    const gA = el('g');
    // Its KaTeX labels sit in their own layer, which moves with the scene's camera: close on the training GPU for the
    // first part, then back to show both GPUs.
    const labelsA = document.createElement('div');
    labelsA.className = 'gx-scene';
    mathLayer.appendChild(labelsA);
    const SHOTS = { solo: [TG.x - 22, TG.y - 18, TG.x + TG.w + 22, TG.y + TG.h + 18], both: [0, 0, W, H] };
    const camera = ([x0, y0, x1, y1]) => {
        const s = Math.min(W / (x1 - x0), H / (y1 - y0));
        return { s, tx: (W - s * (x1 - x0)) / 2 - s * x0, ty: (H - s * (y1 - y0)) / 2 - s * y0 };
    };
    const CAM = { solo: camera(SHOTS.solo), both: camera(SHOTS.both) };
    const gpu = (b, title) => {
        const g = el('g', {}, gA);
        el('rect', { x: b.x, y: b.y, width: b.w, height: b.h, rx: 12, fill: '#fafbfc', stroke: COL.rule, 'stroke-width': 1.6 }, g);
        text(g, b.x + 16, b.y + 25, title, { size: 16, weight: 650, anchor: 'start' });
        return g;
    };
    // The memory bar along a GPU's bottom edge: a frame, and segments that grow from the left. The shares are the
    // measured peaks over a B200's 192 GB: about 122 GB for the training rank and 83 GB (77.6 GiB) for a sidecar
    // worker, so on one GPU the two run about 7% past the end of the bar.
    const BAR_W = 316, BAR_H = 22, GEN_SHARE = 122 / 192, EXTRA_SHARE = 83 / 192;
    const memory = (b, parent) => {
        const x = b.x + 24, y = b.y + b.h - 46;
        text(parent, x, y - 10, 'memory', { size: 12.5, fill: COL.muted, anchor: 'start' });
        const frame = el('rect', { x, y, width: BAR_W, height: BAR_H, rx: 6, fill: '#fff', stroke: COL.rule, 'stroke-width': 1.5 }, parent);
        const seg = (fill, ink, name) => {
            const r = el('rect', { y: y + 2.5, height: BAR_H - 5, rx: 4, fill }, parent);
            const t = text(parent, 0, y + BAR_H / 2 + 0.5, name, { size: 12, fill: ink });
            return { r, t };
        };
        return { x, y, frame, seg };
    };
    const span = (s, x, w, o = 1) => { // a segment from x, w wide; its name shows once it fits
        op(s.r, w > 1 ? o : 0); set(s.r, { x, width: Math.max(w, 0.01) });
        op(s.t, clamp((w - 110) / 30) * o); set(s.t, { x: x + w / 2 });
    };

    const gTrain = gpu(TG, 'Training GPU');
    const memT = memory(TG, gTrain);
    const genSeg = memT.seg('#ddd6fe', '#4c1d95', 'generator');
    const extraSeg = memT.seg('#cbd5e1', '#1e293b', 'decoder + VGGT-Ω');
    const GEN_W = GEN_SHARE * (BAR_W - 5), EXTRA_W = EXTRA_SHARE * (BAR_W - 5);
    const overSeg = el('rect', { y: memT.y + 2.5, height: BAR_H - 5, rx: 4, fill: '#fca5a5', stroke: COL.grad, 'stroke-width': 1.4 }, gTrain);
    const overNote = text(gTrain, memT.x + 2.5 + GEN_W + 2 + EXTRA_W, memT.y - 10, 'out of memory', { size: 12.5, fill: COL.grad, anchor: 'end', weight: 650 });

    // the generator and its 50 steps
    const GEN = { x: 54, y: 120, w: 96, h: 58 };
    el('rect', { x: GEN.x, y: GEN.y, width: GEN.w, height: GEN.h, rx: 8, fill: '#f5f3ff', stroke: COL.model, 'stroke-width': 2 }, gTrain);
    text(gTrain, GEN.x + GEN.w / 2, GEN.y + 20, 'generator', { size: 14.5 });
    const fLabel = label(tex('f_\\theta'), 17, COL.model, '', labelsA);
    const NCELL = 10, cells = [];
    for (let k = 0; k < NCELL; k++) cells.push(el('rect', { x: GEN.x + k * (GEN.w + 1.5) / NCELL, y: GEN.y + GEN.h + 8, width: GEN.w / NCELL - 1.5, height: 6, rx: 1.5 }, gTrain));
    const stepsNote = text(gTrain, GEN.x + GEN.w / 2, GEN.y + GEN.h + 28, '50 steps, no gradients', { size: 12, fill: COL.muted });
    const genArrow = arrow(gTrain, 'model');

    const gSide = gpu(SG, 'Sidecar GPU');
    const memS = memory(SG, gSide);
    const sideSeg = memS.seg('#cbd5e1', '#1e293b', 'decoder + VGGT-Ω');
    const wire = arrow(gA, 'ink');
    const wireNote = text(gA, (TG.x + TG.w + SG.x) / 2, 136, 'sample', { size: 12.5, fill: COL.muted });
    const backWire = arrow(gA, 'grad', { dash: '5 4' });

    // the two models that score the sample; they start on the training GPU and move to the sidecar
    const BW = 68, BHT = 44;
    const model = name => {
        const g = el('g', {}, gA);
        const r = el('rect', { x: 0, y: 0, width: BW, height: BHT, rx: 8, fill: '#f1f5f9', stroke: COL.side, 'stroke-width': 1.8 }, g);
        text(g, BW / 2, BHT / 2, name, { size: 14 });
        return { g, r };
    };
    const dec = model('decoder'), vggt = model('VGGT-Ω');
    const DEC_T = [250, 128], VG_T = [340, 128], DEC_S = [630, 107], VG_S = [720, 107];
    const lit = (m, back, o) => set(m.r, { stroke: back > 0.5 ? COL.grad : COL.side, 'stroke-dasharray': back > 0.5 ? '5 3' : 'none', 'stroke-width': 1.8 + 1.2 * o });
    // their arrows on the training GPU: forwards, then backwards (dashed)
    const tf1 = arrow(gA, 'ink'), tf2 = arrow(gA, 'ink'), tb1 = arrow(gA, 'grad', { dash: '4 3' }), tb2 = arrow(gA, 'grad', { dash: '4 3' });
    const backNote = text(gA, 300, 112, 'then backwards', { size: 12.5, fill: COL.grad });

    // the sample: the video tile over the motion tile
    const TILE = 46, MOT_H = 36, CARD_T = [176, 106], CARD_S = [556, 106];
    const VID_C = CARD_T[1] + TILE / 2, MOT_C = CARD_T[1] + TILE + 6 + MOT_H / 2;
    const clip = el('clipPath', { id: 'sx-tile' }, defs);
    el('rect', { x: 0, y: 0, width: TILE, height: TILE, rx: 5 }, clip);
    const gCard = el('g', {}, gA);
    const gTile = el('g', { 'clip-path': 'url(#sx-tile)' }, gCard);
    el('image', { href: 'explainer/frames.jpg', x: -8 * TILE, y: 0, width: 12 * TILE, height: TILE, preserveAspectRatio: 'none' }, gTile);
    el('rect', { x: 0, y: 0, width: TILE, height: TILE, rx: 5, fill: 'none', stroke: COL.video, 'stroke-width': 2.2 }, gCard);
    el('rect', { x: 0, y: TILE + 6, width: TILE, height: MOT_H, rx: 5, fill: '#ecfdf5', stroke: COL.motion, 'stroke-width': 2.2 }, gCard);
    { // a small walking figure in the motion tile
        const y0 = TILE + 6, J = { head: [25, y0 + 7], neck: [24, y0 + 12], hip: [22, y0 + 22], lk: [26, y0 + 28], lf: [24, y0 + 33], rk: [19, y0 + 28], rf: [15, y0 + 32], lh: [29, y0 + 20], rh: [18, y0 + 20] };
        for (const [a, b] of [['neck', 'hip'], ['hip', 'lk'], ['lk', 'lf'], ['hip', 'rk'], ['rk', 'rf'], ['neck', 'lh'], ['neck', 'rh']])
            el('line', { x1: J[a][0], y1: J[a][1], x2: J[b][0], y2: J[b][1], stroke: COL.motion, 'stroke-width': 2.2, 'stroke-linecap': 'round' }, gCard);
        el('circle', { cx: J.head[0], cy: J.head[1], r: 3.4, fill: COL.motion }, gCard);
    }
    const cardNote = text(gCard, TILE / 2, TILE + 6 + MOT_H + 14, 'sample', { size: 12.5, fill: COL.muted });

    // the sidecar's scoring: the head's camera, the compass, and the arrows forwards and backwards
    const CAL = { x: DEC_S[0], y: 158, w: VG_S[0] + BW - DEC_S[0], h: 36 };
    const gCal = el('g', {}, gA);
    const calRect = el('rect', { x: CAL.x, y: CAL.y, width: CAL.w, height: CAL.h, rx: 8, fill: '#f1f5f9', stroke: COL.side, 'stroke-width': 1.8 }, gCal);
    text(gCal, CAL.x + CAL.w / 2, CAL.y + CAL.h / 2, "the head's camera", { size: 14 });
    // The compass of geometry.js, smaller: the head seen from above, the direction it faces (the green arrow), the
    // camera VGGT-Omega reads from the video (the blue cone), and the angle between the two in red.
    const CX = 864, CY = 152, CR = 46;
    const gCompass = el('g', {}, gA);
    el('circle', { cx: CX, cy: CY, r: CR, fill: '#fafafa', stroke: COL.faint, 'stroke-width': 1.5 }, gCompass);
    const dir = (deg, r) => [CX + r * Math.sin(rad(deg)), CY - r * Math.cos(rad(deg))];
    const A_V = -24, A_H = 12;                                               // where the video's camera and the head point, in degrees
    const cone = el('path', { fill: COL.video, 'fill-opacity': 0.14, stroke: COL.video, 'stroke-width': 1.5 }, gCompass);
    const arc = el('path', { fill: 'none', stroke: COL.grad, 'stroke-width': 2.2 }, gCompass);
    const camH = arrow(gCompass, 'motion', { width: 2.4 });
    const gHead = el('g', { transform: `translate(${CX},${CY}) rotate(${A_H}) scale(0.62)` }, gCompass);
    el('path', { d: 'M-4.5,-14 L0,-20 L4.5,-14 Z', fill: '#e2e8f0', stroke: '#64748b', 'stroke-width': 1.2 }, gHead);
    el('circle', { r: 15, fill: '#f1f5f9', stroke: '#64748b', 'stroke-width': 1.4 }, gHead);
    el('rect', { x: -11, y: -14.5, width: 22, height: 4.2, rx: 2, fill: '#334155' }, gHead);
    const headName = text(gCompass, ...dir(A_H + 26, CR + 13), 'head', { size: 12.5, fill: COL.motion });
    const camName = text(gCompass, CX - 34, CY - CR - 6, 'camera', { size: 12.5, fill: COL.video, anchor: 'end' });   // clear of the cone and of VGGT-Omega's box
    text(gCompass, CX, CY + CR + 14, 'the head, from above', { size: 11, fill: COL.muted });
    const lossLabel = label(tex('\\mathcal{L}_{\\text{geom}}'), 15, COL.grad, '', labelsA);
    const sf = [0, 1, 2, 3, 4].map(() => arrow(gA, 'ink')), sb = [0, 1, 2, 3, 4].map(() => arrow(gA, 'grad', { dash: '4 3' }));
    // each hop: forwards from [x1, y1] to [x2, y2]; backwards the other way, a little lower
    const HOPS = [
        [CARD_S[0] + TILE + 3, VID_C, DEC_S[0] - 3, VID_C],                 // video -> decoder
        [DEC_S[0] + BW + 3, VID_C, VG_S[0] - 3, VID_C],                     // decoder -> VGGT-Omega
        [VG_S[0] + BW + 3, VID_C, CX - CR - 3, CY - 10],                    // VGGT-Omega -> compass
        [CARD_S[0] + TILE + 3, MOT_C, CAL.x - 3, MOT_C],                    // motion -> the head's camera
        [CAL.x + CAL.w + 3, MOT_C, CX - CR - 3, CY + 12],                   // the head's camera -> compass
    ];
    const gChipA = label(tex('g'), 17, COL.grad, 'gx-chip', labelsA);
    const G_DEF = 'g = \\dfrac{\\partial\\,\\mathcal{L}_{\\text{geom}}}{\\partial\\,\\text{sample}}';
    const gDefT = label(tex(G_DEF), 13.5, COL.grad, '', labelsA), gDefS = label(tex(G_DEF), 13.5, COL.grad, '', labelsA);

    // ---------- scene B: one update on two lanes ----------
    const gB = el('g');
    const LANE_T = 136, LANE_S = 250, LH = 54, TX0 = 176;
    text(gB, 36, LANE_T, 'Training GPU', { size: 15, weight: 650, anchor: 'start' });
    text(gB, 36, LANE_S, 'Sidecar GPU', { size: 15, weight: 650, anchor: 'start' });
    const slot = (x0, x1, lane, name, sub, color, fill) => {
        const y = lane - LH / 2, g = el('g', {}, gB);
        el('rect', { x: x0, y, width: x1 - x0, height: LH, rx: 8, fill: '#fff', stroke: COL.rule, 'stroke-width': 1.5 }, g);
        const done = el('rect', { x: x0, y, width: 0.01, height: LH, rx: 8, fill, stroke: color, 'stroke-width': 1.8 }, g);
        const t1 = text(g, (x0 + x1) / 2, sub ? lane - 9 : lane, name, { size: 14 });
        if (sub) text(g, (x0 + x1) / 2, lane + 10, sub, { size: 11.5, fill: COL.muted });
        return { x0, x1, done, t1 };
    };
    const filled = (s, x) => { const w = clamp(x - s.x0, 0, s.x1 - s.x0); op(s.done, w > 0.5 ? 1 : 0); set(s.done, { width: Math.max(w, 0.01) }); };
    const ROLL = slot(TX0, 372, LANE_T, 'make a sample', '50 steps, no gradients', COL.model, '#f5f3ff');
    const DATA = [0, 1, 2, 3].map(k => slot(382 + k * 72, 382 + k * 72 + 66, LANE_T, `data ${k + 1}`, null, COL.side, '#f1f5f9'));
    const RERUN = slot(676, 802, LANE_T, 're-run one step', 'with gradients', COL.model, '#f5f3ff');
    const UPD = slot(812, 908, LANE_T, 'update', null, COL.side, '#f1f5f9');
    const SCORE = slot(382, 640, LANE_S, 'score the sample', 'decode, VGGT-Ω, run backwards', COL.side, '#f1f5f9');
    const thetaLabel = label(tex('\\theta'), 16, COL.ink);
    text(gB, (TX0 + 372) / 2, LANE_S, 'idle', { size: 13, fill: COL.muted });
    text(gB, (650 + 908) / 2, LANE_S, 'idle', { size: 13, fill: COL.muted });
    const down = arrow(gB, 'ink'), up = arrow(gB, 'grad', { dash: '5 4' });
    const downNote = text(gB, 366, (LANE_T + LANE_S) / 2, 'sample', { size: 13, fill: COL.muted, anchor: 'end' });
    const gChipB = label(tex('g'), 17, COL.grad, 'gx-chip');
    const head = el('line', { stroke: '#2b6cb0', 'stroke-width': 2, 'stroke-linecap': 'round' }, gB);
    el('line', { x1: TX0, y1: 310, x2: 908, y2: 310, stroke: COL.muted, 'stroke-width': 1.3, 'marker-end': 'url(#sx-ah-muted)' }, gB);
    text(gB, 908, 327, 'time (not to scale)', { size: 12, fill: COL.muted, anchor: 'end' });

    // ---------- scene C: eight pairs ----------
    const gC = el('g');
    const ROWS = 8, RY = 60, RDY = 37, CHIP_H = 27, LX = [196, 366], RX = [594, 764];
    for (const X of [LX, RX]) el('rect', { x: X[0] - 22, y: RY - 20, width: X[1] - X[0] + 44, height: ROWS * RDY + 26, rx: 12, fill: '#fafbfc', stroke: COL.rule, 'stroke-width': 1.6 }, gC);
    text(gC, (LX[0] + LX[1]) / 2, RY - 36, 'Training node', { size: 16, weight: 650 });
    text(gC, (RX[0] + RX[1]) / 2, RY - 36, 'Sidecar node', { size: 16, weight: 650 });
    text(gC, W / 2, RY - 42, 'sample \u2192', { size: 12.5 });
    text(gC, W / 2, RY - 26, '\u2190 gradient', { size: 12.5, fill: COL.grad });
    const rows = [];
    for (let i = 0; i < ROWS; i++) {
        const y = RY + i * RDY, g = el('g', {}, gC);
        el('rect', { x: LX[0], y, width: LX[1] - LX[0], height: CHIP_H, rx: 7, fill: '#f5f3ff', stroke: COL.model, 'stroke-width': 1.6 }, g);
        text(g, (LX[0] + LX[1]) / 2, y + CHIP_H / 2, `training GPU ${i + 1}`, { size: 13 });
        el('rect', { x: RX[0], y, width: RX[1] - RX[0], height: CHIP_H, rx: 7, fill: '#f1f5f9', stroke: COL.side, 'stroke-width': 1.6 }, g);
        text(g, (RX[0] + RX[1]) / 2, y + CHIP_H / 2, `worker ${i + 1}`, { size: 13 });
        el('line', { x1: LX[1] + 4, y1: y + CHIP_H / 2, x2: RX[0] - 4, y2: y + CHIP_H / 2, stroke: COL.rule, 'stroke-width': 1.5 }, g);
        const out = el('rect', { y: y + CHIP_H / 2 - 5, width: 10, height: 10, rx: 2.5, fill: COL.ink }, g);
        const back = el('rect', { y: y + CHIP_H / 2 - 5, width: 10, height: 10, rx: 2.5, fill: COL.grad }, g);
        rows.push({ out, back });
    }

    // ---------- the scene at time t ----------
    const win = (t, t0, t1 = Infinity, f = 0.5) => clamp((t - t0) / f) * (t1 === Infinity ? 1 : clamp((t1 - t) / f));
    function render(t) {
        const oA = 1 - clamp((t - at('data', 0)) / 0.6);
        const oB = clamp((t - at('data', 0.3)) / 0.6) * (1 - clamp((t - at('pairs', 0)) / 0.5));
        const oC = clamp((t - at('pairs', 0.4)) / 0.6);
        op(gA, oA); op(gB, oB); op(gC, oC);
        const zoom = ease(P(t, 'move', 0, 1.5)), cam = { s: lerp(CAM.solo.s, CAM.both.s, zoom), tx: lerp(CAM.solo.tx, CAM.both.tx, zoom), ty: lerp(CAM.solo.ty, CAM.both.ty, zoom) };
        set(gA, { transform: `translate(${cam.tx.toFixed(2)},${cam.ty.toFixed(2)}) scale(${cam.s.toFixed(4)})` });
        const camCss = `translate(${cam.tx.toFixed(2)}px, ${cam.ty.toFixed(2)}px) scale(${cam.s.toFixed(4)})`;
        if (labelsA._t !== camCss) { labelsA.style.transform = camCss; labelsA._t = camCss; }
        // while the sidecar scores, the training GPU steps back; it returns when g does
        const trainO = lerp(1, 0.4, P(t, 'score', 0, 0.6) * (1 - P(t, 'return', 0.2, 0.9)));
        op(gTrain, trainO);

        // ---- scene A
        // the rollout, then the sample pops out of the generator
        const roll = P(t, 'finish', 0.5, 2.4);
        cells.forEach((c, k) => set(c, { fill: roll * NCELL > k ? COL.model : COL.faint }));
        op(stepsNote, P(t, 'finish', 0.3, 0.8));
        const born = P(t, 'finish', 2.4, 3.0), sent = ease(P(t, 'send', 0.9, 3.4));
        op(gCard, born);
        move(gCard, lerp(CARD_T[0] - 14 * (1 - ease(born)), CARD_S[0], sent), CARD_T[1]);
        op(cardNote, 1 - P(t, 'score', 0, 0.5));
        grow(genArrow, GEN.x + GEN.w + 3, VID_C + 21, CARD_T[0] - 4, VID_C + 21, born, 1 - P(t, 'send', 0.6, 1.2));
        place(fLabel, GEN.x + GEN.w / 2, GEN.y + 40, oA * trainO);

        // what g needs, on the training GPU; then the move to the sidecar
        const moved = ease(P(t, 'move', 1.6, 3.4));
        const needO = win(t, at('need', 0.3), at('move', 0.5), 0.5);
        op(dec.g, P(t, 'need', 0.3, 0.9)); op(vggt.g, P(t, 'need', 0.8, 1.4));
        move(dec.g, lerp(DEC_T[0], DEC_S[0], moved), lerp(DEC_T[1], DEC_S[1], moved));
        move(vggt.g, lerp(VG_T[0], VG_S[0], moved), lerp(VG_T[1], VG_S[1], moved));
        const ym = DEC_T[1] + BHT / 2;
        grow(tf1, CARD_T[0] + TILE + 4, ym - 5, DEC_T[0] - 4, ym - 5, P(t, 'need', 1.6, 2.1), needO);
        grow(tf2, DEC_T[0] + BW + 3, ym - 5, VG_T[0] - 4, ym - 5, P(t, 'need', 2.3, 2.8), needO);
        grow(tb2, VG_T[0] - 3, ym + 7, DEC_T[0] + BW + 4, ym + 7, P(t, 'need', 4.0, 4.5), needO);
        grow(tb1, DEC_T[0] - 3, ym + 7, CARD_T[0] + TILE + 5, ym + 7, P(t, 'need', 5.0, 5.5), needO);
        op(backNote, P(t, 'need', 3.6, 4.1) * needO);
        place(gDefT, (DEC_T[0] + VG_T[0] + BW) / 2, DEC_T[1] + BHT + 34, P(t, 'need', 5.5, 6.1) * needO * oA);
        // which models are running backwards (a dashed red outline), and which are busy
        const backV = Math.max(win(t, at('need', 3.6), at('move', 0.3), 0.3), win(t, at('back', 0.5), at('return', 1.0), 0.3));
        const backD = Math.max(win(t, at('need', 4.5), at('move', 0.3), 0.3), win(t, at('back', 1.2), at('return', 1.0), 0.3));
        lit(vggt, backV, Math.max(win(t, at('score', 2.0), at('score', 3.2), 0.3), backV));
        lit(dec, backD, Math.max(win(t, at('score', 0.8), at('score', 2.0), 0.3), backD));

        // memory: the generator's share, and the share the two models would take here
        const crowd = ease(P(t, 'overflow', 0.6, 2.4)) * (1 - ease(P(t, 'move', 1.6, 3.2)));
        span(genSeg, memT.x + 2.5, GEN_W);
        const x0 = memT.x + 2.5 + GEN_W + 2, end = x0 + EXTRA_W * crowd, edge = memT.x + BAR_W - 1;
        span(extraSeg, x0, EXTRA_W * crowd);
        const over = Math.max(0, end - edge);                    // the part past the end of the GPU's memory
        op(extraSeg.t, clamp((crowd - 0.75) / 0.2)); set(extraSeg.t, { x: (x0 + Math.min(end, edge)) / 2 });   // its name, in the part that fits
        op(overSeg, over > 0.5 ? 1 : 0); set(overSeg, { x: edge, width: Math.max(over, 0.01) });
        op(overNote, clamp(over / 8));
        set(memT.frame, { stroke: over > 0.5 ? COL.grad : COL.rule, 'stroke-width': over > 0.5 ? 2.2 : 1.5 });

        // the sidecar appears; the sample crosses; g comes back
        op(gSide, P(t, 'move', 0.7, 1.5));
        span(sideSeg, memS.x + 2.5, EXTRA_W * ease(P(t, 'move', 2.6, 4.0)));
        const wireO = P(t, 'send', 0, 0.6) * lerp(1, 0.35, P(t, 'score', 0, 0.6));
        grow(wire, TG.x + TG.w + 4, 150, SG.x - 5, 150, P(t, 'send', 0, 0.7), wireO);
        op(wireNote, wireO);

        // scoring on the sidecar: forwards along the two paths, into the compass
        const F = [P(t, 'score', 0.4, 0.9), P(t, 'score', 1.7, 2.1), P(t, 'score', 3.0, 3.5), P(t, 'score', 4.3, 4.7), P(t, 'score', 5.0, 5.5)];
        const scoreO = P(t, 'score', 0, 0.4);
        HOPS.forEach(([x1, y1, x2, y2], i) => { const up = i === 2 || i === 4 ? 0 : 4; grow(sf[i], x1, y1 - up, x2, y2 - up, F[i], scoreO); });
        op(gCal, P(t, 'score', 0.2, 0.8));
        const calBack = win(t, at('back', 0.9), at('return', 1.0), 0.3) > 0.5;
        set(calRect, { stroke: calBack ? COL.grad : COL.side, 'stroke-dasharray': calBack ? '5 3' : 'none', 'stroke-width': 1.8 + 1.2 * win(t, at('score', 4.5), at('score', 5.2), 0.3) });
        op(gCompass, P(t, 'score', 2.8, 3.4));
        // the video's camera opens as a cone, then the head's arrow, then the angle between them
        const pv = ease(P(t, 'score', 3.5, 4.1)), ph = P(t, 'score', 5.5, 6.1), rc = (CR - 3) * pv;
        const [c1x, c1y] = dir(A_V - 17, rc), [c2x, c2y] = dir(A_V + 17, rc), [hx, hy] = dir(A_H, CR - 8);
        set(cone, { d: `M${CX},${CY} L${c1x.toFixed(2)},${c1y.toFixed(2)} A${rc.toFixed(2)},${rc.toFixed(2)} 0 0 1 ${c2x.toFixed(2)},${c2y.toFixed(2)} Z` });
        op(cone, pv > 0.02 ? 1 : 0); op(camName, pv);
        grow(camH, CX, CY, hx, hy, ph); op(headName, ph);
        const pa = P(t, 'score', 6.2, 6.9), [ax, ay] = dir(A_V, 28), [bx, by] = dir(lerp(A_V, A_H, pa), 28);
        set(arc, { d: `M${ax.toFixed(2)},${ay.toFixed(2)} A28,28 0 0 1 ${bx.toFixed(2)},${by.toFixed(2)}` }); op(arc, pa > 0.02 ? 1 : 0);
        place(lossLabel, CX, CY + 28, pa * oA);
        // backwards, right to left along both paths, down to the sample; then g forms and travels home
        const Bk = [P(t, 'back', 1.9, 2.3), P(t, 'back', 1.2, 1.6), P(t, 'back', 0.4, 0.9), P(t, 'back', 1.9, 2.3), P(t, 'back', 0.4, 0.9)];
        const backO = 1 - P(t, 'return', 0.6, 1.2);
        HOPS.forEach(([x1, y1, x2, y2], i) => grow(sb[i], x2, y2 + 7, x1, y1 + 7, Bk[i], backO));
        const gBorn = P(t, 'back', 2.6, 3.2), gHome = ease(P(t, 'return', 0.8, 3.4));
        grow(backWire, SG.x - 4, 234, TG.x + TG.w + 5, 234, P(t, 'return', 0.2, 0.9));
        place(gChipA, lerp(CARD_S[0] + TILE / 2, GEN.x + GEN.w / 2, gHome), lerp(224, 234, clamp(gHome * 4)), gBorn * oA);
        place(gDefS, CARD_S[0] + TILE / 2 + 92, 226, P(t, 'back', 3.0, 3.6) * (1 - P(t, 'return', 0.5, 1.1)) * oA);

        // ---- scene B: the playhead crosses the update
        const sweep1 = P(t, 'data', 2.0, 6.6), sweep2 = P(t, 'rerun', 1.6, 3.6), sweep3 = P(t, 'rerun', 3.9, 5.2);
        const x = sweep3 > 0 ? lerp(UPD.x0, UPD.x1, sweep3) : sweep2 > 0 ? lerp(RERUN.x0, RERUN.x1, sweep2) : lerp(ROLL.x1, DATA[3].x1, sweep1);
        filled(ROLL, ROLL.x1);
        DATA.forEach(d => filled(d, sweep1 > 0 ? x : d.x0));
        filled(SCORE, sweep1 > 0 ? (sweep2 > 0 || sweep3 > 0 ? SCORE.x1 : x) : SCORE.x0);
        filled(RERUN, sweep3 > 0 ? RERUN.x1 : sweep2 > 0 ? x : RERUN.x0);
        filled(UPD, sweep3 > 0 ? x : UPD.x0);
        op(head, sweep1 > 0 && P(t, 'rerun', 5.2, 5.6) < 1 ? 1 : 0);
        set(head, { x1: x, y1: LANE_T - LH / 2 - 10, x2: x, y2: LANE_S + LH / 2 + 10 });
        grow(down, ROLL.x1 + 2, LANE_T + LH / 2 + 3, SCORE.x0 + 6, LANE_S - LH / 2 - 4, P(t, 'data', 0.9, 1.7));
        op(downNote, P(t, 'data', 0.9, 1.7));
        const rise = P(t, 'rerun', 0.3, 1.3);
        grow(up, SCORE.x1 + 2, LANE_S - LH / 2 - 3, RERUN.x0 + 8, LANE_T + LH / 2 + 4, rise);
        place(gChipB, lerp(SCORE.x1 + 2, RERUN.x0 + 8, 0.5) + 22, (LANE_T + LANE_S) / 2, rise * oB);
        place(thetaLabel, (UPD.x0 + UPD.x1) / 2 + 28, LANE_T, oB);
        set(UPD.t1, { x: (UPD.x0 + UPD.x1) / 2 - 8 });

        // ---- scene C: samples go out, gradients come back, pair by pair
        const tc = t - at('pairs', 0);
        rows.forEach((r, i) => {
            const u = ((tc * 0.45 + i * 0.37) % 2 + 2) % 2;            // 0..1: a sample crosses; 1..2: g returns
            const a = LX[1] + 6, b = RX[0] - 16;
            op(r.out, u < 1 ? win(u, 0, 1, 0.12) : 0); set(r.out, { x: lerp(a, b, ease(clamp(u))) });
            op(r.back, u >= 1 ? win(u - 1, 0, 1, 0.12) : 0); set(r.back, { x: lerp(b, a, ease(clamp(u - 1))) });
        });
    }

    // ---------- the controls (geometry.js's) ----------
    const beats = [...root.querySelectorAll('.gx-beat')];
    const partBtns = [...root.querySelectorAll('.gx-part')];
    const parts = partBtns.map(b => IDX[b.dataset.from]);
    const partOf = li => { let p = 0; parts.forEach((first, i) => { if (li >= first) p = i; }); return p; };
    const track = root.querySelector('.gx-track');
    const knob = document.createElement('div'); knob.className = 'gx-knob';
    const segs = [];
    parts.forEach((first, pi) => {
        const last = pi + 1 < parts.length ? parts[pi + 1] : LINES.length;
        const chap = document.createElement('div'); chap.className = 'gx-chap';
        let dur = 0;
        for (let i = first; i < last; i++) {
            const s = document.createElement('div'); s.className = 'gx-seg'; s.style.flexGrow = LINES[i].dur;
            const fill = document.createElement('i'); s.appendChild(fill);
            chap.appendChild(s); segs[i] = { s, fill }; dur += LINES[i].dur;
        }
        chap.style.flexGrow = dur; chap._dur = dur;
        partBtns[pi].style.flexGrow = dur;
        track.appendChild(chap);
    });
    track.appendChild(knob);
    const chaps = [...track.querySelectorAll('.gx-chap')];
    let t = 0, playing = !reduceMotion, stopAt = null, visible = false, last = null, dirty = true, dragging = false;
    const sizeParts = () => { // each chapter starts from its name's width, then grows by its length
        partBtns.forEach((b, i) => {
            b.style.flex = 'none'; const w = Math.ceil(b.scrollWidth) + 6;
            for (const e of [b, chaps[i]]) e.style.flex = `${chaps[i]._dur} 1 ${w}px`;
        });
        dirty = true;
    };
    const playBtn = root.querySelector('.gx-play');
    sizeParts();
    document.fonts?.ready.then(sizeParts);
    const param = new URLSearchParams(location.search).get('sx');
    if (param !== null) { t = clamp(+param, 0, TOTAL - 1e-3); playing = false; }
    else if (reduceMotion) t = LINES[0].t1 - 1e-3;
    const endOf = i => LINES[i].t1 - 1e-3;
    const go = (i, step) => { // to line i: a step plays it and holds (or shows its last frame, with reduced motion)
        i = clamp(i, 0, LINES.length - 1);
        if (reduceMotion) { t = endOf(i); playing = false; stopAt = null; }
        else { t = LINES[i].t0; playing = true; stopAt = step ? endOf(i) : null; }
        dirty = true;
    };
    const next = () => go(lineAt(t) + 1, true);
    const prev = () => { const i = lineAt(t); go(t - LINES[i].t0 > 1.5 && !reduceMotion ? i : i - 1, true); };
    root.querySelector('.gx-next').addEventListener('click', next);
    root.querySelector('.gx-prev').addEventListener('click', prev);
    partBtns.forEach((b, pi) => b.addEventListener('click', () => go(parts[pi], false)));
    root.querySelector('.gx-replay').addEventListener('click', () => go(parts[partOf(lineAt(t))], false));
    playBtn.addEventListener('click', () => {
        if (playing) { playing = false; } else { if (t >= TOTAL - 0.01) t = 0; playing = true; stopAt = null; }
        dirty = true;
    });
    const seekTo = clientX => {
        let best = null;
        segs.forEach(({ s }, i) => {
            const r = s.getBoundingClientRect(), f = clamp((clientX - r.left) / r.width), d = clientX < r.left ? r.left - clientX : clientX > r.right ? clientX - r.right : 0;
            if (!best || d < best.d) best = { d, t: LINES[i].t0 + f * LINES[i].dur };
        });
        t = clamp(best.t, 0, TOTAL - 1e-3); playing = false; stopAt = null; dirty = true;
    };
    track.addEventListener('pointerdown', e => { dragging = true; track.setPointerCapture(e.pointerId); track.classList.add('dragging'); seekTo(e.clientX); });
    track.addEventListener('pointermove', e => { if (dragging) seekTo(e.clientX); });
    const endDrag = () => { dragging = false; track.classList.remove('dragging'); };
    track.addEventListener('pointerup', endDrag);
    track.addEventListener('pointercancel', endDrag);
    track.addEventListener('keydown', e => {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { t = clamp(t + (e.key === 'ArrowLeft' ? -2 : 2), 0, TOTAL - 1e-3); playing = false; dirty = true; e.preventDefault(); e.stopPropagation(); }
    });
    // The keyboard's arrows step this story only while the focus is inside it (on the page they belong to #gx above).
    root.addEventListener('keydown', e => {
        if (e.metaKey || e.ctrlKey || e.altKey) return;
        if (e.key === 'ArrowRight') { next(); e.preventDefault(); e.stopPropagation(); }
        else if (e.key === 'ArrowLeft') { prev(); e.preventDefault(); e.stopPropagation(); }
    });
    new IntersectionObserver(es => { for (const e of es) { visible = e.intersectionRatio >= 0.35; last = null; } }, { threshold: [0, 0.35, 0.6] }).observe(stage);

    let shownLine = -1, shownPlaying = null;
    function ui() {
        const li = lineAt(Math.min(t, TOTAL - 1e-3));
        if (li !== shownLine) {
            LINES.forEach((l, i) => l.el.classList.toggle('on', i === li));
            beats.forEach(b => b.classList.toggle('on', b === LINES[li].beat));
            const pi = partOf(li);
            partBtns.forEach((b, i) => b.classList.toggle('on', i === pi));
            shownLine = li;
        }
        const tt = Math.min(t, TOTAL);
        LINES.forEach((l, i) => { const f = clamp((tt - l.t0) / l.dur); if (segs[i]._f !== f) { segs[i].fill.style.width = `${f * 100}%`; segs[i]._f = f; } });
        const s = segs[li].s, f = clamp((tt - LINES[li].t0) / LINES[li].dur);
        knob.style.left = `${s.offsetLeft + s.parentNode.offsetLeft + f * s.offsetWidth}px`;
        track.setAttribute('aria-valuenow', tt.toFixed(1));
        if (shownPlaying !== playing) {
            playBtn.classList.toggle('paused', !playing);
            playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
            shownPlaying = playing;
        }
    }
    track.setAttribute('aria-valuemin', 0); track.setAttribute('aria-valuemax', TOTAL.toFixed(1));
    function frameLoop(now) {
        if (visible && playing && last !== null) {
            t += Math.min(0.1, (now - last) / 1000);
            if (stopAt !== null && t >= stopAt) { t = stopAt; playing = false; stopAt = null; }
            if (t >= TOTAL + LOOP_HOLD) t = 0;
            dirty = true;
        }
        last = now;
        if (dirty && (visible || param !== null)) { render(Math.min(t, TOTAL - 1e-3)); ui(); dirty = false; }
        requestAnimationFrame(frameLoop);
    }
    window.sxTimes = LINES.map(l => [l.id, +l.t0.toFixed(3), +l.t1.toFixed(3)]);
    window.sxSeek = s => { t = clamp(s, 0, TOTAL - 1e-3); playing = false; render(t); ui(); return { line: LINES[lineAt(t)].id, total: TOTAL }; };
    render(Math.min(t, TOTAL - 1e-3)); ui();
    requestAnimationFrame(frameLoop);
})();
