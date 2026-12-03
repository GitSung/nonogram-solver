// Nonogram solver for make.fun nonogram-solver-01.
//
// Approach:
//  1. Exact line solving: each row/column clue is a small automaton
//     (state = (run index, current run length)). Forward/backward reachable
//     sets over automaton states (bitsets with precomputed byte-image
//     tables) give every cell value forced by that line alone. Iterating
//     all lines to a fixpoint is generalized arc consistency.
//  2. Search, two engines sharing the line solver:
//     - DPLL with conflict-driven branching (branch inside the smallest
//       unknown component, activity bumped by conflicts, phase saving,
//       Luby restarts). Fast on small/medium puzzles.
//     - CDCL over cell variables: line propagations become reasons via
//       proof tracing on the automaton DP (minimal explanations), learned
//       clauses with LBD-based restarts and clause minimization. Stronger
//       on large puzzles where DPLL thrashes.
//  3. Deterministic work budgets (counted in line solves, never wall
//     clock): easy puzzles first, leftover budget flows to unsolved ones.
//     A format-valid fallback grid is written before search starts, and
//     overwritten whenever a verified solution is found.
//
// No randomness, no clock reads, no network: output is byte-identical
// across runs.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR || 'input';
const DEBUG = !!process.env.MAKEFUN_DEBUG;
const log = (...a) => { if (DEBUG) console.error(...a); };
const OUT = process.env.MAKEFUN_OUTPUT_DIR || 'output';

// ---------- line automaton with bitset transition tables ----------
function buildLine(clue) {
  const k = clue.length;
  const starts = [];
  let S = 0;
  for (let b = 0; b < k; b++) { starts.push(S); S += clue[b] + 1; }
  starts.push(S); S += 1;
  const id = (b, t) => starts[b] + t;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  for (let b = 0; b < k; b++) {
    t0[id(b, 0)] = id(b, 0);
    t1[id(b, 0)] = id(b, 1);
    for (let t = 1; t < clue[b]; t++) t1[id(b, t)] = id(b, t + 1);
    t0[id(b, clue[b])] = id(b + 1, 0);
  }
  t0[id(k, 0)] = id(k, 0);
  const accept = new Uint8Array(S);
  accept[id(k, 0)] = 1;
  if (k > 0) accept[id(k - 1, clue[k - 1])] = 1;
  const W = 4; // 128 states max (runs of 1: k<=35, S<=71 for n<=70)
  const pred = Array.from({ length: S }, () => []);
  for (let s = 0; s < S; s++) {
    if (t0[s] >= 0) pred[t0[s]].push([s, 0]);
    if (t1[s] >= 0) pred[t1[s]].push([s, 1]);
  }
  const img0 = [], img1 = [], rev0 = [], rev1 = [];
  for (let ch = 0; ch < W * 4; ch++) {
    const t0c = new Uint32Array(256 * W), t1c = new Uint32Array(256 * W);
    const r0 = new Uint32Array(256 * W), r1 = new Uint32Array(256 * W);
    for (let byte = 0; byte < 256; byte++) {
      for (let bit = 0; bit < 8; bit++) {
        if (!(byte >> bit & 1)) continue;
        const s = ch * 8 + bit;
        if (s >= S) continue;
        if (t0[s] >= 0) t0c[byte * W + (t0[s] >> 5)] |= 1 << (t0[s] & 31);
        if (t1[s] >= 0) t1c[byte * W + (t1[s] >> 5)] |= 1 << (t1[s] & 31);
        for (const [sp, v] of pred[s]) {
          const t = v ? r1 : r0;
          t[byte * W + (sp >> 5)] |= 1 << (sp & 31);
        }
      }
    }
    img0.push(t0c); img1.push(t1c); rev0.push(r0); rev1.push(r1);
  }
  const accMask = new Uint32Array(W);
  for (let s = 0; s < S; s++) if (accept[s]) accMask[s >> 5] |= 1 << (s & 31);
  return { S, t0, t1, accept, start: id(0, 0), img0, img1, rev0, rev1, pred, accMask };
}

// Shared line-solver scratch space (one puzzle at a time).
class LineKit {
  constructor(maxN) {
    this.F = new Uint32Array((maxN + 1) * 4);
    this.B = new Uint32Array((maxN + 1) * 4);
    this.cells = new Int8Array(maxN);
    this.out = new Int8Array(maxN);
    this.Fa = new Float64Array((maxN + 1) * 160);
    this.Ba = new Float64Array((maxN + 1) * 160);
  }
  // Forward/backward reachable state sets for line L over this.cells[0..n).
  lineFB(L, n) {
    const W = 4, F = this.F, B = this.B, cells = this.cells;
    F.fill(0, 0, (n + 1) * W); B.fill(0, 0, (n + 1) * W);
    F[L.start >> 5] |= 1 << (L.start & 31);
    for (let i = 0; i < n; i++) {
      const c = cells[i], base = i * W, nb = (i + 1) * W;
      for (let w = 0; w < W; w++) {
        const word = F[base + w];
        if (!word) continue;
        for (let byteI = 0; byteI < 4; byteI++) {
          const byte = (word >> (byteI * 8)) & 255;
          if (!byte) continue;
          const ch = w * 4 + byteI;
          if (c !== 1) { const t = L.img0[ch]; for (let k = 0; k < W; k++) F[nb + k] |= t[byte * W + k]; }
          if (c !== 0) { const t = L.img1[ch]; for (let k = 0; k < W; k++) F[nb + k] |= t[byte * W + k]; }
        }
      }
    }
    const last = n * W;
    let ok = false;
    for (let w = 0; w < W; w++) { B[last + w] = F[last + w] & L.accMask[w]; if (B[last + w]) ok = true; }
    if (!ok) return false;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], base = i * W, nb = (i + 1) * W;
      for (let w = 0; w < W; w++) {
        const word = B[nb + w];
        if (!word) continue;
        for (let byteI = 0; byteI < 4; byteI++) {
          const byte = (word >> (byteI * 8)) & 255;
          if (!byte) continue;
          const ch = w * 4 + byteI;
          if (c !== 1) { const t = L.rev0[ch]; for (let k = 0; k < W; k++) B[base + k] |= t[byte * W + k]; }
          if (c !== 0) { const t = L.rev1[ch]; for (let k = 0; k < W; k++) B[base + k] |= t[byte * W + k]; }
        }
      }
    }
    return true;
  }
  fBit(i, s) { return (this.F[i * 4 + (s >> 5)] >> (s & 31)) & 1; }
  bBit(i, s) { return (this.B[i * 4 + (s >> 5)] >> (s & 31)) & 1; }
  // Solve line: fills this.out with forced values (-1 unknown).
  // Returns false on contradiction.
  solveLine(L, n) {
    if (!this.lineFB(L, n)) return false;
    const W = 4, F = this.F, B = this.B, cells = this.cells, out = this.out;
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      if (c >= 0) { out[i] = c; continue; }
      const base = i * W, nb = (i + 1) * W;
      let can0 = false, can1 = false;
      for (let v = 0; v <= 1; v++) {
        const tabs = v ? L.img1 : L.img0;
        let hit = false;
        for (let w = 0; w < W && !hit; w++) {
          const word = F[base + w];
          if (!word) continue;
          for (let byteI = 0; byteI < 4; byteI++) {
            const byte = (word >> (byteI * 8)) & 255;
            if (!byte) continue;
            const t = tabs[w * 4 + byteI];
            for (let k = 0; k < W; k++) { if (t[byte * W + k] & B[nb + k]) { hit = true; break; } }
            if (hit) break;
          }
        }
        if (v === 0) can0 = hit; else can1 = hit;
      }
      if (!can0 && !can1) return false;
      out[i] = can0 && can1 ? -1 : can1 ? 1 : 0;
    }
    return true;
  }
  // Minimal explanations by proof tracing on the DP (used by CDCL).
  explainF(L, n, i, s, memo) {
    const key = i * L.S + s;
    if (memo[key]) return memo[key];
    const cells = this.cells;
    const acc = new Set();
    memo[key] = acc;
    if (i === 0) return acc;
    const c = cells[i - 1];
    for (const [sp, v] of L.pred[s]) {
      if (c >= 0 && c !== v) { acc.add(i - 1); continue; }
      if (!this.fBit(i - 1, sp)) { for (const x of this.explainF(L, n, i - 1, sp, memo)) acc.add(x); }
    }
    return acc;
  }
  explainB(L, n, i, s, memo, memoF) {
    const key = i * L.S + s;
    if (memo[key]) return memo[key];
    const { t0, t1, accept } = L;
    const cells = this.cells;
    const acc = new Set();
    memo[key] = acc;
    if (i === n) { if (accept[s]) { for (const x of this.explainF(L, n, n, s, memoF)) acc.add(x); } return acc; }
    const c = cells[i];
    for (let v = 0; v <= 1; v++) {
      const ns = v ? t1[s] : t0[s];
      if (ns < 0) continue;
      if (c >= 0 && c !== v) { acc.add(i); continue; }
      if (!this.bBit(i + 1, ns)) { for (const x of this.explainB(L, n, i + 1, ns, memo, memoF)) acc.add(x); }
    }
    return acc;
  }
  explainForced(L, n, pos, val) {
    const { S, t0, t1 } = L;
    const memoF = new Array((n + 1) * S), memoB = new Array((n + 1) * S);
    const acc = new Set();
    const tBad = val === 1 ? t0 : t1;
    for (let s = 0; s < S; s++) {
      const ns = tBad[s];
      if (ns < 0) continue;
      if (this.bBit(pos + 1, ns)) { for (const x of this.explainF(L, n, pos, s, memoF)) acc.add(x); }
      else { for (const x of this.explainB(L, n, pos + 1, ns, memoB, memoF)) acc.add(x); }
    }
    return [...acc];
  }
  explainConflict(L, n) {
    const { S, accept } = L;
    const memoF = new Array((n + 1) * S);
    const acc = new Set();
    for (let s = 0; s < S; s++) if (accept[s]) { for (const x of this.explainF(L, n, n, s, memoF)) acc.add(x); }
    return [...acc];
  }
  // Placement-count fractions per cell (root heuristics / phases).
  lineFrac(L, n) {
    const { S, t0, t1, accept, start } = L;
    const F = this.Fa, B = this.Ba, cells = this.cells;
    F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    F[start] = 1;
    for (let i = 0; i < n; i++) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const f = F[base + s];
        if (!f) continue;
        if (c !== 1 && t0[s] >= 0) F[nb + t0[s]] = Math.min(1e300, F[nb + t0[s]] + f);
        if (c !== 0 && t1[s] >= 0) F[nb + t1[s]] = Math.min(1e300, F[nb + t1[s]] + f);
      }
    }
    const last = n * S;
    let total = 0;
    for (let s = 0; s < S; s++) if (accept[s]) { B[last + s] = 1; total += F[last + s]; }
    if (!total) return null;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let b = 0;
        if (c !== 1 && t0[s] >= 0) b += B[nb + t0[s]];
        if (c !== 0 && t1[s] >= 0) b += B[nb + t1[s]];
        B[base + s] = Math.min(1e300, b);
      }
    }
    const frac = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const base = i * S, nb = (i + 1) * S;
      let num = 0;
      for (let s = 0; s < S; s++) if (t1[s] >= 0) num += F[base + s] * B[nb + t1[s]];
      frac[i] = Math.min(1, num / total);
    }
    return frac;
  }
}

// ---------- DPLL engine (v1-style recursive search) ----------
class DPLL {
  constructor(puz, kit) {
    this.W = puz.W; this.H = puz.H; this.N = puz.W * puz.H;
    this.kit = kit;
    this.rows = puz.rowLines; this.cols = puz.colLines;
    this.act = new Float64Array(this.N);
    this.phase = new Int8Array(this.N).fill(-1);
    this.bump = 1;
    this.work = 0;
    this.conflicts = 0;
    this.nodes = 0;
    this.nodeLimit = Infinity;
    this.budget = Infinity;
    this.restart = 1;
    this.base = null;
    this.parent = new Int32Array(this.N);
    this.qR = [];
    this.qC = [];
    this.inQR = new Uint8Array(this.H);
    this.inQC = new Uint8Array(this.W);
    this.conflictLine = null;
    // deterministic rng; seed rotates per solve slice for trajectory diversity
    this.rngState = 777;
    this.sliceCount = 0;
  }
  rnd() {
    let x = this.rngState;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this.rngState = x >>> 0;
    return this.rngState / 4294967296;
  }
  loadRow(g, r) { const { W } = this; const cells = this.kit.cells; const b = r * W; for (let c = 0; c < W; c++) cells[c] = g[b + c]; }
  loadCol(g, c) { const { W, H } = this; const cells = this.kit.cells; for (let r = 0; r < H; r++) cells[r] = g[r * W + c]; }
  // Propagate line constraints to fixpoint on grid g, seeded with rows/cols.
  propagate(g, seedRows, seedCols) {
    const { W, H } = this;
    this.qR.length = 0; this.qC.length = 0;
    this.inQR.fill(0); this.inQC.fill(0);
    for (const r of seedRows) if (!this.inQR[r]) { this.inQR[r] = 1; this.qR.push(r); }
    for (const c of seedCols) if (!this.inQC[c]) { this.inQC[c] = 1; this.qC.push(c); }
    while (this.qR.length || this.qC.length) {
      while (this.qR.length) {
        const r = this.qR.pop(); this.inQR[r] = 0;
        this.work++;
        this.loadRow(g, r);
        if (!this.kit.solveLine(this.rows[r], W)) { this.conflictLine = { kind: 'r', idx: r }; return false; }
        const out = this.kit.out, b = r * W;
        for (let c = 0; c < W; c++) {
          if (out[c] >= 0 && g[b + c] < 0) {
            g[b + c] = out[c];
            if (!this.inQC[c]) { this.inQC[c] = 1; this.qC.push(c); }
          }
        }
      }
      while (this.qC.length) {
        const c = this.qC.pop(); this.inQC[c] = 0;
        this.work++;
        this.loadCol(g, c);
        if (!this.kit.solveLine(this.cols[c], H)) { this.conflictLine = { kind: 'c', idx: c }; return false; }
        const out = this.kit.out;
        for (let r = 0; r < H; r++) {
          if (out[r] >= 0 && g[r * W + c] < 0) {
            g[r * W + c] = out[r];
            if (!this.inQR[r]) { this.inQR[r] = 1; this.qR.push(r); }
          }
        }
      }
    }
    return true;
  }
  bumpConflict(g) {
    const { W, H } = this;
    const cl = this.conflictLine;
    if (!cl) return;
    this.conflicts++;
    if (cl.kind === 'r') { const b = cl.idx * W; for (let c = 0; c < W; c++) if (g[b + c] >= 0) this.act[b + c] += this.bump; }
    else { for (let r = 0; r < H; r++) if (g[r * W + cl.idx] >= 0) this.act[r * W + cl.idx] += this.bump; }
    this.bump *= 1.05;
    if (this.bump > 1e100) { for (let i = 0; i < this.act.length; i++) this.act[i] *= 1e-100; this.bump *= 1e-100; }
  }
  // Connected components of unknown cells under row/column coupling.
  components(g) {
    const { W, H } = this;
    let unknownCount = 0;
    for (let i = 0; i < g.length; i++) if (g[i] < 0) unknownCount++;
    if (!unknownCount) return [];
    if (unknownCount > g.length * 0.45) {
      const all = [];
      for (let i = 0; i < g.length; i++) if (g[i] < 0) all.push(i);
      return [all];
    }
    const parent = this.parent;
    for (let i = 0; i < g.length; i++) parent[i] = g[i] < 0 ? i : -1;
    const find = x => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (let r = 0; r < H; r++) {
      let f = -1;
      for (let c = 0; c < W; c++) { const i = r * W + c; if (g[i] < 0) { if (f < 0) f = i; else { const a = find(f), b = find(i); if (a !== b) parent[a] = b; } } }
    }
    for (let c = 0; c < W; c++) {
      let f = -1;
      for (let r = 0; r < H; r++) { const i = r * W + c; if (g[i] < 0) { if (f < 0) f = i; else { const a = find(f), b = find(i); if (a !== b) parent[a] = b; } } }
    }
    const by = new Map();
    for (let i = 0; i < g.length; i++) {
      if (g[i] >= 0) continue;
      const rt = find(i);
      if (!by.has(rt)) by.set(rt, []);
      by.get(rt).push(i);
    }
    return [...by.values()].sort((a, b) => a.length - b.length);
  }
  search(g) {
    if (++this.nodes > this.nodeLimit || this.work > this.budget) return null;
    const { W, H } = this;
    const comps = this.components(g);
    if (!comps.length) return g;
    const comp = comps[0];
    const rowU = new Int32Array(H), colU = new Int32Array(W);
    for (const i of comp) { rowU[(i / W) | 0]++; colU[i % W]++; }
    let best = -1, bestScore = -Infinity;
    for (const i of comp) {
      const tight = 1 / (1 + Math.min(rowU[(i / W) | 0], colU[i % W]));
      const score = this.act[i] * 10 + tight * (1 + this.rnd() * 0.05);
      if (score > bestScore) { bestScore = score; best = i; }
    }
    const r = (best / W) | 0, c = best % W;
    let first = this.phase[best];
    if (first < 0) {
      this.loadRow(g, r); const frA = this.kit.lineFrac(this.rows[r], W); const fr = frA ? frA[c] : 0.5;
      this.loadCol(g, c); const fcA = this.kit.lineFrac(this.cols[c], H); const fc = fcA ? fcA[r] : 0.5;
      const p = fr * fc / (fr * fc + (1 - fr) * (1 - fc) + 1e-12);
      first = p >= 0.5 ? 1 : 0;
    }
    for (const v of [first, 1 - first]) {
      const gg = Int8Array.from(g);
      gg[best] = v; this.phase[best] = v;
      if (!this.propagate(gg, [r], [c])) { this.bumpConflict(gg); continue; }
      const res = this.search(gg);
      if (res) return res;
      if (this.nodes > this.nodeLimit || this.work > this.budget) return null;
    }
    return null;
  }
  luby(i) {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }
  // Resumable: run restarts until the work slice is spent.
  // Returns 'solved' | 'budget' | 'unsat'.
  solve(slice) {
    if (this.done) return this.done;
    const SEEDS = [777, 20240, 5150, 8675309, 424243, 13579];
    if (this.sliceCount > 0) this.rngState = SEEDS[this.sliceCount % SEEDS.length];
    this.sliceCount++;
    if (!this.base) {
      const g = new Int8Array(this.N).fill(-1);
      const allR = [...Array(this.H).keys()], allC = [...Array(this.W).keys()];
      if (!this.propagate(g, allR, allC)) { this.done = 'unsat'; return this.done; }
      this.base = g;
      if (!this.components(g).length) { this.grid = g; this.done = 'solved'; return this.done; }
    }
    const until = this.work + slice;
    this.budget = until;
    while (this.work <= until) {
      this.nodes = 0;
      this.nodeLimit = 100 * this.luby(this.restart);
      const res = this.search(Int8Array.from(this.base));
      if (res) { this.grid = res; this.done = 'solved'; return this.done; }
      this.restart++;
    }
    return 'budget';
  }
}

// ---------- CDCL engine ----------
class CDCL {
  constructor(puz, kit) {
    this.W = puz.W; this.H = puz.H; this.N = puz.W * puz.H;
    this.kit = kit;
    this.rows = puz.rowLines; this.cols = puz.colLines;
    const N = this.N;
    this.assign = new Int8Array(N); // 0 unassigned, 1 true(filled), 2 false(empty)
    this.level = new Int32Array(N);
    this.reasonKind = new Uint8Array(N); // 1=line snapshot/lits in pool, 2=clause
    this.reasonLine = new Int32Array(N);
    this.reasonStart = new Int32Array(N);
    this.reasonLen = new Int32Array(N);
    this.reasonClause = new Int32Array(N);
    this.pool = [];
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    this.activity = new Float64Array(N);
    this.phase = new Int8Array(N).fill(1);
    this.seen = new Uint8Array(N);
    this.clauses = [];
    this.watches = Array.from({ length: 2 * N }, () => []);
    this.heap = [];
    this.heapPos = new Int32Array(N).fill(-1);
    this.lineQueue = [];
    this.inQueue = new Uint8Array(this.W + this.H);
    this.work = 0;
    this.conflicts = 0;
    this.varInc = 1;
    this.lbdSum = 0;
    this.lbdCount = 0;
    this.restartIdx = 0;
    this.confSinceRestart = 0;
    this.snap = null;
    this.snapPos = null;
  }
  litVal(lit) { const a = this.assign[lit >> 1]; if (a === 0) return 0; const isTrue = (a === 1) === ((lit & 1) === 0); return isTrue ? 1 : -1; }
  enqueue(lit) {
    const v = this.litVal(lit);
    if (v !== 0) return v > 0;
    const cell = lit >> 1;
    this.assign[cell] = (lit & 1) === 0 ? 1 : 2;
    this.level[cell] = this.trailLim.length;
    this.trail.push(lit);
    this.queueLine((cell / this.W) | 0);
    this.queueLine(this.H + (cell % this.W));
    return true;
  }
  queueLine(li) { if (!this.inQueue[li]) { this.inQueue[li] = 1; this.lineQueue.push(li); } }
  heapLess(a, b) { return this.activity[a] > this.activity[b]; }
  heapInsert(v) {
    if (this.heapPos[v] >= 0) return;
    let i = this.heap.length;
    this.heap.push(v); this.heapPos[v] = i;
    while (i > 0) { const p = (i - 1) >> 1; if (!this.heapLess(this.heap[i], this.heap[p])) break; this.heapSwap(i, p); i = p; }
  }
  heapSwap(i, j) { const h = this.heap; const t = h[i]; h[i] = h[j]; h[j] = t; this.heapPos[h[i]] = i; this.heapPos[h[j]] = j; }
  heapPop() {
    const h = this.heap;
    const top = h[0];
    const last = h.pop();
    this.heapPos[top] = -1;
    if (h.length) {
      h[0] = last; this.heapPos[last] = 0;
      let i = 0;
      while (true) {
        let l = 2 * i + 1, r = l + 1, m = i;
        if (l < h.length && this.heapLess(h[l], h[m])) m = l;
        if (r < h.length && this.heapLess(h[r], h[m])) m = r;
        if (m === i) break;
        this.heapSwap(i, m); i = m;
      }
    }
    return top;
  }
  heapIncrease(v) {
    let i = this.heapPos[v];
    if (i < 0) return;
    while (i > 0) { const p = (i - 1) >> 1; if (!this.heapLess(this.heap[i], this.heap[p])) break; this.heapSwap(i, p); i = p; }
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) { for (let i = 0; i < this.N; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; }
    this.heapIncrease(v);
  }
  loadLine(li) {
    const { W, H, assign } = this;
    const cells = this.kit.cells;
    this.snap = [];
    this.snapPos = [];
    if (li < H) {
      const r = li, base = r * W;
      for (let c = 0; c < W; c++) { const a = assign[base + c]; cells[c] = a === 0 ? -1 : a === 1 ? 1 : 0; if (a) { this.snap.push(base + c); this.snapPos.push(c); } }
      return { L: this.rows[r], n: W, kind: 0, idx: r };
    }
    const c = li - H;
    for (let r = 0; r < H; r++) { const a = assign[r * W + c]; cells[r] = a === 0 ? -1 : a === 1 ? 1 : 0; if (a) { this.snap.push(r * W + c); this.snapPos.push(r); } }
    return { L: this.cols[c], n: H, kind: 1, idx: c };
  }
  cellAt(kind, idx, pos) { return kind === 0 ? idx * this.W + pos : pos * this.W + idx; }
  propagate() {
    while (true) {
      // watched clauses
      while (this.qhead < this.trail.length) {
        const p = this.trail[this.qhead++];
        const falseLit = p ^ 1;
        const ws = this.watches[falseLit];
        let i = 0, j = 0;
        while (i < ws.length) {
          const ci = ws[i];
          const cl = this.clauses[ci];
          if (cl.deleted) { i++; continue; }
          const lits = cl.lits;
          if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
          // lits[1] is the false watched lit now
          const first = lits[0];
          if (this.litVal(first) === 1) { ws[j++] = ci; i++; continue; }
          let found = false;
          for (let k = 2; k < lits.length; k++) {
            if (this.litVal(lits[k]) !== -1) {
              const t = lits[1]; lits[1] = lits[k]; lits[k] = t;
              this.watches[lits[1]].push(ci);
              found = true;
              break;
            }
          }
          if (found) { i++; continue; }
          ws[j++] = ci; i++;
          const fv = this.litVal(first);
          if (fv === -1) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            return [...lits];
          }
          this.reasonKind[first >> 1] = 2;
          this.reasonClause[first >> 1] = ci;
          this.enqueue(first);
        }
        ws.length = j;
      }
      if (!this.lineQueue.length) return null;
      const li = this.lineQueue.pop();
      this.inQueue[li] = 0;
      this.work++;
      const { L, n, kind, idx } = this.loadLine(li);
      const snap = this.snap, snapPos = this.snapPos;
      if (!this.kit.solveLine(L, n)) {
        const posList = this.kit.explainConflict(L, n);
        const confl = posList.map(p => { const cell = this.cellAt(kind, idx, p); return (cell << 1) | (this.assign[cell] === 1 ? 1 : 0); });
        return confl.length ? confl : snap.map(cell => (cell << 1) | (this.assign[cell] === 1 ? 1 : 0));
      }
      const out = this.kit.out;
      for (let p = 0; p < n; p++) {
        if (out[p] >= 0) {
          const cell = this.cellAt(kind, idx, p);
          if (this.assign[cell] === 0) {
            this.reasonKind[cell] = 1;
            this.reasonLine[cell] = li;
            this.reasonStart[cell] = this.pool.length;
            this.reasonLen[cell] = snap.length;
            for (const s of snap) this.pool.push(s);
            this.enqueue((cell << 1) | (out[p] === 1 ? 0 : 1));
          }
        }
      }
    }
  }
  // Materialize the reason literals of var v (false lits of the reason clause).
  reasonLits(v) {
    if (this.reasonKind[v] === 2) {
      const c = this.clauses[this.reasonClause[v]].lits;
      return c.slice(1);
    }
    if (this.reasonLine[v] === -2147483648) {
      const start = this.reasonStart[v], len = this.reasonLen[v];
      const res = [];
      for (let i = 0; i < len; i++) res.push(this.pool[start + i]);
      return res;
    }
    const li = this.reasonLine[v];
    const start = this.reasonStart[v], len = this.reasonLen[v];
    const { W, H, assign } = this;
    const cells = this.kit.cells;
    let L, n, kind, idx;
    if (li < H) { L = this.rows[li]; n = W; kind = 0; idx = li; for (let c = 0; c < W; c++) cells[c] = -1; }
    else { L = this.cols[li - H]; n = H; kind = 1; idx = li - H; for (let r = 0; r < H; r++) cells[r] = -1; }
    for (let i = 0; i < len; i++) {
      const cell = this.pool[start + i];
      const pos = kind === 0 ? cell % W : (cell / W) | 0;
      cells[pos] = assign[cell] === 1 ? 1 : 0;
    }
    const pos = kind === 0 ? v % W : (v / W) | 0;
    const val = assign[v] === 1 ? 1 : 0;
    this.kit.lineFB(L, n);
    const expl = this.kit.explainForced(L, n, pos, val);
    const lits = expl.map(p => { const cell = this.cellAt(kind, idx, p); return (cell << 1) | (assign[cell] === 1 ? 1 : 0); });
    // cache materialized lits
    this.reasonLine[v] = -2147483648;
    this.reasonStart[v] = this.pool.length;
    this.reasonLen[v] = lits.length;
    for (const l of lits) this.pool.push(l);
    return lits;
  }
  analyze(confl) {
    const learnt = [0];
    const touched = [];
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
    // Effective conflict level: a line conflict can involve only lower-level
    // vars (cancelUntil drops pending line work), so run 1UIP at the max
    // level actually present in the conflict clause.
    let curLevel = 0;
    for (const q of confl) { const lv = this.level[q >> 1]; if (lv > curLevel) curLevel = lv; }
    if (curLevel === 0) return { clause: [], backtrackLevel: 0, lbd: 0 };
    const levelsSeen = new Set();
    do {
      const lits = p === -1 ? confl : this.reasonLits(p >> 1);
      for (let j = 0; j < lits.length; j++) {
        const q = lits[j];
        const v = q >> 1;
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          touched.push(v);
          if (this.level[v] >= curLevel) pathC++;
          else { learnt.push(q); levelsSeen.add(this.level[v]); }
        }
      }
      while (idx >= 0 && !this.seen[this.trail[idx] >> 1]) idx--;
      if (idx < 0) return { clause: [], backtrackLevel: 0, lbd: 0 };
      p = this.trail[idx--];
      this.seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    levelsSeen.add(curLevel);
    // clause minimization (self-subsuming)
    if (learnt.length > 2) {
      const seenSet = new Set();
      for (let i = 1; i < learnt.length; i++) seenSet.add(learnt[i] >> 1);
      const kept = [learnt[0]];
      for (let i = 1; i < learnt.length; i++) {
        const v = learnt[i] >> 1;
        if (this.reasonKind[v] === 0) { kept.push(learnt[i]); continue; } // decision vars are never redundant
        const rl = this.reasonLits(v);
        let redundant = true;
        for (const q of rl) {
          const u = q >> 1;
          if (this.level[u] > 0 && !seenSet.has(u)) { redundant = false; break; }
        }
        if (!redundant) kept.push(learnt[i]);
      }
      learnt.length = 0;
      learnt.push(...kept);
    }
    let backtrackLevel = 0, maxIdx = 1;
    for (let i = 1; i < learnt.length; i++) {
      const lv = this.level[learnt[i] >> 1];
      if (lv > backtrackLevel) { backtrackLevel = lv; maxIdx = i; }
    }
    if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[maxIdx]; learnt[maxIdx] = t; }
    for (const v of touched) this.seen[v] = 0;
    return { clause: learnt, backtrackLevel, lbd: levelsSeen.size };
  }
  cancelUntil(level) {
    while (this.trailLim.length > level) {
      const lim = this.trailLim.pop();
      while (this.trail.length > lim) {
        const lit = this.trail.pop();
        const v = lit >> 1;
        this.phase[v] = this.assign[v];
        this.assign[v] = 0;
        this.reasonKind[v] = 0;
        this.heapInsert(v);
      }
    }
    this.qhead = this.trail.length;
    this.lineQueue.length = 0;
    this.inQueue.fill(0);
  }
  reduceDB() {
    // delete half of learnt clauses with lbd > 2 (keep short/high-quality)
    const cand = [];
    for (let i = 0; i < this.clauses.length; i++) {
      const c = this.clauses[i];
      if (c.deleted || c.lbd <= 2 || c.lits.length <= 2) continue;
      // keep reasons of assigned vars
      let isReason = false;
      for (const lit of c.lits) { const v = lit >> 1; if (this.assign[v] && this.reasonKind[v] === 2 && this.reasonClause[v] === i) { isReason = true; break; } }
      if (!isReason) cand.push(i);
    }
    cand.sort((a, b) => (this.clauses[b].lbd - this.clauses[a].lbd) || (this.clauses[b].lits.length - this.clauses[a].lits.length));
    const del = Math.floor(cand.length / 2);
    for (let i = 0; i < del; i++) this.clauses[cand[i]].deleted = true;
    // compact pool: keep reason segments of level-0 assigned vars
    const newPool = [];
    for (const lit of this.trail) {
      const v = lit >> 1;
      if (this.reasonKind[v] === 1) {
        const start = this.reasonStart[v], len = this.reasonLen[v];
        this.reasonStart[v] = newPool.length;
        for (let i = 0; i < len; i++) newPool.push(this.pool[start + i]);
      }
    }
    this.pool = newPool;
  }
  initPhases() {
    const { W, H } = this;
    const cells = this.kit.cells;
    const fr = new Float64Array(this.N), fc = new Float64Array(this.N);
    for (let r = 0; r < H; r++) { cells.fill(-1, 0, W); const f = this.kit.lineFrac(this.rows[r], W); for (let c = 0; c < W; c++) fr[r * W + c] = f ? f[c] : 0.5; }
    for (let c = 0; c < W; c++) { cells.fill(-1, 0, H); const f = this.kit.lineFrac(this.cols[c], H); for (let r = 0; r < H; r++) fc[r * W + c] = f ? f[r] : 0.5; }
    for (let i = 0; i < this.N; i++) {
      const p = (fr[i] + fc[i]) / 2;
      this.phase[i] = p >= 0.5 ? 1 : 2;
      this.activity[i] = 1 - Math.abs(p - 0.5) * 2;
    }
  }
  // Resumable. Returns 'solved' | 'budget' | 'unsat'.
  solve(workBudget) {
    if (this.done) return this.done;
    if (!this.started) {
      this.started = true;
      this.initPhases();
      for (let li = 0; li < this.W + this.H; li++) this.queueLine(li);
      const c0 = this.propagate();
      if (c0) { this.done = 'unsat'; return this.done; }
      for (let v = 0; v < this.N; v++) if (this.assign[v] === 0) this.heapInsert(v);
    }
    const workLimit = this.work + workBudget;
    while (true) {
      if (this.work > workLimit) return 'budget';
      let v = -1;
      while (this.heap.length) { const cand = this.heapPop(); if (this.assign[cand] === 0) { v = cand; break; } }
      if (v < 0) { this.done = 'solved'; return this.done; }
      this.trailLim.push(this.trail.length);
      this.reasonKind[v] = 0;
      this.enqueue((v << 1) | (this.phase[v] === 1 ? 0 : 1));
      let confl = this.propagate();
      while (confl) {
        this.conflicts++;
        this.confSinceRestart++;
        this.varInc *= 1.05;
        if (this.trailLim.length === 0) { this.done = 'unsat'; return this.done; }
        const { clause, backtrackLevel, lbd } = this.analyze(confl);
        if (clause.length === 0) { this.done = 'unsat'; return this.done; }
        this.lbdSum += lbd; this.lbdCount++;
        this.cancelUntil(backtrackLevel);
        if (clause.length === 1) {
          this.reasonKind[clause[0] >> 1] = 1;
          this.reasonLine[clause[0] >> 1] = -2147483648;
          this.reasonStart[clause[0] >> 1] = this.pool.length;
          this.reasonLen[clause[0] >> 1] = 0;
          if (!this.enqueue(clause[0])) { this.done = 'unsat'; return this.done; }
        } else {
          const ci = this.clauses.length;
          this.clauses.push({ lits: Int32Array.from(clause), lbd, deleted: false });
          this.watches[clause[0]].push(ci);
          this.watches[clause[1]].push(ci);
          this.reasonKind[clause[0] >> 1] = 2;
          this.reasonClause[clause[0] >> 1] = ci;
          this.enqueue(clause[0]);
        }
        confl = this.propagate();
        if (this.work > workLimit) return 'budget';
        // Glucose-style restart: recent LBD average vs global
        if (this.confSinceRestart >= 50) {
          const globalAvg = this.lbdSum / Math.max(1, this.lbdCount);
          if (lbd > globalAvg * 1.1 || this.confSinceRestart > 2000) {
            this.restartIdx++;
            this.confSinceRestart = 0;
            this.cancelUntil(0);
            this.reduceDB();
            break;
          }
        }
      }
    }
  }
  gridArray() {
    const g = new Int8Array(this.N);
    for (let i = 0; i < this.N; i++) g[i] = this.assign[i] === 1 ? 1 : 0;
    return g;
  }
}

// ---------- puzzle I/O ----------
function parsePuzzle(text) {
  const lines = text.split('\n').map(s => s.trim()).filter(s => s.length);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const parseClue = s => (s === '-' || s === '0' || s === '') ? [] : s.split(/\s+/).map(Number).filter(x => x > 0);
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}
function runsOf(arr) {
  const runs = [];
  let run = 0;
  for (const v of arr) { if (v) run++; else if (run) { runs.push(run); run = 0; } }
  if (run) runs.push(run);
  return runs;
}
function verify(puz, grid) {
  const { W, H, rowClues, colClues } = puz;
  for (let r = 0; r < H; r++) {
    const runs = runsOf(grid.slice(r * W, r * W + W));
    const clue = rowClues[r];
    if (runs.length !== clue.length || runs.some((v, i) => v !== clue[i])) return false;
  }
  for (let c = 0; c < W; c++) {
    const col = [];
    for (let r = 0; r < H; r++) col.push(grid[r * W + c]);
    const runs = runsOf(col);
    const clue = colClues[c];
    if (runs.length !== clue.length || runs.some((v, i) => v !== clue[i])) return false;
  }
  return true;
}
function gridText(puz, grid) {
  const { W, H } = puz;
  const rows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------- driver with deterministic work budgets ----------
function main() {
  mkdirSync(OUT, { recursive: true });
  const names = readdirSync(IN).filter(n => existsSync(join(IN, n, 'puzzle.txt'))).sort();
  const puzzles = [];
  for (const name of names) {
    let puz;
    try { puz = parsePuzzle(readFileSync(join(IN, name, 'puzzle.txt'), 'utf8')); } catch (e) { continue; }
    puz.name = name;
    try { puz.rowLines = puz.rowClues.map(buildLine); puz.colLines = puz.colClues.map(buildLine); } catch (e) { continue; }
    puz.area = puz.W * puz.H;
    puz.solved = false;
    puz.dpll = null;
    puz.cdcl = null;
    puz.dpllChunks = 0;
    puz.cdclChunks = 0;
    puzzles.push(puz);
    // fallback output first (format-valid), overwritten on solve
    const dir = join(OUT, name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), gridText(puz, new Int8Array(puz.area)));
  }
  const maxN = Math.max(...puzzles.map(p => Math.max(p.W, p.H)));
  const kit = new LineKit(maxN);
  const solveWith = (puz, engine, budget) => {
    if (puz.solved || budget <= 0) return;
    try { solveWithInner(puz, engine, budget); } catch (e) { log(puz.name, engine, 'error', String(e)); }
  };
  const solveWithInner = (puz, engine, budget) => {
    if (engine === 'dpll') {
      if (!puz.dpll) puz.dpll = new DPLL(puz, kit);
      if (puz.dpll.done) return;
      const res = puz.dpll.solve(budget);
      log(puz.name, 'dpll', res, 'work', puz.dpll.work, 'conf', puz.dpll.conflicts);
      if (res === 'solved' && verify(puz, puz.dpll.grid)) {
        puz.solved = true;
        writeFileSync(join(OUT, puz.name, 'solution.txt'), gridText(puz, puz.dpll.grid));
      }
    } else {
      if (!puz.cdcl) puz.cdcl = new CDCL(puz, kit);
      if (puz.cdcl.done) return;
      const res = puz.cdcl.solve(budget);
      log(puz.name, 'cdcl', res, 'work', puz.cdcl.work, 'conf', puz.cdcl.conflicts);
      if (res === 'solved') {
        const g = puz.cdcl.gridArray();
        if (verify(puz, g)) { puz.solved = true; writeFileSync(join(OUT, puz.name, 'solution.txt'), gridText(puz, g)); }
      }
    }
  };
  const smalls = puzzles.filter(p => p.area < 1000);
  const mediums = puzzles.filter(p => p.area >= 1000 && p.area < 2500);
  const bigs = puzzles.filter(p => p.area >= 2500);
  // global work pools (line-solve units), sized for ~30s worst-case local time
  let dpllPool = 480000;
  let cdclPool = 160000;
  const pooled = (puz, engine, budget) => {
    if (puz.solved || budget <= 0) return;
    if (engine === 'dpll') {
      const b = Math.min(budget, dpllPool);
      if (b <= 0) return;
      if (!puz.dpll) puz.dpll = new DPLL(puz, kit);
      const before = puz.dpll.work;
      solveWith(puz, 'dpll', b);
      dpllPool -= (puz.dpll.work - before);
    } else {
      const b = Math.min(budget, cdclPool);
      if (b <= 0) return;
      if (!puz.cdcl) puz.cdcl = new CDCL(puz, kit);
      const before = puz.cdcl.work;
      solveWith(puz, 'cdcl', b);
      cdclPool -= (puz.cdcl.work - before);
    }
  };
  // Tier 1: smalls are cheap and reliable.
  for (const p of smalls) { pooled(p, 'dpll', 10000); if (!p.solved) pooled(p, 'cdcl', 20000); }
  // Tier 2: mediums first (solvable, high value), both engines, seed rotation.
  for (const p of mediums) pooled(p, 'dpll', 250000);
  for (const p of mediums) pooled(p, 'cdcl', 120000);
  // Tier 3: bigs get a modest CDCL lottery share.
  for (let round = 0; round < 2; round++) {
    for (const p of bigs) pooled(p, 'cdcl', 30000);
    if (bigs.every(p => p.solved)) break;
  }
  // Tier 4: medium insurance with reseeded DPLL, then big DPLL pass.
  for (const p of mediums) pooled(p, 'dpll', 150000);
  for (const p of bigs) pooled(p, 'dpll', 120000);
  // Tier 5: leftovers.
  for (const p of [...mediums, ...bigs]) { pooled(p, 'cdcl', 60000); pooled(p, 'dpll', 100000); }
  log('pools left dpll', dpllPool, 'cdcl', cdclPool);
}
main();
