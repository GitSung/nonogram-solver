// Nonogram solver: exact line solving by DP over run placements, iterated to
// a fixed point, then conflict-driven search: branch on the most active cell
// of the smallest unknown component, bump the activity of cells in lines
// that contradict, save phases, and restart on a Luby schedule. Work is
// budgeted in line solves (never by the clock) and all randomness comes
// from a seeded generator, so executions answer identically.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Line automaton: state (run, taken); taken = 0: run not started;
// 0 < taken < clue[run]: inside the run; taken == clue[run]: run complete,
// a gap must follow. t0/t1 give the next state on an empty/filled cell.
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
  return { S, t0, t1, accept, start: id(0, 0) };
}

class Solver {
  constructor(W, H, rowClues, colClues, budget, seed) {
    this.W = W; this.H = H;
    this.rowL = rowClues.map(buildLine);
    this.colL = colClues.map(buildLine);
    this.budget = budget;
    this.work = 0;
    this.nodes = 0;
    this.nodeLimit = Infinity;
    const maxS = Math.max(...this.rowL.map(l => l.S), ...this.colL.map(l => l.S));
    const maxN = Math.max(W, H);
    this.F = new Uint8Array((maxN + 1) * maxS);
    this.B = new Uint8Array((maxN + 1) * maxS);
    this.CF = new Float64Array((maxN + 1) * maxS);
    this.CB = new Float64Array((maxN + 1) * maxS);
    this.out = new Int8Array(maxN);
    this.cells = new Int8Array(maxN);
    this.act = new Float64Array(W * H);
    this.phase = new Int8Array(W * H).fill(-1);
    this.parent = new Int32Array(W * H);
    this.bump = 1;
    this.restart = 1;
    this.base = null;
    let rs = seed >>> 0;
    this.rnd = () => { rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5; rs >>>= 0; return rs / 4294967296; };
  }
  lineFB(L, n) {
    const { S, t0, t1, accept, start } = L;
    const F = this.F, B = this.B, cells = this.cells;
    F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    F[start] = 1;
    for (let i = 0; i < n; i++) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (!F[base + s]) continue;
        if (c !== 1 && t0[s] >= 0) F[nb + t0[s]] = 1;
        if (c !== 0 && t1[s] >= 0) F[nb + t1[s]] = 1;
      }
    }
    const last = n * S;
    let ok = false;
    for (let s = 0; s < S; s++) if (accept[s] && F[last + s]) { B[last + s] = 1; ok = true; }
    if (!ok) return false;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if ((c !== 1 && t0[s] >= 0 && B[nb + t0[s]]) || (c !== 0 && t1[s] >= 0 && B[nb + t1[s]])) B[base + s] = 1;
      }
    }
    return true;
  }
  solveLine(L, n) {
    if (!this.lineFB(L, n)) return false;
    const { S, t0, t1 } = L;
    const F = this.F, B = this.B, cells = this.cells, out = this.out;
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      if (c >= 0) { out[i] = c; continue; }
      const base = i * S, nb = (i + 1) * S;
      let can0 = false, can1 = false;
      for (let s = 0; s < S; s++) {
        if (!F[base + s]) continue;
        if (t0[s] >= 0 && B[nb + t0[s]]) can0 = true;
        if (t1[s] >= 0 && B[nb + t1[s]]) can1 = true;
        if (can0 && can1) break;
      }
      if (!can0 && !can1) return false;
      out[i] = can0 && can1 ? -1 : can1 ? 1 : 0;
    }
    return true;
  }
  // Fraction of placements of the line with cell `at` filled.
  lineFrac(L, n, at) {
    const { S, t0, t1, accept, start } = L;
    const CF = this.CF, CB = this.CB, cells = this.cells;
    CF.fill(0, 0, (n + 1) * S); CB.fill(0, 0, (n + 1) * S);
    CF[start] = 1;
    for (let i = 0; i < n; i++) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      let mx = 0;
      for (let s = 0; s < S; s++) {
        const f = CF[base + s];
        if (!f) continue;
        if (c !== 1 && t0[s] >= 0) { CF[nb + t0[s]] += f; if (CF[nb + t0[s]] > mx) mx = CF[nb + t0[s]]; }
        if (c !== 0 && t1[s] >= 0) { CF[nb + t1[s]] += f; if (CF[nb + t1[s]] > mx) mx = CF[nb + t1[s]]; }
      }
      if (mx > 0) for (let s = 0; s < S; s++) CF[nb + s] /= mx;
    }
    const last = n * S;
    let total = 0;
    for (let s = 0; s < S; s++) if (accept[s]) { CB[last + s] = 1; total += CF[last + s]; }
    if (!total) return 0.5;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], base = i * S, nb = (i + 1) * S;
      let mx = 0;
      for (let s = 0; s < S; s++) {
        let b = 0;
        if (c !== 1 && t0[s] >= 0) b += CB[nb + t0[s]];
        if (c !== 0 && t1[s] >= 0) b += CB[nb + t1[s]];
        CB[base + s] = b;
        if (b > mx) mx = b;
      }
      if (mx > 0) for (let s = 0; s < S; s++) CB[base + s] /= mx;
    }
    const base = at * S, nb = (at + 1) * S;
    let s0 = 0, s1 = 0;
    for (let s = 0; s < S; s++) {
      const f = CF[base + s];
      if (!f) continue;
      if (t0[s] >= 0) s0 += f * CB[nb + t0[s]];
      if (t1[s] >= 0) s1 += f * CB[nb + t1[s]];
    }
    return (s0 + s1) > 0 ? s1 / (s0 + s1) : 0.5;
  }
  loadRow(g, r) { const W = this.W, b = r * W; for (let c = 0; c < W; c++) this.cells[c] = g[b + c]; }
  loadCol(g, c) { const W = this.W, H = this.H; for (let r = 0; r < H; r++) this.cells[r] = g[r * W + c]; }
  propagate(g, dR, dC) {
    const { W, H } = this;
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    const qR = [], qC = [];
    for (const r of dR) if (!inR[r]) { inR[r] = 1; qR.push(r); }
    for (const c of dC) if (!inC[c]) { inC[c] = 1; qC.push(c); }
    while (qR.length || qC.length) {
      while (qR.length) {
        const r = qR.pop(); inR[r] = 0;
        this.work++;
        this.loadRow(g, r);
        if (!this.solveLine(this.rowL[r], W)) { this.conflictLine = { kind: 'r', idx: r }; return false; }
        const b = r * W;
        for (let c = 0; c < W; c++) {
          const v = this.out[c];
          if (v >= 0 && g[b + c] < 0) { g[b + c] = v; this.phase[b + c] = v; if (!inC[c]) { inC[c] = 1; qC.push(c); } }
        }
      }
      while (qC.length) {
        const c = qC.pop(); inC[c] = 0;
        this.work++;
        this.loadCol(g, c);
        if (!this.solveLine(this.colL[c], H)) { this.conflictLine = { kind: 'c', idx: c }; return false; }
        for (let r = 0; r < H; r++) {
          const v = this.out[r];
          if (v >= 0 && g[r * W + c] < 0) { g[r * W + c] = v; this.phase[r * W + c] = v; if (!inR[r]) { inR[r] = 1; qR.push(r); } }
        }
      }
    }
    return true;
  }
  bumpConflict(g) {
    const cl = this.conflictLine;
    if (!cl) return;
    const W = this.W;
    if (cl.kind === 'r') { const b = cl.idx * W; for (let c = 0; c < W; c++) if (g[b + c] >= 0) this.act[b + c] += this.bump; }
    else { for (let r = 0; r < this.H; r++) if (g[r * W + cl.idx] >= 0) this.act[r * W + cl.idx] += this.bump; }
    this.bump *= 1.05;
    if (this.bump > 1e100) { for (let i = 0; i < this.act.length; i++) this.act[i] *= 1e-100; this.bump *= 1e-100; }
  }
  components(g) {
    const { W, H } = this;
    let unknownCount = 0;
    for (let i = 0; i < g.length; i++) if (g[i] < 0) unknownCount++;
    if (unknownCount > g.length * 0.45) {
      // Nearly everything is unknown: one component for practical purposes.
      const all = [];
      for (let i = 0; i < g.length; i++) if (g[i] < 0) all.push(i);
      return all.length ? [all] : [];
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
      this.loadRow(g, r); const fr = this.lineFrac(this.rowL[r], W, c);
      this.loadCol(g, c); const fc = this.lineFrac(this.colL[c], H, r);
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
  // Run restarts until the work budget slice is spent. Returns a solved
  // grid, or null; activity and phases persist across slices.
  solveSlice(slice) {
    const { W, H } = this;
    if (!this.base) {
      const g = new Int8Array(W * H).fill(-1);
      if (!this.propagate(g, [...Array(H).keys()], [...Array(W).keys()])) { this.base = g; return g; }
      this.base = g;
      if (!this.components(g).length) return g;
    }
    const luby = i => { let k = 1; while ((1 << k) - 1 < i) k++; if (i === (1 << k) - 1) return 1 << (k - 1); return luby(i - (1 << (k - 1)) + 1); };
    const until = this.work + slice;
    const savedBudget = this.budget;
    this.budget = until;
    while (this.work <= until) {
      this.nodes = 0;
      this.nodeLimit = 100 * luby(this.restart);
      const res = this.search(Int8Array.from(this.base));
      if (res) { this.budget = savedBudget; return res; }
      this.restart++;
    }
    this.budget = savedBudget;
    return null;
  }
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = s => { const v = s.trim().split(' ').map(Number); return v.length === 1 && v[0] === 0 ? [] : v; };
  const rows = [], cols = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

function hashSeed(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map(id => {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  return { id, text, ...parsePuzzle(text) };
});
// One deterministic work budget for the set (line solves). First pass: a
// slice per puzzle by size tier; whatever the easy puzzles do not spend
// then goes to the unsolved ones, smallest first.
const TOTAL_BUDGET = 720000;
const solvers = puzzles.map(p => new Solver(p.W, p.H, p.rows, p.cols, Infinity, hashSeed(p.text)));
const results = new Array(puzzles.length).fill(null);

// Write a format-valid fallback for every puzzle up front, then overwrite
// each as it is solved: a timeout or crash late in the run then costs only
// the unsolved puzzles, never the whole set.
function writeSolution(p, grid) {
  const lines = [];
  for (let r = 0; r < p.H; r++) {
    let s = '';
    for (let c = 0; c < p.W; c++) s += grid && grid[r * p.W + c] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, p.id), { recursive: true });
  writeFileSync(join(OUT, p.id, 'solution.txt'), lines.join('\n') + '\n');
}
for (const p of puzzles) writeSolution(p, null);

let spent = 0;
for (let i = 0; i < puzzles.length; i++) {
  const p = puzzles[i];
  const area = p.W * p.H;
  const slice = area < 1000 ? 5000 : area < 2500 ? 300000 : 25000;
  const before = solvers[i].work;
  try { results[i] = solvers[i].solveSlice(slice); } catch { results[i] = null; }
  spent += solvers[i].work - before;
  if (results[i]) writeSolution(p, results[i]);
  else if (solvers[i].base) writeSolution(p, solvers[i].base);
}
// Whatever the easy puzzles did not spend goes to the unsolved ones,
// smallest first (they are the most likely to finish).
let remaining = TOTAL_BUDGET - spent;
const byArea = puzzles.map((p, i) => i).sort((a, b) => puzzles[a].W * puzzles[a].H - puzzles[b].W * puzzles[b].H);
for (const i of byArea) {
  if (remaining <= 0) break;
  if (results[i]) continue;
  const before = solvers[i].work;
  try { results[i] = solvers[i].solveSlice(remaining); } catch { results[i] = null; }
  remaining -= solvers[i].work - before;
  if (results[i]) writeSolution(puzzles[i], results[i]);
}
