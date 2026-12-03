// Nonogram solver v4 for make.fun nonogram-solver-01.
//
// Design (v4 = v3's CDCL engine + belief-propagation decimation;
// v3 plateaued at 7/10 on practice because GAC assigns ~0 cells on
// the 60-70 puzzles and CDCL trajectories there are heavy-tailed):
//  0. Belief propagation over the row/column factor graph: weighted
//     line marginals from a forward-backward automaton DP, messages
//     in log-odds with damping and dirty-line scheduling. Cells whose
//     belief is confident and whose row/column marginals agree are
//     fixed in batches as base decision levels (restarts cancel only
//     to the base, conflict analysis may backtrack through it, so
//     wrong guesses are unmade by learning). BP phases guide the
//     residual CDCL core; some variants rephase to BP beliefs.
//  1. Line solving by automaton DP with shift-based bitsets. The clue
//     automaton state is (run index, current run length); its transitions
//     are a left shift by one (extend a run) plus two masked terms, so a
//     forward/backward reachable-set pass costs a handful of 32-bit ops
//     per cell instead of table lookups. Iterating lines to a fixpoint is
//     generalized arc consistency (GAC).
//  2. CDCL over cell variables with lazy clause generation: a line
//     propagation's reason is reconstructed on demand from the trail
//     prefix, and minimized by the counterexample-path method (find an
//     accepting path that breaks the forced value, add one disagreeing
//     assignment, repeat; then a deletion pass). Reasons are irreducible,
//     which keeps learnt clauses short. 1UIP analysis, VSIDS, phase
//     saving, Luby+Glucose restarts, recursive clause minimization,
//     failed-literal probing at level 0, and a root singleton-consistency
//     (SAC) probing phase in some variants.
//  3. Component decomposition: unassigned cells coupled by rows/columns
//     form independent components. Branching is restricted to the
//     smallest component; when it is fully assigned it is committed at
//     level 0 (components are independent given assigned border cells,
//     so committing one component's solution is sound) and the next
//     component is taken up.
//  4. Deterministic work budgets counted in line-DP units (never wall
//     clock). CDCL trajectories on these instances are heavy-tailed, so
//     the driver runs a small portfolio of seed/parameter variants:
//     smalls and mediums first, then a short progress probe per large
//     puzzle (level-0 assignment fraction), then concentrated budget on
//     the most promising large puzzles. A format-valid fallback grid is
//     written before search and replaced whenever a verified solution
//     is found.
//
// No randomness beyond fixed seeds, no clock reads, no network: output
// is byte-identical across runs.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR || 'input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || 'output';
const DEBUG = !!process.env.MAKEFUN_DEBUG;
const log = (...a) => { if (DEBUG) console.error(...a); };

// ---------- line automaton (shift-based bitsets, 3 words = 96 states) ----------
const W3 = 3;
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
  const zeroM = new Uint32Array(W3), endM = new Uint32Array(W3);
  const t1srcM = new Uint32Array(W3), t1dstM = new Uint32Array(W3), accM = new Uint32Array(W3);
  const set = (m, s) => { m[s >> 5] |= 1 << (s & 31); };
  for (let b = 0; b <= k; b++) set(zeroM, id(b, 0));
  for (let b = 0; b < k; b++) {
    set(endM, id(b, clue[b]));
    for (let t = 0; t < clue[b]; t++) set(t1srcM, id(b, t));
    for (let t = 1; t <= clue[b]; t++) set(t1dstM, id(b, t));
  }
  set(accM, id(k, 0));
  if (k > 0) set(accM, id(k - 1, clue[k - 1]));
  // predecessor lists (<=2 per state) for active-set backward passes
  const pred1 = new Int32Array(S).fill(-1), pred2 = new Int32Array(S).fill(-1);
  const addPred = (s, p) => { if (pred1[s] === p || pred2[s] === p) return; if (pred1[s] < 0) pred1[s] = p; else pred2[s] = p; };
  for (let p = 0; p < S; p++) { if (t0[p] >= 0) addPred(t0[p], p); if (t1[p] >= 0) addPred(t1[p], p); }
  return { S, k, t0, t1, zeroM, endM, t1srcM, t1dstM, accM, clue, pred1, pred2 };
}

class LineKit {
  constructor(maxN) {
    this.F = new Uint32Array((maxN + 1) * W3);
    this.B = new Uint32Array((maxN + 1) * W3);
    this.cells = new Int8Array(maxN);
    this.out = new Int8Array(maxN);
    this.path = new Int8Array(maxN);
    this.Fc = new Float64Array((maxN + 1) * 160);
    this.Bc = new Float64Array((maxN + 1) * 160);
    this.work = 0;
    this.wSolve = 0; this.wPath = 0; this.wCount = 0; this.wFrac = 0;
    this.activeA = new Int32Array(160);
    this.activeB = new Int32Array(160);
    this.activeMark = new Uint8Array(160);
    this.prevCells = new Int8Array(maxN);
  }
  // Forward reachable sets into this.F (positions 0..n). Returns false if
  // no accepting state is reachable at n.
  forward(L, n) {
    this.work++;
    const F = this.F;
    F.fill(0, 0, (n + 1) * W3);
    F[0] = 1; // start state 0
    return this.forwardRange(L, n, 0, F);
  }
  // Recompute F[from+1..n] from the existing F[from] (cells[0..from-1]
  // unchanged since F was built). Returns accept-reachability at n.
  forwardFrom(L, n, from) {
    this.work++;
    if (from <= 0) { const F = this.F; F.fill(0, 0, (n + 1) * W3); F[0] = 1; return this.forwardRange(L, n, 0, F); }
    this.F.fill(0, (from + 1) * W3, (n + 1) * W3);
    return this.forwardRange(L, n, from, this.F);
  }
  forwardRange(L, n, from, F) {
    const cells = this.cells;
    const { zeroM, endM, t1srcM, accM } = L;
    for (let i = from; i < n; i++) {
      const c = cells[i], b = i * W3, nb = b + W3;
      const f0 = F[b], f1 = F[b + 1], f2 = F[b + 2];
      if (c !== 1) { // image under 0: (F & zero) | shiftL(F & end)
        const e0 = f0 & endM[0], e1 = f1 & endM[1], e2 = f2 & endM[2];
        F[nb] |= (f0 & zeroM[0]) | (e0 << 1);
        F[nb + 1] |= (f1 & zeroM[1]) | ((e1 << 1) | (e0 >>> 31));
        F[nb + 2] |= (f2 & zeroM[2]) | ((e2 << 1) | (e1 >>> 31));
      }
      if (c !== 0) { // image under 1: shiftL(F & t1src)
        const e0 = f0 & t1srcM[0], e1 = f1 & t1srcM[1], e2 = f2 & t1srcM[2];
        F[nb] |= e0 << 1;
        F[nb + 1] |= (e1 << 1) | (e0 >>> 31);
        F[nb + 2] |= (e2 << 1) | (e1 >>> 31);
      }
    }
    const lb = n * W3;
    return ((F[lb] & accM[0]) | (F[lb + 1] & accM[1]) | (F[lb + 2] & accM[2])) !== 0;
  }
  // Backward reachable sets into B (intersected with F). fd is the first
  // changed cell index since F/B were built (-1 = full recompute); the
  // backward pass stops early once B stabilizes below fd.
  backwardRange(L, n, F, B, fd) {
    const cells = this.cells;
    const { zeroM, endM, t1dstM, accM } = L;
    const lb = n * W3;
    B[lb] = F[lb] & accM[0]; B[lb + 1] = F[lb + 1] & accM[1]; B[lb + 2] = F[lb + 2] & accM[2];
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], b = i * W3, nb = b + W3;
      const g0 = B[nb], g1 = B[nb + 1], g2 = B[nb + 2];
      let r0 = 0, r1 = 0, r2 = 0;
      if (c !== 1) { // preimage under 0: (B & zero) | (shiftR(B) & end)
        r0 |= (g0 & zeroM[0]) | (((g0 >>> 1) | (g1 << 31)) & endM[0]);
        r1 |= (g1 & zeroM[1]) | (((g1 >>> 1) | (g2 << 31)) & endM[1]);
        r2 |= (g2 & zeroM[2]) | ((g2 >>> 1) & endM[2]);
      }
      if (c !== 0) { // preimage under 1: shiftR(B & t1dst)
        const e0 = g0 & t1dstM[0], e1 = g1 & t1dstM[1], e2 = g2 & t1dstM[2];
        r0 |= (e0 >>> 1) | (e1 << 31);
        r1 |= (e1 >>> 1) | (e2 << 31);
        r2 |= e2 >>> 1;
      }
      const nb0 = r0 & F[b], nb1 = r1 & F[b + 1], nb2 = r2 & F[b + 2];
      if (i < fd && nb0 === B[b] && nb1 === B[b + 1] && nb2 === B[b + 2]) break;
      B[b] = nb0; B[b + 1] = nb1; B[b + 2] = nb2;
    }
  }
  backward(L, n) { this.backwardRange(L, n, this.F, this.B, -1); }
  // Solve line over this.cells[0..n): fills this.out with forced values
  // (-1 unknown). Returns false on contradiction. Incremental: F/B are
  // cached per line object (L.incF/L.incB with a cells snapshot); only
  // the changed suffix/prefix is recomputed. The snapshot makes the
  // cache sound even when several solver variants share line objects.
  solveLine(L, n) {
    this.work++;
    this.wSolve++;
    const cells = this.cells, out = this.out;
    if (!L.incF) {
      L.incF = new Uint32Array((n + 1) * W3);
      L.incB = new Uint32Array((n + 1) * W3);
      L.incCells = new Int8Array(n);
      L.incValid = false;
    }
    const F = L.incF, B = L.incB;
    let fd = -1;
    if (L.incValid) {
      for (let i = 0; i < n; i++) if (cells[i] !== L.incCells[i]) { fd = i; break; }
      if (fd >= 0) {
        F.fill(0, (fd + 1) * W3, (n + 1) * W3);
        if (!this.forwardRange(L, n, fd, F)) { L.incValid = false; return false; }
        this.backwardRange(L, n, F, B, fd);
      }
    } else {
      F.fill(0, 0, (n + 1) * W3); F[0] = 1;
      if (!this.forwardRange(L, n, 0, F)) { L.incValid = false; return false; }
      this.backwardRange(L, n, F, B, -1);
    }
    L.incCells.set(cells.subarray(0, n));
    L.incValid = true;
    const { zeroM, endM, t1srcM } = L;
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      if (c >= 0) { out[i] = c; continue; }
      const b = i * W3, nb = b + W3;
      const f0 = F[b], f1 = F[b + 1], f2 = F[b + 2];
      const g0 = B[nb], g1 = B[nb + 1], g2 = B[nb + 2];
      // can1: shiftL(F & t1src) meets B
      const a0 = f0 & t1srcM[0], a1 = f1 & t1srcM[1], a2 = f2 & t1srcM[2];
      const can1 = (((a0 << 1) & g0) | (((a1 << 1) | (a0 >>> 31)) & g1) | (((a2 << 1) | (a1 >>> 31)) & g2)) !== 0;
      // can0: ((F & zero) | shiftL(F & end)) meets B
      const e0 = f0 & endM[0], e1 = f1 & endM[1], e2 = f2 & endM[2];
      const can0 = ((((f0 & zeroM[0]) | (e0 << 1)) & g0) | (((f1 & zeroM[1]) | ((e1 << 1) | (e0 >>> 31))) & g1) | (((f2 & zeroM[2]) | ((e2 << 1) | (e1 >>> 31))) & g2)) !== 0;
      if (!can0 && !can1) { L.incValid = false; return false; }
      out[i] = can0 && can1 ? -1 : can1 ? 1 : 0;
    }
    return true;
  }
  // Find one accepting path consistent with this.cells; fills this.path.
  // Returns false if none. Deterministic predecessor choice.
  findPath(L, n, fromPos = 0) {
    this.wPath++;
    if (!(fromPos > 0 ? this.forwardFrom(L, n, fromPos) : this.forward(L, n))) return false;
    const F = this.F, cells = this.cells, path = this.path;
    const { S, accM, t0, t1 } = L;
    let s = -1;
    const lb = n * W3;
    for (let st = 0; st < S; st++) if (((accM[st >> 5] >> (st & 31)) & 1) && ((F[lb + (st >> 5)] >> (st & 31)) & 1)) { s = st; break; }
    if (s < 0) return false;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i];
      const b = i * W3;
      let done = false;
      // try value 1 first when allowed: predecessor s-1 via t1
      if (c !== 0 && s > 0 && t1[s - 1] === s && ((F[b + ((s - 1) >> 5)] >> ((s - 1) & 31)) & 1)) { path[i] = 1; s = s - 1; done = true; }
      else if (c !== 1) {
        if (t0[s] === s && ((F[b + (s >> 5)] >> (s & 31)) & 1)) { path[i] = 0; done = true; }
        else if (s > 0 && t0[s - 1] === s && ((F[b + ((s - 1) >> 5)] >> ((s - 1) & 31)) & 1)) { path[i] = 0; s = s - 1; done = true; }
      }
      if (!done) return false; // cannot happen if forward() succeeded
    }
    return true;
  }
  // Count accepting paths consistent with this.cells, capped at cap.
  countPaths(L, n, cap) {
    this.work++;
    this.wCount++;
    const { S, t0, t1, accM } = L;
    const F = this.Fc, cells = this.cells;
    const mark = this.activeMark;
    F.fill(0, 0, (n + 1) * S);
    F[0] = 1;
    let cur = this.activeA, nxt = this.activeB;
    cur[0] = 0;
    let curLen = 1;
    for (let i = 0; i < n; i++) {
      const c = cells[i], b = i * S, nb = b + S;
      let nxtLen = 0;
      for (let ai = 0; ai < curLen; ai++) {
        const s = cur[ai];
        const f = F[b + s];
        if (c !== 1 && t0[s] >= 0) {
          const ns = t0[s];
          if (!mark[ns]) { mark[ns] = 1; nxt[nxtLen++] = ns; }
          F[nb + ns] = Math.min(cap, F[nb + ns] + f);
        }
        if (c !== 0 && t1[s] >= 0) {
          const ns = t1[s];
          if (!mark[ns]) { mark[ns] = 1; nxt[nxtLen++] = ns; }
          F[nb + ns] = Math.min(cap, F[nb + ns] + f);
        }
      }
      for (let ai = 0; ai < nxtLen; ai++) mark[nxt[ai]] = 0;
      const tmp = cur; cur = nxt; nxt = tmp;
      curLen = nxtLen;
      if (!curLen) return 0;
    }
    let total = 0;
    const lb = n * S;
    for (let s = 0; s < S; s++) if ((accM[s >> 5] >> (s & 31)) & 1) total = Math.min(cap, total + F[lb + s]);
    return total;
  }
  // Per-cell fraction of accepting paths with value 1 (for phases).
  lineFrac(L, n) {
    this.work++;
    this.wFrac++;
    const { S, t0, t1, accM } = L;
    const F = this.Fc, B = this.Bc, cells = this.cells;
    F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    F[0] = 1;
    for (let i = 0; i < n; i++) {
      const c = cells[i], b = i * S, nb = b + S;
      for (let s = 0; s < S; s++) {
        const f = F[b + s];
        if (!f) continue;
        if (c !== 1 && t0[s] >= 0) F[nb + t0[s]] = Math.min(1e300, F[nb + t0[s]] + f);
        if (c !== 0 && t1[s] >= 0) F[nb + t1[s]] = Math.min(1e300, F[nb + t1[s]] + f);
      }
    }
    const lb = n * S;
    let total = 0;
    for (let s = 0; s < S; s++) if ((accM[s >> 5] >> (s & 31)) & 1) { B[lb + s] = 1; total += F[lb + s]; }
    if (!total) return null;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i], b = i * S, nb = b + S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (c !== 1 && t0[s] >= 0) v += B[nb + t0[s]];
        if (c !== 0 && t1[s] >= 0) v += B[nb + t1[s]];
        B[b + s] = Math.min(1e300, v);
      }
    }
    const frac = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const b = i * S, nb = b + S;
      let num = 0;
      for (let s = 0; s < S; s++) if (t1[s] >= 0) num += F[b + s] * B[nb + t1[s]];
      frac[i] = Math.min(1, num / total);
    }
    return frac;
  }
  // Weighted line marginal for belief propagation: w1[i] is the incoming
  // probability that cell i is filled (from the opposite factor). Fills
  // out[i] with the marginal probability under this line's clue.
  // Forward-backward over automaton states, per-step normalized, using
  // active-state lists. Returns false if no placement has weight.
  lineMarginal(L, n, w1, out) {
    // Float DP over ~n*S state-steps costs roughly 24 bitset line
    // solves; count it so work budgets track wall time.
    this.work += 24;
    this.wFrac++;
    const { S, t0, t1, accM, pred1, pred2 } = L;
    for (let i = 0; i < n; i++) w1[i] = w1[i] < 1e-15 ? 1e-15 : w1[i] > 1 - 1e-15 ? 1 - 1e-15 : w1[i];
    const F = this.Fc, B = this.Bc;
    const mark = this.activeMark;
    if (!this.fwdActive || this.fwdActive.length < (n + 1) * 160) { this.fwdActive = new Int32Array((n + 1) * 160); this.fwdLen = new Int32Array(n + 1); }
    const fwdActive = this.fwdActive, fwdLen = this.fwdLen;
    F.fill(0, 0, (n + 1) * S);
    F[0] = 1;
    fwdActive[0] = 0; fwdLen[0] = 1;
    let cur = this.activeA, nxt = this.activeB;
    cur[0] = 0;
    let curLen = 1;
    for (let i = 0; i < n; i++) {
      const b = i * S, nb = b + S;
      const p1 = w1[i], p0 = 1 - p1;
      let nxtLen = 0;
      for (let ai = 0; ai < curLen; ai++) {
        const s = cur[ai];
        const f = F[b + s];
        if (!f) continue;
        if (t0[s] >= 0) { const ns = t0[s]; if (!mark[ns]) { mark[ns] = 1; nxt[nxtLen++] = ns; } F[nb + ns] += f * p0; }
        if (t1[s] >= 0) { const ns = t1[s]; if (!mark[ns]) { mark[ns] = 1; nxt[nxtLen++] = ns; } F[nb + ns] += f * p1; }
      }
      for (let ai = 0; ai < nxtLen; ai++) mark[nxt[ai]] = 0;
      let sum = 0;
      for (let ai = 0; ai < nxtLen; ai++) sum += F[nb + nxt[ai]];
      if (sum <= 0) return false;
      const inv = 1 / sum;
      const fa = (i + 1) * 160;
      for (let ai = 0; ai < nxtLen; ai++) { F[nb + nxt[ai]] *= inv; fwdActive[fa + ai] = nxt[ai]; }
      fwdLen[i + 1] = nxtLen;
      const tmp = cur; cur = nxt; nxt = tmp;
      curLen = nxtLen;
      if (!curLen) return false;
    }
    const lb = n * S;
    B.fill(0, 0, (n + 1) * S);
    let tot = 0;
    let curB = this.activeA, nxtB = this.activeB;
    let curBLen = 0;
    for (let s = 0; s < S; s++) if ((accM[s >> 5] >> (s & 31)) & 1) { B[lb + s] = 1; tot += F[lb + s]; curB[curBLen++] = s; }
    if (tot <= 0) return false;
    for (let i = n - 1; i >= 0; i--) {
      const b = i * S, nb = b + S;
      const p1 = w1[i], p0 = 1 - p1;
      let nxtBLen = 0;
      for (let ai = 0; ai < curBLen; ai++) {
        const s = curB[ai];
        const pA = pred1[s], pB = pred2[s];
        if (pA >= 0 && !mark[pA]) { mark[pA] = 1; nxtB[nxtBLen++] = pA; }
        if (pB >= 0 && !mark[pB]) { mark[pB] = 1; nxtB[nxtBLen++] = pB; }
      }
      let sum = 0;
      for (let ai = 0; ai < nxtBLen; ai++) {
        const s = nxtB[ai];
        mark[s] = 0;
        let v = 0;
        if (t0[s] >= 0) v += p0 * B[nb + t0[s]];
        if (t1[s] >= 0) v += p1 * B[nb + t1[s]];
        B[b + s] = v; sum += v;
      }
      if (sum <= 0) return false;
      const inv = 1 / sum;
      for (let ai = 0; ai < nxtBLen; ai++) B[b + nxtB[ai]] *= inv;
      const tmp = curB; curB = nxtB; nxtB = tmp;
      curBLen = nxtBLen;
    }
    for (let i = 0; i < n; i++) {
      const b = i * S, nb = b + S;
      const p1 = w1[i], p0 = 1 - p1;
      let n1 = 0, n0 = 0;
      const fa = i * 160, fl = fwdLen[i];
      for (let ai = 0; ai < fl; ai++) {
        const s = fwdActive[fa + ai];
        const f = F[b + s];
        if (!f) continue;
        if (t1[s] >= 0) n1 += f * p1 * B[nb + t1[s]];
        if (t0[s] >= 0) n0 += f * p0 * B[nb + t0[s]];
      }
      out[i] = (n1 + n0) > 0 ? n1 / (n1 + n0) : 0.5;
    }
    return true;
  }
  // Counterexample-path explanation. cellsA holds the assigned cells of
  // the line (-1 = not assigned). If pos >= 0, explain why pos is forced
  // to val; else explain why the line is contradictory under cellsA.
  // Returns an irreducible list of positions in cellsA.
  explain(L, n, cellsA, pos, val) {
    const inE = new Uint8Array(n);
    const E = [];
    const cells = this.cells;
    const prev = this.prevCells;
    let havePrev = false;
    const setup = () => {
      for (let i = 0; i < n; i++) cells[i] = inE[i] ? cellsA[i] : -1;
      if (pos >= 0) cells[pos] = 1 - val;
    };
    // findPath with incremental forward DP: consecutive setups differ in
    // one position, so F is reused up to the first changed cell.
    const pathNow = () => {
      setup();
      let from = 0;
      if (havePrev) {
        from = n;
        for (let i = 0; i < n; i++) if (cells[i] !== prev[i]) { from = i; break; }
      }
      const ok = this.findPath(L, n, from);
      prev.set(cells.subarray(0, n));
      havePrev = true;
      return ok;
    };
    while (true) {
      if (!pathNow()) break;
      const D = [];
      for (let i = 0; i < n; i++) {
        if (i !== pos && cellsA[i] >= 0 && !inE[i] && this.path[i] !== cellsA[i]) D.push(i);
      }
      if (!D.length) break; // cannot happen for a valid explanation request
      // add the disagreement nearest the explained cell
      let best = D[0], bd = Infinity;
      for (const d of D) { const dist = pos >= 0 ? Math.abs(d - pos) : d; if (dist < bd) { bd = dist; best = d; } }
      inE[best] = 1; E.push(best);
    }
    // deletion pass: drop any element whose removal keeps the explanation
    if (this.nodel) return E;
    for (let i = E.length - 1; i >= 0; i--) {
      inE[E[i]] = 0;
      if (!pathNow()) E.splice(i, 1);
      else inE[E[i]] = 1;
    }
    return E;
  }
}

// ---------- CDCL solver with component decomposition ----------
class Solver {
  constructor(puz, kit, opts) {
    this.W = puz.W; this.H = puz.H; this.N = puz.W * puz.H;
    this.kit = kit;
    this.rows = puz.rowLines; this.cols = puz.colLines;
    this.seed = opts.seed; this.decay = opts.decay; this.probing = opts.probing;
    this.nodel = !!opts.nodel;
    this.noMinimize = !!opts.noMinimize;
    this.sacWork = opts.sacWork || 0;
    this.sacRestartWork = opts.sacRestartWork || 0;
    this.sacDone = false;
    this.sacDirty = new Set();
    this.branchMode = opts.branch || 'vsids';
    this.phaseMode = opts.phase || 'save';
    // BP-guided decimation (v4): run belief propagation over the
    // row/column factor graph, fix confident cells as CDCL decisions
    // (most confident first, batched per decision level), then let
    // CDCL finish the residual core with BP phases. Wrong decimation
    // guesses are ordinary decisions: conflict learning backtracks
    // over them, so completeness is preserved.
    this.bpWork = opts.bpWork || 0;         // work budget for BP phase
    this.bpDamp = opts.bpDamp ?? 0.3;
    this.bpThresh = opts.bpThresh ?? 0.995; // confidence to decimate
    this.bpCore = opts.bpCore ?? 400;       // stop decimating at this core size
    this.bpBatchFrac = opts.bpBatchFrac ?? 0.02;
    this.bpBatchesPerRun = opts.bpBatchesPerRun ?? 999;
    this.bpAgree = opts.bpAgree !== false;
    this.bpIters = opts.bpIters ?? 50;
    this.bpTol = opts.bpTol ?? 2e-4;
    this.bpReinforce = opts.bpReinforce ?? 0;
    this.bpField = null;
    // SAC-on-stall: when BP can no longer decide the residual core,
    // probe core vars (both values) at the base frontier; conflicts
    // learn clauses/units, non-conflicting probes cancel back to the
    // base, so BP guidance survives.
    this.sacStallWork = opts.sacStallWork || 0;
    this.sacStallRounds = 0;
    this.lookaheadCore = opts.lookaheadCore ?? 700;
    this.bpDone = false;
    this.bpMr = null; this.bpMc = null;     // warm-start messages (log-odds)
    this.bpPhase = null;                    // quantized BP beliefs -> phases
    this.bpBelief = null;
    this.bpRounds = 0; this.bpFixed = 0;
    this.rephaseEvery = opts.rephaseEvery || 0; // restarts between BP rephases
    this.restartsSeen = 0;
    // Base levels: BP decimation batches (and component commits) sit
    // at decision levels < baseLevel. Restarts cancel only to
    // baseLevel, so BP guidance survives; conflict analysis may still
    // backtrack below baseLevel (assumptions are ordinary decisions,
    // learnt clauses stay globally valid), which shrinks baseLevel
    // and triggers a fresh BP round under the new facts.
    this.baseLevel = 0;
    this.bpWorkSpent = 0;
    this.explCache = opts.explCache ? new Map() : null;
    this.explHits = 0; this.explMisses = 0;
    this.rowCnt = new Float64Array(this.H);
    this.colCnt = new Float64Array(this.W);
    this.restartIdx = 0;
    const N = this.N;
    this.assign = new Int8Array(N); // 0 unassigned, 1 filled, 2 empty
    this.level = new Int32Array(N);
    this.trailPos = new Int32Array(N).fill(-1);
    this.stamp = new Int32Array(N);
    this.stampCtr = 0;
    this.reasonKind = new Uint8Array(N); // 0 decision, 1 line, 2 clause, 3 committed
    this.reasonLine = new Int32Array(N);
    this.reasonClause = new Int32Array(N);
    this.cacheStamp = new Int32Array(N).fill(-1);
    this.cacheLits = new Array(N).fill(null);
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
    this.conflicts = 0;
    this.decisions = 0;
    this.probes = 0;
    this.commits = 0;
    this.varInc = 1;
    this.lbdSum = 0; this.lbdCount = 0;
    this.lbdQueue = []; this.lbdQueueSum = 0;
    this.confSinceRestart = 0;
    this.branchSet = null;
    this.branchMask = new Uint8Array(N);
    this.probeChoice = -1;
    this.done = null;
    this.started = false;
    this.parent = new Int32Array(N);
    this.cellsA = new Int8Array(Math.max(this.W, this.H));
  }
  litVal(lit) { const a = this.assign[lit >> 1]; if (a === 0) return 0; return ((a === 1) === ((lit & 1) === 0)) ? 1 : -1; }
  falseLit(cell) { return (cell << 1) | (this.assign[cell] === 1 ? 1 : 0); }
  enqueue(lit, kind, data) {
    const v = this.litVal(lit);
    if (v !== 0) return v > 0;
    const cell = lit >> 1;
    this.assign[cell] = (lit & 1) === 0 ? 1 : 2;
    this.level[cell] = this.trailLim.length;
    this.trailPos[cell] = this.trail.length;
    this.stamp[cell] = ++this.stampCtr;
    this.reasonKind[cell] = kind;
    if (kind === 1) this.reasonLine[cell] = data;
    if (kind === 2) this.reasonClause[cell] = data;
    this.trail.push(lit);
    this.queueLine((cell / this.W) | 0);
    this.queueLine(this.H + (cell % this.W));
    if (this.trailLim.length === 0) { this.sacDirty.add((cell / this.W) | 0); this.sacDirty.add(this.H + (cell % this.W)); }
    return true;
  }
  queueLine(li) { if (!this.inQueue[li]) { this.inQueue[li] = 1; this.lineQueue.push(li); } }
  // --- heap over branchSet vars, max activity ---
  heapLess(a, b) { return this.activity[a] > this.activity[b]; }
  heapSwap(i, j) { const h = this.heap; const t = h[i]; h[i] = h[j]; h[j] = t; this.heapPos[h[i]] = i; this.heapPos[h[j]] = j; }
  heapUp(i) { while (i > 0) { const p = (i - 1) >> 1; if (!this.heapLess(this.heap[i], this.heap[p])) break; this.heapSwap(i, p); i = p; } }
  heapDown(i) {
    const h = this.heap;
    while (true) {
      let l = 2 * i + 1, r = l + 1, m = i;
      if (l < h.length && this.heapLess(h[l], h[m])) m = l;
      if (r < h.length && this.heapLess(h[r], h[m])) m = r;
      if (m === i) break;
      this.heapSwap(i, m); i = m;
    }
  }
  heapInsert(v) {
    if (this.heapPos[v] >= 0 || !this.branchMask[v]) return;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  heapPop() {
    const h = this.heap;
    const top = h[0];
    const last = h.pop();
    this.heapPos[top] = -1;
    if (h.length) { h[0] = last; this.heapPos[last] = 0; this.heapDown(0); }
    return top;
  }
  heapRebuild() {
    this.heap.length = 0;
    this.heapPos.fill(-1);
    for (const v of this.branchSet) if (this.assign[v] === 0) { this.heapPos[v] = this.heap.length; this.heap.push(v); }
    for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) { for (let i = 0; i < this.N; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; }
    const i = this.heapPos[v];
    if (i >= 0) this.heapUp(i);
  }
  loadLine(li) {
    const { W, H, assign } = this;
    const cells = this.kit.cells;
    if (li < H) {
      const base = li * W;
      for (let c = 0; c < W; c++) { const a = assign[base + c]; cells[c] = a === 0 ? -1 : a === 1 ? 1 : 0; }
      return { L: this.rows[li], n: W, kind: 0, idx: li };
    }
    const c = li - H;
    for (let r = 0; r < H; r++) { const a = assign[r * W + c]; cells[r] = a === 0 ? -1 : a === 1 ? 1 : 0; }
    return { L: this.cols[c], n: H, kind: 1, idx: c };
  }
  cellAt(kind, idx, pos) { return kind === 0 ? idx * this.W + pos : pos * this.W + idx; }
  explainCached(li, L, n, cellsA, pos, val) {
    if (!this.explCache) return this.kit.explain(L, n, cellsA, pos, val);
    let key = li + ',' + pos + ',' + val + ':';
    for (let p = 0; p < n; p++) if (cellsA[p] >= 0) key += (p * 2 + cellsA[p]) + ',';
    const hit = this.explCache.get(key);
    if (hit) { this.explHits++; return hit; }
    this.explMisses++;
    const E = this.kit.explain(L, n, cellsA, pos, val);
    if (this.explCache.size > 400000) this.explCache.clear();
    this.explCache.set(key, E);
    return E;
  }
  propagate() {
    while (true) {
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
          if (this.litVal(first) === -1) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            return [...lits];
          }
          this.enqueue(first, 2, ci);
        }
        ws.length = j;
      }
      if (!this.lineQueue.length) return null;
      const li = this.lineQueue.pop();
      this.inQueue[li] = 0;
      const { L, n, kind, idx } = this.loadLine(li);
      if (!this.kit.solveLine(L, n)) {
        const cellsA = this.cellsA;
        for (let p = 0; p < n; p++) { const cell = this.cellAt(kind, idx, p); cellsA[p] = this.assign[cell] === 0 ? -1 : this.assign[cell] === 1 ? 1 : 0; }
        const E = this.explainCached(li, L, n, cellsA, -1, 0);
        if (process.env.NONOGRAM_CHECK_LEARNT) {
          const cells = this.kit.cells;
          for (let p = 0; p < n; p++) cells[p] = E.includes(p) ? cellsA[p] : -1;
          if (this.kit.solveLine(L, n)) { console.error('CONFLICT EXPL BAD', { li, E }); process.exit(4); }
        }
        return E.map(p => this.falseLit(this.cellAt(kind, idx, p)));
      }
      const out = this.kit.out;
      for (let p = 0; p < n; p++) {
        if (out[p] >= 0) {
          const cell = this.cellAt(kind, idx, p);
          if (this.assign[cell] === 0) this.enqueue((cell << 1) | (out[p] === 1 ? 0 : 1), 1, li);
        }
      }
    }
  }
  reasonLits(v) {
    if (this.cacheStamp[v] === this.stamp[v]) return this.cacheLits[v];
    let lits;
    if (this.reasonKind[v] === 2) {
      const cl = this.clauses[this.reasonClause[v]];
      lits = cl.lits.slice(1);
      if (process.env.NONOGRAM_CHECK_LEARNT) {
        // lits[0] must be v's literal; every other lit false before v
        if ((cl.lits[0] >> 1) !== v) { console.error('REASON CLAUSE HEAD MISMATCH', v, cl.lits[0], cl.lits); process.exit(4); }
        for (const q of lits) {
          const u = q >> 1;
          if (this.assign[u] === 0 || this.trailPos[u] >= this.trailPos[v] || this.litVal(q) !== -1) {
            console.error('REASON CLAUSE LIT BAD', v, q, 'assign', this.assign[u], 'tp', this.trailPos[u], 'vtp', this.trailPos[v]); process.exit(4);
          }
        }
      }
    } else if (this.reasonKind[v] === 1) {
      const li = this.reasonLine[v];
      const { W, H, assign } = this;
      let L, n, kind, idx;
      if (li < H) { L = this.rows[li]; n = W; kind = 0; idx = li; }
      else { L = this.cols[li - H]; n = H; kind = 1; idx = li - H; }
      const cellsA = this.cellsA;
      const tp = this.trailPos[v];
      for (let p = 0; p < n; p++) {
        const cell = this.cellAt(kind, idx, p);
        cellsA[p] = (assign[cell] !== 0 && this.trailPos[cell] < tp) ? (assign[cell] === 1 ? 1 : 0) : -1;
      }
      const pos = kind === 0 ? v % W : (v / W) | 0;
      const val = assign[v] === 1 ? 1 : 0;
      const E = this.explainCached(li, L, n, cellsA, pos, val);
      lits = E.map(p => this.falseLit(this.cellAt(kind, idx, p)));
      if (process.env.NONOGRAM_CHECK_LEARNT) {
        // E alone must force pos=val on this line
        const cells = this.kit.cells;
        for (let p = 0; p < n; p++) cells[p] = E.includes(p) ? cellsA[p] : -1;
        const okE = this.kit.solveLine(L, n);
        if (!okE || this.kit.out[pos] !== val) {
          console.error('REASON LINE BAD', { v, li, pos, val, E, okE, out: this.kit.out[pos] }); process.exit(4);
        }
        for (const q of lits) {
          const u = q >> 1;
          if (this.trailPos[u] >= tp) { console.error('REASON LINE TP BAD', v, q); process.exit(4); }
        }
      }
    } else {
      lits = [];
    }
    this.cacheStamp[v] = this.stamp[v];
    this.cacheLits[v] = lits;
    return lits;
  }
  analyze(confl) {
    const learnt = [0];
    const touched = [];
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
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
      if (idx < 0) { for (const v of touched) this.seen[v] = 0; return { clause: [], backtrackLevel: 0, lbd: 0 }; }
      p = this.trail[idx--];
      this.seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    levelsSeen.add(curLevel);
    if (process.env.NONOGRAM_DUMP_ANALYZE) {
      this.lastAnalyze = {
        clausePreMin: learnt.slice(), confl: confl.slice(), touched: touched.slice(),
        uip: p, curLevel,
        trail: this.trail.slice(), trailLim: this.trailLim.slice(),
        assign: Int8Array.from(this.assign), level: Int32Array.from(this.level),
        trailPos: Int32Array.from(this.trailPos),
        reasonKind: Uint8Array.from(this.reasonKind), reasonLine: Int32Array.from(this.reasonLine),
        reasonClause: Int32Array.from(this.reasonClause),
        clauses: this.clauses.map(c => ({ lits: c.lits.slice(), deleted: c.deleted })),
      };
      if (process.env.NONOGRAM_STOP_FIRST_ANALYZE) throw new Error('STOP_FIRST_ANALYZE');
    }
    // clause minimization: drop literals implied by the rest of the clause
    if (learnt.length > 2 && !this.noMinimize) {
      const inClause = new Set();
      for (let i = 1; i < learnt.length; i++) inClause.add(learnt[i] >> 1);
      const proven = new Set();
      const kept = [learnt[0]];
      for (let i = 1; i < learnt.length; i++) {
        const v = learnt[i] >> 1;
        if (this.reasonKind[v] !== 1 && this.reasonKind[v] !== 2) { kept.push(learnt[i]); continue; }
        // DFS: v is redundant iff every reason path from v hits the clause
        // (or a level-0 var) before any decision var. Start from v's reason
        // vars (v itself is in the clause by construction).
        const visited = new Set([v]);
        const stack = [];
        for (const q of this.reasonLits(v)) {
          const w = q >> 1;
          if (this.level[w] > 0 && !inClause.has(w)) stack.push(w);
        }
        let redundant = true;
        while (stack.length) {
          const u = stack.pop();
          if (this.level[u] === 0 || inClause.has(u) || proven.has(u)) continue;
          if (visited.has(u)) continue;
          if (this.reasonKind[u] !== 1 && this.reasonKind[u] !== 2) { redundant = false; break; }
          visited.add(u);
          for (const q of this.reasonLits(u)) {
            const w = q >> 1;
            if (this.level[w] > 0 && !inClause.has(w) && !visited.has(w)) stack.push(w);
          }
        }
        if (redundant) { proven.add(v); for (const u of visited) proven.add(u); }
        else kept.push(learnt[i]);
      }
      learnt.length = 0;
      learnt.push(...kept);
      levelsSeen.clear();
      for (let i = 1; i < learnt.length; i++) levelsSeen.add(this.level[learnt[i] >> 1]);
      levelsSeen.add(curLevel);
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
    if (level < this.baseLevel) this.baseLevel = level;
    while (this.trailLim.length > level) {
      const lim = this.trailLim.pop();
      while (this.trail.length > lim) {
        const lit = this.trail.pop();
        const v = lit >> 1;
        this.phase[v] = this.assign[v];
        this.assign[v] = 0;
        this.trailPos[v] = -1;
        this.heapInsert(v);
      }
    }
    this.qhead = this.trail.length;
    // Keep pending line work: lines queued by assignments that survive
    // the backtrack still need processing (dropping them would leave
    // propagation incomplete). Lines queued by popped assignments are
    // harmless to reprocess.
  }
  reduceDB() {
    const cand = [];
    for (let i = 0; i < this.clauses.length; i++) {
      const c = this.clauses[i];
      if (c.deleted || c.lbd <= 2 || c.lits.length <= 2) continue;
      let isReason = false;
      for (const lit of c.lits) { const v = lit >> 1; if (this.assign[v] && this.reasonKind[v] === 2 && this.reasonClause[v] === i) { isReason = true; break; } }
      if (!isReason) cand.push(i);
    }
    cand.sort((a, b) => (this.clauses[b].lbd - this.clauses[a].lbd) || (this.clauses[b].lits.length - this.clauses[a].lits.length));
    const del = Math.floor(cand.length / 2);
    for (let i = 0; i < del; i++) this.clauses[cand[i]].deleted = true;
  }
  // components of unassigned cells under row/column coupling
  components() {
    const { W, H, assign, parent } = this;
    for (let i = 0; i < this.N; i++) parent[i] = assign[i] === 0 ? i : -1;
    const find = x => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    const union = (a, b) => { const ra = find(a), rb = find(b); if (ra !== rb) parent[ra] = rb; };
    for (let r = 0; r < H; r++) {
      let f = -1;
      for (let c = 0; c < W; c++) { const i = r * W + c; if (assign[i] === 0) { if (f < 0) f = i; else union(f, i); } }
    }
    for (let c = 0; c < W; c++) {
      let f = -1;
      for (let r = 0; r < H; r++) { const i = r * W + c; if (assign[i] === 0) { if (f < 0) f = i; else union(f, i); } }
    }
    const by = new Map();
    for (let i = 0; i < this.N; i++) {
      if (assign[i] !== 0) continue;
      const rt = find(i);
      if (!by.has(rt)) by.set(rt, []);
      by.get(rt).push(i);
    }
    return [...by.values()].sort((a, b) => (a.length - b.length) || (a[0] - b[0]));
  }
  setBranchSet() {
    const comps = this.components();
    if (!comps.length) { this.branchSet = []; return false; }
    this.branchSet = comps[0];
    this.branchMask.fill(0);
    for (const v of this.branchSet) this.branchMask[v] = 1;
    if (this.branchMode === 'line' || this.phaseMode === 'frac') {
      const { W, H } = this;
      const fr = new Float64Array(this.N), fc = new Float64Array(this.N);
      for (let li = 0; li < W + H; li++) {
        const { L, n, kind, idx } = this.loadLine(li);
        if (this.branchMode === 'line') {
          const cnt = this.kit.countPaths(L, n, 1e6);
          if (kind === 0) this.rowCnt[idx] = cnt; else this.colCnt[idx] = cnt;
        }
        if (this.phaseMode === 'frac') {
          const f = this.kit.lineFrac(L, n);
          if (kind === 0) { for (let c = 0; c < W; c++) fr[idx * W + c] = f ? f[c] : 0.5; }
          else { for (let r = 0; r < H; r++) fc[r * W + idx] = f ? f[r] : 0.5; }
        }
      }
      if (this.phaseMode === 'frac') {
        for (const v of this.branchSet) this.phase[v] = ((fr[v] + fc[v]) / 2 >= 0.5) ? 1 : 2;
      }
    }
    this.heapRebuild();
    return true;
  }
  branchSetDone() {
    if (!this.branchSet) return false;
    for (const v of this.branchSet) if (this.assign[v] === 0) return false;
    return true;
  }
  // Commit a fully assigned branch component as a new base level.
  // Returns 'ok'|'unsat'|'solved'.
  commitBranch() {
    const vals = this.branchSet.map(v => this.assign[v]);
    const cells = this.branchSet.slice();
    this.cancelUntil(this.baseLevel);
    for (let i = 0; i < cells.length; i++) {
      // one level per cell (see bpRound: 1UIP needs one decision/level)
      this.trailLim.push(this.trail.length);
      this.enqueue((cells[i] << 1) | (vals[i] === 1 ? 0 : 1), 3, 0);
    }
    this.baseLevel = this.trailLim.length;
    this.commits++;
    const confl = this.propagate();
    if (confl) {
      const r = this.handleConflicts(confl);
      if (r === 'unsat') return 'unsat';
      if (!this.setBranchSet()) return 'solved';
      return 'ok';
    }
    if (!this.setBranchSet()) return 'solved';
    return 'ok';
  }
  luby(i) {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }
  shouldRestart() {
    if (this.confSinceRestart >= 100 * this.luby(this.restartIdx + 1)) return true;
    if (this.confSinceRestart < 50) return false;
    const globalAvg = this.lbdSum / Math.max(1, this.lbdCount);
    const recentAvg = this.lbdQueueSum / Math.max(1, this.lbdQueue.length);
    return recentAvg > globalAvg * 1.1;
  }
  // Debug: verify a learnt clause by independent propagation. The
  // negation of a sound 1UIP clause must propagate to a conflict
  // using line GAC + previously learnt clauses alone.
  checkLearnt(clause, confl) {
    const saved = {
      assign: Int8Array.from(this.assign), level: Int32Array.from(this.level),
      trailPos: Int32Array.from(this.trailPos), stamp: Int32Array.from(this.stamp),
      reasonKind: Uint8Array.from(this.reasonKind), reasonLine: Int32Array.from(this.reasonLine),
      reasonClause: Int32Array.from(this.reasonClause),
      trail: this.trail.slice(), trailLim: this.trailLim.slice(), qhead: this.qhead,
      lineQueue: this.lineQueue.slice(), inQueue: Uint8Array.from(this.inQueue),
      baseLevel: this.baseLevel, stampCtr: this.stampCtr,
      cacheStamp: Int32Array.from(this.cacheStamp), cacheLits: this.cacheLits.slice(),
      clauseLits: this.clauses.map(c => c.lits.slice()),
      watches: this.watches.map(w2 => w2.slice()),
      heap: this.heap.slice(), heapPos: Int32Array.from(this.heapPos),
    };
    // fresh state: keep clauses/watches (watch positions may move; that is harmless)
    this.assign.fill(0); this.trailPos.fill(-1); this.trail.length = 0; this.trailLim.length = 0;
    this.qhead = 0; this.lineQueue.length = 0; this.inQueue.fill(0); this.baseLevel = 0;
    this.cacheStamp.fill(-1);
    for (let li = 0; li < this.W + this.H; li++) this.queueLine(li);
    let ok = true;
    for (const lit of (this.units || [])) { if (!this.enqueue(lit, 3, 0)) { ok = false; break; } }
    if (ok) for (const lit of clause) { if (!this.enqueue(lit ^ 1, 3, 0)) { ok = false; break; } }
    let confl2 = ok ? this.propagate() : [0];
    if (!confl2) {
      console.error('UNSOUND LEARNT CLAUSE', JSON.stringify(clause), 'from confl', JSON.stringify(confl), 'conf#', this.conflicts);
      process.exit(3);
    }
    // restore
    this.assign.set(saved.assign); this.level.set(saved.level); this.trailPos.set(saved.trailPos);
    this.stamp.set(saved.stamp); this.reasonKind.set(saved.reasonKind); this.reasonLine.set(saved.reasonLine);
    this.reasonClause.set(saved.reasonClause); this.trail = saved.trail; this.trailLim = saved.trailLim;
    this.qhead = saved.qhead; this.lineQueue = saved.lineQueue; this.inQueue.set(saved.inQueue);
    this.baseLevel = saved.baseLevel; this.stampCtr = saved.stampCtr;
    this.cacheStamp.set(saved.cacheStamp); this.cacheLits = saved.cacheLits;
    this.clauses.forEach((c, i) => { c.lits = saved.clauseLits[i]; });
    this.watches = saved.watches;
    this.heap = saved.heap; this.heapPos.set(saved.heapPos);
    // line caches: force recompute (snapshot guard makes this unnecessary, but be safe)
    for (const L of [...this.rows, ...this.cols]) L.incValid = false;
  }
  // Handle a conflict chain. Returns 'ok' | 'unsat' | 'restarted'.
  handleConflicts(confl) {
    while (confl) {
      this.conflicts++;
      this.confSinceRestart++;
      this.varInc *= this.decay;
      if (this.trailLim.length === 0) { log('UNSAT level0 conflict', { confl }); return 'unsat'; }
      const { clause, backtrackLevel, lbd } = this.analyze(confl);
      if (clause.length === 0) { log('UNSAT analyze empty', { confl }); return 'unsat'; }
      this.lbdSum += lbd; this.lbdCount++;
      this.lbdQueue.push(lbd); this.lbdQueueSum += lbd;
      if (this.lbdQueue.length > 50) this.lbdQueueSum -= this.lbdQueue.shift();
      if (process.env.NONOGRAM_CHECK_LEARNT) this.checkLearnt(clause, confl);
      this.cancelUntil(backtrackLevel);
      if (clause.length === 1) {
        (this.units ??= []).push(clause[0]);
        if (!this.enqueue(clause[0], 3, 0)) return 'unsat';
      } else {
        const ci = this.clauses.length;
        this.clauses.push({ lits: clause.slice(), lbd, deleted: false });
        for (const lit of clause) { const v = lit >> 1; this.sacDirty.add((v / this.W) | 0); this.sacDirty.add(this.H + (v % this.W)); }
        this.watches[clause[0]].push(ci);
        this.watches[clause[1]].push(ci);
        this.enqueue(clause[0], 2, ci);
      }
      confl = this.propagate();
      if (!confl && this.shouldRestart()) {
        this.confSinceRestart = 0;
        this.restartIdx++;
        this.cancelUntil(this.baseLevel);
        this.reduceDB();
        return 'restarted';
      }
    }
    return 'ok';
  }
  // Lookahead branching for small cores: probe both values of the
  // most active branch vars, score by propagation-gain product,
  // learn from any failed literal. Returns 'learned' if a conflict
  // was learned (caller should re-decide), else 'ok' with
  // probeChoice/lookaheadVal set.
  lookaheadRound(topK) {
    const cand = this.branchSet.filter(v => this.assign[v] === 0);
    cand.sort((a, b) => (this.activity[b] - this.activity[a]) || (a - b));
    const top = cand.slice(0, topK);
    let bestVar = -1, bestScore = -1, bestVal = 1;
    const baseLvl = this.trailLim.length;
    for (const v of top) {
      if (this.assign[v] !== 0) continue;
      let g1 = 0, g2 = 0;
      let learned = false;
      for (const val of [this.phase[v], this.phase[v] === 1 ? 2 : 1]) {
        const lim = this.trail.length;
        this.trailLim.push(lim);
        this.enqueue((v << 1) | (val === 1 ? 0 : 1), 0, 0);
        this.probes++;
        const confl = this.propagate();
        if (confl) {
          const r = this.handleConflicts(confl);
          if (r === 'unsat') { this.done = 'unsat'; return 'learned'; }
          learned = true;
          break;
        }
        const gain = this.trail.length - lim;
        if (val === this.phase[v]) g1 = gain; else g2 = gain;
        this.cancelUntil(baseLvl);
      }
      if (learned) return 'learned';
      const score = g1 * g2 + g1 + g2;
      if (score > bestScore) { bestScore = score; bestVar = v; bestVal = g1 >= g2 ? this.phase[v] : (this.phase[v] === 1 ? 2 : 1); }
    }
    if (bestVar >= 0) { this.probeChoice = bestVar; this.lookaheadVal = bestVal; this.lookaheadVar = bestVar; }
    return 'ok';
  }
  // Failed-literal probing at level 0 over the current branch component.
  // Returns 'learned' if a unit/clause was learned, else 'ok'.
  probeRound(workCap) {
    const startWork = this.kit.work;
    const cand = this.branchSet.filter(v => this.assign[v] === 0);
    cand.sort((a, b) => (this.activity[b] - this.activity[a]) || (a - b));
    const top = cand.slice(0, 24);
    let bestVar = -1, bestScore = -1;
    for (const v of top) {
      if (this.kit.work - startWork > workCap) break;
      if (this.assign[v] !== 0) continue;
      let score = 1;
      let learned = false;
      for (const val of [this.phase[v], this.phase[v] === 1 ? 2 : 1]) {
        const lim = this.trail.length;
        this.trailLim.push(lim);
        this.enqueue((v << 1) | (val === 1 ? 0 : 1), 0, 0);
        this.probes++;
        const confl = this.propagate();
        if (confl) {
          const r = this.handleConflicts(confl);
          if (r === 'unsat') { this.done = 'unsat'; return 'learned'; }
          learned = true;
          break;
        }
        score *= (this.trail.length - lim);
        this.cancelUntil(this.baseLevel);
      }
      if (learned) return 'learned';
      if (score > bestScore) { bestScore = score; bestVar = v; }
    }
    if (bestVar >= 0) {
      this.probeChoice = bestVar;
      for (let i = 0; i < 3; i++) this.bumpVar(bestVar);
    }
    return 'ok';
  }
  // Singleton-consistency probing: probe unassigned vars (both values,
  // ordered by fewest line placements first), assign forced vars at
  // level 0 via learnt units, repeat until a round forces nothing new
  // or the work cap is spent. With fullRounds=false, candidates are
  // restricted to vars in lines touched by new level-0 information
  // (sacDirty) since the last SAC - far cheaper on restarts.
  sac(capWork, fullRounds = true) {
    const startWork = this.kit.work;
    let changed = true;
    let rounds = 0;
    while (changed && this.kit.work - startWork < capWork && !this.done) {
      changed = false;
      rounds++;
      // line placement counts under current (level-0) assignments
      const rowCnt = new Float64Array(this.H), colCnt = new Float64Array(this.W);
      for (let li = 0; li < this.W + this.H; li++) {
        const { L, n, kind, idx } = this.loadLine(li);
        const cnt = this.kit.countPaths(L, n, 1e6);
        if (kind === 0) rowCnt[idx] = cnt; else colCnt[idx] = cnt;
      }
      const vars = [];
      if (fullRounds) {
        for (let v = 0; v < this.N; v++) if (this.assign[v] === 0) vars.push(v);
      } else {
        const seen = new Set();
        for (const li of this.sacDirty) {
          const n = li < this.H ? this.W : this.H;
          const kind = li < this.H ? 0 : 1;
          const idx = li < this.H ? li : li - this.H;
          for (let p = 0; p < n; p++) {
            const v = this.cellAt(kind, idx, p);
            if (this.assign[v] === 0 && !seen.has(v)) { seen.add(v); vars.push(v); }
          }
        }
      }
      this.sacDirty.clear();
      vars.sort((a, b) => {
        const ka = Math.min(rowCnt[(a / this.W) | 0], colCnt[a % this.W]);
        const kb = Math.min(rowCnt[(b / this.W) | 0], colCnt[b % this.W]);
        return (ka - kb) || (this.activity[b] - this.activity[a]) || (a - b);
      });
      for (const v of vars) {
        if (this.kit.work - startWork >= capWork) break;
        if (this.assign[v] !== 0) continue;
        for (const val of [this.phase[v], this.phase[v] === 1 ? 2 : 1]) {
          this.trailLim.push(this.trail.length);
          this.enqueue((v << 1) | (val === 1 ? 0 : 1), 0, 0);
          this.probes++;
          const confl = this.propagate();
          if (confl) {
            const r = this.handleConflicts(confl);
            if (r === 'unsat') { this.done = 'unsat'; return; }
            changed = true;
            break;
          }
          this.cancelUntil(this.baseLevel);
        }
      }
      log('sac round', rounds, 'changed', changed, 'lvl0', this.trailLim.length ? this.trailLim[0] : this.trail.length, 'work+', this.kit.work - startWork);
    }
    this.setBranchSet();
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
      let x = ((i + 1) * 2654435761 ^ (this.seed * 40503)) >>> 0;
      x ^= x >> 13; x = (x * 1274126177) >>> 0; x ^= x >> 16;
      this.activity[i] = (1 - Math.abs(p - 0.5) * 2) + (x / 4294967296) * 0.01;
    }
  }
  unassignedCount() {
    let c = 0;
    for (let i = 0; i < this.N; i++) if (this.assign[i] === 0) c++;
    return c;
  }
  // One BP run (warm-started, dirty-line scheduling) under current
  // base assignments. Only lines whose incoming messages moved by
  // more than bpTol since their last evaluation are recomputed.
  // Returns quantized beliefs (prob of filled) or null on contradiction.
  bpRun(maxSweeps) {
    const { W, H, N, assign } = this;
    if (!this.bpMr) { this.bpMr = new Float64Array(N); this.bpMc = new Float64Array(N); }
    const mr = this.bpMr, mc = this.bpMc;
    const maxN = Math.max(W, H);
    if (!this.bpW) { this.bpW = new Float64Array(maxN); this.bpOut = new Float64Array(maxN); }
    const w = this.bpW, out = this.bpOut;
    const damp = this.bpDamp;
    const tol = this.bpTol ?? 2e-4;
    const clamp = x => x > 30 ? 30 : x < -30 ? -30 : x;
    const sig = x => 1 / (1 + Math.exp(-x));
    if (!this.bpRowMarg) { this.bpRowMarg = new Float64Array(N); this.bpColMarg = new Float64Array(N); }
    if (!this.bpDirtyR) { this.bpDirtyR = new Uint8Array(H); this.bpDirtyC = new Uint8Array(W); }
    const dR = this.bpDirtyR, dC = this.bpDirtyC;
    dR.fill(1); dC.fill(1);
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let anyDirty = false;
      for (let r = 0; r < H; r++) {
        if (!dR[r]) continue;
        dR[r] = 0; anyDirty = true;
        for (let c = 0; c < W; c++) { const i = r * W + c; const a = assign[i]; w[c] = a === 0 ? sig(mc[i] + (this.bpField ? this.bpField[i] : 0)) : a === 1 ? 1 - 1e-9 : 1e-9; }
        if (!this.kit.lineMarginal(this.rows[r], W, w, out)) return null;
        for (let c = 0; c < W; c++) {
          const i = r * W + c;
          this.bpRowMarg[i] = out[c];
          if (assign[i] !== 0) continue;
          const m = out[c] < 1e-9 ? 1e-9 : out[c] > 1 - 1e-9 ? 1 - 1e-9 : out[c];
          const target = clamp(Math.log(m / (1 - m)) - mc[i] - (this.bpField ? this.bpField[i] : 0));
          const nv = clamp(mr[i] * damp + target * (1 - damp));
          if (Math.abs(nv - mr[i]) > tol) dC[c] = 1;
          mr[i] = nv;
        }
      }
      for (let c = 0; c < W; c++) {
        if (!dC[c]) continue;
        dC[c] = 0; anyDirty = true;
        for (let r = 0; r < H; r++) { const i = r * W + c; const a = assign[i]; w[r] = a === 0 ? sig(mr[i] + (this.bpField ? this.bpField[i] : 0)) : a === 1 ? 1 - 1e-9 : 1e-9; }
        if (!this.kit.lineMarginal(this.cols[c], H, w, out)) return null;
        for (let r = 0; r < H; r++) {
          const i = r * W + c;
          this.bpColMarg[i] = out[r];
          if (assign[i] !== 0) continue;
          const m = out[r] < 1e-9 ? 1e-9 : out[r] > 1 - 1e-9 ? 1 - 1e-9 : out[r];
          const target = clamp(Math.log(m / (1 - m)) - mr[i] - (this.bpField ? this.bpField[i] : 0));
          const nv = clamp(mc[i] * damp + target * (1 - damp));
          if (Math.abs(nv - mc[i]) > tol) dR[r] = 1;
          mc[i] = nv;
        }
      }
      if (!anyDirty) break;
    }
    const belief = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const a = assign[i];
      const f = this.bpField ? this.bpField[i] : 0;
      belief[i] = a !== 0 ? (a === 1 ? 1 : 0) : Math.round(sig(mr[i] + mc[i] + f) * 1e6) / 1e6;
    }
    return belief;
  }
  // One BP decimation round. Must be called with trailLim.length ===
  // baseLevel (search decisions fully cancelled). Runs BP under the
  // current base assignments, fixes one batch of confident cells as a
  // new base level, propagates (learning from any conflict), and
  // refreshes phases. Returns 'ok' | 'solved' | 'unsat' | 'none'
  // ('none' = no batch fixed; CDCL should search the core).
  bpRound() {
    const unknown = this.unassignedCount();
    if (unknown === 0) return 'solved';
    const belief = this.bpRun(this.bpIters ?? 50);
    if (!belief) return 'unsat';
    this.bpBelief = belief;
    this.bpRounds++;
    this.bpApplyPhases();
    if (this.bpReinforce > 0) {
      if (!this.bpField) this.bpField = new Float64Array(this.N);
      const gamma = this.bpReinforce;
      for (let i = 0; i < this.N; i++) {
        if (this.assign[i] !== 0) continue;
        const b = belief[i] < 1e-6 ? 1e-6 : belief[i] > 1 - 1e-6 ? 1 - 1e-6 : belief[i];
        const lo = Math.max(-6, Math.min(6, Math.log(b / (1 - b))));
        const nf = this.bpField[i] + gamma * lo;
        this.bpField[i] = nf > 10 ? 10 : nf < -10 ? -10 : nf;
      }
    }
    const thresh = this.bpThresh;
    const cand = [];
    for (let i = 0; i < this.N; i++) {
      if (this.assign[i] !== 0) continue;
      const b = belief[i];
      if (!(b >= thresh || b <= 1 - thresh)) continue;
      // agreement: row and column marginals must lean the same way
      if (this.bpAgree !== false) {
        const rm = this.bpRowMarg[i], cm = this.bpColMarg[i];
        if (b >= 0.5 && (rm < 0.9 || cm < 0.9)) continue;
        if (b < 0.5 && (rm > 0.1 || cm > 0.1)) continue;
      }
      cand.push(i);
    }
    if (!cand.length) {
      if (unknown <= this.bpCore) return 'none';
      const all = [];
      for (let i = 0; i < this.N; i++) if (this.assign[i] === 0) all.push(i);
      all.sort((a, b2) => (Math.abs(belief[b2] - 0.5) - Math.abs(belief[a] - 0.5)) || (a - b2));
      cand.push(...all.slice(0, 8));
    }
    cand.sort((a, b2) => (Math.abs(belief[b2] - 0.5) - Math.abs(belief[a] - 0.5)) || (a - b2));
    // Fix batches from this one BP run, propagating between batches;
    // re-running BP per batch would waste most of the BP budget.
    // Batch size adapts: halves after a batch conflict (finer levels
    // lose less guidance to backtracking), floor 8.
    if (this.bpBatchSize === undefined) this.bpBatchSize = Math.max(16, Math.floor(unknown * (this.bpBatchFrac ?? 0.03)));
    const batchSize = this.bpBatchSize;
    let ci = 0;
    let batches = 0;
    const maxBatches = this.bpBatchesPerRun ?? 999;
    while (ci < cand.length && batches < maxBatches) {
      batches++;
      let inBatch = 0;
      while (ci < cand.length && inBatch < batchSize) {
        const v = cand[ci++];
        if (this.assign[v] !== 0) continue;
        // One decision level per cell: 1UIP analysis assumes a
        // single decision per level; batching several decisions into
        // one level would let analysis resolve the extra decisions
        // away instead of recording them in the learnt clause.
        this.trailLim.push(this.trail.length);
        this.decisions++;
        this.enqueue((v << 1) | (belief[v] >= 0.5 ? 0 : 1), 0, 0);
        this.bpFixed++;
        inBatch++;
      }
      if (inBatch === 0) break;
      this.baseLevel = this.trailLim.length;
      const confl = this.propagate();
      if (confl) {
        this.bpBatchSize = Math.max(8, Math.floor(this.bpBatchSize / 2));
        const r = this.handleConflicts(confl);
        if (r === 'unsat') { this.done = 'unsat'; return 'unsat'; }
        return 'ok'; // facts changed; caller re-runs BP
      }
      if (this.unassignedCount() === 0) return 'solved';
    }
    return 'ok';
  }
  // Apply BP beliefs as phases (and uncertainty-boosted activity).
  bpApplyPhases() {
    if (!this.bpBelief) return;
    if (!this.bpPhase) this.bpPhase = new Int8Array(this.N);
    for (let i = 0; i < this.N; i++) {
      this.bpPhase[i] = this.bpBelief[i] >= 0.5 ? 1 : 2;
      this.phase[i] = this.bpPhase[i];
    }
  }
  // Resumable. Returns 'solved' | 'budget' | 'unsat'.
  solve(budget) {
    if (this.done) return this.done;
    this.kit.nodel = this.nodel;
    if (!this.started) {
      this.started = true;
      this.initPhases();
      for (let li = 0; li < this.W + this.H; li++) this.queueLine(li);
      const c0 = this.propagate();
      if (c0) { this.done = 'unsat'; return this.done; }
      if (!this.setBranchSet()) { this.done = 'solved'; return this.done; }
    }
    const workLimit = this.kit.work + budget;
    if (this.sacWork > 0 && !this.sacDone && this.trailLim.length === 0) {
      this.sacDone = true;
      this.sac(Math.min(this.sacWork, budget), true);
      this.sacDirty.clear();
      if (this.done) return this.done;
      if (!this.branchSet || !this.branchSet.length) { this.done = 'solved'; return this.done; }
    }
    while (true) {
      if (this.done) return this.done;
      if (this.kit.work > workLimit) return 'budget';
      // BP decimation interleave: at the base frontier, fix another
      // confident batch before CDCL searches the residual core.
      if (this.bpWork > 0 && this.trailLim.length === this.baseLevel && this.bpWorkSpent < this.bpWork && (this.bpNoneMark === undefined || this.bpNoneMark < 0 || this.conflicts > this.bpNoneMark + 100)) {
        const unk = this.unassignedCount();
        if (unk > this.bpCore) {
          const wBefore = this.kit.work;
          const r = this.bpRound();
          this.bpWorkSpent += this.kit.work - wBefore;
          if (this.done) return this.done;
          if (r === 'solved') { this.done = 'solved'; return this.done; }
          if (r === 'unsat') { this.done = 'unsat'; return this.done; }
          if (r === 'ok') {
            // stall detection: BP rounds stop shrinking the core
            const unkNow = this.unassignedCount();
            if (this.bpStallUnknown === undefined || unkNow < this.bpStallUnknown - 16) {
              this.bpStallUnknown = unkNow; this.bpStallCount = 0;
            } else if (++this.bpStallCount >= 3 && this.sacStallWork > 0 && this.sacStallRounds < 3 && unkNow <= 1500 && this.trailLim.length === this.baseLevel) {
              this.bpStallCount = 0;
              this.sacStallRounds++;
              const lvl0Before = this.trailLim.length ? this.trailLim[0] : this.trail.length;
              this.sac(Math.min(this.sacStallWork, workLimit - this.kit.work), true);
              if (this.done) return this.done;
              const lvl0After = this.trailLim.length ? this.trailLim[0] : this.trail.length;
              log('sacStall(stall) round', this.sacStallRounds, 'lvl0', lvl0Before, '->', lvl0After, 'unassigned', this.unassignedCount(), 'baseLevel', this.baseLevel);
              if (this.unassignedCount() === 0) { this.done = 'solved'; return this.done; }
              this.bpStallUnknown = this.unassignedCount();
              continue;
            }
            if (this.trailLim.length === this.baseLevel) {
              if (!this.setBranchSet()) { this.done = 'solved'; return this.done; }
            } else {
              this.heapRebuild();
            }
            continue;
          }
          // r === 'none': core is BP-undecided. Try SAC probing on
          // the core before handing it to CDCL; then allow BP again.
          if (this.sacStallWork > 0 && this.sacStallRounds < 3 && unk <= 1500) {
            this.sacStallRounds++;
            const lvl0Before = this.trailLim.length ? this.trailLim[0] : this.trail.length;
            this.sac(Math.min(this.sacStallWork, workLimit - this.kit.work), true);
            if (this.done) return this.done;
            const lvl0After = this.trailLim.length ? this.trailLim[0] : this.trail.length;
            log('sacStall round', this.sacStallRounds, 'lvl0', lvl0Before, '->', lvl0After, 'unassigned', this.unassignedCount(), 'baseLevel', this.baseLevel);
            if (this.unassignedCount() === 0) { this.done = 'solved'; return this.done; }
            this.bpNoneMark = -1;
            continue;
          }
          // Prevent a busy loop: only retry BP after search progress.
          this.bpNoneMark = this.conflicts;
        }
      }
      if (this.branchSetDone()) {
        const r = this.commitBranch();
        if (r === 'unsat') { this.done = 'unsat'; return this.done; }
        if (r === 'solved') { this.done = 'solved'; return this.done; }
        continue;
      }
      if (this.branchMode === 'lookahead') {
        let branchUnk = 0;
        for (const bv of this.branchSet) if (this.assign[bv] === 0) branchUnk++;
        if (branchUnk > 0 && branchUnk <= (this.lookaheadCore ?? 700)) {
          const lr = this.lookaheadRound(16);
          if (this.done) return this.done;
          if (lr === 'learned') continue;
        }
      }
      let v = -1;
      if (this.probeChoice >= 0 && this.assign[this.probeChoice] === 0 && this.branchMask[this.probeChoice]) {
        v = this.probeChoice;
      }
      this.probeChoice = -1;
      if (v < 0 && this.branchMode === 'line') {
        const cand = [];
        while (this.heap.length && cand.length < 30) {
          const c = this.heapPop();
          if (this.assign[c] === 0 && this.branchMask[c]) cand.push(c);
        }
        let bestScore = -Infinity;
        for (const c of cand) {
          const mc = Math.min(this.rowCnt[(c / this.W) | 0], this.colCnt[c % this.W]);
          const score = this.activity[c] / Math.sqrt(mc + 1);
          if (score > bestScore) { bestScore = score; v = c; }
        }
        for (const c of cand) if (c !== v) this.heapInsert(c);
      }
      while (v < 0 && this.heap.length) {
        const cand = this.heapPop();
        if (this.assign[cand] === 0 && this.branchMask[cand]) v = cand;
      }
      if (v < 0) { this.heapRebuild(); continue; }
      this.decisions++;
      this.trailLim.push(this.trail.length);
      const decVal = (this.lookaheadVal !== undefined && this.lookaheadVar === v) ? this.lookaheadVal : this.phase[v];
      this.enqueue((v << 1) | (decVal === 1 ? 0 : 1), 0, 0);
      const confl = this.propagate();
      if (confl) {
        const r = this.handleConflicts(confl);
        if (r === 'unsat') { this.done = 'unsat'; return this.done; }
        if (r === 'restarted') {
          this.restartsSeen++;
          if (this.rephaseEvery > 0 && this.bpPhase && this.restartsSeen % this.rephaseEvery === 0) {
            for (let i = 0; i < this.N; i++) this.phase[i] = this.bpPhase[i];
          }
          if (!this.setBranchSet()) { this.done = 'solved'; return this.done; }
          if (this.sacRestartWork > 0 && this.kit.work < workLimit) {
            this.sac(Math.min(this.sacRestartWork, workLimit - this.kit.work), false);
            if (this.done) return this.done;
            if (!this.branchSet || !this.branchSet.length) { this.done = 'solved'; return this.done; }
          } else if (this.probing && this.kit.work < workLimit) {
            this.probeRound(Math.min(6000, workLimit - this.kit.work));
            if (this.done) return this.done;
            // probing may have assigned branch cells; refresh component view
            if (this.trailLim.length === this.baseLevel) this.setBranchSet();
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

// ---------- driver ----------
const TOTAL_POOL = 5800000; // work units (BP marginals count 24), calibrated for <=21s local worst case (judge wall 60s, timeout scores nothing)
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
    puz.solvers = [null, null, null, null, null, null];
    puz.spent = 0;
    puzzles.push(puz);
    const dir = join(OUT, name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), gridText(puz, new Int8Array(puz.area)));
  }
  if (!puzzles.length) return;
  const maxN = Math.max(...puzzles.map(p => Math.max(p.W, p.H)));
  const kit = new LineKit(maxN);
  // Portfolio variants (v4): BP decimation solves most instances
  // outright; loose BP is fast, tight BP cracks the hard tail, and
  // CDCL variants remain as fallback for BP-resistant cores.
  const OPTS = [
    // V0 BP-loose: fast sweeps, solves the bulk
    { seed: 11, decay: 1.05, probing: true, bpWork: 600000, bpBatchesPerRun: 1, bpBatchFrac: 0.02, bpIters: 12, bpTol: 0.01, bpDamp: 0.1, bpThresh: 0.995, bpCore: 400 },
    // V1 BP-tight: converged beliefs, fine batches
    { seed: 11, decay: 1.05, probing: true, bpWork: 2400000, bpBatchesPerRun: 1, bpBatchFrac: 0.02, bpIters: 20, bpTol: 0.002, bpDamp: 0.25, bpThresh: 0.995, bpCore: 400 },
    // V2 BP-core: decimate less, CDCL core with BP rephasing
    { seed: 97, decay: 1.02, probing: true, bpWork: 700000, bpBatchesPerRun: 1, bpBatchFrac: 0.02, bpIters: 12, bpTol: 0.01, bpDamp: 0.1, bpThresh: 0.995, bpCore: 1500, rephaseEvery: 5 },
    // V3 BP-tight2: stricter threshold, smaller batches, other seed
    { seed: 555, decay: 1.08, probing: true, bpWork: 2400000, bpBatchesPerRun: 1, bpBatchFrac: 0.01, bpIters: 30, bpTol: 0.001, bpDamp: 0.3, bpThresh: 0.999, bpCore: 300 },
    // V4 CDCL + SAC (v3's medium cracker)
    { seed: 11, decay: 1.05, probing: true, sacWork: 500000, sacRestartWork: 120000 },
    // V5 CDCL plain, different seed/decay
    { seed: 555, decay: 1.08, probing: true },
    // V6 BP-strict-core800: strict threshold, CDCL core at 800 with
    // explanation cache + rephasing (cracks BP-resistant larges)
    { seed: 11, decay: 1.05, probing: true, bpWork: 1000000, bpBatchesPerRun: 1, bpBatchFrac: 0.01, bpIters: 30, bpTol: 0.001, bpDamp: 0.3, bpThresh: 0.999, bpCore: 800, explCache: true, rephaseEvery: 5 },
  ];
  let poolLeft = TOTAL_POOL;
  const runSlice = (puz, which, budget) => {
    if (puz.solved || budget <= 0 || poolLeft <= 0) return;
    const b = Math.min(budget, poolLeft);
    if (!puz.solvers[which]) puz.solvers[which] = new Solver(puz, kit, OPTS[which]);
    const solver = puz.solvers[which];
    if (solver.done) return;
    const before = kit.work;
    let res;
    try { res = solver.solve(b); } catch (e) { log(puz.name, which, 'error', String(e)); solver.done = 'unsat'; return; }
    const used = kit.work - before;
    poolLeft -= used;
    puz.spent += used;
    log(puz.name, 'solver' + which, res, 'work+', used, 'conf', solver.conflicts, 'dec', solver.decisions, 'probes', solver.probes, 'commits', solver.commits, 'unassigned', solver.unassignedCount(), 'poolLeft', poolLeft);
    if (res === 'solved') {
      const g = solver.gridArray();
      if (verify(puz, g)) {
        puz.solved = true;
        writeFileSync(join(OUT, puz.name, 'solution.txt'), gridText(puz, g));
      } else {
        log(puz.name, 'solver' + which, 'solved but verify FAILED');
      }
    }
  };
  // Phases: every puzzle gets the cheap BP-loose chance first, then
  // tight BP, then the remaining variants; leftover pool round-robins.
  // Order within a phase: smallest area first (cheap wins banked
  // early, hard larges still get funded in later phases).
  const byArea = [...puzzles].sort((a, b) => (a.area - b.area) || (a.name < b.name ? -1 : 1));
  const phases = [
    [0, 450000],   // BP-loose
    [1, 1400000],  // BP-tight (capped first pass; round-robin resumes)
    [6, 1400000],  // BP-strict-core800
    [3, 1400000],  // BP-tight2
    [2, 1200000],  // BP-core + rephase
    [4, 800000],   // CDCL + SAC
    [5, 1400000],  // CDCL plain
  ];
  for (const [which, slice] of phases) {
    for (const p of byArea) {
      if (poolLeft <= 0) break;
      runSlice(p, which, slice);
    }
    log('phase done variant', which, 'poolLeft', poolLeft, 'solved', puzzles.filter(p => p.solved).length + '/' + puzzles.length);
  }
  let pass = 0;
  while (poolLeft > 0 && puzzles.some(p => !p.solved)) {
    let progressed = false;
    for (const p of byArea) {
      if (p.solved) continue;
      const which = [1, 6, 3, 2, 5, 4, 0][pass % 7];
      const before = p.spent;
      runSlice(p, which, 700000);
      if (p.spent > before) progressed = true;
      if (poolLeft <= 0) break;
    }
    pass++;
    if (!progressed) break;
  }
  log('done poolLeft', poolLeft, 'solved', puzzles.filter(p => p.solved).map(p => p.name).join(','), 'workMix solve/path/count/frac', kit.wSolve, kit.wPath, kit.wCount, kit.wFrac);
}
if (!process.env.NONOGRAM_NO_MAIN) main();
export { buildLine, LineKit, Solver, parsePuzzle, verify, gridText };
