// Nonogram solver: exact line DP + belief propagation with decimation,
// exact propagation / DFS finish, and min-conflicts repair.
// Deterministic: all budgets are work counts, randomness is seeded from clues.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

// ---------- seeded RNG (xoshiro-ish, deterministic) ----------
function makeRng(seed) {
  let a = seed >>> 0 || 1;
  let b = (seed ^ 0x9e3779b9) >>> 0 || 7;
  let c = (seed * 2654435761) >>> 0 || 13;
  let d = (seed ^ 0x85ebca6b) >>> 0 || 29;
  return function () {
    const t = (b << 9) >>> 0;
    let r = (a + d) >>> 0;
    r = ((r << 7) | (r >>> 25)) >>> 0;
    r = (r + a) >>> 0;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t;
    d = ((d << 11) | (d >>> 21)) >>> 0;
    return (r >>> 0) / 4294967296;
  };
}
function hashClues(w, h, rows, cols) {
  let x = 2166136261 >>> 0;
  const mix = (v) => { x ^= (v + 0x9e3779b9) >>> 0; x = Math.imul(x, 16777619) >>> 0; };
  mix(w); mix(h);
  for (const r of rows) { mix(r.length); for (const v of r) mix(v); }
  for (const c of cols) { mix(c.length); for (const v of c) mix(v); }
  return x >>> 0;
}

// ---------- line automaton ----------
// States: gap_b (b blocks done, separator satisfied), sep_b (block b just
// finished, next cell must be empty unless the line ends), in_b_j (j cells
// of block b placed, j < len).
function buildLine(clue, cells) {
  const blocks = clue.filter((v) => v > 0);
  const k = blocks.length;
  const emptyTo = [];
  const fillTo = [];
  const gapId = [], sepId = [];
  for (let b = 0; b <= k; b++) { gapId.push(emptyTo.length); emptyTo.push(-1); fillTo.push(-1); }
  for (let b = 0; b < k; b++) { sepId.push(emptyTo.length); emptyTo.push(-1); fillTo.push(-1); }
  const inId = blocks.map((len) => {
    const ids = [];
    for (let j = 1; j < len; j++) { ids.push(emptyTo.length); emptyTo.push(-1); fillTo.push(-1); }
    return ids;
  });
  for (let b = 0; b <= k; b++) {
    const g = gapId[b];
    emptyTo[g] = g;
    if (b < k) fillTo[g] = blocks[b] === 1 ? sepId[b] : inId[b][0];
  }
  for (let b = 0; b < k; b++) emptyTo[sepId[b]] = gapId[b + 1];
  for (let b = 0; b < k; b++) {
    for (let j = 1; j < blocks[b]; j++) {
      const s = inId[b][j - 1];
      fillTo[s] = j + 1 === blocks[b] ? sepId[b] : inId[b][j];
    }
  }
  const S = emptyTo.length;
  const acceptStates = k === 0 ? [gapId[0]] : [gapId[k], sepId[k - 1]];
  return {
    clue: blocks, cells, n: cells.length, S,
    emptyTo: Int16Array.from(emptyTo), fillTo: Int16Array.from(fillTo),
    start: gapId[0], acceptStates,
    alpha: new Float64Array((cells.length + 1) * S),
    beta: new Float64Array((cells.length + 1) * S),
    reachF: new Uint8Array((cells.length + 1) * S),
    reachB: new Uint8Array((cells.length + 1) * S),
    wF: new Float64Array(cells.length), wE: new Float64Array(cells.length),
  };
}

// Exact line analysis given cell states (0 unknown, 1 filled, 2 empty).
// Writes canFill/canEmpty per position into out arrays; returns false on contradiction.
function lineExact(line, state, canF, canE) {
  const { n, S, emptyTo, fillTo, cells, reachF, reachB } = line;
  reachF.fill(0); reachB.fill(0);
  reachF[line.start] = 1;
  for (let p = 0; p < n; p++) {
    const st = state[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!reachF[base + s]) continue;
      if (st !== 1 && emptyTo[s] >= 0) reachF[nb + emptyTo[s]] = 1;
      if (st !== 2 && fillTo[s] >= 0) reachF[nb + fillTo[s]] = 1;
    }
  }
  if (!line.acceptStates.some((a) => reachF[n * S + a])) return false;
  for (const a of line.acceptStates) reachB[n * S + a] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const st = state[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (st !== 1 && emptyTo[s] >= 0 && reachB[nb + emptyTo[s]]) ok = 1;
      if (!ok && st !== 2 && fillTo[s] >= 0 && reachB[nb + fillTo[s]]) ok = 1;
      reachB[base + s] = ok;
    }
  }
  for (let p = 0; p < n; p++) {
    const st = state[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    let f = 0, e = 0;
    for (let s = 0; s < S; s++) {
      if (!reachF[base + s]) continue;
      if (st !== 2 && fillTo[s] >= 0 && reachB[nb + fillTo[s]]) f = 1;
      if (st !== 1 && emptyTo[s] >= 0 && reachB[nb + emptyTo[s]]) e = 1;
      if (f && e) break;
    }
    canF[p] = f; canE[p] = e;
    if (!f && !e) return false;
  }
  return true;
}

const EXP_TABLE = (() => {
  const t = new Float64Array(2601);
  for (let i = 0; i < 2601; i++) t[i] = Math.exp((i - 1300) * 0.01);
  return t;
})();
function expHalf(L) {
  let idx = Math.round(L * 50) + 1300;
  if (idx < 0) idx = 0; else if (idx > 2600) idx = 2600;
  return EXP_TABLE[idx];
}

// Weighted line marginals. cavity[p] = external log-odds (filled vs empty)
// from the other dimension; fixed cells override via state.
// Writes extrinsic log-odds message per position into msgOut.
function lineMarginals(line, state, cavity, msgOut) {
  const { n, S, emptyTo, fillTo, cells, alpha, beta } = line;
  alpha.fill(0); beta.fill(0);
  alpha[line.start] = 1;
  const wF = line.wF, wE = line.wE;
  for (let p = 0; p < n; p++) {
    const st = state[cells[p]];
    let L = cavity[p];
    if (st === 1) L = 26; else if (st === 2) L = -26;
    if (L > 26) L = 26; else if (L < -26) L = -26;
    wF[p] = expHalf(L);
    wE[p] = expHalf(-L);
  }
  for (let p = 0; p < n; p++) {
    const base = p * S, nb = (p + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s];
      if (a === 0) continue;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) { alpha[nb + e] += a * wE[p]; }
      if (f >= 0) { alpha[nb + f] += a * wF[p]; }
    }
    for (let s = 0; s < S; s++) sum += alpha[nb + s];
    if (sum === 0 || !isFinite(sum)) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) alpha[nb + s] *= inv;
  }
  if (!line.acceptStates.some((a) => alpha[n * S + a] > 0)) return false;
  for (const a of line.acceptStates) beta[n * S + a] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const base = p * S, nb = (p + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) v += wE[p] * beta[nb + e];
      if (f >= 0) v += wF[p] * beta[nb + f];
      beta[base + s] = v;
      sum += v;
    }
    if (sum === 0 || !isFinite(sum)) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) beta[base + s] *= inv;
  }
  for (let p = 0; p < n; p++) {
    const base = p * S, nb = (p + 1) * S;
    let pf = 0, pe = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s];
      if (a === 0) continue;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) pe += a * wE[p] * beta[nb + e];
      if (f >= 0) pf += a * wF[p] * beta[nb + f];
    }
    // extrinsic message: remove cavity contribution
    const st = state[cells[p]];
    if (st !== 0) { msgOut[p] = st === 1 ? 26 : -26; continue; }
    let m = Math.log((pf + 1e-300) / (pe + 1e-300)) - cavity[p];
    if (m > 14) m = 14; else if (m < -14) m = -14;
    msgOut[p] = m;
  }
  return true;
}

// Min flips to satisfy a line clue given a full assignment (0/1 in assign[]).
function lineCost(line, assign) {
  const { n, S, emptyTo, fillTo, cells } = line;
  let cur = new Float64Array(S).fill(1e9);
  let nxt = new Float64Array(S).fill(1e9);
  cur[line.start] = 0;
  for (let p = 0; p < n; p++) {
    nxt.fill(1e9);
    const v = assign[cells[p]];
    for (let s = 0; s < S; s++) {
      const c = cur[s];
      if (c >= 1e9) continue;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < nxt[e]) nxt[e] = nc; }
      if (f >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < nxt[f]) nxt[f] = nc; }
    }
    const t = cur; cur = nxt; nxt = t;
  }
  return Math.min(...line.acceptStates.map((a) => cur[a]));
}

class Puzzle {
  constructor(w, h, rowClues, colClues) {
    this.w = w; this.h = h;
    this.rowClues = rowClues; this.colClues = colClues;
    this.N = w * h;
    this.lines = [];
    for (let r = 0; r < h; r++) {
      const cells = [];
      for (let c = 0; c < w; c++) cells.push(r * w + c);
      this.lines.push(buildLine(rowClues[r], cells));
    }
    for (let c = 0; c < w; c++) {
      const cells = [];
      for (let r = 0; r < h; r++) cells.push(r * w + c);
      this.lines.push(buildLine(colClues[c], cells));
    }
    this.cellLines = new Int32Array(this.N * 2);
    for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
      this.cellLines[(r * w + c) * 2] = r;
      this.cellLines[(r * w + c) * 2 + 1] = h + c;
    }
    this.seed = hashClues(w, h, rowClues, colClues);
    this.maxN = Math.max(w, h);
    this.canF = new Uint8Array(this.maxN);
    this.canE = new Uint8Array(this.maxN);
    this.cavity = new Float64Array(this.maxN);
    this.msgOut = new Float64Array(this.maxN);
  }

  // Propagate exact line constraints. state mutated; returns false on contradiction.
  propagate(state, dirty) {
    const queue = dirty ? dirty.slice() : this.lines.map((_, i) => i);
    const inQ = new Uint8Array(this.lines.length);
    for (const i of queue) inQ[i] = 1;
    let head = 0;
    while (head < queue.length) {
      const li = queue[head++];
      inQ[li] = 0;
      const line = this.lines[li];
      if (!lineExact(line, state, this.canF, this.canE)) return false;
      for (let p = 0; p < line.n; p++) {
        const cell = line.cells[p];
        if (state[cell] !== 0) continue;
        if (this.canF[p] && !this.canE[p]) state[cell] = 1;
        else if (this.canE[p] && !this.canF[p]) state[cell] = 2;
        else continue;
        const other = this.cellLines[cell * 2] === li
          ? this.cellLines[cell * 2 + 1] : this.cellLines[cell * 2];
        if (!inQ[other]) { queue.push(other); inQ[other] = 1; }
      }
    }
    return true;
  }

  unknownCount(state) {
    let u = 0;
    for (let i = 0; i < this.N; i++) if (state[i] === 0) u++;
    return u;
  }

  checkAssign(assign) {
    for (const line of this.lines) if (lineCost(line, assign) > 0) return false;
    return true;
  }
  totalCost(assign) {
    let t = 0;
    for (const line of this.lines) t += lineCost(line, assign);
    return t;
  }
}

// DFS with propagation. budget = {nodes, mode} mode: 'uncertain'|'confident'.
// belief: Float64Array log-odds hints or null. dirty: lines to seed propagation.
function dfsSolve(P, state, budget, belief, dirty) {
  if (budget.nodes-- <= 0) return null;
  const st = Int8Array.from(state);
  if (!P.propagate(st, dirty)) return null;
  let cell = -1, bestScore = budget.mode === "confident" ? -1 : 1e18;
  for (let i = 0; i < P.N; i++) {
    if (st[i] !== 0) continue;
    const sc = belief ? Math.abs(belief[i]) : i;
    if (budget.mode === "confident" ? sc > bestScore : sc < bestScore) {
      bestScore = sc; cell = i;
    }
  }
  if (cell === -1) {
    const assign = new Uint8Array(P.N);
    for (let i = 0; i < P.N; i++) assign[i] = st[i] === 1 ? 1 : 0;
    return assign;
  }
  const order = belief && belief[cell] < 0 ? [2, 1] : [1, 2];
  const dirtyLines = [P.cellLines[cell * 2], P.cellLines[cell * 2 + 1]];
  for (const v of order) {
    const st2 = Int8Array.from(st);
    st2[cell] = v;
    const r = dfsSolve(P, st2, budget, belief, dirtyLines);
    if (r) return r;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Run BP sweeps (no decimation) and return belief log-odds per cell.
function bpBelief(P, state, rng, sweeps, damping, noise) {
  const msgR = new Float64Array(P.N);
  const msgC = new Float64Array(P.N);
  for (let i = 0; i < P.N; i++) {
    msgR[i] = (rng() - 0.5) * noise;
    msgC[i] = (rng() - 0.5) * noise;
  }
  for (let sw = 0; sw < sweeps; sw++) {
    for (let pass = 0; pass < 2; pass++) {
      const isRow = (sw % 2 === 0) === (pass === 0);
      const lo = isRow ? 0 : P.h;
      const hi = isRow ? P.h : P.h + P.w;
      for (let li = lo; li < hi; li++) {
        const line = P.lines[li];
        for (let p = 0; p < line.n; p++) {
          P.cavity[p] = isRow ? msgC[line.cells[p]] : msgR[line.cells[p]];
        }
        if (!lineMarginals(line, state, P.cavity, P.msgOut)) return null;
        for (let p = 0; p < line.n; p++) {
          const cell = line.cells[p];
          if (isRow) msgR[cell] = damping * msgR[cell] + (1 - damping) * P.msgOut[p];
          else msgC[cell] = damping * msgC[cell] + (1 - damping) * P.msgOut[p];
        }
      }
    }
  }
  const belief = new Float64Array(P.N);
  for (let i = 0; i < P.N; i++) belief[i] = msgR[i] + msgC[i];
  return belief;
}

// One BP + decimation attempt with snapshot backtracking on contradiction.
// Returns {assign} on success, {state, belief, unknown} partial, or null.
function bpAttempt(P, baseState, rng, opts) {
  const state0 = Int8Array.from(baseState);
  if (!P.propagate(state0)) return null;
  let state = state0;
  let msgR = new Float64Array(P.N);
  let msgC = new Float64Array(P.N);
  for (let i = 0; i < P.N; i++) {
    msgR[i] = (rng() - 0.5) * opts.noise;
    msgC[i] = (rng() - 0.5) * opts.noise;
  }
  const belief = new Float64Array(P.N);
  let unknown = P.unknownCount(state);
  let frac = opts.decimateFrac;
  let backtracks = 0;
  const stack = [];
  let round = 0;
  let dfsTriedAt = -1;
  let bestState = Int8Array.from(state);
  let bestBelief = new Float64Array(P.N);
  let bestUnknown = unknown;
  while (unknown > 0) {
    round++;
    if (round > 600) break;
    // BP sweeps
    let contra = false;
    for (let sw = 0; sw < opts.sweepsPerRound && !contra; sw++) {
      const rowFirst = (sw + round) % 2 === 0;
      for (let pass = 0; pass < 2 && !contra; pass++) {
        const isRow = rowFirst ? pass === 0 : pass === 1;
        const lo = isRow ? 0 : P.h;
        const hi = isRow ? P.h : P.h + P.w;
        for (let li = lo; li < hi; li++) {
          const line = P.lines[li];
          for (let p = 0; p < line.n; p++) {
            const cell = line.cells[p];
            P.cavity[p] = isRow ? msgC[cell] : msgR[cell];
          }
          if (!lineMarginals(line, state, P.cavity, P.msgOut)) { contra = true; break; }
          const d = opts.damping;
          for (let p = 0; p < line.n; p++) {
            const cell = line.cells[p];
            if (isRow) msgR[cell] = d * msgR[cell] + (1 - d) * opts.msgScale * P.msgOut[p];
            else msgC[cell] = d * msgC[cell] + (1 - d) * opts.msgScale * P.msgOut[p];
          }
        }
      }
    }
    if (!contra) {
      for (let i = 0; i < P.N; i++) belief[i] = msgR[i] + msgC[i];
      // snapshot before decimation (bounded stack)
      stack.push({
        state: Int8Array.from(state),
        msgR: Float64Array.from(msgR),
        msgC: Float64Array.from(msgC),
        unknown,
      });
      if (stack.length > 40) stack.shift();
      const cand = [];
      for (let i = 0; i < P.N; i++) if (state[i] === 0) cand.push(i);
      cand.sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
      let confident = 0;
      while (confident < cand.length && Math.abs(belief[cand[confident]]) >= opts.confT) confident++;
      const batch = Math.min(
        Math.max(2, Math.floor(unknown * frac), Math.min(confident, Math.floor(unknown * opts.maxFrac))),
        opts.batchCap || cand.length, cand.length);
      for (let i = 0; i < batch; i++) {
        const cell = cand[i];
        state[cell] = belief[cell] >= 0 ? 1 : 2;
      }
      if (!P.propagate(state)) contra = true;
      if (!contra) {
        unknown = P.unknownCount(state);
        if (unknown < bestUnknown) {
          bestUnknown = unknown;
          bestState = Int8Array.from(state);
          bestBelief = Float64Array.from(belief);
        }
      }
    }
    if (contra) {
      if (backtracks >= opts.maxBacktracks || stack.length === 0) return { state: bestState, belief: bestBelief, unknown: bestUnknown };
      backtracks++;
      const snap = stack.pop();
      state = snap.state; msgR = snap.msgR; msgC = snap.msgC; unknown = snap.unknown;
      frac = Math.max(0.0015, frac * 0.45);
      // perturb messages so the retry decimates differently
      for (let i = 0; i < P.N; i++) {
        if (state[i] === 0) {
          msgR[i] += (rng() - 0.5) * opts.noise * 2;
          msgC[i] += (rng() - 0.5) * opts.noise * 2;
        }
      }
      continue;
    }
    if (unknown > 0 && unknown <= opts.dfsThreshold && unknown !== dfsTriedAt) {
      dfsTriedAt = unknown;
      for (let i = 0; i < P.N; i++) belief[i] = msgR[i] + msgC[i];
      const budget = { nodes: opts.dfsNodes };
      const r = dfsSolve(P, state, budget, belief);
      if (r) return { assign: r };
      if (budget.nodes > 0) {
        // exhaustive DFS failure: this branch is unsatisfiable -> backtrack
        if (backtracks >= opts.maxBacktracks || stack.length === 0) return { state: bestState, belief: bestBelief, unknown: bestUnknown };
        backtracks++;
        const snap = stack.pop();
        state = snap.state; msgR = snap.msgR; msgC = snap.msgC; unknown = snap.unknown;
        frac = Math.max(0.0015, frac * 0.45);
        for (let i = 0; i < P.N; i++) {
          if (state[i] === 0) {
            msgR[i] += (rng() - 0.5) * opts.noise * 2;
            msgC[i] += (rng() - 0.5) * opts.noise * 2;
          }
        }
      }
      // budget exhausted: keep decimating
    }
  }
  for (let i = 0; i < P.N; i++) belief[i] = msgR[i] + msgC[i];
  if (unknown === 0) {
    const assign = new Uint8Array(P.N);
    for (let i = 0; i < P.N; i++) assign[i] = state[i] === 1 ? 1 : 0;
    if (P.checkAssign(assign)) return { assign };
  }
  return { state, belief, unknown };
}

// Min-plus line DP: for each position, delta in line cost if that cell flips.
function lineFlipDeltas(line, assign, out) {
  const { n, S, emptyTo, fillTo, cells, alpha: fwd, beta: bwd } = line;
  const INF = 1e9;
  fwd.fill(INF); bwd.fill(INF);
  fwd[line.start] = 0;
  for (let p = 0; p < n; p++) {
    const v = assign[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c >= INF) continue;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < fwd[nb + e]) fwd[nb + e] = nc; }
      if (f >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < fwd[nb + f]) fwd[nb + f] = nc; }
    }
  }
  for (const a of line.acceptStates) bwd[n * S + a] = 0;
  for (let p = n - 1; p >= 0; p--) {
    const v = assign[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    for (let s = 0; s < S; s++) {
      let best = INF;
      const e = emptyTo[s], f = fillTo[s];
      if (e >= 0) best = Math.min(best, (v === 1 ? 1 : 0) + bwd[nb + e]);
      if (f >= 0) best = Math.min(best, (v === 0 ? 1 : 0) + bwd[nb + f]);
      bwd[base + s] = best;
    }
  }
  let lineTotal = INF;
  for (const a of line.acceptStates) lineTotal = Math.min(lineTotal, fwd[n * S + a]);
  for (let p = 0; p < n; p++) {
    const v = assign[cells[p]];
    const base = p * S, nb = (p + 1) * S;
    let bestFlip = INF;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c >= INF) continue;
      // flipped value is 1-v: cost contribution 1 if we take the transition
      // matching the flipped value... min flips counts mismatches vs assign,
      // so taking transition for value u costs (u !== v ? 1 : 0); forcing the
      // cell to 1-v means we must take that transition and pay 1.
      const t = v === 1 ? emptyTo[s] : fillTo[s];
      if (t >= 0) bestFlip = Math.min(bestFlip, c + 1 + bwd[nb + t]);
    }
    out[p] = bestFlip - lineTotal;
  }
  return lineTotal;
}

// Min-conflicts repair from a full assignment, using flip deltas of bad lines.
function repair(P, assign, rng, maxSteps) {
  const a = Uint8Array.from(assign);
  const lineCosts = P.lines.map((l) => lineCost(l, a));
  let total = lineCosts.reduce((s, v) => s + v, 0);
  let best = Uint8Array.from(a), bestTotal = total;
  const tabu = new Int32Array(P.N).fill(-1000000);
  const deltaBuf = new Float64Array(P.maxN);
  const approx = new Float64Array(P.N);
  let sinceImprove = 0;
  for (let step = 0; step < maxSteps && total > 0; step++) {
    const bad = [];
    for (let li = 0; li < P.lines.length; li++) if (lineCosts[li] > 0) bad.push(li);
    if (bad.length === 0) break;
    const candSet = new Set();
    for (const li of bad) {
      const line = P.lines[li];
      lineFlipDeltas(line, a, deltaBuf);
      for (let p = 0; p < line.n; p++) {
        const cell = line.cells[p];
        if (!candSet.has(cell)) { candSet.add(cell); approx[cell] = 0; }
        approx[cell] += deltaBuf[p];
      }
    }
    // candidates in exactly one bad line also break their good other line (+>=1)
    const cand = [...candSet];
    for (const cell of cand) {
      const r = P.cellLines[cell * 2], c = P.cellLines[cell * 2 + 1];
      if (lineCosts[r] === 0 || lineCosts[c] === 0) approx[cell] += 1;
    }
    cand.sort((x, y) => approx[x] - approx[y]);
    // exact-evaluate the top few
    let bestCell = -1, bestDelta = 1e9;
    const evalN = Math.min(24, cand.length);
    for (let i = 0; i < evalN; i++) {
      const cell = cand[i];
      const r = P.cellLines[cell * 2], c = P.cellLines[cell * 2 + 1];
      a[cell] ^= 1;
      const delta = lineCost(P.lines[r], a) + lineCost(P.lines[c], a)
        - lineCosts[r] - lineCosts[c];
      a[cell] ^= 1;
      const pen = step - tabu[cell] < 9 && total + delta >= bestTotal ? 50 : 0;
      if (delta + pen < bestDelta) { bestDelta = delta + pen; bestCell = cell; }
    }
    let cell = bestCell;
    if (bestDelta >= 0 && rng() < 0.3) {
      cell = cand[Math.floor(rng() * Math.min(cand.length, 60))];
    }
    const r = P.cellLines[cell * 2], c = P.cellLines[cell * 2 + 1];
    a[cell] ^= 1;
    const nr = lineCost(P.lines[r], a), nc = lineCost(P.lines[c], a);
    total += nr + nc - lineCosts[r] - lineCosts[c];
    lineCosts[r] = nr; lineCosts[c] = nc;
    tabu[cell] = step;
    if (total < bestTotal) {
      bestTotal = total; best = Uint8Array.from(a); sinceImprove = 0;
      if (total === 0) return { assign: a, cost: 0 };
    } else if (++sinceImprove > 220) {
      // perturb from best: flip a few cells in bad lines
      a.set(best);
      for (let li = 0; li < P.lines.length; li++) lineCosts[li] = lineCost(P.lines[li], a);
      total = bestTotal;
      const badCells = [];
      for (let li = 0; li < P.lines.length; li++) {
        if (lineCosts[li] > 0) for (const cc of P.lines[li].cells) badCells.push(cc);
      }
      const kicks = 3 + Math.floor(rng() * 6);
      for (let k2 = 0; k2 < kicks && badCells.length; k2++) {
        const cc = badCells[Math.floor(rng() * badCells.length)];
        a[cc] ^= 1;
      }
      for (let li = 0; li < P.lines.length; li++) lineCosts[li] = lineCost(P.lines[li], a);
      total = lineCosts.reduce((s2, v) => s2 + v, 0);
      sinceImprove = 0;
    }
  }
  return { assign: best, cost: bestTotal };
}

export { Puzzle, lineMarginals, bpAttempt, repair, dfsSolve, workPlan, bpBelief };
export function solvePuzzle(w, h, rowClues, colClues, work) {
  const P = new Puzzle(w, h, rowClues, colClues);
  const base = new Int8Array(P.N);
  const stats = { attempts: 0, method: "none", solved: false, estMs: 0 };
  if (!P.propagate(base)) {
    return { assign: new Uint8Array(P.N), stats };
  }
  const unknown0 = P.unknownCount(base);
  stats.unknown0 = unknown0;
  if (unknown0 === 0) {
    const assign = new Uint8Array(P.N);
    for (let i = 0; i < P.N; i++) assign[i] = base[i] === 1 ? 1 : 0;
    stats.method = "propagate"; stats.solved = true;
    return { assign, stats };
  }
  // small / medium: DFS with probing budget first
  if (P.N <= 1600) {
    const budget = { nodes: work.dfsNodesSmall };
    const r = dfsSolve(P, base, budget, null);
    stats.estMs += (work.dfsNodesSmall - budget.nodes) * 0.05;
    if (r) { stats.method = "dfs"; stats.solved = true; return { assign: r, stats }; }
  }
  // mid/large: BP belief + confident-branching DPLL (exact, backtracking)
  if (work.dpllNodes > 0) {
    const rngB = makeRng((P.seed ^ (work.seedSalt || 0) ^ 0x51ab) >>> 0);
    const belief = bpBelief(P, base, rngB, work.beliefSweeps, work.beliefDamping ?? 0.15, work.beliefNoise ?? 0.5);
    if (belief) {
      const budget = { nodes: work.dpllNodes, mode: "confident" };
      const r = dfsSolve(P, base, budget, belief);
      stats.dpllNodesUsed = work.dpllNodes - budget.nodes;
      stats.estMs += work.beliefSweeps * P.N * 0.0045 + stats.dpllNodesUsed * 1.0;
      if (r) { stats.method = "bp-dpll"; stats.solved = true; return { assign: r, stats }; }
    }
  }
  // BP attempts with varied parameters
  let bestPartial = null;
  const attempts = work.attempts;
  for (let att = 0; att < attempts.length; att++) {
    const rng = makeRng((P.seed ^ (work.seedSalt || 0) ^ Math.imul(att + 1, 0x9e3779b9)) >>> 0);
    stats.attempts++; stats.estMs += P.N * 0.55;
    const res = bpAttempt(P, base, rng, attempts[att]);
    if (res && res.assign) {
      stats.method = "bp" + att; stats.solved = true;
      return { assign: res.assign, stats };
    }
    if (res && res.state) {
      // full/partial assignment: try repair from belief thresholding
      const assign = new Uint8Array(P.N);
      for (let i = 0; i < P.N; i++) {
        assign[i] = res.state[i] === 1 ? 1
          : res.state[i] === 2 ? 0
          : (res.belief[i] >= 0 ? 1 : 0);
      }
      const cost = P.totalCost(assign);
      if (!bestPartial || cost < bestPartial.cost) bestPartial = { assign, cost };
    }
  }
  // repair best partial / belief guesses with several seeds
  if (bestPartial && work.repairSteps > 0) {
    stats.estMs += work.repairSeeds * work.repairSteps * 3.3;
    for (let s = 0; s < work.repairSeeds; s++) {
      const rng = makeRng((P.seed ^ Math.imul(s + 101, 0x85ebca6b)) >>> 0);
      const r = repair(P, bestPartial.assign, rng, work.repairSteps);
      if (r.cost === 0) { stats.method = "repair"; stats.solved = true; return { assign: r.assign, stats }; }
      if (r.cost < bestPartial.cost) bestPartial = r;
    }
  }
  if (bestPartial) {
    stats.method = "best-partial-cost-" + bestPartial.cost;
    return { assign: bestPartial.assign, stats };
  }
  // fallback: threshold by clue density (always answered in format)
  const assign = new Uint8Array(P.N);
  stats.method = "fallback";
  return { assign, stats };
}

function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const rows = [], cols = [];
  for (let i = 0; i < h; i++) rows.push(lines[1 + i].trim().split(/\s+/).filter(Boolean).map(Number));
  for (let i = 0; i < w; i++) cols.push(lines[1 + h + i].trim().split(/\s+/).filter(Boolean).map(Number));
  return { w, h, rows, cols };
}

function workPlan(w, h, phase = 0) {
  const big = Math.max(w, h) >= 55;
  const mid = Math.max(w, h) >= 35;
  const base = {
    sweepsPerRound: 3, damping: 0.15, noise: 0.5,
    decimateFrac: 0.008, confT: 5, maxFrac: 0.07, msgScale: 1,
    dfsThreshold: 70, dfsNodes: 3000, maxBacktracks: 14,
  };
  const salt = Math.imul(phase, 0x9e3779b9) >>> 0;
  if (big) {
    return phase === 0
      ? { dfsNodesSmall: 0, dpllNodes: 4500, beliefSweeps: 28, beliefDamping: 0.1, attempts: [], repairSeeds: 0, repairSteps: 0, seedSalt: 0 }
      : { dfsNodesSmall: 0, dpllNodes: 7000, beliefSweeps: 28, beliefDamping: 0.1, attempts: [{ ...base }], repairSeeds: 2, repairSteps: 700, seedSalt: salt };
  }
  if (mid) {
    return phase === 0
      ? { dfsNodesSmall: 20000, dpllNodes: 3500, beliefSweeps: 28, beliefDamping: 0.1, attempts: [], repairSeeds: 0, repairSteps: 0, seedSalt: 0 }
      : { dfsNodesSmall: 20000, dpllNodes: 6000, beliefSweeps: 28, beliefDamping: 0.1, attempts: [{ ...base, decimateFrac: 0.014 }], repairSeeds: 2, repairSteps: 700, seedSalt: salt };
  }
  return {
    dfsNodesSmall: 60000, dpllNodes: 0, beliefSweeps: 0,
    attempts: phase === 0 ? [] : [{ ...base, decimateFrac: 0.02 }],
    repairSeeds: 2, repairSteps: 600, seedSalt: salt,
  };
}

function writeSolution(outputDir, pz, assign) {
  const out = [];
  for (let r = 0; r < pz.h; r++) {
    let line = "";
    for (let c = 0; c < pz.w; c++) line += assign[r * pz.w + c] ? "#" : ".";
    out.push(line);
  }
  const dir = join(outputDir, pz.id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "solution.txt"), out.join("\n") + "\n");
}

function main() {
  const here = dirname(fileURLToPath(import.meta.url));
  const inputDir = process.argv[2] || process.env.MAKEFUN_INPUT_DIR
    || (existsSync("/input") ? "/input" : join(here, "input"));
  const outputDir = process.argv[3] || process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let ids = [];
  try {
    ids = readdirSync(inputDir).filter((d) => /^i\d+$/.test(d)).sort();
  } catch { ids = []; }
  if (ids.length === 0) ids = Array.from({ length: 10 }, (_, i) => "i" + String(i + 1).padStart(3, "0"));
  const puzzles = ids.map((id) => {
    const text = readFileSync(join(inputDir, id, "puzzle.txt"), "utf8");
    return { id, ...parsePuzzle(text) };
  });
  // smallest first so cheap puzzles are secured; work is budgeted by
  // estimated milliseconds of deterministic work, never by wall clock.
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h);
  let estUsed = 0;
  const EST_BUDGET = 30000;
  let unsolved = [];
  for (const pz of puzzles) {
    const { assign, stats } = solvePuzzle(pz.w, pz.h, pz.rows, pz.cols, workPlan(pz.w, pz.h, 0));
    estUsed += stats.estMs;
    writeSolution(outputDir, pz, assign);
    if (!stats.solved) unsolved.push(pz);
  }
  for (let phase = 1; phase <= 3 && unsolved.length > 0 && estUsed < EST_BUDGET; phase++) {
    const still = [];
    for (const pz of unsolved) {
      if (estUsed >= EST_BUDGET) { still.push(pz); continue; }
      const { assign, stats } = solvePuzzle(pz.w, pz.h, pz.rows, pz.cols, workPlan(pz.w, pz.h, phase));
      estUsed += stats.estMs;
      if (stats.solved) writeSolution(outputDir, pz, assign);
      else still.push(pz);
    }
    unsolved = still;
  }
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) main();
