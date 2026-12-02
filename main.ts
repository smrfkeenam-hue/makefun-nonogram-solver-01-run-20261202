// Nonogram solver.
//
// Small puzzles: complete line solving (forward/backward DP over a clue
// automaton) leaves only a handful of unknowns, finished by contradiction
// probing and depth-first search with propagation at every node.
//
// Large puzzles: line solving alone forces almost nothing (the generator
// keeps only puzzles it cannot finish, and at 40+ a side it barely starts),
// so they are solved by belief propagation over the row/column factor graph
// -- each line factor's cell marginals come from the same automaton via a
// weighted forward/backward pass -- with decimation: run BP, fix the most
// confident cells, repeat. Failed attempts retry with different damping,
// decimation rates and ranking noise.
//
// Deterministic: effort is capped by a work budget (line-solve calls and BP
// sweeps), never by wall-clock, and all randomness is seeded from the clues,
// so two runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// ---- Line automaton -------------------------------------------------------
// State layout, contiguous per block: A_0, B_{0,1..c0}, A_1, B_{1,1..c1}, ..., A_k
// where A_b = between blocks (next block to place is b) and B_{b,r} = inside
// block b with r cells filled. With this layout both transitions are shifts:
//   empty:  A_b -> A_b (identity),        B_{b,c} -> A_{b+1} (+1)
//   filled: A_b -> B_{b,1} (+1, b < k),   B_{b,r<c} -> B_{b,r+1} (+1)
// so reachable-state sets are BigInt bitsets and a line solve is O(n) bigint ops.
interface LineInfo {
  n: number;
  maskA: bigint;
  maskBend: bigint;
  maskF: bigint;
  accept: bigint;
  states: number;
  transE: Int32Array;
  transF: Int32Array;
  acceptArr: Uint8Array;
  clue: number[];
}

function buildLine(n: number, clue: number[]): LineInfo {
  let maskA = 0n;
  let maskBend = 0n;
  let maskF = 0n;
  let s = 0;
  const k = clue.length;
  const transE: number[] = [];
  const transF: number[] = [];
  for (let b = 0; b <= k; b++) {
    maskA |= 1n << BigInt(s);
    if (b < k) maskF |= 1n << BigInt(s);
    transE[s] = s;
    transF[s] = b < k ? s + 1 : -1;
    s++;
    if (b < k) {
      for (let r = 1; r <= clue[b]!; r++) {
        if (r < clue[b]!) maskF |= 1n << BigInt(s);
        else maskBend |= 1n << BigInt(s);
        transE[s] = r === clue[b]! ? s + 1 : -1;
        transF[s] = r < clue[b]! ? s + 1 : -1;
        s++;
      }
    }
  }
  let accept = 1n << BigInt(s - 1);
  if (k > 0) accept |= 1n << BigInt(s - 2);
  const acceptArr = new Uint8Array(s);
  acceptArr[s - 1] = 1;
  if (k > 0) acceptArr[s - 2] = 1;
  return {
    n,
    maskA,
    maskBend,
    maskF,
    accept,
    states: s,
    transE: Int32Array.from(transE),
    transF: Int32Array.from(transF),
    acceptArr,
    clue,
  };
}

const imgE = (info: LineInfo, set: bigint) => (set & info.maskA) | ((set & info.maskBend) << 1n);
const imgF = (info: LineInfo, set: bigint) => (set & info.maskF) << 1n;
const preE = (info: LineInfo, set: bigint) => (set & info.maskA) | ((set >> 1n) & info.maskBend);
const preF = (info: LineInfo, set: bigint) => (set >> 1n) & info.maskF;

// Solve one line exactly given current cell values. Returns null on
// contradiction, else writes forced values into `out` and returns how many
// cells became known.
function solveLine(info: LineInfo, cells: Int8Array, n: number, out: Int8Array): number | null {
  const fwd: bigint[] = new Array(n + 1);
  fwd[0] = 1n;
  for (let i = 0; i < n; i++) {
    const cur = fwd[i]!;
    const c = cells[i]!;
    let nxt = 0n;
    if (c !== FILLED) nxt |= imgE(info, cur);
    if (c !== EMPTY) nxt |= imgF(info, cur);
    fwd[i + 1] = nxt;
  }
  const bwd: bigint[] = new Array(n + 1);
  bwd[n] = info.accept;
  for (let i = n - 1; i >= 0; i--) {
    const nxt = bwd[i + 1]!;
    const c = cells[i]!;
    let cur = 0n;
    if (c !== FILLED) cur |= preE(info, nxt);
    if (c !== EMPTY) cur |= preF(info, nxt);
    bwd[i] = cur;
  }
  if ((bwd[0]! & 1n) === 0n) return null;
  let forced = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) {
      out[i] = cells[i]!;
      continue;
    }
    const canE = (imgE(info, fwd[i]!) & bwd[i + 1]!) !== 0n;
    const canF = (imgF(info, fwd[i]!) & bwd[i + 1]!) !== 0n;
    if (!canE && !canF) return null;
    if (canE && !canF) {
      out[i] = EMPTY;
      forced++;
    } else if (canF && !canE) {
      out[i] = FILLED;
      forced++;
    } else {
      out[i] = UNKNOWN;
    }
  }
  return forced;
}

// ---- Puzzle ---------------------------------------------------------------
interface Puzzle {
  w: number;
  h: number;
  rowInfo: LineInfo[];
  colInfo: LineInfo[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return {
    w,
    h,
    rowInfo: rows.map((c) => buildLine(w, c)),
    colInfo: cols.map((c) => buildLine(h, c)),
  };
}

let workLeft = 0; // deterministic budget: line-solve calls + BP sweep cost
const PROBE_MAX_UNKNOWN = 800;

// Propagate line solving to a fixed point. Mutates grid. Returns false on
// contradiction (or when the work budget runs out mid-propagation).
function propagate(p: Puzzle, grid: Int8Array, seedLines?: number[]): boolean {
  const { w, h } = p;
  const totalLines = h + w;
  const inQueue = new Uint8Array(totalLines);
  const queue: number[] = [];
  const push = (id: number) => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seedLines) for (const id of seedLines) push(id);
  else for (let id = 0; id < totalLines; id++) push(id);

  const cells = new Int8Array(Math.max(w, h));
  const out = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    if (workLeft-- <= 0) return false;
    const id = queue[head++]!;
    inQueue[id] = 0;
    const isRow = id < h;
    const idx = isRow ? id : id - h;
    const n = isRow ? w : h;
    for (let i = 0; i < n; i++) cells[i] = isRow ? grid[idx * w + i]! : grid[i * w + idx]!;
    const info = isRow ? p.rowInfo[idx]! : p.colInfo[idx]!;
    const forced = solveLine(info, cells, n, out);
    if (forced === null) return false;
    if (forced > 0) {
      for (let i = 0; i < n; i++) {
        if (cells[i] === UNKNOWN && out[i] !== UNKNOWN) {
          if (isRow) grid[idx * w + i] = out[i]!;
          else grid[i * w + idx] = out[i]!;
          push(isRow ? h + i : i);
        }
      }
    }
  }
  return true;
}

function countUnknowns(grid: Int8Array): number {
  let c = 0;
  for (const v of grid) if (v === UNKNOWN) c++;
  return c;
}

function pickBranchCell(p: Puzzle, grid: Int8Array): number {
  const { w, h } = p;
  const rowU = new Int32Array(h);
  const colU = new Int32Array(w);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (grid[y * w + x] === UNKNOWN) {
        rowU[y]!++;
        colU[x]!++;
      }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < h; y++) {
    if (rowU[y] === 0) continue;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] !== UNKNOWN) continue;
      const score = rowU[y]! * colU[x]! + rowU[y]! + colU[x]!;
      if (score < bestScore) {
        bestScore = score;
        best = y * w + x;
      }
    }
  }
  return best;
}

// Contradiction probing: for unknown cells (most constrained first), test
// each value; if propagation contradicts, the other value is forced.
function probe(p: Puzzle, grid: Int8Array, maxProbes: number): boolean {
  const { w, h } = p;
  let probes = 0;
  for (;;) {
    const rowU = new Int32Array(h);
    const colU = new Int32Array(w);
    const unknowns: number[] = [];
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (grid[y * w + x] === UNKNOWN) {
          rowU[y]!++;
          colU[x]!++;
          unknowns.push(y * w + x);
        }
    if (unknowns.length === 0) return true;
    unknowns.sort((a, b) => {
      const sa = rowU[(a / w) | 0]! + colU[a % w]!;
      const sb = rowU[(b / w) | 0]! + colU[b % w]!;
      return sa - sb || a - b;
    });
    let forcedAny = false;
    for (const cell of unknowns) {
      if (grid[cell] !== UNKNOWN) continue;
      if (probes >= maxProbes || workLeft <= 0) return true;
      for (const v of [FILLED, EMPTY] as const) {
        probes++;
        const trial = Int8Array.from(grid);
        trial[cell] = v;
        const y = (cell / w) | 0;
        const x = cell % w;
        if (!propagate(p, trial, [y, h + x])) {
          if (workLeft <= 0) return true;
          grid[cell] = v === FILLED ? EMPTY : FILLED;
          if (!propagate(p, grid, [y, h + x])) return false;
          forcedAny = true;
          break;
        }
      }
    }
    if (!forcedAny) return true;
  }
}

// Depth-first search; grid must already be propagated. Probing at shallow
// depth when few enough unknowns remain.
function searchFrom(p: Puzzle, grid: Int8Array, depth: number): Int8Array | null {
  if (depth <= 2 && countUnknowns(grid) <= PROBE_MAX_UNKNOWN) {
    if (!probe(p, grid, depth === 0 ? 4000 : 600)) return null;
  }
  if (countUnknowns(grid) === 0) return grid;
  if (workLeft <= 0) return null;
  const cell = pickBranchCell(p, grid);
  const y = (cell / p.w) | 0;
  const x = cell % p.w;
  for (const v of [FILLED, EMPTY] as const) {
    const trial = Int8Array.from(grid);
    trial[cell] = v;
    if (!propagate(p, trial, [y, p.h + x])) {
      if (workLeft <= 0) return null;
      continue;
    }
    const solved = searchFrom(p, trial, depth + 1);
    if (solved) return solved;
    if (workLeft <= 0) return null;
  }
  return null;
}

// ---- Belief propagation ---------------------------------------------------
// Deterministic RNG (mulberry32) for decimation ranking noise.
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Scratch buffers for line marginals, grown on demand.
let scratchAlpha = new Float64Array(0);
let scratchBeta = new Float64Array(0);
let scratchW = new Float64Array(0);

// Marginal log-odds for each cell of a line, given input log-odds `a`
// (weight exp(a[i]) for a filled cell, 1 for empty), under the clue
// constraint. Weighted forward/backward over the automaton.
function lineMarginals(info: LineInfo, a: Float64Array, n: number, out: Float64Array): void {
  const S = info.states;
  const need = (n + 1) * S;
  if (scratchAlpha.length < need) {
    scratchAlpha = new Float64Array(need);
    scratchBeta = new Float64Array(need);
  }
  if (scratchW.length < n) scratchW = new Float64Array(n);
  const alpha = scratchAlpha;
  const beta = scratchBeta;
  const wf = scratchW;
  alpha.fill(0, 0, need);
  beta.fill(0, 0, need);
  for (let i = 0; i < n; i++) wf[i] = Math.exp(Math.max(-30, Math.min(30, a[i]!)));
  const { transE, transF, acceptArr } = info;
  alpha[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const next = (i + 1) * S;
    const wgt = wf[i]!;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const av = alpha[base + s]!;
      if (!av) continue;
      const te = transE[s]!;
      if (te >= 0) alpha[next + te]! += av;
      const tf = transF[s]!;
      if (tf >= 0) alpha[next + tf]! += av * wgt;
    }
    for (let s = 0; s < S; s++) sum += alpha[next + s]!;
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) alpha[next + s]! *= inv;
    }
  }
  for (let s = 0; s < S; s++) beta[n * S + s] = acceptArr[s]!;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const next = (i + 1) * S;
    const wgt = wf[i]!;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const te = transE[s]!;
      if (te >= 0) v += beta[next + te]!;
      const tf = transF[s]!;
      if (tf >= 0) v += wgt * beta[next + tf]!;
      beta[base + s] = v;
      sum += v;
    }
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) beta[base + s]! *= inv;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const next = (i + 1) * S;
    const wgt = wf[i]!;
    let pe = 0;
    let pf = 0;
    for (let s = 0; s < S; s++) {
      const av = alpha[base + s]!;
      if (!av) continue;
      const te = transE[s]!;
      if (te >= 0) pe += av * beta[next + te]!;
      const tf = transF[s]!;
      if (tf >= 0) pf += av * wgt * beta[next + tf]!;
    }
    out[i] = Math.log((pf + 1e-300) / (pe + 1e-300));
  }
}

function gridValid(p: Puzzle, grid: Int8Array): boolean {
  const { w, h } = p;
  const checkLine = (clue: number[], get: (i: number) => number, n: number) => {
    let b = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      const v = i < n ? get(i) : EMPTY;
      if (v === FILLED) run++;
      else if (run > 0) {
        if (clue[b++] !== run) return false;
        run = 0;
      }
    }
    return b === clue.length;
  };
  for (let y = 0; y < h; y++)
    if (!checkLine(p.rowInfo[y]!.clue, (x) => grid[y * w + x]!, w)) return false;
  for (let x = 0; x < w; x++)
    if (!checkLine(p.colInfo[x]!.clue, (y) => grid[y * w + x]!, h)) return false;
  return true;
}

interface BpParams {
  damp: number;
  iters: number; // BP sweeps per decimation round
  fixFrac: number; // fraction of free cells fixed per round
  noise: number; // ranking noise amplitude
}

// One BP + decimation attempt. Consumes workLeft (a sweep costs
// (w+h)*8 units). Returns a valid grid or null.
function bpAttempt(p: Puzzle, params: BpParams, rng: () => number): Int8Array | null {
  const { w, h } = p;
  const msgR = new Float64Array(w * h);
  const msgC = new Float64Array(w * h);
  const fixed = new Int8Array(w * h);
  const sweepCost = (w + h) * 8;
  const a = new Float64Array(Math.max(w, h));
  const m = new Float64Array(Math.max(w, h));

  const sweep = () => {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        a[x] = fixed[i] !== 0 ? fixed[i]! * 30 : msgC[i]!;
      }
      lineMarginals(p.rowInfo[y]!, a, w, m);
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (fixed[i] !== 0) continue;
        const target = Math.max(-30, Math.min(30, m[x]! - a[x]!));
        msgR[i] = params.damp * target + (1 - params.damp) * msgR[i]!;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        a[y] = fixed[i] !== 0 ? fixed[i]! * 30 : msgR[i]!;
      }
      lineMarginals(p.colInfo[x]!, a, h, m);
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (fixed[i] !== 0) continue;
        const target = Math.max(-30, Math.min(30, m[y]! - a[y]!));
        msgC[i] = params.damp * target + (1 - params.damp) * msgC[i]!;
      }
    }
  };

  for (;;) {
    for (let it = 0; it < params.iters; it++) {
      if (workLeft < sweepCost) return null;
      workLeft -= sweepCost;
      sweep();
    }
    const grid = new Int8Array(w * h);
    const cand: [number, number, number][] = [];
    for (let i = 0; i < w * h; i++) {
      const L = fixed[i] !== 0 ? fixed[i]! * 30 : msgR[i]! + msgC[i]!;
      grid[i] = L >= 0 ? FILLED : EMPTY;
      if (fixed[i] === 0) {
        const rank = Math.abs(L) * (1 + params.noise * (rng() - 0.5));
        cand.push([rank, i, L >= 0 ? FILLED : EMPTY]);
      }
    }
    if (gridValid(p, grid)) return grid;
    if (cand.length === 0) return null;
    // Exact finish once few cells remain free: search from the fixed grid.
    if (cand.length <= 80) {
      const g2 = Int8Array.from(fixed);
      // Cap the exact finish so it cannot starve later BP attempts.
      const saveWork = workLeft;
      workLeft = Math.min(workLeft, 30_000);
      let solved: Int8Array | null = null;
      if (propagate(p, g2)) solved = searchFrom(p, g2, 3);
      const spent = Math.min(saveWork, 30_000) - Math.max(0, workLeft);
      workLeft = saveWork - spent;
      if (solved) return solved;
      if (workLeft <= 0) return null;
    }
    cand.sort((u, v) => v[0] - u[0] || u[1] - v[1]);
    const fixN = Math.max(1, Math.floor(cand.length * params.fixFrac));
    for (let j = 0; j < fixN && j < cand.length; j++) fixed[cand[j]![1]] = cand[j]![2];
  }
}

function bpSolve(p: Puzzle, attemptOffset = 0): Int8Array | null {
  let seed = (p.w * 1000003) ^ (p.h * 9176);
  for (const info of p.rowInfo) for (const c of info.clue) seed = (Math.imul(seed, 31) + c) | 0;
  for (const info of p.colInfo) for (const c of info.clue) seed = (Math.imul(seed, 31) + c) | 0;
  const schedule: BpParams[] = [
    { damp: 0.5, iters: 8, fixFrac: 0.1, noise: 0 },
    { damp: 0.5, iters: 10, fixFrac: 0.05, noise: 0.1 },
    { damp: 0.3, iters: 8, fixFrac: 0.08, noise: 0.3 },
    { damp: 0.7, iters: 8, fixFrac: 0.12, noise: 0.3 },
    { damp: 0.5, iters: 6, fixFrac: 0.07, noise: 0.6 },
    { damp: 0.4, iters: 12, fixFrac: 0.04, noise: 0.6 },
  ];
  for (let attempt = 0; attempt < schedule.length && workLeft > 0; attempt++) {
    const rng = mulberry32(seed + (attempt + attemptOffset * 7) * 0x9e3779b9);
    const solved = bpAttempt(p, schedule[(attempt + attemptOffset) % schedule.length]!, rng);
    if (solved) return solved;
    if (process.env.NONO_DEBUG)
      console.error(`debug bp attempt=${attempt} failed workLeft=${workLeft}`);
  }
  return null;
}

// ---- Driver ---------------------------------------------------------------
function solvePuzzle(
  p: Puzzle,
  budget: number,
  attemptOffset = 0,
): { grid: Int8Array; solved: boolean } {
  workLeft = budget;
  const grid = new Int8Array(p.w * p.h);
  const saveWork = workLeft;
  workLeft = Number.MAX_SAFE_INTEGER;
  propagate(p, grid);
  const unknowns = countUnknowns(grid);
  workLeft = saveWork;
  if (process.env.NONO_DEBUG)
    console.error(
      `debug ${p.w}x${p.h} unknownsAfterLine=${unknowns}/${p.w * p.h} budget=${budget}`,
    );
  let solved: Int8Array | null = null;
  if (unknowns === 0) solved = grid;
  else if (unknowns <= PROBE_MAX_UNKNOWN) solved = searchFrom(p, grid, 0);
  else solved = bpSolve(p, attemptOffset);
  if (solved) return { grid: solved, solved: true };
  // Fallback: line-solving grid, unknowns as empty (valid format, no points).
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return { grid, solved: false };
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(inputDir).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')),
}));

// Smallest first so easy points are secured. Budget split by area, with
// unused budget from fast solves recycled into the remaining puzzles.
const order = [...puzzles].sort(
  (a, b) => a.puzzle.w * a.puzzle.h - b.puzzle.w * b.puzzle.h || a.id.localeCompare(b.id),
);
const TOTAL_BUDGET = 5_000_000;
let budgetLeft = TOTAL_BUDGET;
let areaLeft = order.reduce((s, e) => s + e.puzzle.w * e.puzzle.h, 0);
const results = new Map<string, Int8Array>();
const unsolved: typeof order = [];

for (const entry of order) {
  const { id, puzzle } = entry;
  const area = puzzle.w * puzzle.h;
  const share = Math.min(
    budgetLeft,
    Math.max(60_000, Math.floor((budgetLeft * area) / Math.max(1, areaLeft))),
  );
  const t0 = Date.now();
  const { grid, solved } = solvePuzzle(puzzle, share);
  if (process.env.NONO_DEBUG) console.error(`debug ${id} ms=${Date.now() - t0} solved=${solved}`);
  budgetLeft -= share - Math.max(0, workLeft);
  areaLeft -= area;
  results.set(id, grid);
  if (!solved) unsolved.push(entry);
}

// Second pass: retry failures with whatever budget the fast solves saved,
// using a rotated attempt schedule and fresh seeds.
for (const { id, puzzle } of unsolved) {
  if (budgetLeft <= 0) break;
  const share = Math.floor(budgetLeft / Math.max(1, unsolved.length));
  const t0 = Date.now();
  const { grid, solved } = solvePuzzle(puzzle, share, 3);
  if (process.env.NONO_DEBUG)
    console.error(`debug retry ${id} ms=${Date.now() - t0} solved=${solved}`);
  budgetLeft -= share - Math.max(0, workLeft);
  if (solved) results.set(id, grid);
}

for (const { id, puzzle } of puzzles) {
  const grid = results.get(id)!;
  const rows: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = '';
    for (let x = 0; x < puzzle.w; x++) row += grid[y * puzzle.w + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
}
