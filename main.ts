// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Written from scratch for this competition. The puzzles are random
// planted grids (density about 0.5), where plain line deduction settles
// almost nothing, so the solver combines three layers:
//
//   * Exact line deduction by a forward/backward dynamic program over a
//     line's block placements (which cells every placement agrees on,
//     and how many placements cover each cell), driven to a fixed point
//     over rows and columns by a work queue. This layer is exact: it
//     never guesses, and it detects contradictions.
//   * Belief propagation over the row/column factor graph: the same DP,
//     weighted by the crossing lines' messages, estimates a fill
//     probability for every cell. Cells the BP is sure about are fixed
//     (decimation), and the remaining probabilities guide the search.
//   * Depth-first search with exact propagation at every node, branching
//     on the cell the BP is most confident about and trying its
//     preferred value first.
//
// All limits are counted in work (line analyses), never in wall time,
// so two runs write byte-identical outputs. If the work budget runs
// out, the best grid found is still written in the required format.
//
// Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR). Node built-ins only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 1e12;

// ---------------------------------------------------------------------------
// Shared scratch for the line analyses (they never re-enter themselves).
// ---------------------------------------------------------------------------
let scrFwd = new Float64Array(0);
let scrBwd = new Float64Array(0);
let scrFP = new Int32Array(0);
let scrEP = new Int32Array(0);
let scrFill = new Float64Array(0);
let scrCanEmpty = new Uint8Array(0);
let scrLogF = new Float64Array(0);
let scrLogB = new Float64Array(0);

function growScratch(k, L) {
  const W = L + 1;
  if (scrFwd.length < (k + 1) * W) {
    scrFwd = new Float64Array((k + 1) * W);
    scrBwd = new Float64Array((k + 1) * W);
  }
  if (scrLogF.length < k + 1) {
    scrLogF = new Float64Array(k + 1);
    scrLogB = new Float64Array(k + 1);
  }
  if (scrFP.length < W) {
    scrFP = new Int32Array(W);
    scrEP = new Int32Array(W);
  }
  if (scrFill.length < L) {
    scrFill = new Float64Array(L);
    scrCanEmpty = new Uint8Array(L);
  }
}

// ---------------------------------------------------------------------------
// Exact line analysis. `line` is a Uint8Array of UNKNOWN/FILLED/EMPTY and
// `clue` the block lengths. Returns the (capped) number of consistent
// placements, or 0 on contradiction. On success scrFill[c] holds the
// (capped) number of placements covering cell c and scrCanEmpty[c] is 1
// when some placement leaves cell c empty.
// ---------------------------------------------------------------------------
function analyzeLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  growScratch(k, L);
  const fwd = scrFwd;
  const bwd = scrBwd;
  const fP = scrFP;
  const eP = scrEP;
  fP[0] = 0;
  eP[0] = 0;
  for (let i = 0; i < L; i++) {
    fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
    eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // fwd[j*W + i]: ways to place the first j blocks inside cells [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = fP[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W;
    const prev = (j - 1) * W;
    fwd[row] = 0;
    for (let i = 1; i <= L; i++) {
      let c = 0;
      if (line[i - 1] !== FILLED) c += fwd[row + i - 1];
      const s = i - len;
      if (s >= 0 && eP[i] - eP[s] === 0) {
        if (j === 1) c += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) c += fwd[prev + s - 1];
      }
      fwd[row + i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  const count = fwd[k * W + L];
  if (count === 0) return 0;
  // bwd[j*W + i]: ways to place blocks j..k-1 inside cells [i, L).
  const kRow = k * W;
  for (let i = 0; i <= L; i++) bwd[kRow + i] = fP[L] - fP[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    bwd[row + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let c = 0;
      if (line[i] !== FILLED) c += bwd[row + i + 1];
      const e = i + len;
      if (e <= L && eP[e] - eP[i] === 0) {
        if (j === k - 1) c += bwd[kRow + e];
        else if (e < L && line[e] !== FILLED) c += bwd[next + e + 1];
      }
      bwd[row + i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  const fill = scrFill;
  const canEmpty = scrCanEmpty;
  for (let c = 0; c < L; c++) {
    fill[c] = 0;
    canEmpty[c] = 0;
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] > 0 && bwd[j * W + c + 1] > 0) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Coverage counts via a difference array over block starts.
  return finishFill(line, clue, fwd, bwd, fill, L, k, W, kRow, eP);
}

const scrDiff = new Float64Array(256);
function finishFill(line, clue, fwd, bwd, fill, L, k, W, kRow, eP) {
  const diff = scrDiff.length >= L + 1 ? scrDiff : new Float64Array(L + 1);
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (eP[e] - eP[s] !== 0) continue;
      let left;
      if (j === 0) left = fwd[s];
      else left = s >= 1 && line[s - 1] !== FILLED ? fwd[row + s - 1] : 0;
      if (left === 0) continue;
      let right;
      if (j === k - 1) right = bwd[kRow + e];
      else right = e < L && line[e] !== FILLED ? bwd[next + e + 1] : 0;
      if (right === 0) continue;
      let w = left * right;
      if (w > COUNT_CAP) w = COUNT_CAP;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    fill[c] = run > COUNT_CAP ? COUNT_CAP : run;
  }
  return fwd[k * W + L];
}

// ---------------------------------------------------------------------------
// Weighted line analysis for belief propagation. `w` holds, per cell, the
// cavity probability that the cell is filled (from the crossing lines).
// Cells already fixed in `line` override w. Writes into `out` the line
// factor's marginal probability that each cell is filled, and returns
// false when no placement has positive weight.
// Rows of the DP are renormalised as they are computed; the log scales
// are kept so terms from different block boundaries stay comparable.
// ---------------------------------------------------------------------------
let scrWf = new Float64Array(0);
let scrWe = new Float64Array(0);
let scrProdF = new Float64Array(0);
let scrCover = new Float64Array(0);

function analyzeLineWeighted(line, clue, w, out) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  growScratch(k, L);
  if (scrWf.length < L) {
    scrWf = new Float64Array(L);
    scrWe = new Float64Array(L);
    scrProdF = new Float64Array(L + 1);
    scrCover = new Float64Array(L);
  }
  const fwd = scrFwd;
  const bwd = scrBwd;
  const logF = scrLogF;
  const logB = scrLogB;
  const wf = scrWf;
  const we = scrWe;
  for (let i = 0; i < L; i++) {
    let p = w[i];
    if (line[i] === FILLED) p = 1;
    else if (line[i] === EMPTY) p = 0;
    if (p < 1e-4) p = 1e-4;
    else if (p > 1 - 1e-4) p = 1 - 1e-4;
    wf[i] = p;
    we[i] = 1 - p;
  }
  // Prefix products of filled weights, for block weights in O(1).
  const prodF = scrProdF;
  prodF[0] = 1;
  for (let i = 0; i < L; i++) prodF[i + 1] = prodF[i] * wf[i];

  // Forward pass. fwd[j*W+i]: weight of the first j blocks inside [0, i).
  for (let i = 0; i <= L; i++) {
    // first 0 blocks: all cells empty
    fwd[i] = i === 0 ? 1 : fwd[i - 1] * we[i - 1];
  }
  logF[0] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W;
    const prev = (j - 1) * W;
    fwd[row] = 0;
    let max = 0;
    for (let i = 1; i <= L; i++) {
      let c = 0;
      c += fwd[row + i - 1] * we[i - 1]; // cell i-1 is a gap
      const s = i - len;
      if (s >= 0) {
        const blockW = prodF[i] / prodF[s];
        if (j === 1) c += fwd[s] * blockW;
        else if (s >= 1) c += fwd[prev + s - 1] * we[s - 1] * blockW;
      }
      fwd[row + i] = c;
      if (c > max) max = c;
    }
    if (max === 0) return false;
    const inv = 1 / max;
    for (let i = 0; i <= L; i++) fwd[row + i] *= inv;
    logF[j] = logF[j - 1] + Math.log(max);
  }
  // Backward pass. bwd[j*W+i]: weight of blocks j..k-1 inside [i, L).
  const kRow = k * W;
  {
    let v = 1;
    bwd[kRow + L] = 1;
    for (let i = L - 1; i >= 0; i--) {
      v *= we[i];
      bwd[kRow + i] = v;
    }
    logB[k] = 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    bwd[row + L] = 0;
    let max = 0;
    for (let i = L - 1; i >= 0; i--) {
      let c = 0;
      c += bwd[row + i + 1] * we[i]; // cell i is a gap
      const e = i + len;
      if (e <= L) {
        const blockW = prodF[e] / prodF[i];
        if (j === k - 1) c += bwd[kRow + e] * blockW;
        else if (e < L) c += bwd[next + e + 1] * we[e] * blockW;
      }
      bwd[row + i] = c;
      if (c > max) max = c;
    }
    if (max === 0) return false;
    const inv = 1 / max;
    for (let i = 0; i <= L; i++) bwd[row + i] *= inv;
    logB[j] = logB[j + 1] + Math.log(max);
  }

  // Marginals: for each cell, the weight of placements filling it versus
  // leaving it empty, combining the passes in log space.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let left;
      let leftLog;
      if (j === 0) {
        left = fwd[s];
        leftLog = logF[0];
      } else {
        if (s < 1) continue;
        left = fwd[row + s - 1] * we[s - 1];
        leftLog = logF[j];
      }
      if (left === 0) continue;
      let right;
      let rightLog;
      if (j === k - 1) {
        right = bwd[kRow + e];
        rightLog = logB[k];
      } else {
        if (e >= L) continue;
        right = bwd[next + e + 1] * we[e];
        rightLog = logB[j + 1];
      }
      if (right === 0) continue;
      const blockW = prodF[e] / prodF[s];
      const lw = leftLog + rightLog + Math.log(left) + Math.log(right) + Math.log(blockW);
      starts[startsN] = s;
      startsEnd[startsN] = e;
      startsLog[startsN] = lw;
      startsN++;
    }
  }
  // Convert start weights to coverage, in log space around the max.
  let gmax = -Infinity;
  for (let i = 0; i < startsN; i++) if (startsLog[i] > gmax) gmax = startsLog[i];
  const cover = scrCover;
  for (let c = 0; c < L; c++) cover[c] = 0;
  for (let i = 0; i < startsN; i++) {
    const v = Math.exp(startsLog[i] - gmax);
    for (let c = starts[i]; c < startsEnd[i]; c++) cover[c] += v;
  }
  startsN = 0;
  for (let c = 0; c < L; c++) {
    // empty weight: fwd[j][c] * we[c] * bwd[j][c+1] over all j, summed
    // in two passes (max, then exp around the shared gmax).
    let best = -Infinity;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * W + c];
      const b = bwd[j * W + c + 1];
      if (a === 0 || b === 0) continue;
      const lw = logF[j] + logB[j] + Math.log(a) + Math.log(b) + Math.log(we[c]);
      if (lw > best) best = lw;
    }
    let emptySum = 0;
    if (best > -Infinity) {
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * W + c];
        const b = bwd[j * W + c + 1];
        if (a === 0 || b === 0) continue;
        const lw = logF[j] + logB[j] + Math.log(a) + Math.log(b) + Math.log(we[c]);
        emptySum += Math.exp(lw - gmax);
      }
    }
    const f = cover[c];
    const total = f + emptySum;
    out[c] = total === 0 ? wf[c] : f / total;
  }
  return true;
}
const starts = new Int32Array(8192);
const startsEnd = new Int32Array(8192);
const startsLog = new Float64Array(8192);
let startsN = 0;

// ---------------------------------------------------------------------------
// Puzzle state and exact propagation.
// Lines are numbered 0..H-1 (rows) then H..H+W-1 (columns).
// ---------------------------------------------------------------------------

function makeState(width, height, rowClues, colClues) {
  return {
    W: width,
    H: height,
    rowClues,
    colClues,
    lineCells: new Uint8Array(Math.max(width, height)),
  };
}

function lineClue(S, id) {
  return id < S.H ? S.rowClues[id] : S.colClues[id - S.H];
}

function extractLine(S, grid, id) {
  const cells = S.lineCells;
  if (id < S.H) {
    const base = id * S.W;
    for (let x = 0; x < S.W; x++) cells[x] = grid[base + x];
    return S.W;
  }
  const x = id - S.H;
  for (let y = 0; y < S.H; y++) cells[y] = grid[y * S.W + x];
  return S.H;
}

function cellIndex(S, id, i) {
  return id < S.H ? id * S.W + i : i * S.W + (id - S.H);
}

// Analyse one line and apply deductions. False on contradiction.
function deduceLine(S, grid, id, changed, budget) {
  budget.used++;
  const len = extractLine(S, grid, id);
  const cells = S.lineCells;
  const count = analyzeLine(cells.subarray(0, len), lineClue(S, id));
  if (count === 0) return false;
  const fill = scrFill;
  const canEmpty = scrCanEmpty;
  for (let i = 0; i < len; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const canFill = fill[i] > 0;
    const canEmp = canEmpty[i] === 1;
    if (!canFill && !canEmp) return false;
    if (canFill && !canEmp) {
      const gi = cellIndex(S, id, i);
      grid[gi] = FILLED;
      changed.push(gi);
    } else if (canEmp && !canFill) {
      const gi = cellIndex(S, id, i);
      grid[gi] = EMPTY;
      changed.push(gi);
    }
  }
  return true;
}

// Propagate to a fixed point; `seed` lists the lines to start from.
// Returns false on contradiction.
function propagate(S, grid, budget, seed) {
  const total = S.W + S.H;
  const inQueue = new Uint8Array(total);
  const queue = [];
  if (seed) {
    for (const id of seed) {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    }
  } else {
    for (let id = 0; id < total; id++) {
      inQueue[id] = 1;
      queue.push(id);
    }
  }
  const changed = [];
  while (queue.length > 0) {
    const id = queue.pop();
    inQueue[id] = 0;
    changed.length = 0;
    if (!deduceLine(S, grid, id, changed, budget)) return false;
    for (const gi of changed) {
      const cross = id < S.H ? S.H + (gi % S.W) : (gi / S.W) | 0;
      if (!inQueue[cross]) {
        inQueue[cross] = 1;
        queue.push(cross);
      }
    }
    if (budget.used > budget.limit) return true; // soft stop: treat as stuck
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Belief propagation. mR/mC hold the row/column factors' messages (fill
// probabilities) per cell; the belief combines both. Fixed cells in the
// grid keep belief 0/1 and are skipped.
// ---------------------------------------------------------------------------

function beliefPropagation(S, grid, budget, sweeps, state, damping = 0.5) {
  const N = S.W * S.H;
  const mR = state ? state.mR : new Float64Array(N).fill(0.5);
  const mC = state ? state.mC : new Float64Array(N).fill(0.5);
  const belief = new Float64Array(N).fill(0.5);
  const w = new Float64Array(Math.max(S.W, S.H));
  const marg = new Float64Array(Math.max(S.W, S.H));
  const DAMP = damping;
  for (let gi = 0; gi < N; gi++) {
    if (grid[gi] === FILLED) {
      mR[gi] = 1;
      mC[gi] = 1;
      belief[gi] = 1;
    } else if (grid[gi] === EMPTY) {
      mR[gi] = 0;
      mC[gi] = 0;
      belief[gi] = 0;
    }
  }
  const combine = (a, b) => {
    const num = a * b;
    const den = num + (1 - a) * (1 - b);
    return den === 0 ? 0.5 : num / den;
  };
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let maxDelta = 0;
    // Row factors: cavity weights come from the column messages.
    for (let y = 0; y < S.H; y++) {
      const len = extractLine(S, grid, y);
      for (let x = 0; x < S.W; x++) w[x] = mC[y * S.W + x];
      budget.used += 2;
      if (!analyzeLineWeighted(S.lineCells.subarray(0, len), S.rowClues[y], w, marg)) continue;
      for (let x = 0; x < S.W; x++) {
        const gi = y * S.W + x;
        if (grid[gi] !== UNKNOWN) continue;
        // message = factor marginal with the cavity divided out (odds)
        const q = Math.min(1 - 1e-6, Math.max(1e-6, marg[x]));
        const cav = Math.min(1 - 1e-6, Math.max(1e-6, w[x]));
        let msg = (q / (1 - q)) * ((1 - cav) / cav);
        msg = msg / (1 + msg);
        const updated = mR[gi] + DAMP * (msg - mR[gi]);
        const d = Math.abs(updated - mR[gi]);
        if (d > maxDelta) maxDelta = d;
        mR[gi] = updated;
      }
    }
    // Column factors: cavity weights come from the row messages.
    for (let x = 0; x < S.W; x++) {
      const len = extractLine(S, grid, S.H + x);
      for (let y = 0; y < S.H; y++) w[y] = mR[y * S.W + x];
      budget.used += 2;
      if (!analyzeLineWeighted(S.lineCells.subarray(0, len), S.colClues[x], w, marg)) continue;
      for (let y = 0; y < S.H; y++) {
        const gi = y * S.W + x;
        if (grid[gi] !== UNKNOWN) continue;
        const q = Math.min(1 - 1e-6, Math.max(1e-6, marg[y]));
        const cav = Math.min(1 - 1e-6, Math.max(1e-6, w[y]));
        let msg = (q / (1 - q)) * ((1 - cav) / cav);
        msg = msg / (1 + msg);
        const updated = mC[gi] + DAMP * (msg - mC[gi]);
        const d = Math.abs(updated - mC[gi]);
        if (d > maxDelta) maxDelta = d;
        mC[gi] = updated;
      }
    }
    for (let gi = 0; gi < N; gi++) {
      if (grid[gi] === UNKNOWN) belief[gi] = combine(mR[gi], mC[gi]);
    }
    if (maxDelta < 0.005) break;
    if (budget.used > budget.limit) break;
  }
  return { belief, state: { mR, mC } };
}

// Run `fn` with the budget's limit temporarily lowered to `cap`.
function withCap(budget, cap, fn) {
  const saved = budget.limit;
  budget.limit = Math.min(saved, cap);
  try {
    return fn();
  } finally {
    budget.limit = saved;
  }
}

// ---------------------------------------------------------------------------
// Depth-first search with exact propagation, guided by BP beliefs:
// branch on the unknown cell with the most confident belief, trying its
// preferred value first. Returns a solved grid or null.
// ---------------------------------------------------------------------------
function search(S, grid, belief, budget, ctx, depth) {
  if (budget.used > budget.limit) return null;
  // At shallow depths, re-estimate the beliefs on the current partial
  // grid: conditioned on the assignments made so far they are far
  // sharper than the root beliefs.
  let localBelief = belief;
  let unknowns = 0;
  for (let gi = 0; gi < grid.length; gi++) if (grid[gi] === UNKNOWN) unknowns++;
  if (unknowns === 0) return grid;
  if (ctx.refreshLeft > 0 && depth <= ctx.refreshDepth && unknowns >= 30) {
    ctx.refreshLeft--;
    const warm = {
      mR: Float64Array.from(ctx.state.mR),
      mC: Float64Array.from(ctx.state.mC),
    };
    localBelief = beliefPropagation(S, grid, budget, 8, warm).belief;
  }
  // Choose the most confident unknown cell.
  let bestGi = -1;
  let bestConf = -1;
  for (let gi = 0; gi < grid.length; gi++) {
    if (grid[gi] !== UNKNOWN) continue;
    const conf = Math.abs(localBelief[gi] - 0.5);
    if (conf > bestConf) {
      bestConf = conf;
      bestGi = gi;
    }
  }
  if (bestGi === -1) return grid;
  const first = localBelief[bestGi] >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const value of [first, second]) {
    const trial = Int8Array.from(grid);
    trial[bestGi] = value;
    if (propagate(S, trial, budget, [(bestGi / S.W) | 0, S.H + (bestGi % S.W)])) {
      if (countUnknown(trial) === 0) return trial;
      const solved = search(S, trial, localBelief, budget, ctx, depth + 1);
      if (solved) return solved;
    }
    if (budget.used > budget.limit) return null;
  }
  return null;
}

// One solving attempt from the propagated grid, given a BP result:
// a decimation loop (fix small batches of the cells BP is most
// confident about, propagate exactly, re-run BP warm-started), then a
// belief-guided search — first on the decimated grid under a capped
// budget (a wrong fix fails fast there), then on the original grid.
// Returns { solved, cur }: solved is a full solution or null, cur the
// most-decimated consistent grid (for the caller's fallback output).
function attemptSolve(S, grid, bp0, budget, opts) {
  const belief0 = bp0.belief;
  let cur = grid;
  let belief = belief0;
  let bpState = bp0.state;
  let solved = null;
  for (let round = 0; round < 20 && !solved; round++) {
    const cand = [];
    for (let gi = 0; gi < cur.length; gi++) {
      if (cur[gi] !== UNKNOWN) continue;
      const conf = Math.abs(belief[gi] - 0.5);
      if (conf >= opts.threshold) cand.push([conf, gi]);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const batchN = Math.min(
      cand.length,
      Math.max(6, Math.floor(countUnknown(cur) * opts.batchFrac)),
    );
    const trial = Int8Array.from(cur);
    for (let i = 0; i < batchN; i++) {
      const gi = cand[i][1];
      trial[gi] = belief[gi] >= 0.5 ? FILLED : EMPTY;
    }
    const before = countUnknown(cur);
    if (!propagate(S, trial, budget)) break;
    cur = trial;
    if (countUnknown(cur) === 0) {
      solved = cur;
      break;
    }
    if (countUnknown(cur) >= before - batchN) break; // no progress
    if (budget.used > budget.limit * 0.5) break;
    const bp = beliefPropagation(S, cur, budget, 10, bpState);
    belief = bp.belief;
    bpState = bp.state;
  }
  if (!solved) {
    const ctx = { refreshLeft: opts.refreshLeft, refreshDepth: opts.refreshDepth, state: bp0.state };
    if (countUnknown(cur) === 0) {
      solved = cur;
    } else {
      if (cur !== grid) {
        solved = withCap(budget, budget.used + Math.floor(budget.limit * 0.25), () =>
          search(S, cur, belief, budget, ctx, 0),
        );
      }
      if (!solved && budget.used <= budget.limit) {
        if (opts.restarts) {
          // Restarted searches with deterministically perturbed
          // beliefs: on hard instances a single depth-first run has a
          // heavy-tailed cost, and a fresh tilt of the value ordering
          // often finds a solution quickly where the unperturbed run
          // thrashes.
          for (let r = 0; r < opts.restarts && !solved; r++) {
            if (budget.used > budget.limit * 0.97) break;
            const pb = perturbedBelief(belief0, r);
            solved = withCap(budget, budget.used + opts.restartSlice, () =>
              search(S, grid, pb, budget, ctx, 0),
            );
          }
          if (!solved && budget.used <= budget.limit) {
            solved = search(S, grid, belief0, budget, ctx, 0);
          }
        } else {
          solved = search(S, grid, belief0, budget, ctx, 0);
        }
      }
    }
  }
  return { solved, cur };
}

// Deterministically tilt a belief array: cell gi in restart r gets a
// pseudo-random nudge from a hash of (gi, r), so restarts explore
// different value orderings while the whole run stays reproducible.
function perturbedBelief(belief, r) {
  const out = new Float64Array(belief.length);
  for (let gi = 0; gi < belief.length; gi++) {
    const b = belief[gi];
    if (b <= 0 || b >= 1) {
      out[gi] = b;
      continue;
    }
    let h = (gi + 1) * 2654435761 + (r + 1) * 40503;
    h = (h ^ (h >>> 13)) >>> 0;
    const tilt = ((h % 2000) / 1000 - 1) * 0.9;
    const logit = Math.log(b / (1 - b)) + tilt;
    out[gi] = 1 / (1 + Math.exp(-logit));
  }
  return out;
}

// Solve one puzzle within the given work budget. Always returns a
// complete grid (leftover unknowns become EMPTY), so the answer is
// always in the required format.
function solvePuzzle(puzzle, budget) {
  const { width, height, rows, cols } = puzzle;
  const S = makeState(width, height, rows, cols);
  const grid = new Int8Array(width * height);
  let solved = null;
  if (propagate(S, grid, budget)) {
    if (countUnknown(grid) === 0) {
      solved = grid;
    } else {
      // Attempt A: conservative decimation, capped at 55% of the
      // budget. Attempt B (only if A fails): a fresh BP with different
      // damping and more aggressive decimation — on hard instances a
      // different belief landscape often succeeds where the first
      // attempt's choices poisoned the search.
      const bpA = beliefPropagation(S, grid, budget, 40);
      let fallback = grid;
      const resA = withCap(budget, Math.floor(budget.limit * 0.55), () =>
        attemptSolve(S, grid, bpA, budget, {
          threshold: 0.45,
          batchFrac: 0.04,
          refreshLeft: 12,
          refreshDepth: 5,
        }),
      );
      solved = resA.solved;
      fallback = resA.cur;
      if (!solved && budget.used < budget.limit) {
        const bpB = beliefPropagation(S, grid, budget, 40, null, 0.3);
        const resB = attemptSolve(S, grid, bpB, budget, {
          threshold: 0.35,
          batchFrac: 0.08,
          refreshLeft: 60,
          refreshDepth: 10,
          restarts: 6,
          restartSlice: 60000,
        });
        solved = resB.solved;
        if (countUnknown(resB.cur) < countUnknown(fallback)) fallback = resB.cur;
      }
      if (!solved) solved = fallback;
    }
  } else {
    solved = grid;
  }
  for (let i = 0; i < solved.length; i++) {
    if (solved[i] === UNKNOWN) solved[i] = EMPTY;
  }
  return solved;
}

// ---------------------------------------------------------------------------
// I/O.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')),
  }));
  // Solve smaller puzzles first: if anything ever ran long, the cheap
  // points are already on disk. The order does not affect any output.
  puzzles.sort(
    (a, b) =>
      a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height ||
      (a.id < b.id ? -1 : 1),
  );
  // One shared work pool for the whole run, split fairly across the
  // instances that remain, so the run always finishes every instance
  // with time to spare instead of spending everything on one puzzle.
  let pool = 1100000;
  puzzles.forEach(({ id, puzzle }, idx) => {
    const cells = puzzle.width * puzzle.height;
    const remaining = puzzles.length - idx;
    const fair = Math.floor((pool / remaining) * 2);
    const limit = Math.max(20000, Math.min(30000 + cells * 150, fair));
    const budget = { used: 0, limit };
    const solved = solvePuzzle(puzzle, budget);
    pool -= budget.used;
    const out = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += solved[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      out.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out.join('\n') + '\n');
  });
}

main();
