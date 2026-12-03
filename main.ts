// Mira's nonogram solver — nonogram-solver-01-run-20261202 (v3).
//
// Three exact/heuristic layers, all deterministic (fixed work counters and
// fixed BP iteration counts — never the wall clock — so two runs write
// identical bytes):
//  1. Exact line DP (forward/backward placement counting) + propagation to
//     a fixed point, with full probing at the search root.
//  2. Loopy belief propagation over the grid factor graph: each row/column
//     factor sends exact weighted forward-backward marginals (log-space,
//     cavity-corrected in odds space so messages never echo). Beliefs
//     polarise strongly on these random planted puzzles.
//  3. Progressive BP decimation: fix the most certain cells in batches,
//     exact-propagate after each batch, lower the certainty threshold in
//     phases; a batch that contradicts is halved and retried from a
//     snapshot, and a single contradicting cell is flipped (proven wrong).
//  Depth-first search with pattern-count branching finishes the small
//  core that is left.
//
// Entry: node /bot/main.ts ; reads $MAKEFUN_INPUT_DIR (default /input),
// writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output).
// One run answers all 10 instances inside a 60 s wall budget.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;
const INF_COUNT = 1e9; // cap for placement counts

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function verify(p, grid) {
  const { width: W, height: H } = p;
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FIL) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line DP. For one line (cells) against its clue, every consistent
// placement of the blocks is counted (capped). From the forward/backward
// count tables we read, per cell, whether it can be empty, whether it can
// be filled, and the filled-marginal (share of placements covering it).
// Scratch buffers are reused across calls (single-threaded, deterministic).
// ---------------------------------------------------------------------------

const dp = {
  maxL: 0,
  maxK: 0,
  fwd: null, // Float64Array (maxK+1) x (maxL+1)
  bwd: null, // Float64Array (maxK+1) x (maxL+2)
  noFil: null, // prefix counts of FILLED cells, length maxL+1
  noEmp: null, // prefix counts of EMPTY cells, length maxL+1
};

function dpInit(L, k) {
  if (L > dp.maxL || k > dp.maxK) {
    dp.maxL = Math.max(dp.maxL, L);
    dp.maxK = Math.max(dp.maxK, k);
    dp.fwd = new Float64Array((dp.maxK + 1) * (dp.maxL + 1));
    dp.bwd = new Float64Array((dp.maxK + 1) * (dp.maxL + 2));
    dp.noFil = new Int32Array(dp.maxL + 1);
    dp.noEmp = new Int32Array(dp.maxL + 1);
  }
}

const cap = (v) => (v > INF_COUNT ? INF_COUNT : v);

// Analyse one line. Returns null when no placement fits (contradiction),
// else { total, pFill } and fills the shared canEmpty/canFill/pFill scratch.
// Callers must consume the scratch before the next lineAnalyse call.
const lineScratch = { canEmpty: new Uint8Array(256), canFill: new Uint8Array(256), pFill: new Float64Array(256) };

function lineAnalyse(line, clue) {
  const L = line.length;
  const k = clue.length;
  dpInit(L, k);
  const { fwd, bwd, noFil, noEmp } = dp;
  const W1 = dp.maxL + 1;
  const W2 = dp.maxL + 2;
  noFil[0] = 0;
  noEmp[0] = 0;
  for (let i = 0; i < L; i++) {
    noFil[i + 1] = noFil[i] + (line[i] === FIL ? 1 : 0);
    noEmp[i + 1] = noEmp[i] + (line[i] === EMP ? 1 : 0);
  }
  const filIn = (a, b) => noFil[b] - noFil[a];
  const empIn = (a, b) => noEmp[b] - noEmp[a];

  // fwd[j][i]: ways to place blocks 0..j-1 inside cells [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = filIn(0, i) === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FIL) v += fwd[row + i - 1];
      const s = i - len;
      if (s >= 0 && empIn(s, i) === 0) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FIL) v += fwd[prev + s - 1];
      }
      fwd[row + i] = cap(v);
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return null;

  // bwd[j][i]: ways to place blocks j..k-1 inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filIn(i, L) === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W2;
    const next = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FIL) v += bwd[row + i + 1];
      const e = i + len;
      if (e <= L && empIn(i, e) === 0) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FIL) v += bwd[next + e + 1];
      }
      bwd[row + i] = cap(v);
    }
  }

  const canEmpty = lineScratch.canEmpty;
  const canFill = lineScratch.canFill;
  const pFill = lineScratch.pFill;
  for (let c = 0; c < L; c++) {
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) { ce = 1; break; }
    }
    canEmpty[c] = ce;
    canFill[c] = 0;
    pFill[c] = 0;
  }
  // Fill mass: every valid placement of block j at s contributes
  // leftWays * rightWays to each cell it covers.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (empIn(s, s + len) !== 0) continue;
      let left;
      if (j === 0) left = fwd[s];
      else if (s >= 1 && line[s - 1] !== FIL) left = fwd[j * W1 + s - 1];
      else continue;
      if (left === 0) continue;
      let right;
      if (j === k - 1) right = bwd[k * W2 + s + len];
      else if (s + len < L && line[s + len] !== FIL) right = bwd[(j + 1) * W2 + s + len + 1];
      else continue;
      if (right === 0) continue;
      const mass = cap(left * right);
      for (let c = s; c < s + len; c++) {
        canFill[c] = 1;
        pFill[c] = cap(pFill[c] + mass);
      }
    }
  }
  for (let c = 0; c < L; c++) pFill[c] = total > 0 ? Math.min(1, pFill[c] / total) : 0;
  return { canEmpty, canFill, total, pFill };
}

// Deduce one line into `out`: cells forced FIL/EMP, else UNK.
// Returns false on contradiction.
function solveLineInto(line, clue, out) {
  const a = lineAnalyse(line, clue);
  if (!a) return false;
  for (let c = 0; c < line.length; c++) {
    if (line[c] !== UNK) { out[c] = line[c]; continue; }
    const f = a.canFill[c] === 1;
    const e = a.canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNK : f ? FIL : EMP;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation workspace (reused buffers; calls are strictly sequential).
// ---------------------------------------------------------------------------

function makeWs(W, H) {
  return {
    rowDirty: new Uint8Array(H),
    colDirty: new Uint8Array(W),
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    lineBuf: new Int8Array(Math.max(W, H)),
  };
}

function lineMatches(line, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FIL) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Propagation to a fixed point. `seed` is null (all lines dirty) or
// { r, c } (only that row and column start dirty — sound when the rest of
// the grid is already at a fixed point). `trail`, when given, collects the
// indices of cells this call sets. `work` is a shared counter; each line
// DP charges ~(k+1)*(L+1). Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'.
// NOTE: a line with no unknown cells is still checked against its clue:
// without that, a wrongly fixed cell could leave a full-but-wrong line
// undetected while other cells are still unknown.
function propagate(p, grid, ws, work, budget, seed, trail) {
  const { width: W, height: H } = p;
  const { rowDirty, colDirty, rowBuf, rowOut, colBuf, colOut } = ws;
  rowDirty.fill(0);
  colDirty.fill(0);
  if (seed) { rowDirty[seed.r] = 1; colDirty[seed.c] = 1; }
  else { rowDirty.fill(1); colDirty.fill(1); }
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNK) unk++; }
      if (unk === 0) {
        if (!lineMatches(rowBuf, p.rows[y])) return 'contradiction';
        continue;
      }
      work.n += (p.rows[y].length + 1) * (W + 1);
      if (work.n > budget) return 'budget';
      if (!solveLineInto(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (trail) trail.push(y * W + x);
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNK) unk++; }
      if (unk === 0) {
        if (!lineMatches(colBuf, p.cols[x])) return 'contradiction';
        continue;
      }
      work.n += (p.cols[x].length + 1) * (H + 1);
      if (work.n > budget) return 'budget';
      if (!solveLineInto(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (trail) trail.push(y * W + x);
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Full probing: line-solve, then try every unknown cell both ways with
// line propagation only. A value that contradicts is ruled out (the other
// value is fixed, taking the whole trial grid); cells both trials agree
// on are fixed too. Repeats until a full pass moves nothing. Sound
// deductions only; an exhausted budget means "inconclusive", never a
// contradiction. Stops early once few unknowns remain (DFS takes over).
// ---------------------------------------------------------------------------

function probe(p, grid, ws, work, budget) {
  const { width: W, height: H } = p;
  let st = propagate(p, grid, ws, work, budget, null, null);
  if (st !== 'stuck') return st;
  const trailA = [];
  const trailB = [];
  for (;;) {
    if (countUnknown(grid) <= 60) return 'stuck';
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNK) continue;
      if (work.n > budget) return 'budget';
      const r = (cell / W) | 0;
      const c = cell % W;
      let solvedGrid = null;
      const trials = [];
      for (const v of [FIL, EMP]) {
        const g = grid.slice();
        g[cell] = v;
        const trail = v === FIL ? trailA : trailB;
        trail.length = 0;
        const s = propagate(p, g, ws, work, budget, { r, c }, trail);
        if (s === 'solved') { solvedGrid = g; break; }
        if (s === 'budget') return 'budget';
        trials.push({ v, s, g, trail: trail.slice() });
      }
      if (solvedGrid) { grid.set(solvedGrid); return 'solved'; }
      if (trials.length !== 2) continue;
      const [a, b] = trials;
      if (a.s === 'contradiction' && b.s === 'contradiction') return 'contradiction';
      if (a.s === 'contradiction') { grid.set(b.g); moved = true; continue; }
      if (b.s === 'contradiction') { grid.set(a.g); moved = true; continue; }
      // Both stalled: fix every cell both trials agree on.
      const seen = new Set();
      for (const i of a.trail) seen.add(i);
      for (const i of b.trail) seen.add(i);
      let any = false;
      for (const i of seen) {
        if (grid[i] === UNK && a.g[i] !== UNK && a.g[i] === b.g[i]) { grid[i] = a.g[i]; any = true; }
      }
      if (any) {
        moved = true;
        const s2 = propagate(p, grid, ws, work, budget, null, null);
        if (s2 !== 'stuck') return s2;
      }
    }
    if (!moved) return 'stuck';
    const s3 = propagate(p, grid, ws, work, budget, null, null);
    if (s3 !== 'stuck') return s3;
  }
}

// ---------------------------------------------------------------------------
// Branch choice: the line (row or column) with the fewest feasible
// placements (>1), then the unknown cell whose combined row/column
// filled-marginal is closest to a half (splits the patterns best).
// Value order: try the majority value first.
// ---------------------------------------------------------------------------

function chooseBranch(p, grid, ws, work, budget) {
  const { width: W, height: H } = p;
  const lineBuf = ws.lineBuf;
  let best = null; // {kind, idx, count, unk}
  const consider = (kind, idx, line, clue) => {
    let unk = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNK) unk++;
    if (unk === 0) return;
    work.n += (clue.length + 1) * (line.length + 1);
    if (work.n > budget) return;
    const a = lineAnalyse(line, clue);
    if (!a) return;
    if (a.total <= 1) return;
    if (!best || a.total < best.count || (a.total === best.count && unk < best.unk)) {
      best = { kind, idx, count: a.total, unk };
    }
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    consider('row', y, lineBuf.subarray(0, W), p.rows[y]);
    if (work.n > budget) return null;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    consider('col', x, lineBuf.subarray(0, H), p.cols[x]);
    if (work.n > budget) return null;
  }
  if (!best) return null;
  let cell = -1;
  let cellScore = -1;
  let cellVal = FIL;
  const pick = (idx, pr, pc) => {
    const m = (pr + pc) / 2;
    const split = 0.5 - Math.abs(m - 0.5);
    if (split > cellScore) { cellScore = split; cell = idx; cellVal = m >= 0.5 ? FIL : EMP; }
  };
  if (best.kind === 'row') {
    const y = best.idx;
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    const ra = lineAnalyse(lineBuf.subarray(0, W), p.rows[y]);
    const rowP = ra ? Array.from(ra.pFill.subarray(0, W)) : null;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNK) continue;
      const colBuf = new Int8Array(H);
      for (let yy = 0; yy < H; yy++) colBuf[yy] = grid[yy * W + x];
      const ca = lineAnalyse(colBuf, p.cols[x]);
      pick(y * W + x, rowP ? rowP[x] : 0.5, ca ? ca.pFill[y] : 0.5);
    }
  } else {
    const x = best.idx;
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    const ca = lineAnalyse(lineBuf.subarray(0, H), p.cols[x]);
    const colP = ca ? Array.from(ca.pFill.subarray(0, H)) : null;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] !== UNK) continue;
      const rowBuf = new Int8Array(W);
      for (let xx = 0; xx < W; xx++) rowBuf[xx] = grid[y * W + xx];
      const ra = lineAnalyse(rowBuf, p.rows[y]);
      pick(y * W + x, ra ? ra.pFill[x] : 0.5, colP ? colP[y] : 0.5);
    }
  }
  if (cell < 0) return null;
  return { cell, first: cellVal, second: cellVal === FIL ? EMP : FIL };
}

// ---------------------------------------------------------------------------
// Depth-first search: propagate at every node; full probing only at the
// root (depth 0) when useProbe is set. Returns the solved grid or null.
function search(p, grid, ws, work, budget, depth, useProbe) {
  const st = propagate(p, grid, ws, work, budget, null, null);
  if (st !== 'stuck') return st === 'solved' ? grid : null;
  if (depth === 0 && useProbe !== false) {
    const pr = probe(p, grid, ws, work, budget);
    if (pr === 'solved') return grid;
    if (pr === 'contradiction' || pr === 'budget') return null;
    const st2 = propagate(p, grid, ws, work, budget, null, null);
    if (st2 !== 'stuck') return st2 === 'solved' ? grid : null;
  }
  const br = chooseBranch(p, grid, ws, work, budget);
  if (!br || work.n > budget) return null;
  for (const v of [br.first, br.second]) {
    const g = grid.slice();
    g[br.cell] = v;
    const r = search(p, g, ws, work, budget, depth + 1, useProbe);
    if (r) return r;
    if (work.n > budget) return null;
  }
  return null;
}

// Core DFS (no probing): same branching, but reports whether the whole
// tree was explored within budget. { sol, complete }: complete && !sol
// proves the grid has NO solution (decimation poison); !complete means
// the budget ran out before a verdict.
function searchCore(p, grid, ws, work, budget) {
  const state = { complete: true };
  const visit = (g, depth) => {
    const st = propagate(p, g, ws, work, budget, null, null);
    if (work.n > budget) { state.complete = false; return null; }
    if (st !== 'stuck') return st === 'solved' ? g : null;
    const br = chooseBranch(p, g, ws, work, budget);
    if (!br) { state.complete = false; return null; }
    if (work.n > budget) { state.complete = false; return null; }
    for (const v of [br.first, br.second]) {
      const gg = g.slice();
      gg[br.cell] = v;
      const r = visit(gg, depth + 1);
      if (r) return r;
      if (!state.complete) return null;
    }
    return null;
  };
  const sol = visit(grid, 0);
  return { sol, complete: state.complete };
}

// ---------------------------------------------------------------------------
// Weighted line marginals (belief propagation core).
// Same forward/backward DP as the exact solver, but each placement is
// weighted by the priors: fw[i] = P(cell i filled), ew[i] = 1 - fw[i]
// (known cells override to 0/1). Per-row max scaling plus log-space
// mass/total ratios keep long lines numerically safe.
// Returns the shared pFill scratch (length L) or null on contradiction.
// ---------------------------------------------------------------------------

const wdp = { maxL: 0, maxK: 0, fwd: null, bwd: null, fS: null, bS: null };
const margScratch = new Float64Array(256);

function wdpInit(L, k) {
  if (L > wdp.maxL || k > wdp.maxK) {
    wdp.maxL = Math.max(wdp.maxL, L);
    wdp.maxK = Math.max(wdp.maxK, k);
    wdp.fwd = new Float64Array((wdp.maxK + 1) * (wdp.maxL + 1));
    wdp.bwd = new Float64Array((wdp.maxK + 1) * (wdp.maxL + 2));
    wdp.fS = new Float64Array(wdp.maxK + 1);
    wdp.bS = new Float64Array(wdp.maxK + 1);
  }
}

function lineMarginals(line, clue, prior) {
  const L = line.length;
  const k = clue.length;
  wdpInit(L, k);
  const { fwd, bwd, fS, bS } = wdp;
  const W1 = wdp.maxL + 1;
  const W2 = wdp.maxL + 2;
  const fw = new Float64Array(L);
  const ew = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    if (line[i] === FIL) { fw[i] = 1; ew[i] = 0; }
    else if (line[i] === EMP) { fw[i] = 0; ew[i] = 1; }
    else { const pr = Math.min(0.99, Math.max(0.01, prior[i])); fw[i] = pr; ew[i] = 1 - pr; }
  }
  const blkW = (s, e) => { let v = 1; for (let t = s; t < e; t++) v *= fw[t]; return v; };
  // fwd[j][i]: total weight of placing blocks 0..j-1 inside cells [0, i).
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * ew[i - 1];
  fS[0] = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1;
    const prev = (j - 1) * W1;
    let mx = 0;
    for (let i = 0; i <= L; i++) {
      let v = i > 0 ? fwd[row + i - 1] * ew[i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        if (s === 0) { if (j === 1) v += blkW(0, i); }
        else v += fwd[prev + s - 1] * ew[s - 1] * blkW(s, i);
      }
      fwd[row + i] = v;
      if (v > mx) mx = v;
    }
    fS[j] = mx > 0 ? mx : 1;
    if (mx > 0) for (let i = 0; i <= L; i++) fwd[row + i] /= mx;
  }
  if (fwd[k * W1 + L] === 0) return null;
  // bwd[j][i]: total weight of placing blocks j..k-1 inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1] * ew[i];
  bS[k] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W2;
    const next = (j + 1) * W2;
    let mx = 0;
    for (let i = L; i >= 0; i--) {
      let v = i < L ? bwd[row + i + 1] * ew[i] : 0;
      const e = i + len;
      if (e <= L) {
        if (j === k - 1) v += bwd[k * W2 + e] * blkW(i, e);
        else if (e < L) v += bwd[next + e + 1] * ew[e] * blkW(i, e);
      }
      bwd[row + i] = v;
      if (v > mx) mx = v;
    }
    bS[j] = mx > 0 ? mx : 1;
    if (mx > 0) for (let i = 0; i <= L; i++) bwd[row + i] /= mx;
  }
  // Log-space scales: row-max products underflow in float64 on long lines,
  // so masses and the total are combined as log-differences (ratios).
  const logPf = new Float64Array(k + 1);
  logPf[0] = 0;
  for (let j = 1; j <= k; j++) logPf[j] = logPf[j - 1] + Math.log(fS[j]);
  const logQb = new Float64Array(k + 1);
  logQb[k] = 0;
  for (let j = k - 1; j >= 0; j--) logQb[j] = logQb[j + 1] + Math.log(bS[j]);
  const logTotal = Math.log(fwd[k * W1 + L]) + logPf[k];
  const logFw = new Float64Array(L);
  const logEw = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    logFw[i] = fw[i] > 0 ? Math.log(fw[i]) : -Infinity;
    logEw[i] = ew[i] > 0 ? Math.log(ew[i]) : -Infinity;
  }
  const logBlkW = (s, e) => {
    let v = 0;
    for (let t = s; t < e; t++) {
      if (logFw[t] === -Infinity) return -Infinity;
      v += logFw[t];
    }
    return v;
  };
  const pFill = margScratch;
  for (let c = 0; c < L; c++) pFill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const lb = logBlkW(s, s + len);
      if (lb === -Infinity) continue;
      let ll;
      if (j === 0) {
        if (fwd[s] === 0) continue;
        ll = Math.log(fwd[s]);
      } else if (s >= 1) {
        if (fwd[j * W1 + s - 1] === 0 || logEw[s - 1] === -Infinity) continue;
        ll = Math.log(fwd[j * W1 + s - 1]) + logPf[j] + logEw[s - 1];
      } else continue;
      const e = s + len;
      let lr;
      if (j === k - 1) {
        if (bwd[k * W2 + e] === 0) continue;
        lr = Math.log(bwd[k * W2 + e]);
      } else if (e < L) {
        if (bwd[(j + 1) * W2 + e + 1] === 0 || logEw[e] === -Infinity) continue;
        lr = Math.log(bwd[(j + 1) * W2 + e + 1]) + logQb[j + 1] + logEw[e];
      } else continue;
      const mass = Math.exp(ll + lb + lr - logTotal);
      for (let c = s; c < s + len; c++) pFill[c] += mass;
    }
  }
  for (let c = 0; c < L; c++) pFill[c] = Math.min(1, Math.max(0, pFill[c]));
  return pFill;
}

// ---------------------------------------------------------------------------
// Loopy belief propagation with cavity correction.
// Each variable (cell) has exactly two factors (its row, its column), so
// the variable-to-factor message is the other factor's message, and the
// factor-to-variable message divides out the cell's own prior in odds
// space — without that division the messages echo and the beliefs turn
// overconfident and wrong. Returns { belief, iters, fail }.
// ---------------------------------------------------------------------------

const clamp01 = (v) => Math.min(0.999, Math.max(0.001, v));
const oddsOf = (p) => clamp01(p) / (1 - clamp01(p));
const probOfOdds = (o) => o / (1 + o);

function runBP(p, grid, iters, damp) {
  const { width: W, height: H } = p;
  const N = W * H;
  const rowM = new Float64Array(N).fill(0.5);
  const colM = new Float64Array(N).fill(0.5);
  const prior = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  let done = iters;
  for (let it = 0; it < iters; it++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; prior[x] = colM[y * W + x]; }
      const m = lineMarginals(line.subarray(0, W), p.rows[y], prior.subarray(0, W));
      if (!m) return { belief: null, iters: it, fail: 'row-contradiction' };
      for (let x = 0; x < W; x++) {
        const nv = probOfOdds(oddsOf(m[x]) / oddsOf(colM[y * W + x]));
        const old = rowM[y * W + x];
        rowM[y * W + x] = damp * old + (1 - damp) * nv;
        const d = Math.abs(rowM[y * W + x] - old);
        if (d > maxChange) maxChange = d;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; prior[y] = rowM[y * W + x]; }
      const m = lineMarginals(line.subarray(0, H), p.cols[x], prior.subarray(0, H));
      if (!m) return { belief: null, iters: it, fail: 'col-contradiction' };
      for (let y = 0; y < H; y++) {
        const nv = probOfOdds(oddsOf(m[y]) / oddsOf(rowM[y * W + x]));
        const old = colM[y * W + x];
        colM[y * W + x] = damp * old + (1 - damp) * nv;
        const d = Math.abs(colM[y * W + x] - old);
        if (d > maxChange) maxChange = d;
      }
    }
    if (maxChange < 1e-4) { done = it + 1; break; }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] === FIL) belief[i] = 1;
    else if (grid[i] === EMP) belief[i] = 0;
    else {
      const r = rowM[i];
      const c = colM[i];
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      belief[i] = den > 0 ? num / den : 0.5;
    }
  }
  return { belief, iters: done, fail: null };
}

// Progressive BP decimation with snapshot backtracking, tracked for the
// outer backtrack loop. Every successful batch fix appends
// { snap, batch, phase } to `stack` (snap = grid before the batch).
// `skip` cells are never batch-fixed (they were backtracked before).
// `startPhase` resumes at a phase (lower thresholds are supersets, so no
// candidate is missed). bpBudget caps total BP iterations (deterministic).
// Returns the propagate status: 'solved' | 'stuck' | 'contradiction' |
// 'budget'.
function decimateTracked(p, grid, ws, work, budget, bpBudget, skip, stack, startPhase, damp) {
  const phases = [
    [0.99, 500], [0.95, 200], [0.9, 100], [0.85, 50],
    [0.8, 25], [0.75, 10], [0.7, 5],
  ];
  for (let ph = startPhase; ph < phases.length; ph++) {
    const [T, maxK] = phases[ph];
    for (let round = 0; round < 30; round++) {
      let st = propagate(p, grid, ws, work, budget, null, null);
      if (st !== 'stuck') return st;
      if (bpBudget.n >= bpBudget.cap) return 'budget';
      const res = runBP(p, grid, 30, damp === undefined ? 0.5 : damp);
      bpBudget.n += res.iters;
      if (!res.belief) return 'contradiction';
      const cands = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNK || skip[i]) continue;
        const b = res.belief[i];
        if (b > T || b < 1 - T) cands.push(i);
      }
      if (cands.length === 0) break; // next phase, lower threshold
      cands.sort((a, b) => {
        const ca = Math.abs(res.belief[a] - 0.5);
        const cb = Math.abs(res.belief[b] - 0.5);
        return cb - ca || a - b;
      });
      let batch = cands.slice(0, maxK);
      const snap = grid.slice();
      let settled = false;
      while (batch.length >= 1) {
        grid.set(snap);
        for (const i of batch) grid[i] = res.belief[i] > 0.5 ? FIL : EMP;
        st = propagate(p, grid, ws, work, budget, null, null);
        if (st === 'solved') { stack.push({ snap, batch, phase: ph }); return 'solved'; }
        if (st === 'stuck') { settled = true; break; }
        if (st === 'budget') return 'budget';
        // Contradiction: halve the batch and retry from the snapshot.
        if (batch.length === 1) {
          grid.set(snap);
          const cell = batch[0];
          grid[cell] = res.belief[cell] > 0.5 ? EMP : FIL;
          st = propagate(p, grid, ws, work, budget, null, null);
          if (st === 'solved') { stack.push({ snap, batch: [cell], phase: ph }); return 'solved'; }
          if (st === 'stuck') { stack.push({ snap, batch: [cell], phase: ph }); settled = true; break; }
          if (st === 'budget') return 'budget';
          return 'contradiction';
        }
        batch = batch.slice(0, Math.max(1, Math.floor(batch.length / 2)));
      }
      if (!settled) return 'contradiction';
      stack.push({ snap, batch, phase: ph });
    }
  }
  return propagate(p, grid, ws, work, budget, null, null);
}

function decimate(p, grid, ws, work, budget, bpBudget, damp) {
  return decimateTracked(p, grid, ws, work, budget, bpBudget, new Uint8Array(grid.length), [], 0, damp);
}

// Attempt B: BP decimation with backtracking. When the core DFS PROVES
// the decimated grid unsolvable (or decimation itself contradicts), the
// last batch is undone and only its LEAST-certain half is skipped — the
// poison is likelier among the least certain cells — then decimation
// resumes from that phase. When the core DFS is merely inconclusive
// (budget out), a full probing search gets one last try.
function attemptB(p, ws, scale, damp) {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  const skip = new Uint8Array(cells);
  const stack = [];
  const work = { n: 0 };
  const budget = 20000000 * scale;
  const bpBudget = { n: 0, cap: 700 * scale };
  let startPhase = 0;
  const backtrack = () => {
    if (stack.length === 0) return false;
    const last = stack.pop();
    grid.set(last.snap);
    // Skip only the least-certain half of the batch (batch is stored
    // most-certain first); a single-cell batch is skipped whole.
    const tail = last.batch.length === 1
      ? last.batch
      : last.batch.slice(Math.ceil(last.batch.length / 2));
    for (const cell of tail) skip[cell] = 1;
    startPhase = last.phase;
    return true;
  };
  for (let retry = 0; retry < 6; retry++) {
    const dst = decimateTracked(p, grid, ws, work, budget, bpBudget, skip, stack, startPhase, damp);
    if (dst === 'solved') return { grid: grid, work: work.n, bp: bpBudget.n, how: 'bp-decimation' };
    if (dst === 'contradiction') {
      if (!backtrack()) return { grid: null, work: work.n, bp: bpBudget.n, how: 'bp-contradiction' };
      continue;
    }
    const core = searchCore(p, grid, ws, work, 8000000 * scale);
    if (core.sol) return { grid: core.sol, work: work.n, bp: bpBudget.n, how: 'bp-decimation+search' };
    if (core.complete) {
      // Proven unsolvable: undo the last batch and retry without its tail.
      if (!backtrack()) return { grid: null, work: work.n, bp: bpBudget.n, how: 'bp-poisoned' };
      continue;
    }
    // Inconclusive core: one full probing search before giving up.
    const r = search(p, grid, ws, work, budget, 0, true);
    if (r) return { grid: r, work: work.n, bp: bpBudget.n, how: 'bp-decimation+probesearch' };
    return { grid: null, work: work.n, bp: bpBudget.n, how: 'bp-core-inconclusive' };
  }
  return { grid: null, work: work.n, bp: bpBudget.n, how: 'bp-retries-out' };
}

// Attempt B (one-shot): a SINGLE BP run on the pristine grid, fix every
// cell beyond threshold T at once, propagate, then probing DFS. Re-running
// BP on a partially fixed grid drags later beliefs into a wrong fixed
// point (the poison that killed i008), so BP is run exactly once here.
function attemptOneShot(p, ws, scale, T) {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  const work = { n: 0 };
  const budget = 40000000 * scale;
  let st = propagate(p, grid, ws, work, budget, null, null);
  if (st === 'solved') return { grid, work: work.n, bp: 0, how: 'oneshot-' + T };
  if (st !== 'stuck') return { grid: null, work: work.n, bp: 0, how: 'oneshot-' + T + '-prop' };
  const res = runBP(p, grid, 30, 0.5);
  if (!res.belief) return { grid: null, work: work.n, bp: res.iters, how: 'oneshot-' + T + '-bp' };
  for (let i = 0; i < cells; i++) {
    if (grid[i] !== UNK) continue;
    const b = res.belief[i];
    if (b > T || b < 1 - T) grid[i] = b > 0.5 ? FIL : EMP;
  }
  st = propagate(p, grid, ws, work, budget, null, null);
  if (st === 'solved') return { grid, work: work.n, bp: res.iters, how: 'oneshot-' + T };
  if (st !== 'stuck') return { grid: null, work: work.n, bp: res.iters, how: 'oneshot-' + T + '-contra' };
  const r = search(p, grid, ws, work, budget, 0, true);
  if (r) return { grid: r, work: work.n, bp: res.iters, how: 'oneshot-' + T + '+search' };
  return { grid: null, work: work.n, bp: res.iters, how: 'oneshot-' + T + '-searchfail' };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: attempts, each from a fresh grid.
//  A (small puzzles only): exact propagate + probing + DFS.
//  B: one-shot BP decimation at thresholds 0.99 / 0.995 / 0.999.
//  C: iterative BP decimation with backtracking (fallback).
//  D (small/medium only): clean probing + DFS with a large budget.
// ---------------------------------------------------------------------------

function solvePuzzle(p, scale, cheap) {
  const { width: W, height: H } = p;
  const cells = W * H;
  const ws = makeWs(W, H);
  let bpTotal = 0;
  let workTotal = 0;
  // Attempt A: small puzzles go straight to exact search.
  if (cells <= 1500) {
    const work = { n: 0 };
    const grid = new Int8Array(cells);
    const r = search(p, grid, ws, work, 60000000 * scale, 0, true);
    workTotal += work.n;
    if (r) return { grid: r, work: workTotal, bp: 0, how: 'exact-search' };
  }
  // Attempt B: one-shot BP decimation, loosening the threshold on retry.
  // In cheap mode only the 0.99 threshold runs (one BP call, one search).
  // If a search burns its whole budget, the core is hard rather than
  // poisoned — a looser threshold will not fix it, so skip the ladder.
  for (const T of cheap ? [0.99] : [0.99, 0.995, 0.999]) {
    const b = attemptOneShot(p, ws, scale, T);
    bpTotal += b.bp;
    workTotal += b.work;
    if (b.grid) return { grid: b.grid, work: workTotal, bp: bpTotal, how: b.how };
    if (b.how.endsWith('-searchfail') && b.work >= 36000000 * scale) break;
  }
  if (cheap) return { grid: null, work: workTotal, bp: bpTotal, how: 'unsolved-cheap' };
  // Attempt C: iterative BP decimation with backtracking (fallback).
  const c = attemptB(p, ws, scale, 0.5);
  bpTotal += c.bp;
  workTotal += c.work;
  if (c.grid) return { grid: c.grid, work: workTotal, bp: bpTotal, how: c.how };
  // Attempt D: clean exact search with a large budget (small/medium only).
  if (cells <= 2500) {
    const work = { n: 0 };
    const grid = new Int8Array(cells);
    const r = search(p, grid, ws, work, 30000000 * scale, 0, true);
    workTotal += work.n;
    if (r) return { grid: r, work: workTotal, bp: bpTotal, how: 'exact-search-big' };
  }
  return { grid: null, work: workTotal, bp: bpTotal, how: 'unsolved' };
}

// ---------------------------------------------------------------------------
// Driver: one pass over the puzzles, smallest first. Outputs are written
// incrementally (placeholders first, then each solved grid at once), and
// global deterministic work/BP caps keep the run inside the wall budget.
// ---------------------------------------------------------------------------

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FIL ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Driver: one pass over the puzzles, smallest first. Outputs are written
// INCREMENTALLY: a valid all-empty solution is written for every puzzle
// up front, and each solved grid overwrites its placeholder as soon as it
// is found — so even a run cut short by the wall clock leaves valid files.
// Global deterministic caps (fixed work counters, never the clock) keep
// the whole run inside the wall budget: once the caps are hit, later
// puzzles only get the cheap attempts (exact search + one-shot).
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, p, cells: p.width * p.height, solved: false, grid: null, how: '' };
  });
  puzzles.sort((a, b) => a.cells - b.cells);

  // Placeholders first: every instance has a valid (if unscored) answer
  // on disk before any solving starts.
  for (const pz of puzzles) {
    mkdirSync(join(O, pz.id), { recursive: true });
    writeFileSync(join(O, pz.id, 'solution.txt'), gridText(pz.p, new Int8Array(pz.cells)));
  }

  const t0 = Date.now();
  const log = [];
  let spentWork = 0;
  let spentBp = 0;
  const WORK_CAP = 300000000;
  const BP_CAP = 2500;
  for (const pz of puzzles) {
    const cheap = spentWork > WORK_CAP || spentBp > BP_CAP;
    const r = solvePuzzle(pz.p, 1, cheap);
    spentWork += r.work;
    spentBp += r.bp;
    if (r.grid) {
      pz.solved = true;
      pz.grid = r.grid;
      pz.how = r.how;
      writeFileSync(join(O, pz.id, 'solution.txt'), gridText(pz.p, r.grid));
    }
    log.push(`${pz.id} ${pz.p.width}x${pz.p.height} ${r.grid ? 'SOLVED(' + r.how + ')' : 'unsolved'} work=${r.work} bp=${r.bp}${cheap ? ' cheap' : ''}`);
  }
  const solved = puzzles.filter((pz) => pz.solved).length;
  // Diagnostics only — never influence the output.
  console.error(`[solver] ${solved}/${puzzles.length} solved, work=${spentWork}, bp=${spentBp}, wall_ms=${Date.now() - t0}`);
  for (const l of log) console.error(`[solver] ${l}`);
}

main();
