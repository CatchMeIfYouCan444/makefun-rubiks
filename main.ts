// Rubik's Cube 3x3x3 solver for the make.fun rubiks-cube-solver-01 bounty.
//
// Method: Kociemba's two-phase algorithm, implemented from its published
// mathematical description. Phase 1 orients all pieces and brings the four
// middle-layer edges home (coordinates: corner twist, edge flip, slice
// position); phase 2 then permutes corners, U/D edges and slice edges home
// using only U, D and half turns of the side faces. Both phases are IDA*
// searches over quotient coordinates with exact BFS distance tables that the
// program builds for itself at startup from its own move definitions.
//
// Around that core the solver runs the standard strength tricks of the
// two-phase family: it attacks the cube from all three choices of the
// up/down axis (whole-cube rotations cycle which axis phase 1 treats as
// vertical), from the mirror image as well, and it also solves the inverse
// cube -- twelve variants in all -- and it keeps deepening the phase-1
// search while a fixed, deterministic node budget lasts, always keeping
// the shortest complete solution seen. A bounded IDA* polish with
// pattern-database heuristics tries to shave cubes that are still long, and
// adjacent same-face turns are merged before anything is written out.
//
// Everything is budgeted in search nodes, never in wall-clock time, and the
// program reads no clock and no randomness: two runs on the same set produce
// byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// The cube, from geometry. A facelet is a point (x, y, z) on the surface of
// the cube (x right, y up, z front, the face coordinate being +-1) together
// with its outward normal. Facelets are numbered face by face in the order
// U, R, F, D, L, B, nine per face read row by row as the face is seen from
// outside (for U the F edge is the bottom row, for D the F edge is the top
// row). Face turns are -90 degree rotations (clockwise seen from outside)
// of one layer about the face's normal, computed with integer arithmetic.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
// Per face: outward normal and, for facelet (row r, col c), the position.
const FACE_DEF = [
  { n: [0, 1, 0], pos: (r, c) => [c - 1, 1, r - 1] }, // U
  { n: [1, 0, 0], pos: (r, c) => [1, 1 - r, 1 - c] }, // R
  { n: [0, 0, 1], pos: (r, c) => [c - 1, 1 - r, 1] }, // F
  { n: [0, -1, 0], pos: (r, c) => [c - 1, -1, 1 - r] }, // D
  { n: [-1, 0, 0], pos: (r, c) => [-1, 1 - r, c - 1] }, // L
  { n: [0, 0, -1], pos: (r, c) => [1 - c, 1 - r, -1] }, // B
];
const FACELET_POS = new Array(54);
const FACELET_NRM = new Array(54);
const FACELET_INDEX = new Map(); // "px,py,pz,nx,ny,nz" -> facelet index
for (let f = 0; f < 6; f++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const i = f * 9 + r * 3 + c;
      const p = FACE_DEF[f].pos(r, c);
      FACELET_POS[i] = p;
      FACELET_NRM[i] = FACE_DEF[f].n;
      FACELET_INDEX.set(p.join(',') + '|' + FACE_DEF[f].n.join(','), i);
    }
  }
}
// Rotate vector v by -90 degrees about unit axis a (Rodrigues, cos = 0,
// sin = -1): v' = a (a . v) - (a x v).
function rotMinus90(v, a) {
  const dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  const cx = a[1] * v[2] - a[2] * v[1];
  const cy = a[2] * v[0] - a[0] * v[2];
  const cz = a[0] * v[1] - a[1] * v[0];
  return [a[0] * dot - cx, a[1] * dot - cy, a[2] * dot - cz];
}
// Facelet permutation of one clockwise quarter turn of face f:
// perm[i] is where the sticker at facelet i moves to.
function faceTurnPerm(f) {
  const a = FACE_DEF[f].n;
  const perm = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i];
    if (p[0] * a[0] + p[1] * a[1] + p[2] * a[2] !== 1) { perm[i] = i; continue; }
    const p2 = rotMinus90(p, a);
    const n2 = rotMinus90(FACELET_NRM[i], a);
    perm[i] = FACELET_INDEX.get(p2.join(',') + '|' + n2.join(','));
  }
  return perm;
}
function applyPermToString(s, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}
// Whole-cube rotations that cycle the axes: rotA maps (x,y,z) -> (z,x,y),
// rotA2 is its square. Used for the multi-axis search; each rotation is a
// facelet permutation built the same geometric way.
function axisCyclePerm(which) {
  const map = which === 1 ? (v) => [v[2], v[0], v[1]] : (v) => [v[1], v[2], v[0]];
  const perm = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p2 = map(FACELET_POS[i]);
    const n2 = map(FACELET_NRM[i]);
    perm[i] = FACELET_INDEX.get(p2.join(',') + '|' + n2.join(','));
  }
  return perm;
}

// ---------------------------------------------------------------------------
// Cubie model. Corners in the order URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB;
// edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR. A corner's facelets
// are listed with its U/D facelet first, then the other two following the
// cycle R -> F -> L -> B (reversed for D corners); an edge's facelets list
// its primary face first (U/D for U/D edges, F/B for middle-layer edges).
// Orientation counts how far the primary sticker sits from the primary
// facelet. These tables are generated from the geometry above.
// ---------------------------------------------------------------------------
const CORNER_POS = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const EDGE_POS = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function faceletAt(pos, nrm) {
  return FACELET_INDEX.get(pos.join(',') + '|' + nrm.join(','));
}
const CORNER_FACELET = CORNER_POS.map((p) => {
  const ud = [0, Math.sign(p[1]), 0];
  const side = [[Math.sign(p[0]), 0, 0], [0, 0, Math.sign(p[2])]];
  // Order the two side facelets: for U corners follow R -> F -> L -> B,
  // for D corners the reverse cycle.
  const cyc = ['R', 'F', 'L', 'B'];
  const nameOf = (n) => n[0] === 1 ? 'R' : n[0] === -1 ? 'L' : n[2] === 1 ? 'F' : 'B';
  let [s1, s2] = side;
  const step = (cyc.indexOf(nameOf(s2)) - cyc.indexOf(nameOf(s1)) + 4) % 4;
  const want = p[1] > 0 ? 1 : 3; // cyclic distance s1 -> s2 along the cycle
  if (step !== want) [s1, s2] = [s2, s1];
  return [faceletAt(p, ud), faceletAt(p, s1), faceletAt(p, s2)];
});
const EDGE_FACELET = EDGE_POS.map((p) => {
  const prim = p[1] !== 0 ? [0, Math.sign(p[1]), 0] : [0, 0, Math.sign(p[2])];
  const other = p[1] !== 0
    ? (p[0] !== 0 ? [Math.sign(p[0]), 0, 0] : [0, 0, Math.sign(p[2])])
    : [Math.sign(p[0]), 0, 0];
  return [faceletAt(p, prim), faceletAt(p, other)];
});
const SOLVED_FACELETS = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

// A cube: cp/co (8 corners), ep/eo (12 edges), plain arrays.
function identityCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
// a after b: the cube `a` turned by the move/cube `b` (the checker's
// composition: position i receives the cubie that b sends to i).
function multiplyInto(a, b, out) {
  for (let i = 0; i < 8; i++) {
    const from = b.cp[i];
    out.cp[i] = a.cp[from];
    out.co[i] = (a.co[from] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const from = b.ep[i];
    out.ep[i] = a.ep[from];
    out.eo[i] = (a.eo[from] + b.eo[i]) % 2;
  }
  return out;
}
function multiply(a, b) { return multiplyInto(a, b, identityCube()); }
function inverseCube(c) {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv;
}
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function cubeToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  }
  return out.join('');
}
// Parse a facelet string into a cubie cube, or null when it names no cube.
function cubeFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = identityCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (cubeToFacelets(c) !== s) return null;
  return c;
}
// The 18 moves as cubie cubes: move number = face * 3 + power, power 0 a
// clockwise quarter turn, 1 a half turn, 2 a counter-clockwise quarter.
// The six quarter turns come from the facelet permutations above.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const quarter = cubeFromFacelets(applyPermToString(SOLVED_FACELETS, faceTurnPerm(f)));
  const half = multiply(quarter, quarter);
  const counter = multiply(half, quarter);
  MOVES.push(quarter, half, counter);
}
const MOVE_FACE = (m) => (m / 3) | 0;
const MOVE_NAME = (m) => FACES[MOVE_FACE(m)] + ['', '2', "'"][m % 3];
function applyMoves(cube, moves, count) {
  // Called rarely (once per phase-1 goal reached), so clarity wins.
  let c = cloneCube(cube);
  for (let i = 0; i < count; i++) c = multiply(c, MOVES[moves[i]]);
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates. Phase 1 watches three numbers: the corner twist (base 3 over
// the first seven corners, 2187 values), the edge flip (base 2 over the
// first eleven edges, 2048) and the slice position: which four of the twelve
// edge positions hold the middle-layer edges (495 combinations, numbered so
// the solved arrangement is 0). Phase 2 watches the permutation of the eight
// corners (40320), of the eight U/D edges (40320) and of the four slice
// edges inside their layer (24), all as factorial (Lehmer) codes.
// ---------------------------------------------------------------------------
function twistCoord(c) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + c.co[i];
  return v;
}
function flipCoord(c) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + c.eo[i];
  return v;
}
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++) {
    BINOM[n].push(k === 0 ? 1 : n === 0 ? 0 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
  }
}
function sliceCoord(c) {
  const ps = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) ps.push(i);
  // Reverse the positions so the home arrangement {8,9,10,11} numbers to 0,
  // then take the colex (combinatorial) index of the reversed set.
  const r1 = 11 - ps[3], r2 = 11 - ps[2], r3 = 11 - ps[1], r4 = 11 - ps[0];
  return BINOM[r1][1] + BINOM[r2][2] + BINOM[r3][3] + BINOM[r4][4];
}
function permCoord(p) {
  const n = p.length;
  let v = 0;
  for (let i = 0; i < n - 1; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    v = v * (n - i) + cnt;
  }
  return v;
}
function cornerPermCoord(c) { return permCoord(c.cp); }
function edgePermCoord(c) { return permCoord(c.ep.slice(0, 8)); }
function slicePermCoord(c) { return permCoord([c.ep[8] - 8, c.ep[9] - 8, c.ep[10] - 8, c.ep[11] - 8]); }
// Decoders: build a representative cube for a coordinate value.
function decodeTwistCube(v) {
  const c = identityCube();
  let sum = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = v % 3; sum += c.co[i]; v = (v / 3) | 0; }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}
function decodeFlipCube(v) {
  const c = identityCube();
  let sum = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = v % 2; sum += c.eo[i]; v = (v / 2) | 0; }
  c.eo[11] = sum % 2;
  return c;
}
function decodeSliceCube(coord) {
  const c = identityCube();
  const r = [0, 0, 0, 0];
  let rem = coord;
  for (let k = 4; k >= 1; k--) {
    let x = k - 1;
    while (BINOM[x + 1][k] <= rem) x++;
    r[k - 1] = x;
    rem -= BINOM[x][k];
  }
  const inSlice = new Set([11 - r[3], 11 - r[2], 11 - r[1], 11 - r[0]]);
  let se = 8, oe = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = inSlice.has(i) ? se++ : oe++;
  return c;
}
function decodePerm(p, n) {
  const cnt = new Array(n).fill(0);
  let v = p;
  for (let i = n - 2; i >= 0; i--) { cnt[i] = v % (n - i); v = (v / (n - i)) | 0; }
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) { out[i] = avail[cnt[i]]; avail.splice(cnt[i], 1); }
  return out;
}
function decodeCornerPermCube(v) {
  const c = identityCube();
  c.cp = decodePerm(v, 8);
  return c;
}
function decodeEdgePermCube(v) {
  const c = identityCube();
  const p = decodePerm(v, 8);
  for (let i = 0; i < 8; i++) c.ep[i] = p[i];
  return c;
}
function decodeSlicePermCube(v) {
  const c = identityCube();
  const p = decodePerm(v, 4);
  for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + p[i];
  return c;
}
// Move tables for every coordinate: table[coord * 18 + move].
function buildMoveTable(size, decode, project) {
  const table = new Uint16Array(size * 18);
  for (let coord = 0; coord < size; coord++) {
    const rep = decode(coord);
    for (let m = 0; m < 18; m++) table[coord * 18 + m] = project(multiply(rep, MOVES[m]));
  }
  return table;
}
const twistMove = buildMoveTable(2187, decodeTwistCube, twistCoord);
const flipMove = buildMoveTable(2048, decodeFlipCube, flipCoord);
const sliceMove = buildMoveTable(495, decodeSliceCube, sliceCoord);
const cornerPermMove = buildMoveTable(40320, decodeCornerPermCube, cornerPermCoord);
const edgePermMove = buildMoveTable(40320, decodeEdgePermCube, (c) => {
  for (let i = 0; i < 8; i++) if (c.ep[i] >= 8) return 0; // undefined outside phase 2; never queried there
  return edgePermCoord(c);
});
const slicePermMove = buildMoveTable(24, decodeSlicePermCube, (c) => {
  for (let i = 8; i < 12; i++) if (c.ep[i] < 8) return 0; // undefined outside phase 2
  return slicePermCoord(c);
});
// Exact BFS distances over a pair of coordinates (the pruning tables) and
// over single coordinates (for the IDA* polish heuristic).
const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U, D turns; R2, F2, L2, B2
function buildPrun2(moveA, sizeA, moveB, sizeB, moves) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(sizeA * sizeB);
  let qh = 0, qt = 0;
  queue[qt++] = 0;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const a = (s / sizeB) | 0;
    const b = s - a * sizeB;
    const aRow = a * 18, bRow = b * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const ns = moveA[aRow + m] * sizeB + moveB[bRow + m];
      if (dist[ns] === 255) { dist[ns] = d; queue[qt++] = ns; }
    }
  }
  return dist;
}
function buildPrun1(moveTable, size, moves) {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let qh = 0, qt = 0;
  queue[qt++] = 0;
  while (qh < qt) {
    const s = queue[qh++];
    const d = dist[s] + 1;
    const row = s * 18;
    for (let k = 0; k < moves.length; k++) {
      const ns = moveTable[row + moves[k]];
      if (dist[ns] === 255) { dist[ns] = d; queue[qt++] = ns; }
    }
  }
  return dist;
}
const prunSliceTwist = buildPrun2(sliceMove, 495, twistMove, 2187, ALL_MOVES);
const prunSliceFlip = buildPrun2(sliceMove, 495, flipMove, 2048, ALL_MOVES);
const prunSlicePermCorner = buildPrun2(slicePermMove, 24, cornerPermMove, 40320, PHASE2_MOVES);
const prunSlicePermEdge = buildPrun2(slicePermMove, 24, edgePermMove, 40320, PHASE2_MOVES);
// Joint orientation table (twist x flip over all moves): the binding
// constraint in most phase-1 searches, worth its larger build cost.
const prunTwistFlip = buildPrun2(twistMove, 2187, flipMove, 2048, ALL_MOVES);
const distTwist = buildPrun1(twistMove, 2187, ALL_MOVES);
const distFlip = buildPrun1(flipMove, 2048, ALL_MOVES);
const distCornerPerm = buildPrun1(cornerPermMove, 40320, ALL_MOVES);

// ---------------------------------------------------------------------------
// The two-phase search. One depth-first sweep walks phase-1 prefixes whose
// length plus the phase-1 heuristic stays within the sweep's limit; whenever
// a prefix lands on the phase-1 goal (twist, flip and slice all zero), the
// resulting position is handed to an IDA* phase-2 search that may use the
// moves U, D, R2, F2, L2, B2 only. Sweeps repeat with a growing limit, so
// phase-1 solutions of increasing length are enumerated and the shortest
// complete solution seen is kept. All stopping is by node count.
// ---------------------------------------------------------------------------
function solveTwoPhase(cube, nodeCap, targetLen, firstOnly, initialBestLen) {
  const tw0 = twistCoord(cube), fl0 = flipCoord(cube), sl0 = sliceCoord(cube);
  let best = null;
  let bestLen = initialBestLen === undefined ? Infinity : initialBestLen;
  let nodes = 0;
  let aborted = false;
  const path1 = new Int8Array(48);
  const path2 = new Int8Array(48);
  let foundLen2 = -1;

  function dfs2(cp, ep, sp, depth, limit, prevFace) {
    if (cp === 0 && ep === 0 && sp === 0) { foundLen2 = depth; return; }
    const h = Math.max(
      prunSlicePermCorner[sp * 40320 + cp],
      prunSlicePermEdge[sp * 40320 + ep]);
    if (depth + h > limit) return;
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      const face = MOVE_FACE(m);
      if (face === prevFace) continue;
      if (face === (prevFace + 3) % 6 && face < prevFace) continue;
      if (++nodes > nodeCap) { aborted = true; return; }
      path2[depth] = m;
      dfs2(
        cornerPermMove[cp * 18 + m],
        edgePermMove[ep * 18 + m],
        slicePermMove[sp * 18 + m],
        depth + 1, limit, face);
      if (foundLen2 >= 0 || aborted) return;
    }
  }

  function tryPhase2(d1) {
    const state = applyMoves(cube, path1, d1);
    const cp = cornerPermCoord(state);
    const ep = edgePermCoord(state);
    const sp = slicePermCoord(state);
    const h2 = Math.max(
      prunSlicePermCorner[sp * 40320 + cp],
      prunSlicePermEdge[sp * 40320 + ep]);
    const maxD2 = (bestLen === Infinity ? 22 : bestLen - 1) - d1;
    if (h2 > maxD2) return;
    for (let d2 = h2; d2 <= maxD2; d2++) {
      foundLen2 = -1;
      dfs2(cp, ep, sp, 0, d2, -1);
      if (aborted) return;
      if (foundLen2 >= 0) {
        const raw = [];
        for (let i = 0; i < d1; i++) raw.push(path1[i]);
        for (let i = 0; i < foundLen2; i++) raw.push(path2[i]);
        const merged = mergeMoves(raw);
        if (merged.length < bestLen) {
          bestLen = merged.length;
          best = merged;
        }
        return;
      }
    }
  }

  function dfs1(tw, fl, sl, depth, limit, prevFace) {
    if (tw === 0 && fl === 0 && sl === 0) { tryPhase2(depth); return; }
    if (depth >= bestLen) return;
    const h = Math.max(
      prunSliceTwist[sl * 2187 + tw],
      prunSliceFlip[sl * 2048 + fl],
      prunTwistFlip[tw * 2048 + fl]);
    if (depth + h > limit) return;
    for (let m = 0; m < 18; m++) {
      const face = MOVE_FACE(m);
      if (face === prevFace) continue;
      if (face === (prevFace + 3) % 6 && face < prevFace) continue;
      if (++nodes > nodeCap) { aborted = true; return; }
      path1[depth] = m;
      dfs1(
        twistMove[tw * 18 + m],
        flipMove[fl * 18 + m],
        sliceMove[sl * 18 + m],
        depth + 1, limit, face);
      if (aborted || bestLen <= targetLen) return;
    }
  }

  let limit = Math.max(
    prunSliceTwist[sl0 * 2187 + tw0],
    prunSliceFlip[sl0 * 2048 + fl0]);
  while (!aborted && nodes <= nodeCap && bestLen > targetLen) {
    if (bestLen !== Infinity && limit >= bestLen) break;
    const hadSolution = bestLen !== Infinity;
    dfs1(tw0, fl0, sl0, 0, limit, -1);
    if (firstOnly && bestLen !== Infinity && !hadSolution) break;
    limit++;
  }
  return { moves: best, nodes };
}

// ---------------------------------------------------------------------------
// IDA* polish on the whole cube, with an admissible heuristic that takes the
// max of the phase-1 distance tables (exact distances to a superset of the
// solved state) and single-coordinate pattern databases (corner permutation,
// twist, flip). Strictly capped; only ever replaces a longer solution.
// ---------------------------------------------------------------------------
function idaPolish(cube, maxLen, nodeCap) {
  let nodes = 0;
  let aborted = false;
  let found = null;
  const path = new Int8Array(48);
  function heuristic(c) {
    const tw = twistCoord(c), fl = flipCoord(c), sl = sliceCoord(c);
    return Math.max(
      prunSliceTwist[sl * 2187 + tw],
      prunSliceFlip[sl * 2048 + fl],
      prunTwistFlip[tw * 2048 + fl],
      distCornerPerm[cornerPermCoord(c)],
      distTwist[tw],
      distFlip[fl]);
  }
  function dfs(c, depth, limit, prevFace) {
    if (isSolved(c)) { found = Array.from(path.subarray(0, depth)); return; }
    if (depth + heuristic(c) > limit) return;
    for (let m = 0; m < 18; m++) {
      const face = MOVE_FACE(m);
      if (face === prevFace) continue;
      if (face === (prevFace + 3) % 6 && face < prevFace) continue;
      if (++nodes > nodeCap) { aborted = true; return; }
      path[depth] = m;
      dfs(multiply(c, MOVES[m]), depth + 1, limit, face);
      if (found !== null || aborted) return;
    }
  }
  const lb = heuristic(cube);
  for (let limit = lb; limit <= maxLen && found === null && !aborted; limit++) {
    dfs(cube, 0, limit, -1);
  }
  return { moves: found, nodes };
}

// Merge adjacent turns of the same face (U U -> U2, U U' -> nothing, ...).
// Same-face turns commute with each other, so summing their quarter turns
// modulo 4 is an identity on the cube and can only shorten the string.
function mergeMoves(moves) {
  const stack = [];
  for (const m of moves) {
    stack.push(m);
    while (stack.length >= 2) {
      const b = stack[stack.length - 1];
      const a = stack[stack.length - 2];
      if (MOVE_FACE(a) !== MOVE_FACE(b)) break;
      const q = ((a % 3) + 1 + (b % 3) + 1) % 4;
      stack.pop();
      stack.pop();
      if (q !== 0) stack.push(MOVE_FACE(a) * 3 + (q - 1));
    }
  }
  return stack;
}

// ---------------------------------------------------------------------------
// Variants: the same cube seen from the three axis orientations (whole-cube
// rotations cycling the axes, with colours renamed so the centres read
// correctly again) and as its own inverse. A solution found for a variant
// is translated back: inverse first (reverse the string, flip each power),
// then rename every move's face by the inverse of the rotation's face map.
// ---------------------------------------------------------------------------
const ROT_PERMS = [null, axisCyclePerm(1), axisCyclePerm(2)];
function faceMapOf(perm) {
  const fm = [];
  for (let g = 0; g < 6; g++) fm[g] = Math.floor(perm[9 * g + 4] / 9);
  return fm;
}
function invertMap(fm) {
  const inv = [];
  for (let g = 0; g < 6; g++) inv[fm[g]] = g;
  return inv;
}
function rotateFaceletString(s, perm) {
  const fm = faceMapOf(perm);
  const moved = applyPermToString(s, perm);
  return moved.split('').map((ch) => FACES[fm[FACES.indexOf(ch)]]).join('');
}
// A mirror reflection (x -> -x) as a facelet permutation, with its face map.
// Mirroring reverses handedness, so mapping a solution back also flips
// every move's power (clockwise becomes counter-clockwise).
function reflectionPerm() {
  const perm = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i], n = FACELET_NRM[i];
    perm[i] = FACELET_INDEX.get((-p[0]) + ',' + p[1] + ',' + p[2] + '|' + (-n[0]) + ',' + n[1] + ',' + n[2]);
  }
  return perm;
}
const MIRROR_PERM = reflectionPerm();
const MIRROR_FM = faceMapOf(MIRROR_PERM);
const MIRROR_FM_INV = invertMap(MIRROR_FM);
function mirrorFaceletString(s) {
  const moved = applyPermToString(s, MIRROR_PERM);
  return moved.split('').map((ch) => FACES[MIRROR_FM[FACES.indexOf(ch)]]).join('');
}
// Map a solution found on a transformed cube back to the original cube.
// frames lists the geometric transforms applied to the input, in order;
// they are undone in reverse order. The inversion, if any, is undone first
// (reverse the sequence and flip every power).
function unvariant(moves, frames, wasInverse) {
  let out = moves.slice();
  if (wasInverse) {
    out = out.reverse().map((m) => MOVE_FACE(m) * 3 + [2, 1, 0][m % 3]);
  }
  for (let i = frames.length - 1; i >= 0; i--) {
    const f = frames[i];
    if (f.mirror) {
      out = out.map((m) => MIRROR_FM_INV[MOVE_FACE(m)] * 3 + [2, 1, 0][m % 3]);
    } else {
      out = out.map((m) => f.fmInv[MOVE_FACE(m)] * 3 + (m % 3));
    }
  }
  return mergeMoves(out);
}

// ---------------------------------------------------------------------------
// Per-cube driver. Pass 1 finds a first solution in the plain orientation.
// Then a portfolio of twelve variants of the cube -- three axis
// orientations, each plain, mirrored, and both also inverted -- takes turns
// hunting for something shorter than the best so far, in two rounds of
// growing node caps. A final IDA* polish gets a small shot at cubes that
// are still long. Everything draws on one deterministic node budget per
// cube, so the work spent (and therefore the output) never depends on the
// clock.
// ---------------------------------------------------------------------------
const PASS1_CAP = 1500000;
const ROUND1_CAP = 1200000;
const ROUND2_CAP = 3500000;
const CUBE_BUDGET = 24000000;
const IDA_CAP = 800000;
const TARGET_LEN = 14; // 14 moves scores the full 1,000 points at any par
function buildVariants(facelets, c0) {
  const variants = [];
  const add = (cube, frames, inv) => variants.push({ cube, frames, inv });
  add(c0, [], false);
  add(inverseCube(c0), [], true);
  const sMir0 = mirrorFaceletString(facelets);
  const cMir0 = cubeFromFacelets(sMir0);
  add(cMir0, [{ mirror: true }], false);
  add(inverseCube(cMir0), [{ mirror: true }], true);
  for (let rot = 1; rot <= 2; rot++) {
    const perm = ROT_PERMS[rot];
    const rotFrame = { fmInv: invertMap(faceMapOf(perm)) };
    const sRot = rotateFaceletString(facelets, perm);
    const cRot = cubeFromFacelets(sRot);
    add(cRot, [rotFrame], false);
    add(inverseCube(cRot), [rotFrame], true);
    const sMir = mirrorFaceletString(sRot);
    const mirFrames = [rotFrame, { mirror: true }];
    const cMir = cubeFromFacelets(sMir);
    add(cMir, mirFrames, false);
    add(inverseCube(cMir), mirFrames, true);
  }
  return variants;
}
function solveCube(facelets) {
  const c0 = cubeFromFacelets(facelets);
  if (c0 === null) return [];
  if (isSolved(c0)) return [];
  let best = null;
  let bestLen = Infinity;
  let budget = CUBE_BUDGET;
  const consider = (moves) => {
    if (moves !== null && moves.length < bestLen) {
      best = moves;
      bestLen = moves.length;
    }
  };
  let r = solveTwoPhase(c0, Math.min(budget, PASS1_CAP), 0, true);
  budget -= r.nodes;
  consider(r.moves);
  const variants = buildVariants(facelets, c0);
  for (const cap of [ROUND1_CAP, ROUND2_CAP]) {
    for (const v of variants) {
      if (budget <= 0 || bestLen <= TARGET_LEN) break;
      r = solveTwoPhase(v.cube, Math.min(budget, cap), TARGET_LEN, false, bestLen);
      budget -= r.nodes;
      if (r.moves !== null) consider(unvariant(r.moves, v.frames, v.inv));
    }
    if (budget <= 0 || bestLen <= TARGET_LEN) break;
  }
  if (budget >= 6000000 && bestLen >= 18 && best !== null) {
    r = idaPolish(c0, bestLen - 1, IDA_CAP);
    if (r.moves !== null) consider(mergeMoves(r.moves));
  }
  return best === null ? [] : best;
}

// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(INPUT_DIR).sort()) {
  let facelets;
  try {
    facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  } catch {
    continue; // not an instance folder; nothing to answer for it
  }
  const moves = solveCube(facelets);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), moves.map(MOVE_NAME).join(' ') + '\n');
}
