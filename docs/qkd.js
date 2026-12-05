// QKD-Stack browser engine.
//
// A dependency-free JavaScript port of the Python package (src/qkd) for the static
// demo. BB84 and E91 only involve 1- and 2-qubit circuits, so measurement outcomes are
// sampled exactly from the Born rule instead of running Qiskit; the classical
// post-processing (sifting, Clopper-Pearson, Cascade, Toeplitz verification and privacy
// amplification, asymptotic and finite-key lengths) is ported line by line.
// tests/test_web_demo.py runs this file in Node and checks it against the Python
// package and closed-form theory. The Python package remains the reference.

// --------------------------------------------------------------------------- //
// Random numbers
// --------------------------------------------------------------------------- //
export function makeRng(seed) {
  if (seed === undefined || seed === null) {
    const buf = new Uint32Array(1);
    globalThis.crypto.getRandomValues(buf);
    seed = buf[0];
  }
  let a = seed >>> 0;
  const random = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    random,
    bit: () => (random() < 0.5 ? 1 : 0),
    permutation(n) {
      const p = new Int32Array(n);
      for (let i = 0; i < n; i++) p[i] = i;
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        const t = p[i]; p[i] = p[j]; p[j] = t;
      }
      return p;
    },
    bits(n) {
      const b = new Uint8Array(n);
      for (let i = 0; i < n; i++) b[i] = random() < 0.5 ? 1 : 0;
      return b;
    },
  };
}

// --------------------------------------------------------------------------- //
// Special functions
// --------------------------------------------------------------------------- //
export function binaryEntropy(p) {
  if (p <= 0 || p >= 1) return 0;
  return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
}

function logGamma(x) {
  // Lanczos approximation (g = 7, n = 9)
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  x -= 1;
  let s = c[0];
  for (let i = 1; i < 9; i++) s += c[i] / (x + i);
  const t = x + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(s);
}

function betaContinuedFraction(x, a, b) {
  const TINY = 1e-300;
  let c = 1, d = 1 - ((a + b) * x) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 500; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d; h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-14) break;
  }
  return h;
}

/** Regularised incomplete beta function I_x(a, b). */
export function betaInc(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const lnFront = logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x);
  if (x < (a + 1) / (a + b + 2)) return (Math.exp(lnFront) * betaContinuedFraction(x, a, b)) / a;
  return 1 - (Math.exp(lnFront) * betaContinuedFraction(1 - x, b, a)) / b;
}

/** One-sided Clopper-Pearson upper bound: beta.ppf(conf, k+1, n-k). */
export function clopperPearsonUpper(k, n, conf) {
  if (n === 0 || k >= n) return 1;
  let lo = 0, hi = 1;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (betaInc(mid, k + 1, n - k) < conf) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

const Z_99 = 2.3263478740408408; // standard normal quantile at 0.99

// --------------------------------------------------------------------------- //
// Security bounds (mirror src/qkd/security.py, amplification.py, finite_key.py)
// --------------------------------------------------------------------------- //
export const TSIRELSON = 2 * Math.SQRT2;
export const BB84_THRESHOLD = 0.110028;

export function diEveHolevo(s) {
  s = Math.min(Math.max(s, 2), TSIRELSON);
  return binaryEntropy((1 + Math.sqrt(Math.max((s / 2) ** 2 - 1, 0))) / 2);
}

export function keyLength(n, eveBitsPerBit, leak, epsSec = 1e-10, epsCor = 1e-15) {
  const l = n * (1 - eveBitsPerBit) - leak - Math.log2(2 / (epsSec ** 2 * epsCor));
  return Math.max(0, Math.floor(l));
}

export function bb84Mu(n, k, epsSec) {
  if (n <= 0 || k <= 0) return Infinity;
  return Math.sqrt(((n + k) / (n * k)) * ((k + 1) / k) * Math.log(2 / epsSec));
}

export function bb84FiniteKeyLength(n, k, qTol, leak, epsSec = 1e-10, epsCor = 1e-15) {
  const q = qTol + bb84Mu(n, k, epsSec);
  if (q >= 0.5) return 0;
  const l = n * (1 - binaryEntropy(q)) - leak - Math.log2(2 / (epsSec ** 2 * epsCor));
  return Math.max(0, Math.floor(l));
}

export function hoeffdingChshLower(s, counts, epsPe) {
  let dev = 0;
  for (const nab of counts) dev += nab > 0 ? Math.sqrt((2 * Math.log(4 / epsPe)) / nab) : Infinity;
  return s - dev;
}

export function diFiniteKeyLength(n, sLow, leak, epsSec = 1e-10, epsCor = 1e-15) {
  if (sLow <= 2) return 0;
  const e = epsSec / 4;
  const aep = 4 * Math.sqrt(n) * Math.log2(2 + Math.SQRT2) * Math.sqrt(Math.log2(2 / e ** 2));
  const hMin = n * (1 - diEveHolevo(sLow)) - aep;
  const l = hMin - leak - 2 * Math.log2(1 / e) - Math.log2(2 / epsCor);
  return Math.max(0, Math.floor(l));
}

// --------------------------------------------------------------------------- //
// Toeplitz hashing
// --------------------------------------------------------------------------- //
function fft(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j];
        const xr = re[i + j + len / 2], xi = im[i + j + len / 2];
        const vr = xr * cr - xi * ci, vi = xr * ci + xi * cr;
        re[i + j] = ur + vr; im[i + j] = ui + vi;
        re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

/** y = T x mod 2 with T[i, j] = seed[i - j + n - 1]; identical to the Python toeplitz_hash. */
export function toeplitzHash(x, nOut, seed) {
  const n = x.length;
  if (seed.length !== n + nOut - 1) throw new Error("seed length must be n + nOut - 1");
  if (nOut === 0) return new Uint8Array(0);
  if (nOut <= 64) { // direct for short tags
    const y = new Uint8Array(nOut);
    for (let i = 0; i < nOut; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) if (x[j]) s ^= seed[i - j + n - 1];
      y[i] = s;
    }
    return y;
  }
  let size = 1;
  while (size < seed.length + n - 1) size <<= 1;
  const ar = new Float64Array(size), ai = new Float64Array(size);
  const br = new Float64Array(size), bi = new Float64Array(size);
  for (let i = 0; i < seed.length; i++) ar[i] = seed[i];
  for (let i = 0; i < n; i++) br[i] = x[i];
  fft(ar, ai, false); fft(br, bi, false);
  for (let i = 0; i < size; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = ar[i] * bi[i] + ai[i] * br[i]; ar[i] = r;
  }
  fft(ar, ai, true);
  const y = new Uint8Array(nOut);
  for (let i = 0; i < nOut; i++) y[i] = Math.round(ar[i + n - 1]) & 1;
  return y;
}

function verify(a, b, epsCor, rng) {
  const t = Math.ceil(Math.log2(1 / epsCor));
  const seed = rng.bits(a.length + t - 1);
  const ha = toeplitzHash(a, t, seed), hb = toeplitzHash(b, t, seed);
  for (let i = 0; i < t; i++) if (ha[i] !== hb[i]) return false;
  return true;
}

// --------------------------------------------------------------------------- //
// Cascade (mirror src/qkd/reconciliation.py)
// --------------------------------------------------------------------------- //
export function cascade(alice, bob, qberEstimate, rng, nPasses = 4) {
  const n = alice.length;
  const b = Uint8Array.from(bob);
  let leaked = 0;
  const parity = (arr, idx, lo, hi) => { let s = 0; for (let i = lo; i < hi; i++) s ^= arr[idx[i]]; return s; };
  const k1 = Math.min(Math.max(Math.ceil(0.73 / Math.max(qberEstimate, 1e-9)), 4), n);
  const perms = [], blockOf = [], errPar = [], sizes = [];

  const binarySearch = (perm, lo, hi) => {
    while (hi - lo > 1) {
      const mid = lo + Math.floor((hi - lo) / 2);
      leaked++;
      if (parity(alice, perm, lo, mid) !== parity(b, perm, lo, mid)) hi = mid; else lo = mid;
    }
    return perm[lo];
  };

  for (let i = 0; i < nPasses; i++) {
    const k = Math.min(k1 * 2 ** i, n);
    let perm;
    if (i === 0) { perm = new Int32Array(n); for (let j = 0; j < n; j++) perm[j] = j; } else perm = rng.permutation(n);
    const nBlocks = Math.ceil(n / k);
    const blk = new Int32Array(n);
    for (let j = 0; j < n; j++) blk[perm[j]] = Math.floor(j / k);
    const ep = new Uint8Array(nBlocks);
    for (let bl = 0; bl < nBlocks; bl++) {
      const lo = bl * k, hi = Math.min(lo + k, n);
      ep[bl] = parity(alice, perm, lo, hi) ^ parity(b, perm, lo, hi);
    }
    leaked += nBlocks;
    perms.push(perm); blockOf.push(blk); errPar.push(ep); sizes.push(k);

    const stack = [];
    for (let bl = 0; bl < nBlocks; bl++) if (ep[bl]) stack.push([i, bl]);
    while (stack.length) {
      const [p, bl] = stack.pop();
      if (!errPar[p][bl]) continue;
      const lo = bl * sizes[p], hi = Math.min(lo + sizes[p], n);
      const pos = binarySearch(perms[p], lo, hi);
      b[pos] ^= 1;
      for (let q = 0; q < perms.length; q++) {
        const jq = blockOf[q][pos];
        errPar[q][jq] ^= 1;
        if (errPar[q][jq]) stack.push([q, jq]);
      }
    }
  }
  return { corrected: b, leaked, blockSizes: sizes };
}

// --------------------------------------------------------------------------- //
// Quantum layer: exact Born-rule sampling
// --------------------------------------------------------------------------- //
/**
 * BB84 rounds. Channel: depolarizing p (state replaced by I/2 with probability p),
 * applied after Eve. attack: {type: "none" | "ir" | "probe", f, theta}.
 */
export function simulateBB84({ n, p = 0, attack = { type: "none" }, pZ = 0.5, rng }) {
  const aBits = new Uint8Array(n), aBases = new Uint8Array(n), bBases = new Uint8Array(n);
  const bRes = new Uint8Array(n), label = new Uint8Array(n), eve = new Uint8Array(n);
  const theta = attack.theta ?? 0;
  const dProbe = (1 - Math.cos(theta / 2)) / 2;       // Bob flip prob when Eve's basis mismatched
  const eProbe = (1 - Math.sin(theta / 2)) / 2;       // Eve's Helstrom error when matched
  for (let i = 0; i < n; i++) {
    const a = rng.bit(), alpha = rng.random() < pZ ? 0 : 1, gamma = rng.random() < pZ ? 0 : 1;
    aBits[i] = a; aBases[i] = alpha; bBases[i] = gamma;
    let sBasis = alpha, sBit = a, flip = 0;
    if (attack.type === "ir" && rng.random() < attack.f) {
      const beta = rng.bit();
      const e = beta === alpha ? a : rng.bit();
      label[i] = beta + 1; eve[i] = e; sBasis = beta; sBit = e;
    } else if (attack.type === "probe") {
      const beta = rng.bit();
      label[i] = beta + 1;
      if (beta === alpha) eve[i] = a ^ (rng.random() < eProbe ? 1 : 0);
      else { eve[i] = rng.bit(); flip = dProbe; }
    }
    if (rng.random() < p) bRes[i] = rng.bit();                          // depolarized
    else if (gamma === sBasis) bRes[i] = sBit ^ (rng.random() < flip ? 1 : 0);
    else bRes[i] = rng.bit();
  }
  return { n, aBits, aBases, bBases, bRes, label, eve, attack };
}

export const ALICE_ANGLES = [0, Math.PI / 2];
export const BOB_ANGLES = [0, Math.PI / 4, -Math.PI / 4];
export const CHSH_TERMS = [[0, 1, 1], [0, 2, 1], [1, 1, 1], [1, 2, -1]];

/**
 * E91 rounds on |Phi+> with independent depolarizing p per qubit (visibility (1-p)^2):
 * uniform marginals and E(a, b) = v cos(t_a - t_b). A fraction `compromised` of rounds
 * come from Eve's pre-programmed devices (both output a shared bit).
 */
export function simulateE91({ n, p = 0, compromised = 0, pKey = null, rng }) {
  const v = (1 - p) ** 2;
  const aSet = new Uint8Array(n), bSet = new Uint8Array(n), aOut = new Uint8Array(n), bOut = new Uint8Array(n);
  const fake = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const as = rng.bit();
    let bs;
    if (pKey === null) bs = Math.floor(rng.random() * 3);
    else { const u = rng.random(); bs = u < pKey ? 0 : u < pKey + (1 - pKey) / 2 ? 1 : 2; }
    aSet[i] = as; bSet[i] = bs;
    if (rng.random() < compromised) {
      const lam = rng.bit(); aOut[i] = lam; bOut[i] = lam; fake[i] = 1;
    } else {
      const same = rng.random() < (1 + v * Math.cos(ALICE_ANGLES[as] - BOB_ANGLES[bs])) / 2;
      const a = rng.bit(); aOut[i] = a; bOut[i] = same ? a : 1 - a;
    }
  }
  return { n, aSet, bSet, aOut, bOut, fake };
}

// --------------------------------------------------------------------------- //
// Analysis helpers
// --------------------------------------------------------------------------- //
function select(arr, idx) { const o = new Uint8Array(idx.length); for (let i = 0; i < idx.length; i++) o[i] = arr[idx[i]]; return o; }

function mutualInformation(x, y) {
  const n = x.length;
  if (!n) return 0;
  const j = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) j[x[i] * 2 + y[i]]++;
  let mi = 0;
  const px = [(j[0] + j[1]) / n, (j[2] + j[3]) / n], py = [(j[0] + j[2]) / n, (j[1] + j[3]) / n];
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
    const pab = j[a * 2 + b] / n;
    if (pab > 0) mi += pab * Math.log2(pab / (px[a] * py[b]));
  }
  return mi;
}

/** Eve's information per sifted bit, conditioned on the public basis information. */
export function eveInformation(r, siftIdx) {
  if (r.attack.type === "none") return 0;
  const groups = [[], []]; // matched, mismatched
  for (const i of siftIdx) {
    if (!r.label[i]) continue;
    groups[r.label[i] - 1 === r.aBases[i] ? 0 : 1].push(i);
  }
  let total = 0;
  for (const g of groups) {
    if (!g.length) continue;
    total += (g.length / siftIdx.length) * mutualInformation(select(r.aBits, g), select(r.eve, g));
  }
  return total;
}

function finish({ alice, bob, nErr, nSample, lengthFn, rng, epsCor }) {
  const n = alice.length;
  const qEst = nSample ? nErr / nSample : 0;
  if (lengthFn(Math.ceil(n * binaryEntropy(qEst))) === 0)
    return { abort: "no key possible even with ideal error correction", final: 0 };
  const casc = cascade(alice, bob, (nErr + 1) / (nSample + 2), rng);
  if (!verify(alice, casc.corrected, epsCor, rng))
    return { abort: "verification failed: residual errors after Cascade", final: 0, leak: casc.leaked };
  const l = lengthFn(casc.leaked);
  if (l === 0) return { abort: "key length non-positive after error-correction leakage", final: 0, leak: casc.leaked };
  const seed = rng.bits(n + l - 1);
  const ka = toeplitzHash(alice, l, seed), kb = toeplitzHash(casc.corrected, l, seed);
  let match = true;
  for (let i = 0; i < l; i++) if (ka[i] !== kb[i]) { match = false; break; }
  return { abort: null, final: l, leak: casc.leaked, keyAlice: ka, keyBob: kb, keysMatch: match };
}

// --------------------------------------------------------------------------- //
// Sessions
// --------------------------------------------------------------------------- //
export function runBB84({ n, p, attack, finite = true, rng, epsSec = 1e-10, epsCor = 1e-15 }) {
  const r = simulateBB84({ n, p, attack, pZ: finite ? 0.8 : 0.5, rng });
  const sift = [];
  for (let i = 0; i < n; i++) if (r.aBases[i] === r.bBases[i]) sift.push(i);
  const eveInfo = eveInformation(r, sift);
  let keyIdx, testIdx;
  if (finite) { // Z-basis key, X-basis test (Tomamichel et al. 2012)
    keyIdx = sift.filter(i => r.aBases[i] === 0); testIdx = sift.filter(i => r.aBases[i] === 1);
  } else {      // random 10% sample of the sifted key
    const perm = rng.permutation(sift.length), m = Math.max(1, Math.round(0.1 * sift.length));
    testIdx = Array.from(perm.slice(0, m), j => sift[j]); keyIdx = Array.from(perm.slice(m), j => sift[j]);
  }
  let nErr = 0;
  for (const i of testIdx) nErr += r.aBits[i] !== r.bRes[i] ? 1 : 0;
  const k = testIdx.length, nKey = keyIdx.length, qber = k ? nErr / k : 0;
  let lengthFn, bound;
  if (finite) {
    bound = Math.min(0.5, qber + bb84Mu(nKey, k, epsSec));
    lengthFn = leak => bb84FiniteKeyLength(nKey, k, qber, leak, epsSec, epsCor);
  } else {
    bound = clopperPearsonUpper(nErr, k, 0.99);
    const eve = binaryEntropy(bound);
    lengthFn = leak => keyLength(nKey, eve, leak, epsSec, epsCor);
  }
  const out = finish({ alice: select(r.aBits, keyIdx), bob: select(r.bRes, keyIdx), nErr, nSample: k, lengthFn, rng, epsCor });
  return { ...out, n, sifted: sift.length, keyBits: nKey, nTest: k, nErr, qber, errorBound: bound, eveInfo };
}

export function estimateChsh(r) {
  let s = 0, v = 0;
  const corr = [], counts = [];
  for (const [a, b, sign] of CHSH_TERMS) {
    let same = 0, tot = 0;
    for (let i = 0; i < r.n; i++) if (r.aSet[i] === a && r.bSet[i] === b) { tot++; if (r.aOut[i] === r.bOut[i]) same++; }
    const e = tot ? (2 * same - tot) / tot : NaN;
    corr.push(e); counts.push(tot);
    s += sign * e; v += tot ? (1 - e * e) / tot : Infinity;
  }
  return { s, sigma: Math.sqrt(v), corr, counts };
}

export function runE91({ n, p, compromised, finite = false, rng, epsSec = 1e-10, epsCor = 1e-15 }) {
  const r = simulateE91({ n, p, compromised, rng });
  const c = estimateChsh(r);
  const keyIdxAll = [];
  for (let i = 0; i < n; i++) if (r.aSet[i] === 0 && r.bSet[i] === 0) keyIdxAll.push(i);
  const perm = rng.permutation(keyIdxAll.length);
  const m = Math.max(1, Math.round((finite ? 0.02 : 0.1) * keyIdxAll.length));
  const testIdx = Array.from(perm.slice(0, m), j => keyIdxAll[j]);
  const keyIdx = Array.from(perm.slice(m), j => keyIdxAll[j]);
  let nErr = 0;
  for (const i of testIdx) nErr += r.aOut[i] !== r.bOut[i] ? 1 : 0;
  const qber = nErr / m, nKey = keyIdx.length;
  const sLow = finite ? hoeffdingChshLower(c.s, c.counts, epsSec / 4) : c.s - Z_99 * c.sigma;
  const chi = diEveHolevo(sLow);
  const base = { n, keyRounds: keyIdxAll.length, qber, chsh: c, sLow, chi };
  if (!(sLow > 2)) return { ...base, abort: `no certified Bell violation (S_low = ${sLow.toFixed(4)} ≤ 2)`, final: 0 };
  const lengthFn = finite ? leak => diFiniteKeyLength(nKey, sLow, leak, epsSec, epsCor)
                          : leak => keyLength(nKey, chi, leak, epsSec, epsCor);
  const out = finish({ alice: select(r.aOut, keyIdx), bob: select(r.bOut, keyIdx), nErr, nSample: m, lengthFn, rng, epsCor });
  return { ...base, ...out };
}
