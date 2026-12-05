// Emits JSON for tests/test_web_demo.py: deterministic outputs of the browser engine.
import * as Q from "../../docs/qkd.js";

const rng = Q.makeRng(12345);
const out = {};

out.clopper = [[0, 100], [3, 100], [17, 1000], [250, 2000]].map(([k, n]) => ({ k, n, u: Q.clopperPearsonUpper(k, n, 0.99) }));

out.toeplitz = [[300, 20], [500, 200], [2000, 1500]].map(([n, l]) => {
  const x = rng.bits(n), seed = rng.bits(n + l - 1);
  return { x: Array.from(x), seed: Array.from(seed), l, y: Array.from(Q.toeplitzHash(x, l, seed)) };
});

out.lengths = {
  key_length: Q.keyLength(10000, 0.2, 1500),
  bb84_finite: Q.bb84FiniteKeyLength(64000, 4000, 0.01, 6000),
  di_finite: Q.diFiniteKeyLength(500000, 2.7, 40000),
  hoeffding: Q.hoeffdingChshLower(2.75, [20000, 21000, 19000, 20500], 2.5e-11),
  chi: [2.0, 2.4, 2.6, 2.8, Q.TSIRELSON].map(Q.diEveHolevo),
};

const casc = [];
for (const q of [0.01, 0.05, 0.1]) {
  const n = 10000, a = rng.bits(n), b = Uint8Array.from(a, v => v ^ (rng.random() < q ? 1 : 0));
  let errs = 0; for (let i = 0; i < n; i++) errs += a[i] !== b[i];
  const res = Q.cascade(a, b, errs / n, rng);
  let resid = 0; for (let i = 0; i < n; i++) resid += res.corrected[i] !== a[i];
  casc.push({ q: errs / n, n, leaked: res.leaked, residual: resid });
}
out.cascade = casc;

const N = 200000;
const qOf = (r) => { let e = 0, s = 0; for (let i = 0; i < r.n; i++) if (r.aBases[i] === r.bBases[i]) { s++; e += r.aBits[i] !== r.bRes[i]; } return [e / s, s]; };
const sim = {};
for (const p of [0, 0.1]) sim[`depol_${p}`] = qOf(Q.simulateBB84({ n: N, p, rng }));
for (const f of [0.5, 1.0]) {
  const r = Q.simulateBB84({ n: N, attack: { type: "ir", f }, rng });
  const sift = []; for (let i = 0; i < N; i++) if (r.aBases[i] === r.bBases[i]) sift.push(i);
  sim[`ir_${f}`] = [...qOf(r), Q.eveInformation(r, sift)];
}
for (const th of [Math.PI / 2, Math.PI]) {
  const r = Q.simulateBB84({ n: N, attack: { type: "probe", theta: th }, rng });
  const sift = []; for (let i = 0; i < N; i++) if (r.aBases[i] === r.bBases[i]) sift.push(i);
  sim[`probe_${th.toFixed(4)}`] = [...qOf(r), Q.eveInformation(r, sift), th];
}
for (const [p, c] of [[0, 0], [0.04, 0], [0, 0.4], [0, 1]]) {
  const r = Q.simulateE91({ n: N, p, compromised: c, rng });
  const ch = Q.estimateChsh(r);
  sim[`e91_${p}_${c}`] = [ch.s, ch.sigma, p, c];
}
out.sim = sim;

const sessions = {};
sessions.bb84_finite_p006 = Q.runBB84({ n: 100000, p: 0.06, attack: { type: "none" }, finite: true, rng });
sessions.bb84_asym_p006 = Q.runBB84({ n: 100000, p: 0.06, attack: { type: "none" }, finite: false, rng });
sessions.bb84_ir05 = Q.runBB84({ n: 40000, p: 0, attack: { type: "ir", f: 0.5 }, finite: false, rng });
sessions.e91_p002 = Q.runE91({ n: 200000, p: 0.02, compromised: 0, rng });
sessions.e91_comp1 = Q.runE91({ n: 100000, p: 0, compromised: 1, rng });
out.sessions = Object.fromEntries(Object.entries(sessions).map(([k, v]) => [k, {
  final: v.final, keysMatch: v.keysMatch ?? null, abort: v.abort, qber: v.qber, n: v.n,
  s: v.chsh ? v.chsh.s : null,
}]));

console.log(JSON.stringify(out));
