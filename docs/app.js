import * as Q from "./qkd.js";

const $ = (id) => document.getElementById(id);
const fmt = (x) => x.toLocaleString("en-US");
const pct = (x) => (100 * x).toFixed(2) + "%";
const BB_SIZES = [5000, 10000, 20000, 50000, 100000];
const E_SIZES = [20000, 50000, 100000, 200000];

// ---------------------------------------------------------------- tabs
for (const t of document.querySelectorAll(".tab")) {
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${t.dataset.tab}`));
  });
}

// ---------------------------------------------------------------- small SVG charts
function hbars(el, rows) {
  const w = 640, rowH = 30, labelW = 170, h = rows.length * rowH + 6;
  const max = Math.max(...rows.map((r) => r.value), 1);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img">`;
  rows.forEach((r, i) => {
    const y = i * rowH + 4, bw = Math.max(1, ((w - labelW - 80) * r.value) / max);
    s += `<text x="${labelW - 8}" y="${y + 17}" text-anchor="end">${r.label}</text>`;
    s += `<rect x="${labelW}" y="${y + 3}" width="${bw}" height="${rowH - 10}" rx="3" fill="${r.color}"/>`;
    s += `<text x="${labelW + bw + 6}" y="${y + 17}">${fmt(r.value)}</text>`;
  });
  el.innerHTML = s + "</svg>";
}

function corrBars(el, ideal, meas, labels) {
  const w = 640, h = 220, mid = h / 2, scale = (h / 2 - 22), gw = (w - 60) / labels.length;
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img">`;
  s += `<line x1="40" x2="${w}" y1="${mid}" y2="${mid}" stroke="#888" stroke-width="1"/>`;
  for (const v of [1, 0.5, -0.5, -1]) {
    s += `<text x="34" y="${mid - v * scale + 4}" text-anchor="end" fill="#5c6577">${v}</text>`;
    s += `<line x1="40" x2="${w}" y1="${mid - v * scale}" y2="${mid - v * scale}" stroke="#eee"/>`;
  }
  labels.forEach((lab, i) => {
    const x0 = 50 + i * gw;
    for (const [j, v, c] of [[0, ideal[i], "var(--grey)"], [1, meas[i], "var(--accent)"]]) {
      const bh = Math.abs(v) * scale, y = v >= 0 ? mid - bh : mid;
      s += `<rect x="${x0 + 18 + j * (gw / 2 - 14)}" y="${y}" width="${gw / 2 - 22}" height="${bh}" rx="2" fill="${c}"/>`;
    }
    s += `<text x="${x0 + gw / 2 - 2}" y="${h - 4}" text-anchor="middle">${lab}  (${meas[i].toFixed(3)})</text>`;
  });
  s += `<rect x="${w - 190}" y="6" width="10" height="10" fill="var(--grey)"/><text x="${w - 175}" y="15">ideal |Φ⁺⟩</text>`;
  s += `<rect x="${w - 100}" y="6" width="10" height="10" fill="var(--accent)"/><text x="${w - 85}" y="15">measured</text>`;
  el.innerHTML = s + "</svg>";
}

function status(el, res, okText) {
  el.className = "status " + (res.abort ? "bad" : "good");
  el.textContent = res.abort ? `ABORT: ${res.abort}. No key is produced.` : okText;
}

const bits = (a, n = 64) => Array.from(a.slice(0, n)).join("") + (a.length > n ? "…" : "");

// ---------------------------------------------------------------- BB84
function bb84() {
  const n = BB_SIZES[+$("bb-n").value], p = +$("bb-p").value;
  const kind = document.querySelector('input[name="bb-att"]:checked').value;
  $("bb-f-wrap").hidden = kind !== "ir";
  $("bb-th-wrap").hidden = kind !== "probe";
  const attack = kind === "ir" ? { type: "ir", f: +$("bb-f").value }
    : kind === "probe" ? { type: "probe", theta: +$("bb-th").value } : { type: "none" };
  $("bb-n-out").textContent = fmt(n);
  $("bb-p-out").textContent = p.toFixed(2);
  $("bb-f-out").textContent = (+$("bb-f").value).toFixed(2);
  $("bb-th-out").textContent = (+$("bb-th").value).toFixed(2);

  const r = Q.runBB84({ n, p, attack, finite: $("bb-finite").checked, rng: Q.makeRng() });
  $("bb-q").textContent = pct(r.qber);
  $("bb-sift").textContent = fmt(r.sifted);
  $("bb-eve").textContent = kind === "none" ? "–" : r.eveInfo.toFixed(3) + " b/bit";
  $("bb-final").textContent = fmt(r.final) + " bits";
  status($("bb-status"), r, `Secure key established: Alice's and Bob's ${fmt(r.final)}-bit keys are identical (${r.keysMatch}).`
    + (kind !== "none" ? " Privacy amplification removed Eve's information." : ""));
  $("bb-keys").textContent = r.abort ? "" : `Alice: ${bits(r.keyAlice)}\nBob:   ${bits(r.keyBob)}`;
  const rows = [
    { label: "raw rounds", value: n, color: "var(--grey)" },
    { label: "sifted", value: r.sifted, color: "var(--grey)" },
    { label: "test bits disclosed", value: r.nTest, color: "var(--grey)" },
    { label: "key bits before EC", value: r.keyBits, color: "var(--grey)" },
  ];
  if (r.leak !== undefined) rows.push({ label: "leaked in Cascade", value: r.leak, color: "#e8a33d" });
  rows.push({ label: "final secret key", value: r.final, color: r.final > 0 ? "var(--good)" : "var(--bad)" });
  hbars($("bb-funnel"), rows);
}

// ---------------------------------------------------------------- E91
function e91() {
  const n = E_SIZES[+$("e-n").value], p = +$("e-p").value, c = +$("e-c").value;
  $("e-n-out").textContent = fmt(n);
  $("e-p-out").textContent = p.toFixed(3);
  $("e-c-out").textContent = c.toFixed(2);
  const r = Q.runE91({ n, p, compromised: c, finite: $("e-finite").checked, rng: Q.makeRng() });
  const ch = r.chsh;
  $("e-s").textContent = `${ch.s.toFixed(3)} ± ${ch.sigma.toFixed(3)}`;
  $("e-sig").textContent = ch.sigma > 0 ? `${((ch.s - 2) / ch.sigma).toFixed(0)}σ` : (ch.s > 2 ? "∞" : "0σ");
  $("e-q").textContent = pct(r.qber);
  $("e-final").textContent = fmt(r.final) + " bits";
  status($("e-status"), r, `Device-independent key established (${fmt(r.final)} bits, identical: ${r.keysMatch}). `
    + `Eve's knowledge bounded by χ(S) = ${r.chi.toFixed(3)} bits per key bit.`);
  const ideal = Q.CHSH_TERMS.map(([a, b]) => Math.cos(Q.ALICE_ANGLES[a] - Q.BOB_ANGLES[b]));
  corrBars($("e-corr"), ideal, ch.corr, Q.CHSH_TERMS.map(([a, b]) => `A${a}B${b}`));
}

// ---------------------------------------------------------------- hardware
async function hardware() {
  try {
    const s = await (await fetch("assets/summary.json")).json();
    const m = [
      ["BB84 QBER", pct(s.bb84.qber_all_sifted), "100,000 rounds"],
      ["BB84 finite-key secret key", fmt(s.bb84.finite_key_session.final_bits) + " bits", "ε = 10⁻¹⁰, general attacks"],
      ["CHSH value S", `${s.e91.S.toFixed(3)} ± ${s.e91.S_sigma.toFixed(3)}`, `${s.e91.violation_sigmas.toFixed(0)}σ above classical`],
      ["Intercept-resend QBER", pct(s.bb84_intercept_resend.qber), `theory ${pct(s.bb84_intercept_resend.qber_predicted_from_baseline)}`],
    ];
    $("hw-metrics").innerHTML = m.map(([k, v, sub]) =>
      `<div class="metric"><span>${k}</span><strong>${v}</strong><small>${sub}</small></div>`).join("");
  } catch {
    $("hw-metrics").innerHTML = "";
  }
}

// ---------------------------------------------------------------- wiring
let timer;
const debounce = (fn) => () => { clearTimeout(timer); timer = setTimeout(fn, 120); };
for (const id of ["bb-n", "bb-p", "bb-f", "bb-th"]) $(id).addEventListener("input", debounce(bb84));
for (const el of document.querySelectorAll('input[name="bb-att"]')) el.addEventListener("change", bb84);
$("bb-finite").addEventListener("change", bb84);
$("bb-run").addEventListener("click", bb84);
for (const id of ["e-n", "e-p", "e-c"]) $(id).addEventListener("input", debounce(e91));
$("e-finite").addEventListener("change", e91);
$("e-run").addEventListener("click", e91);

bb84();
e91();
hardware();
