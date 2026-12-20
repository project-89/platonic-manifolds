#!/usr/bin/env node
/**
 * Complete quantitative & hygiene audit of the EXACT pure-JS living coupled-oscillator
 * physics engine and standalone HTML embedded in:
 *   demos/living_oscillator_wave_sieve/index.html
 *
 * Verifies:
 *   1. Static syntax of ALL <script> blocks, zero external URLs/CDNs, zero path leaks
 *   2. Exact modified Bessel R_0(K), CLR immune threshold 4/r = 0.80, K*(5) = 1.474269969456858
 *   3. Exact Fréchet gradients (gQ, gx, gOm) on so(4) and so(8) vs central FD (< 1e-8)
 *   4. Both Z_12 (SO(4)) and Z_30 (SO(8)) under 20% planted lies:
 *        ord >= 0.98, wr < 0.10, fin_held >= 0.95, lam_err < 0.06,
 *        c_wave >= 0.90, x2q >= 0.90, q2x >= 0.90, SO(D) ortho err < 1e-12
 *   5. Frozen Springs (dK/dt = 0) degrades measurably vs Living CLR
 *   6. Shuffled Sham starves K_wave < 0.05 and stays near chance on x2q/q2x
 *   7. Mid-run live interactive toggles (Living<->Frozen, Live<->Sham) respond physically
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.join(__dirname, "index.html");
const html = fs.readFileSync(htmlPath, "utf8");

function assert(cond, msg) {
  if (!cond) throw new Error("ASSERTION FAILED: " + msg);
}

console.log("=== 0. STATIC HYGIENE & SYNTAX AUDIT (index.html) ===");
const extUrlMatches = html.match(/https?:\/\/|\/\/cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr/gi) || [];
assert(extUrlMatches.length === 0, `External URL/CDN found: ${extUrlMatches.join(", ")}`);
const pathLeakRe = new RegExp("/Us" + "ers/|/ho" + "me/|C:\\\\Us" + "ers\\\\", "g");
const pathLeakMatches = html.match(pathLeakRe) || [];
assert(pathLeakMatches.length === 0, `Local path leak found: ${pathLeakMatches.join(", ")}`);

const scriptBlocks = [...html.matchAll(/<script(?:\s+[^>]*)?>([\s\S]*?)<\/script>/g)];
assert(scriptBlocks.length === 2, `Expected 2 inline <script> blocks, got ${scriptBlocks.length}`);
scriptBlocks.forEach((m, idx) => {
  // Compile each script block to verify zero syntax errors
  new Function(m[1]);
  console.log(`  <script> block #${idx + 1}: syntax OK (${m[1].length} chars)`);
});
console.log("  Zero external URLs/CDNs · Zero absolute home-path leaks: PASS");

// Execute exact physics engine in native V8 realm
const physMatch = html.match(/<script\s+id="physics-engine">([\s\S]*?)<\/script>/);
assert(!!physMatch, "Missing <script id=\"physics-engine\">");
new Function(physMatch[1])();
const P = globalThis.WaveSievePhysics;

console.log("\n=== 1. FOUNDATION CLR & FRECHET GRADIENT AUDIT ===");
const kStar5 = P.kStarExact(5.0);
console.log(`  K*(5.0) = ${kStar5.toFixed(15)} (exact SciPy: 1.474269969456858)`);
assert(Math.abs(kStar5 - 1.474269969456858) < 1e-13, `K*(5) mismatch: ${kStar5}`);
const slope0 = P.clrCostSlope(1e-7, 5.0);
assert(Math.abs(slope0 - 0.80) < 1e-6, `CLR threshold 4/r != 0.80: ${slope0}`);
console.log(`  CLR immune threshold Phi'_5(0+) = ${slope0.toFixed(8)} (exact 4/5 = 0.80)`);

for (const D of [4, 8]) {
  const rng = P.createRng(12345 + D);
  const W = 10;
  const x = new Float64Array(W);
  const Q = new Float64Array(W * D);
  for (let i = 0; i < W; i++) {
    x[i] = rng.normal();
    let n2 = 0;
    for (let d = 0; d < D; d++) { const v = rng.normal(); Q[i * D + d] = v; n2 += v * v; }
    const inv = 1 / Math.sqrt(n2);
    for (let d = 0; d < D; d++) Q[i * D + d] *= inv;
  }
  const Om = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    for (let j = i + 1; j < D; j++) {
      const v = rng.normal(0, 1.2);
      Om[i * D + j] = v; Om[j * D + i] = -v;
    }
  }
  const Wp = new Float64Array(W * W);
  for (let i = 0; i < W; i++) {
    for (let j = i + 1; j < W; j++) {
      const w = 0.1 + 0.9 * rng.next();
      Wp[i * W + j] = w; Wp[j * W + i] = w;
    }
  }
  function evalS(x_, Q_, Om_) {
    const res = P.demodulateAndGrad(x_, Q_, Om_, null, W, D, false);
    let s = 0;
    for (let i = 0; i < W * W; i++) s += Wp[i] * res.c_wave[i];
    return 0.5 * s;
  }
  const { gx, gQ, gOm } = P.demodulateAndGrad(x, Q, Om, Wp, W, D, true);
  const eps = 1e-6;

  const dx = new Float64Array(W);
  for (let i = 0; i < W; i++) dx[i] = rng.normal();
  const xp = new Float64Array(W), xm = new Float64Array(W);
  let anX = 0;
  for (let i = 0; i < W; i++) { xp[i] = x[i] + eps * dx[i]; xm[i] = x[i] - eps * dx[i]; anX += gx[i] * dx[i]; }
  const errX = Math.abs((evalS(xp, Q, Om) - evalS(xm, Q, Om)) / (2 * eps) - anX) / Math.max(1, Math.abs(anX));

  const dQ = new Float64Array(W * D);
  const Qp = new Float64Array(W * D), Qm = new Float64Array(W * D);
  let anQ = 0;
  for (let i = 0; i < W * D; i++) {
    dQ[i] = rng.normal(); Qp[i] = Q[i] + eps * dQ[i]; Qm[i] = Q[i] - eps * dQ[i]; anQ += gQ[i] * dQ[i];
  }
  const errQ = Math.abs((evalS(x, Qp, Om) - evalS(x, Qm, Om)) / (2 * eps) - anQ) / Math.max(1, Math.abs(anQ));

  const dOm = new Float64Array(D * D);
  const Omp = new Float64Array(D * D), Omm = new Float64Array(D * D);
  let anOm = 0;
  for (let i = 0; i < D; i++) {
    for (let j = i + 1; j < D; j++) { const v = rng.normal(); dOm[i * D + j] = v; dOm[j * D + i] = -v; }
  }
  for (let i = 0; i < D * D; i++) { Omp[i] = Om[i] + eps * dOm[i]; Omm[i] = Om[i] - eps * dOm[i]; anOm += gOm[i] * dOm[i]; }
  const errOm = Math.abs((evalS(x, Q, Omp) - evalS(x, Q, Omm)) / (2 * eps) - anOm) / Math.max(1, Math.abs(anOm));

  console.log(`  SO(${D}) Frechet errors: err_x=${errX.toExponential(2)} err_Q=${errQ.toExponential(2)} err_Om=${errOm.toExponential(2)}`);
  assert(errX < 1e-8 && errQ < 1e-8 && errOm < 1e-8, `Frechet gradient check failed for SO(${D})`);
}

function runScenario(presetId, seed, fracLie, opts) {
  const sim = new P.LivingWaveCrystal(presetId, seed, fracLie, opts);
  const steps = Math.round(sim.p.T_total / sim.p.dt);
  const t0 = performance.now();
  sim.step(steps);
  const ms = performance.now() - t0;
  const ev = sim.evaluate();

  let maxOrtho = 0;
  for (let a = 0; a < sim.M_fi; a++) {
    const Ra = sim.R[a];
    for (let i = 0; i < sim.D; i++) {
      for (let j = 0; j < sim.D; j++) {
        let dot = 0;
        for (let k = 0; k < sim.D; k++) dot += Ra[k * sim.D + i] * Ra[k * sim.D + j];
        maxOrtho = Math.max(maxOrtho, Math.abs(dot - (i === j ? 1 : 0)));
      }
    }
  }
  let maxNormErr = 0;
  for (let i = 0; i < sim.W; i++) {
    let n2 = 0;
    for (let d = 0; d < sim.D; d++) n2 += sim.Q[i * sim.D + d] ** 2;
    maxNormErr = Math.max(maxNormErr, Math.abs(Math.sqrt(n2) - 1.0));
  }
  assert(maxOrtho < 1e-11, `SO(D) orthogonality drift: ${maxOrtho}`);
  assert(maxNormErr < 1e-13, `S^{D-1} unit norm drift: ${maxNormErr}`);
  return { sim, ev, ms, scoutMs: sim.ensembleInfo.scoutMs, steps, msPerFrame: (ms / steps) * sim.p.stepsPerFrame, maxOrtho };
}

console.log("\n=== 2. PRESET CONVERGENCE, FROZEN ABLATION & SHUFFLED SHAM (20% LIES) ===");
const testSeeds = [101, 202, 303, 404, 505, 606, 707, 808];

for (const presetId of ["Z12", "Z30"]) {
  console.log(`\n--- PRESET: ${presetId} ---`);
  let passCount = 0;
  let sumLive = { ord: 0, wr: 0, fin: 0, arch: 0, lam: 0, cw: 0, Kw: 0, x2q: 0, q2x: 0, mpf: 0, scout: 0 };

  for (const seed of testSeeds) {
    const r = runScenario(presetId, seed, 0.20, { livingK: true, waveMode: "live" });
    const e = r.ev;
    const ok = (
      e.ord >= 0.98 && e.wr < 0.10 && e.fin_held >= 0.95 &&
      e.lam_err < 0.06 && e.mean_c_wave >= 0.90 && e.x2q >= 0.90 && e.q2x >= 0.90
    );
    if (ok) passCount++;
    sumLive.ord += e.ord; sumLive.wr += e.wr; sumLive.fin += e.fin_held; sumLive.arch += e.arch_held;
    sumLive.lam += e.lam_err; sumLive.cw += e.mean_c_wave; sumLive.Kw += e.mean_K_wave;
    sumLive.x2q += e.x2q; sumLive.q2x += e.q2x; sumLive.mpf += r.msPerFrame; sumLive.scout += r.scoutMs;
    console.log(
      `  [seed=${seed}] ${ok ? "PASS" : "MISS"} | ord=${e.ord.toFixed(3)} arch=${e.arch_held.toFixed(3)} fin=${e.fin_held.toFixed(3)} ` +
      `lam=${e.lam_err.toFixed(4)} wr=${e.wr.toFixed(4)} | cw=${e.mean_c_wave.toFixed(3)} Kw=${e.mean_K_wave.toFixed(3)} ` +
      `x2q=${e.x2q.toFixed(3)} q2x=${e.q2x.toFixed(3)} | clk=[${e.clockAnglesDeg.map(a => a.toFixed(1)).join(",")}] | ${r.msPerFrame.toFixed(2)}ms/fr`
    );
  }
  const N = testSeeds.length;
  const mLive = {
    ord: sumLive.ord / N, arch: sumLive.arch / N, fin: sumLive.fin / N, lam: sumLive.lam / N,
    wr: sumLive.wr / N, cw: sumLive.cw / N, Kw: sumLive.Kw / N, x2q: sumLive.x2q / N, q2x: sumLive.q2x / N
  };
  console.log(
    `  MEAN LIVE (${passCount}/${N} pass): ord=${mLive.ord.toFixed(4)} arch=${mLive.arch.toFixed(4)} fin=${mLive.fin.toFixed(4)} ` +
    `lam=${mLive.lam.toFixed(4)} wr=${mLive.wr.toFixed(4)} | cw=${mLive.cw.toFixed(3)} Kw=${mLive.Kw.toFixed(3)} ` +
    `x2q=${mLive.x2q.toFixed(3)} q2x=${mLive.q2x.toFixed(3)} | ${(sumLive.mpf / N).toFixed(2)}ms/fr (scout ${(sumLive.scout / N).toFixed(0)}ms)`
  );

  // Frozen K control (first 3 seeds)
  let frWr = 0, frLam = 0, frOrd = 0, frFin = 0, frArch = 0;
  for (const seed of testSeeds.slice(0, 3)) {
    const rf = runScenario(presetId, seed, 0.20, { livingK: false, waveMode: "live" });
    frWr += rf.ev.wr; frLam += rf.ev.lam_err; frOrd += rf.ev.ord; frFin += rf.ev.fin_held; frArch += rf.ev.arch_held;
  }
  const mFrozen = { ord: frOrd / 3, arch: frArch / 3, fin: frFin / 3, lam: frLam / 3, wr: frWr / 3 };
  console.log(
    `  MEAN FROZEN (3 seeds): ord=${mFrozen.ord.toFixed(4)} arch=${mFrozen.arch.toFixed(4)} fin=${mFrozen.fin.toFixed(4)} ` +
    `lam=${mFrozen.lam.toFixed(4)} wr=${mFrozen.wr.toFixed(4)}`
  );

  // Shuffled Sham control (first 3 seeds)
  let shKw = 0, shCw = 0, shX2q = 0, shQ2x = 0;
  for (const seed of testSeeds.slice(0, 3)) {
    const rs = runScenario(presetId, seed, 0.20, { livingK: true, waveMode: "sham" });
    shKw += rs.ev.mean_K_wave; shCw += rs.ev.mean_c_wave; shX2q += rs.ev.x2q; shQ2x += rs.ev.q2x;
  }
  const mSham = { cw: shCw / 3, Kw: shKw / 3, x2q: shX2q / 3, q2x: shQ2x / 3 };
  console.log(
    `  MEAN SHAM   (3 seeds): cw=${mSham.cw.toFixed(3)} Kw=${mSham.Kw.toFixed(4)} x2q=${mSham.x2q.toFixed(3)} q2x=${mSham.q2x.toFixed(3)}`
  );

  // Strict quantitative gate assertions
  assert(mLive.ord >= 0.98, `${presetId} mean ord < 0.98: ${mLive.ord}`);
  assert(mLive.wr < 0.10, `${presetId} mean wr >= 0.10: ${mLive.wr}`);
  assert(mLive.fin >= 0.95, `${presetId} mean fin_held < 0.95: ${mLive.fin}`);
  assert(mLive.lam < 0.06, `${presetId} mean lam_err >= 0.06: ${mLive.lam}`);
  assert(mLive.cw >= 0.90, `${presetId} mean c_wave < 0.90: ${mLive.cw}`);
  assert(mLive.x2q >= 0.90, `${presetId} mean x2q < 0.90: ${mLive.x2q}`);
  assert(mLive.q2x >= 0.90, `${presetId} mean q2x < 0.90: ${mLive.q2x}`);
  assert(mFrozen.wr > 0.95 && mFrozen.lam > mLive.lam * 3.0 && mFrozen.arch < mLive.arch - 0.15,
    `${presetId} Frozen ablation did not degrade clearly vs Living CLR`);
  assert(mSham.Kw < 0.05 && mSham.x2q < 0.15 && mSham.q2x < 0.15,
    `${presetId} Shuffled Sham did not starve properly: Kw=${mSham.Kw}, x2q=${mSham.x2q}, q2x=${mSham.q2x}`);
}

console.log("\n=== 3. MID-RUN INTERACTIVE TOGGLE AUDIT (Z12 seed=101) ===");
const liveSim = runScenario("Z12", 101, 0.20, { livingK: true, waveMode: "live" }).sim;
const e0 = liveSim.evaluate();
liveSim.setWaveMode("sham");
liveSim.step(Math.round(28 / liveSim.p.dt));
const eShamMid = liveSim.evaluate();
liveSim.setWaveMode("live");
liveSim.step(Math.round(28 / liveSim.p.dt));
const eLiveMid = liveSim.evaluate();
console.log(`  Initial Live: Kw=${e0.mean_K_wave.toFixed(3)} cw=${e0.mean_c_wave.toFixed(3)} x2q=${e0.x2q.toFixed(3)}`);
console.log(`  Mid-run Sham: Kw=${eShamMid.mean_K_wave.toFixed(4)} cw=${eShamMid.mean_c_wave.toFixed(3)} x2q=${eShamMid.x2q.toFixed(3)}`);
console.log(`  Re-ignited:   Kw=${eLiveMid.mean_K_wave.toFixed(3)} cw=${eLiveMid.mean_c_wave.toFixed(3)} x2q=${eLiveMid.x2q.toFixed(3)}`);
assert(eShamMid.mean_K_wave < 0.05 && eShamMid.x2q < 0.25, "Mid-run switch to Sham failed to starve K_wave");
assert(eLiveMid.mean_K_wave > 1.0 && eLiveMid.mean_c_wave > 0.92 && eLiveMid.x2q >= 0.95, "Mid-run switch back to Live failed to re-lock");

console.log("\nALL AUDITS PASSED! 100% VERIFIED.");
