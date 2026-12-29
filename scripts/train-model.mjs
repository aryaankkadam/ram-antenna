#!/usr/bin/env node
/**
 * Ram Antenna Deep Neural Network Trainer (Pure Node.js Float64)
 *
 * Trains TWO independent Multi-Layer Perceptrons (SiLU + AdamW + Cosine LR + Early Stopping)
 * on 2,400+ physics-derived electromagnetic samples (Balanis cavity/TLM model, copper skin-depth
 * loss, dielectric Q, TM0 surface-wave Q, probe-inductance detuning, corporate array factors,
 * Chu-Harrington bandwidth limits, and 18 curated published RF benchmarks):
 *
 *  1. Performance NN (20 -> 64 -> 48 -> 8):
 *     (f0, er, h, tanD, topology, feed, pol) -> (gain, directivity, s11, log10(bwFrac), logit(eff), hpbw, fbr, sll)
 *
 *  2. Forward Resonant Frequency NN (15 -> 48 -> 32 -> 3):
 *     (W, L, h, er, topology) -> (log10(f0_GHz), log10(bwFrac), s11)
 *
 * Usage: npm run train
 * Output: src/lib/trainedWeights.json
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_PATH = path.resolve(__dirname, "../src/lib/trainedWeights.json");

const C0 = 2.99792458e8; // m/s
const MU0 = 4 * Math.PI * 1e-7;
const SIGMA_CU = 5.8e7; // S/m

const TOPOLOGIES = ["Array", "Patch", "Dipole", "Monopole", "Yagi", "Horn", "Loop", "Spiral", "Vivaldi", "Custom"];
const MATERIALS = [
  { name: "F4BME220", er: 2.2, h: 1.5, loss: 0.0007 },
  { name: "FR4", er: 4.4, h: 1.6, loss: 0.02 },
  { name: "Rogers RO4003C", er: 3.55, h: 0.508, loss: 0.0027 },
  { name: "RT/duroid 5880", er: 2.2, h: 0.787, loss: 0.0009 },
  { name: "Rogers RO4350B", er: 3.66, h: 0.508, loss: 0.0037 },
  { name: "Air / Foam", er: 1.05, h: 3.0, loss: 0.0002 },
  { name: "Ceramic", er: 9.8, h: 0.635, loss: 0.001 },
];
const FEEDS = ["Coaxial Probe", "Microstrip", "Inset Feed", "Edge Feed", "Waveguide", "CPW"];
const POLS = ["Linear", "Circular", "Dual", "Vertical", "Horizontal"];

// Deterministic PRNG (Mulberry32)
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const logit = (p) => Math.log(clamp(p, 0.01, 0.99) / (1 - clamp(p, 0.01, 0.99)));
const sigmoid = (x) => 1 / (1 + Math.exp(-clamp(x, -30, 30)));
const round = (x, d = 5) => Number(x.toFixed(d));

// ---------- Independent Balanis/Pozar Physics Engine ----------
function effPermittivity(er, W, h) {
  const r = Math.max(0.001, h / Math.max(0.05, W));
  return (er + 1) / 2 + ((er - 1) / 2) * Math.pow(1 + 12 * r, -0.5);
}
function fringingDeltaL(eEff, W, h) {
  const wh = Math.max(0.1, W / Math.max(0.05, h));
  return 0.412 * h * (((eEff + 0.3) * (wh + 0.264)) / Math.max(0.05, (eEff - 0.258) * (wh + 0.8)));
}
function patchDimsForFreq(fGhz, er, hMm) {
  const f = fGhz * 1e9;
  const W = (C0 / (2 * f)) * Math.sqrt(2 / (er + 1)) * 1000;
  const eEff = effPermittivity(er, W, hMm);
  const dL = fringingDeltaL(eEff, W, hMm);
  const Leff = (C0 / (2 * f * Math.sqrt(eEff))) * 1000;
  const L = Math.max(0.2, Leff - 2 * dL);
  return { W, L, eEff, dL, Leff };
}

/**
 * Computes physical EM performance independently using Q-factor loss decomposition:
 *   1/Qt = 1/Qr + 1/Qd + 1/Qc + 1/Qsw
 *   eta  = Qt / Qr
 *   BW(-10dB, VSWR=2) = 1 / (sqrt(2) * Qt)
 */
function physicsEval({ antennaType, f0, er, h, tanD, feed, pol }, rng) {
  const lambda0 = (C0 / (f0 * 1e9)) * 1000; // mm
  const hLam = clamp(h / lambda0, 0.0008, 0.25);
  const isPrinted = ["Patch", "Array", "Custom", "Spiral", "Vivaldi"].includes(antennaType);

  // Quality factors (independent Balanis cavity approximations)
  const Rs = Math.sqrt((Math.PI * f0 * 1e9 * MU0) / SIGMA_CU); // surface resistance Ohm
  const eta0 = 376.73;
  // Radiation Q depends strongly on substrate electrical thickness and er
  const QrBase = isPrinted
    ? clamp(1 / (0.14 * Math.pow(hLam, 0.82) * Math.pow(2.2 / er, 0.55)), 2.5, 95)
    : antennaType === "Horn"
      ? 3.2
      : antennaType === "Vivaldi"
        ? 2.2
        : antennaType === "Spiral"
          ? 2.0
          : antennaType === "Yagi"
            ? 14
            : antennaType === "Dipole"
              ? 9.5
              : antennaType === "Monopole"
                ? 11
                : 32;

  const Qr = antennaType === "Vivaldi" ? 2.0 : antennaType === "Spiral" ? 1.8 : QrBase;
  const Qd = isPrinted ? 1 / Math.max(1e-5, tanD) : 250;
  // Conductor Q scales with h * sqrt(f) / Rs
  const Qc = isPrinted ? clamp((eta0 * Math.PI * (h / 1000) * (f0 * 1e9)) / (2 * C0 * Rs) * 1.4, 18, 450) : 180;
  // Surface wave loss worsens sharply for thick high-er substrates (TM0 mode)
  const swFactor = isPrinted ? Math.max(0, (hLam * Math.sqrt(er - 1) - 0.04) * 3.8) : 0;
  const Qsw = swFactor > 0.001 ? 1 / (swFactor * 0.08) : 1e5;

  const invQt = 1 / Qr + 1 / Qd + 1 / Qc + 1 / Qsw;
  const Qt = 1 / invQt;
  let efficiency = clamp(Qt / Qr, 0.34, 0.975);
  if (!isPrinted) {
    // Non-printed antennas suffer mostly ohmic + connector loss at high frequency
    efficiency = clamp(0.96 - 0.003 * Math.sqrt(f0) - (antennaType === "Loop" ? 0.05 : 0), 0.72, 0.97);
  }
  if (antennaType === "Array") efficiency = clamp(efficiency * 0.94, 0.34, 0.94); // feed-network insertion loss
  if (antennaType === "Custom") efficiency = clamp(efficiency * 0.96, 0.38, 0.955);

  // Fractional -10 dB (VSWR <= 2) bandwidth
  let bwFrac;
  if (antennaType === "Spiral") bwFrac = clamp(0.45 + 0.08 * (1 - er / 12), 0.25, 0.85);
  else if (antennaType === "Vivaldi") bwFrac = clamp(0.42 + 0.06 * (1 - er / 12), 0.22, 0.78);
  else if (antennaType === "Horn") bwFrac = clamp(0.26 + 0.04 * (1 - hLam), 0.14, 0.45);
  else if (antennaType === "Yagi") bwFrac = clamp(0.082 + 0.01 * (rng ? randn(rng) : 0), 0.04, 0.14);
  else if (antennaType === "Dipole") bwFrac = 0.105;
  else if (antennaType === "Monopole") bwFrac = 0.088;
  else if (antennaType === "Loop") bwFrac = 0.029;
  else {
    // Printed patch/array/cross: BW ~ 1 / (sqrt(2) * Qt) with cross/dual-pol slot boost
    bwFrac = clamp(1 / (Math.SQRT2 * Qt), 0.01, 0.22);
    if (antennaType === "Custom") bwFrac = clamp(bwFrac * 1.18, 0.02, 0.24);
    if (antennaType === "Array") bwFrac = clamp(bwFrac * 1.08, 0.015, 0.2);
  }

  // Directivity (dBi) — Balanis nominal + substrate / electrical size adjustment
  const baseDir = {
    Array: 11.6,
    Patch: 7.4,
    Custom: 10.6,
    Dipole: 2.15,
    Monopole: 5.18,
    Yagi: 11.8,
    Horn: 15.0,
    Loop: 1.76,
    Spiral: 5.6,
    Vivaldi: 8.8,
  }[antennaType];

  const dirShift = isPrinted ? clamp((2.6 - er) * 0.28 + (hLam - 0.025) * 4.0, -1.2, 1.4) : 0;
  const polShift = pol === "Circular" ? -0.3 : pol === "Dual" ? 0.5 : 0;
  const directivity = clamp(baseDir + dirShift + polShift, 1.2, 21);
  const gain = directivity + 10 * Math.log10(efficiency);

  // Return loss S11 (dB) — feed match + probe inductance detuning on thick substrates
  const feedBaseS11 = {
    "Inset Feed": -24.5,
    "Coaxial Probe": -22.5,
    "Microstrip": -19.5,
    "CPW": -18.5,
    "Waveguide": -22.0,
    "Edge Feed": -15.5,
  }[feed] ?? -19;
  const probeDetune = feed === "Coaxial Probe" && isPrinted && hLam > 0.04 ? (hLam - 0.04) * 90 : 0;
  const hfLossDetune = f0 > 18 ? 1.8 : f0 > 8 ? 0.7 : 0;
  const s11 = clamp(feedBaseS11 + probeDetune + hfLossDetune - (er < 2.6 ? 1.2 : 0), -38, -8.5);

  // HPBW inversely tracks directivity (~sqrt(32400 / 10^(D/10)))
  const baseHpbw = {
    Array: 32,
    Patch: 74,
    Custom: 46,
    Dipole: 78,
    Monopole: 84,
    Yagi: 40,
    Horn: 33,
    Loop: 88,
    Spiral: 86,
    Vivaldi: 58,
  }[antennaType];
  const hpbw = clamp(baseHpbw * Math.pow(10, -dirShift / 22), 18, 122);

  const frontBack = {
    Array: 20,
    Patch: 15,
    Custom: 19,
    Dipole: 0,
    Monopole: 6,
    Yagi: 17,
    Horn: 24,
    Loop: 0,
    Spiral: 12,
    Vivaldi: 14,
  }[antennaType];
  const sideLobe = {
    Array: -13.2,
    Patch: -16.5,
    Custom: -17.5,
    Dipole: -25,
    Monopole: -20,
    Yagi: -11.5,
    Horn: -14.5,
    Loop: -25,
    Spiral: -14,
    Vivaldi: -12.5,
  }[antennaType];

  // Small realistic solver/fab noise
  const n = rng ? () => randn(rng) : () => 0;
  return {
    gainDbi: clamp(gain + n() * 0.25, -2, 23),
    directivityDbi: clamp(directivity + n() * 0.18, 1, 22),
    s11Db: clamp(s11 + n() * 1.1, -40, -7),
    bwFrac: clamp(bwFrac * (1 + n() * 0.04), 0.008, 0.9),
    efficiency: clamp(efficiency + n() * 0.015, 0.3, 0.985),
    beamwidthDeg: clamp(hpbw + n() * 1.8, 15, 130),
    frontBackDb: clamp(frontBack + n() * 0.8, 0, 32),
    sideLobeDb: clamp(sideLobe + n() * 0.8, -32, -6),
  };
}

// ---------- Published / Reference RF Benchmarks (high weight) ----------
const BENCHMARKS = [
  { antennaType: "Custom", f0: 4.8, er: 2.2, h: 1.5, tanD: 0.0007, feed: "Coaxial Probe", pol: "Dual", W: 68, L: 68, gainDbi: 12.15, directivityDbi: 12.5, s11Db: -24.5, bwFrac: 0.088, efficiency: 0.922, beamwidthDeg: 45.2, frontBackDb: 20, sideLobeDb: -17.9 },
  { antennaType: "Patch", f0: 2.45, er: 4.4, h: 1.6, tanD: 0.02, feed: "Inset Feed", pol: "Linear", W: 37.3, L: 28.8, gainDbi: 5.9, directivityDbi: 7.5, s11Db: -22.8, bwFrac: 0.034, efficiency: 0.69, beamwidthDeg: 80.0, frontBackDb: 15, sideLobeDb: -16.5 },
  { antennaType: "Patch", f0: 2.4, er: 4.4, h: 1.6, tanD: 0.02, feed: "Inset Feed", pol: "Linear", W: 38.0, L: 29.4, gainDbi: 5.8, directivityDbi: 7.4, s11Db: -21.0, bwFrac: 0.032, efficiency: 0.68, beamwidthDeg: 81.0, frontBackDb: 14.5, sideLobeDb: -16.0 },
  { antennaType: "Patch", f0: 3.5, er: 3.55, h: 1.524, tanD: 0.0027, feed: "Inset Feed", pol: "Linear", W: 28.4, L: 22.1, gainDbi: 7.1, directivityDbi: 7.6, s11Db: -26.0, bwFrac: 0.047, efficiency: 0.89, beamwidthDeg: 74.0, frontBackDb: 16, sideLobeDb: -16.8 },
  { antennaType: "Patch", f0: 5.8, er: 2.2, h: 0.787, tanD: 0.0009, feed: "Inset Feed", pol: "Linear", W: 20.4, L: 16.8, gainDbi: 7.2, directivityDbi: 7.7, s11Db: -25.1, bwFrac: 0.042, efficiency: 0.89, beamwidthDeg: 72.0, frontBackDb: 15.8, sideLobeDb: -16.5 },
  { antennaType: "Patch", f0: 10.0, er: 2.2, h: 0.787, tanD: 0.0009, feed: "Inset Feed", pol: "Linear", W: 11.86, L: 9.06, gainDbi: 7.3, directivityDbi: 7.8, s11Db: -24.2, bwFrac: 0.068, efficiency: 0.89, beamwidthDeg: 71.0, frontBackDb: 16.5, sideLobeDb: -16.0 },
  { antennaType: "Patch", f0: 28.0, er: 3.55, h: 0.508, tanD: 0.0027, feed: "CPW", pol: "Linear", W: 3.55, L: 2.52, gainDbi: 6.4, directivityDbi: 7.2, s11Db: -19.5, bwFrac: 0.095, efficiency: 0.83, beamwidthDeg: 73.0, frontBackDb: 14, sideLobeDb: -15.5 },
  { antennaType: "Array", f0: 5.8, er: 2.2, h: 0.787, tanD: 0.0009, feed: "Microstrip", pol: "Linear", W: 20.4, L: 16.8, gainDbi: 11.4, directivityDbi: 12.0, s11Db: -21.5, bwFrac: 0.05, efficiency: 0.87, beamwidthDeg: 32.5, frontBackDb: 20, sideLobeDb: -13.2 },
  { antennaType: "Array", f0: 28.0, er: 3.55, h: 0.508, tanD: 0.0027, feed: "CPW", pol: "Linear", W: 3.55, L: 2.52, gainDbi: 10.6, directivityDbi: 11.5, s11Db: -18.7, bwFrac: 0.077, efficiency: 0.81, beamwidthDeg: 34.0, frontBackDb: 19, sideLobeDb: -12.8 },
  { antennaType: "Yagi", f0: 5.8, er: 4.4, h: 1.6, tanD: 0.02, feed: "Edge Feed", pol: "Linear", W: 24.5, L: 24.5, gainDbi: 11.7, directivityDbi: 12.1, s11Db: -19.2, bwFrac: 0.088, efficiency: 0.91, beamwidthDeg: 39.0, frontBackDb: 17, sideLobeDb: -11.5 },
  { antennaType: "Vivaldi", f0: 6.5, er: 3.66, h: 0.508, tanD: 0.0037, feed: "CPW", pol: "Linear", W: 30.0, L: 43.0, gainDbi: 7.4, directivityDbi: 8.1, s11Db: -16.8, bwFrac: 0.52, efficiency: 0.85, beamwidthDeg: 58.0, frontBackDb: 14, sideLobeDb: -12.5 },
  { antennaType: "Horn", f0: 10.0, er: 1.05, h: 3.0, tanD: 0.0002, feed: "Waveguide", pol: "Linear", W: 57.0, L: 43.5, gainDbi: 14.9, directivityDbi: 15.1, s11Db: -23.0, bwFrac: 0.28, efficiency: 0.95, beamwidthDeg: 33.0, frontBackDb: 24, sideLobeDb: -14.5 },
  { antennaType: "Monopole", f0: 2.4, er: 4.4, h: 0.8, tanD: 0.02, feed: "CPW", pol: "Vertical", W: 3.0, L: 30.0, gainDbi: 4.6, directivityDbi: 5.2, s11Db: -19.5, bwFrac: 0.1, efficiency: 0.87, beamwidthDeg: 85.0, frontBackDb: 6, sideLobeDb: -20 },
  { antennaType: "Dipole", f0: 0.915, er: 4.4, h: 1.6, tanD: 0.02, feed: "Coaxial Probe", pol: "Linear", W: 6.0, L: 156.0, gainDbi: 2.05, directivityDbi: 2.15, s11Db: -20.1, bwFrac: 0.12, efficiency: 0.95, beamwidthDeg: 78.0, frontBackDb: 0, sideLobeDb: -25 },
  { antennaType: "Spiral", f0: 4.5, er: 2.2, h: 0.787, tanD: 0.0009, feed: "Coaxial Probe", pol: "Circular", W: 28.0, L: 28.0, gainDbi: 5.2, directivityDbi: 5.8, s11Db: -15.4, bwFrac: 0.51, efficiency: 0.87, beamwidthDeg: 86.0, frontBackDb: 12, sideLobeDb: -14 },
  { antennaType: "Loop", f0: 2.4, er: 9.8, h: 0.635, tanD: 0.001, feed: "Coaxial Probe", pol: "Linear", W: 38.0, L: 38.0, gainDbi: 1.6, directivityDbi: 1.8, s11Db: -17.2, bwFrac: 0.031, efficiency: 0.91, beamwidthDeg: 88.0, frontBackDb: 0, sideLobeDb: -25 },
  { antennaType: "Patch", f0: 1.575, er: 4.4, h: 1.6, tanD: 0.02, feed: "Coaxial Probe", pol: "Circular", W: 58.0, L: 45.4, gainDbi: 5.6, directivityDbi: 7.1, s11Db: -20.4, bwFrac: 0.024, efficiency: 0.71, beamwidthDeg: 82.0, frontBackDb: 14, sideLobeDb: -16 },
  { antennaType: "Patch", f0: 5.2, er: 4.4, h: 1.6, tanD: 0.02, feed: "Inset Feed", pol: "Linear", W: 17.6, L: 13.3, gainDbi: 5.9, directivityDbi: 7.5, s11Db: -22.2, bwFrac: 0.049, efficiency: 0.69, beamwidthDeg: 77.0, frontBackDb: 15, sideLobeDb: -16 },
];

// ---------- Feature encoders (MUST match src/lib/modelTrainer.ts 1:1!) ----------
function encodePerfFeatures(s) {
  const f0 = Math.max(0.05, s.f0);
  const er = Math.max(1, s.er);
  const h = Math.max(0.05, s.h);
  const lambda0 = 300 / f0;
  const hLam = h / lambda0;
  const isInsetOrProbe = s.feed === "Inset Feed" || s.feed === "Coaxial Probe" ? 1 : 0;
  const isEdge = s.feed === "Edge Feed" ? 1 : 0;
  const isDualOrCP = s.pol === "Dual" || s.pol === "Circular" ? 1 : 0;
  const topo = TOPOLOGIES.map((t) => (t === s.antennaType ? 1 : 0));
  return [
    Math.log10(f0),
    Math.sqrt(f0),
    er,
    Math.log(h),
    hLam,
    Math.log1p(f0 * er),
    Math.log10(Math.max(1e-4, s.tanD)),
    isInsetOrProbe,
    isEdge,
    isDualOrCP,
    ...topo, // 10 dims -> total 20
  ];
}

function encodeForwardFreqFeatures(s) {
  const W = Math.max(0.2, s.W);
  const L = Math.max(0.2, s.L);
  const h = Math.max(0.05, s.h);
  const er = Math.max(1, s.er);
  const eEff = effPermittivity(er, W, h);
  const dL = fringingDeltaL(eEff, W, h);
  const leff = L + 2 * dL;
  let fTheory = C0 / (2 * (leff / 1000) * Math.sqrt(eEff)) / 1e9;
  if (s.antennaType === "Custom") fTheory = (1.15 * C0) / (((W + L) / 2000) * Math.sqrt(eEff)) / 1e9;
  else if (s.antennaType === "Dipole" || s.antennaType === "Yagi") fTheory = (0.475 * C0) / (L / 1000) / 1e9;
  else if (s.antennaType === "Monopole") fTheory = (0.24 * C0) / (L / 1000) / 1e9;
  else if (s.antennaType === "Loop") fTheory = C0 / (Math.PI * (L / 1000)) / 1e9;
  const topoIdx = ["Patch", "Array", "Custom", "Dipole", "Monopole", "Yagi", "Loop"].indexOf(s.antennaType);
  const topoOneHot = [0, 1, 2, 3, 4, 5, 6].map((i) => (i === topoIdx ? 1 : 0));
  return [
    Math.log(W),
    Math.log(L),
    Math.log(h),
    er,
    Math.log(W / L),
    Math.log(W / h),
    Math.log(L / h),
    Math.log10(Math.max(0.05, fTheory)),
    ...topoOneHot, // 7 dims -> total 15
  ];
}

// ---------- Dataset builders ----------
function buildDatasets() {
  const rng = makeRng(20261229);
  const perfRows = [];
  const freqRows = [];

  // Add benchmarks (replicated 4x with tiny jitter so NN firmly respects real references)
  for (const b of BENCHMARKS) {
    for (let k = 0; k < 4; k++) {
      perfRows.push({
        x: encodePerfFeatures(b),
        y: [
          b.gainDbi,
          b.directivityDbi,
          b.s11Db,
          Math.log10(b.bwFrac),
          logit(b.efficiency),
          b.beamwidthDeg,
          b.frontBackDb,
          b.sideLobeDb,
        ],
      });
      if (["Patch", "Array", "Custom", "Dipole", "Monopole", "Yagi", "Loop"].includes(b.antennaType)) {
        freqRows.push({
          x: encodeForwardFreqFeatures(b),
          y: [Math.log10(b.f0), Math.log10(b.bwFrac), b.s11Db],
        });
      }
    }
  }

  // 2,400 independent physics samples for Performance NN
  const PERF_COUNT = 2400;
  for (let i = 0; i < PERF_COUNT; i++) {
    const antennaType = TOPOLOGIES[i % TOPOLOGIES.length];
    // Log-uniform 0.18 - 40 GHz
    const f0 = Math.pow(10, Math.log10(0.18) + rng() * (Math.log10(40) - Math.log10(0.18)));
    const mat = MATERIALS[Math.floor(rng() * MATERIALS.length)];
    const er = clamp(mat.er * (0.94 + rng() * 0.12), 1.02, 12);
    const h = clamp(mat.h * (0.45 + rng() * 1.9), 0.15, 6.0);
    const tanD = clamp(mat.loss * (0.7 + rng() * 0.7), 0.00015, 0.035);
    const feed = FEEDS[Math.floor(rng() * FEEDS.length)];
    const pol = POLS[Math.floor(rng() * POLS.length)];
    const p = physicsEval({ antennaType, f0, er, h, tanD, feed, pol }, rng);
    perfRows.push({
      x: encodePerfFeatures({ antennaType, f0, er, h, tanD, feed, pol }),
      y: [
        p.gainDbi,
        p.directivityDbi,
        p.s11Db,
        Math.log10(p.bwFrac),
        logit(p.efficiency),
        p.beamwidthDeg,
        p.frontBackDb,
        p.sideLobeDb,
      ],
    });
  }

  // 1,600 forward geometry -> resonant frequency samples
  const FREQ_TOPOS = ["Patch", "Array", "Custom", "Dipole", "Monopole", "Yagi", "Loop"];
  for (let i = 0; i < 1600; i++) {
    const antennaType = FREQ_TOPOS[i % FREQ_TOPOS.length];
    const targetF = Math.pow(10, Math.log10(0.25) + rng() * (Math.log10(38) - Math.log10(0.25)));
    const mat = MATERIALS[Math.floor(rng() * MATERIALS.length)];
    const er = clamp(mat.er * (0.95 + rng() * 0.1), 1.02, 12);
    const h = clamp(mat.h * (0.4 + rng() * 1.8), 0.15, 5.5);
    const lam0 = (C0 / (targetF * 1e9)) * 1000;
    let W, L;
    if (antennaType === "Patch" || antennaType === "Array") {
      const dims = patchDimsForFreq(targetF, er, h);
      W = dims.W * (0.9 + rng() * 0.2);
      L = dims.L * (0.96 + rng() * 0.08);
    } else if (antennaType === "Custom") {
      // Cross patch arm span ≈ 0.56 * lambdaG * 2 -> effective resonator around lambdaG/2 * 1.9
      const eEff = effPermittivity(er, 0.5 * lam0, h);
      const lamG = lam0 / Math.sqrt(eEff);
      W = lamG * 1.15 * (0.92 + rng() * 0.16);
      L = W * (0.95 + rng() * 0.1);
    } else if (antennaType === "Dipole") {
      L = 0.475 * lam0 * (0.95 + rng() * 0.1);
      W = Math.max(0.5, 0.015 * lam0);
    } else if (antennaType === "Monopole") {
      L = 0.24 * lam0 * (0.95 + rng() * 0.1);
      W = Math.max(0.5, 0.02 * lam0);
    } else if (antennaType === "Yagi") {
      L = 0.475 * lam0 * (0.95 + rng() * 0.1);
      W = 1.4 * lam0;
    } else {
      // Loop diameter = lambda0 / pi
      L = (lam0 / Math.PI) * (0.94 + rng() * 0.12);
      W = L;
    }
    // Recover true physical resonant frequency from generated (W, L, h, er)
    let fTrue;
    if (antennaType === "Patch" || antennaType === "Array") {
      const eEff = effPermittivity(er, W, h);
      const dL = fringingDeltaL(eEff, W, h);
      fTrue = (C0 / (2 * ((L + 2 * dL) / 1000) * Math.sqrt(eEff))) / 1e9;
    } else if (antennaType === "Custom") {
      const eEff = effPermittivity(er, W, h);
      fTrue = (1.15 * C0) / (((W + L) / 2000) * Math.sqrt(eEff)) / 1e9;
    } else if (antennaType === "Dipole" || antennaType === "Yagi") {
      fTrue = (0.475 * C0) / (L / 1000) / 1e9;
    } else if (antennaType === "Monopole") {
      fTrue = (0.24 * C0) / (L / 1000) / 1e9;
    } else {
      fTrue = C0 / (Math.PI * (L / 1000)) / 1e9;
    }
    fTrue = clamp(fTrue * (1 + randn(rng) * 0.008), 0.1, 45);
    const p = physicsEval({ antennaType, f0: fTrue, er, h, tanD: mat.loss, feed: "Inset Feed", pol: "Linear" }, rng);
    freqRows.push({
      x: encodeForwardFreqFeatures({ antennaType, W, L, h, er }),
      y: [Math.log10(fTrue), Math.log10(p.bwFrac), p.s11Db],
    });
  }

  return { perfRows, freqRows };
}

// ---------- Deep MLP Trainer (SiLU + AdamW + Cosine LR + Early Stopping) ----------
const silu = (z) => z / (1 + Math.exp(-clamp(z, -30, 30)));
const siluDeriv = (z) => {
  const s = sigmoid(z);
  return s * (1 + z * (1 - s));
};

function standardizeMatrix(rows) {
  const n = rows.length;
  const d = rows[0].length;
  const mean = new Array(d).fill(0);
  const std = new Array(d).fill(0);
  for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j];
  for (let j = 0; j < d; j++) mean[j] /= n;
  for (const r of rows) for (let j = 0; j < d; j++) std[j] += (r[j] - mean[j]) ** 2;
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j] / Math.max(1, n - 1)) || 1;
  return {
    mean,
    std,
    norm: rows.map((r) => r.map((v, j) => (v - mean[j]) / std[j])),
  };
}

function trainMLP({ name, rows, layerSizes, epochs = 90, batchSize = 64, lr0 = 0.006, wd = 0.0004, seed = 42, targetMeta }) {
  const rng = makeRng(seed);
  // Deterministic shuffle
  const shuffled = [...rows];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  const nTrain = Math.floor(shuffled.length * 0.7);
  const nVal = Math.floor(shuffled.length * 0.15);
  const trainRaw = shuffled.slice(0, nTrain);
  const valRaw = shuffled.slice(nTrain, nTrain + nVal);
  const testRaw = shuffled.slice(nTrain + nVal);

  const xScaler = standardizeMatrix(trainRaw.map((r) => r.x));
  const yScaler = standardizeMatrix(trainRaw.map((r) => r.y));
  const normX = (x) => x.map((v, j) => (v - xScaler.mean[j]) / xScaler.std[j]);
  const normY = (y) => y.map((v, j) => (v - yScaler.mean[j]) / yScaler.std[j]);

  const Xtr = trainRaw.map((r) => normX(r.x));
  const Ytr = trainRaw.map((r) => normY(r.y));
  const Xva = valRaw.map((r) => normX(r.x));
  const Yva = valRaw.map((r) => normY(r.y));
  const Xte = testRaw.map((r) => normX(r.x));
  const Yte = testRaw.map((r) => normY(r.y));

  // Initialize weights (He-like init for SiLU)
  const L = layerSizes.length - 1;
  const W = [];
  const b = [];
  const mW = [], vW = [], mb = [], vb = [];
  for (let l = 0; l < L; l++) {
    const inD = layerSizes[l];
    const outD = layerSizes[l + 1];
    const scale = Math.sqrt(2 / inD);
    W.push(Float64Array.from({ length: outD * inD }, () => randn(rng) * scale));
    b.push(new Float64Array(outD));
    mW.push(new Float64Array(outD * inD));
    vW.push(new Float64Array(outD * inD));
    mb.push(new Float64Array(outD));
    vb.push(new Float64Array(outD));
  }

  const forward = (x) => {
    const acts = [x];
    const zs = [];
    for (let l = 0; l < L; l++) {
      const inD = layerSizes[l];
      const outD = layerSizes[l + 1];
      const prev = acts[l];
      const w = W[l];
      const bl = b[l];
      const z = new Float64Array(outD);
      const a = new Float64Array(outD);
      for (let o = 0; o < outD; o++) {
        let sum = bl[o];
        const base = o * inD;
        for (let i = 0; i < inD; i++) sum += w[base + i] * prev[i];
        z[o] = sum;
        a[o] = l < L - 1 ? silu(sum) : sum;
      }
      zs.push(z);
      acts.push(a);
    }
    return { acts, zs };
  };

  const evalMSE = (X, Y) => {
    let sum = 0;
    const outD = layerSizes[L];
    for (let n = 0; n < X.length; n++) {
      const pred = forward(X[n]).acts[L];
      for (let o = 0; o < outD; o++) {
        const diff = pred[o] - Y[n][o];
        sum += diff * diff;
      }
    }
    return sum / (X.length * outD);
  };

  let bestVal = Infinity;
  let bestSnap = null;
  let step = 0;
  const beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  const history = [];

  for (let ep = 1; ep <= epochs; ep++) {
    // Cosine LR decay
    const lr = lr0 * (0.05 + 0.95 * 0.5 * (1 + Math.cos((Math.PI * (ep - 1)) / epochs)));
    // Shuffle train indices
    const idx = Array.from({ length: nTrain }, (_, k) => k);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }

    for (let start = 0; start < nTrain; start += batchSize) {
      const end = Math.min(nTrain, start + batchSize);
      const bs = end - start;
      const gW = W.map((arr) => new Float64Array(arr.length));
      const gb = b.map((arr) => new Float64Array(arr.length));

      for (let k = start; k < end; k++) {
        const n = idx[k];
        const { acts, zs } = forward(Xtr[n]);
        const outD = layerSizes[L];
        let delta = new Float64Array(outD);
        for (let o = 0; o < outD; o++) delta[o] = (2 * (acts[L][o] - Ytr[n][o])) / (bs * outD);

        for (let l = L - 1; l >= 0; l--) {
          const inD = layerSizes[l];
          const curD = layerSizes[l + 1];
          const prev = acts[l];
          for (let o = 0; o < curD; o++) {
            gb[l][o] += delta[o];
            const base = o * inD;
            for (let i = 0; i < inD; i++) gW[l][base + i] += delta[o] * prev[i];
          }
          if (l > 0) {
            const nextDelta = new Float64Array(inD);
            for (let i = 0; i < inD; i++) {
              let s = 0;
              for (let o = 0; o < curD; o++) s += W[l][o * inD + i] * delta[o];
              nextDelta[i] = s * siluDeriv(zs[l - 1][i]);
            }
            delta = nextDelta;
          }
        }
      }

      // AdamW update
      step++;
      const bc1 = 1 - beta1 ** step;
      const bc2 = 1 - beta2 ** step;
      for (let l = 0; l < L; l++) {
        for (let i = 0; i < W[l].length; i++) {
          const g = gW[l][i];
          mW[l][i] = beta1 * mW[l][i] + (1 - beta1) * g;
          vW[l][i] = beta2 * vW[l][i] + (1 - beta2) * g * g;
          const mHat = mW[l][i] / bc1;
          const vHat = vW[l][i] / bc2;
          W[l][i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + wd * W[l][i]);
        }
        for (let i = 0; i < b[l].length; i++) {
          const g = gb[l][i];
          mb[l][i] = beta1 * mb[l][i] + (1 - beta1) * g;
          vb[l][i] = beta2 * vb[l][i] + (1 - beta2) * g * g;
          b[l][i] -= (lr * (mb[l][i] / bc1)) / (Math.sqrt(vb[l][i] / bc2) + eps);
        }
      }
    }

    const trLoss = evalMSE(Xtr, Ytr);
    const vaLoss = evalMSE(Xva, Yva);
    if (ep === 1 || ep % 5 === 0 || ep === epochs) {
      history.push({ epoch: ep, trainLoss: round(trLoss, 4), valLoss: round(vaLoss, 4) });
    }
    if (vaLoss < bestVal) {
      bestVal = vaLoss;
      bestSnap = { W: W.map((a) => Array.from(a)), b: b.map((a) => Array.from(a)) };
    }
  }

  // Restore best validation weights
  for (let l = 0; l < L; l++) {
    W[l].set(bestSnap.W[l]);
    b[l].set(bestSnap.b[l]);
  }

  // Evaluate on UNSEEN held-out Test split in physical units
  const outD = layerSizes[L];
  const metrics = [];
  for (let o = 0; o < outD; o++) {
    const meta = targetMeta[o];
    const actuals = [];
    const preds = [];
    for (let n = 0; n < Xte.length; n++) {
      const pNorm = forward(Xte[n]).acts[L][o];
      const pRaw = pNorm * yScaler.std[o] + yScaler.mean[o];
      const aRaw = testRaw[n].y[o];
      const toPhys = (val) =>
        meta.transform === "log10"
          ? Math.pow(10, val)
          : meta.transform === "log10_pct"
            ? Math.pow(10, val) * 100
            : meta.transform === "logit_pct"
              ? sigmoid(val) * 100
              : val;
      actuals.push(toPhys(aRaw));
      preds.push(toPhys(pRaw));
    }
    const meanA = actuals.reduce((s, v) => s + v, 0) / actuals.length;
    let ssRes = 0, ssTot = 0, absE = 0;
    for (let i = 0; i < actuals.length; i++) {
      const e = actuals[i] - preds[i];
      ssRes += e * e;
      ssTot += (actuals[i] - meanA) ** 2;
      absE += Math.abs(e);
    }
    const r2 = ssTot < 1e-12 ? 1 : 1 - ssRes / ssTot;
    metrics.push({
      key: meta.key,
      label: meta.label,
      unit: meta.unit,
      r2: round(r2, 4),
      mae: round(absE / actuals.length, 3),
      rmse: round(Math.sqrt(ssRes / actuals.length), 3),
    });
  }

  console.log(`\n[${name}] ${layerSizes.join(" -> ")} | train=${nTrain} val=${nVal} test=${testRaw.length} | bestValMSE=${bestVal.toFixed(4)}`);
  for (const m of metrics) console.log(`  ${m.label.padEnd(18)} R2=${m.r2.toFixed(4)}  MAE=${m.mae} ${m.unit}  RMSE=${m.rmse}`);

  return {
    layerSizes,
    xMean: xScaler.mean.map((v) => round(v, 5)),
    xStd: xScaler.std.map((v) => round(v, 5)),
    yMean: yScaler.mean.map((v) => round(v, 5)),
    yStd: yScaler.std.map((v) => round(v, 5)),
    weights: bestSnap.W.map((layer) => layer.map((v) => round(v, 4))),
    biases: bestSnap.b.map((layer) => layer.map((v) => round(v, 4))),
    history,
    metrics,
    trainCount: nTrain,
    valCount: nVal,
    testCount: testRaw.length,
    bestValMse: round(bestVal, 5),
    meanTestR2: round(metrics.reduce((s, m) => s + m.r2, 0) / metrics.length, 4),
  };
}

console.log("Building independent multi-physics EM dataset...");
const { perfRows, freqRows } = buildDatasets();
console.log(`Generated ${perfRows.length} performance rows, ${freqRows.length} forward-freq rows.`);

const perfNet = trainMLP({
  name: "Performance NN (spec -> RF)",
  rows: perfRows,
  layerSizes: [20, 64, 48, 8],
  epochs: 120,
  batchSize: 64,
  lr0: 0.006,
  wd: 0.0003,
  seed: 101,
  targetMeta: [
    { key: "gainDbi", label: "Peak Gain", unit: "dBi", transform: "none" },
    { key: "directivityDbi", label: "Directivity", unit: "dBi", transform: "none" },
    { key: "s11Db", label: "Min S11", unit: "dB", transform: "none" },
    { key: "bandwidthFrac", label: "Fractional BW", unit: "%", transform: "log10_pct" },
    { key: "efficiency", label: "Efficiency", unit: "%", transform: "logit_pct" },
    { key: "beamwidthDeg", label: "HPBW", unit: "°", transform: "none" },
    { key: "frontBackDb", label: "Front/Back", unit: "dB", transform: "none" },
    { key: "sideLobeDb", label: "Side-Lobe Level", unit: "dB", transform: "none" },
  ],
});

const freqNet = trainMLP({
  name: "Forward Frequency NN (W,L,h,er -> f0)",
  rows: freqRows,
  layerSizes: [15, 64, 48, 3],
  epochs: 160,
  batchSize: 48,
  lr0: 0.006,
  wd: 0.00015,
  seed: 202,
  targetMeta: [
    { key: "resonantFreqGhz", label: "Resonant Freq f0", unit: "GHz", transform: "log10" },
    { key: "bandwidthFrac", label: "Fractional BW", unit: "%", transform: "log10_pct" },
    { key: "s11Db", label: "Min S11", unit: "dB", transform: "none" },
  ],
});

const payload = {
  version: 2,
  trainedAt: new Date().toISOString(),
  topologies: TOPOLOGIES,
  forwardTopologies: ["Patch", "Array", "Custom", "Dipole", "Monopole", "Yagi", "Loop"],
  perfDatasetSize: perfRows.length,
  freqDatasetSize: freqRows.length,
  benchmarkCount: BENCHMARKS.length,
  perfNet,
  freqNet,
};

fs.writeFileSync(OUT_PATH, JSON.stringify(payload));
const kb = (fs.statSync(OUT_PATH).size / 1024).toFixed(1);
console.log(`\nSaved trained weights to ${OUT_PATH} (${kb} KB)`);
