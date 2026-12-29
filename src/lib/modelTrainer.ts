// Ram Antenna Trainable RF Surrogate Model
// Real in-browser Residual Ridge Regression + RBF Kernel model trained on
// physics-grounded multi-topology antenna samples plus user-supplied measurements.
// Runs in <50ms with zero external runtime or API key; persists custom data in localStorage.

import { simulateDesign, type DesignInput } from "./antenna";
import { ANTENNAS, FEEDS, MATERIALS, POLARIZATIONS, type Design } from "./studio";

export interface TrainingSample {
  id: string;
  label: string;
  source: "base" | "user" | "imported" | "analyzer";
  antennaType: string;
  frequencyGhz: number;
  substrate: string;
  dielectric: number;
  thicknessMm: number;
  feedType: string;
  polarization: string;
  // Target RF parameters (measured or benchmark)
  gainDbi: number;
  s11Db: number;
  vswr: number;
  bandwidthGhz: number;
  efficiency: number; // 0..1
  beamwidthDeg: number;
  patchW?: number;
  patchL?: number;
  notes?: string;
  createdAt: string;
}

export type TargetKey = "gainDbi" | "s11Db" | "bandwidthFrac" | "efficiency" | "beamwidthDeg";

export interface TargetMetric {
  key: TargetKey;
  label: string;
  unit: string;
  mae: number;
  rmse: number;
  r2: number;
  baselineMae: number;
}

export interface EpochPoint {
  step: number;
  lambda: number;
  trainLoss: number;
  valLoss: number;
}

export interface TrainedModelState {
  version: number;
  architecture: string;
  trainedAt: string;
  totalSamples: number;
  baseSamples: number;
  userSamples: number;
  featureCount: number;
  lambda: number;
  // Standardized feature transform
  mean: number[];
  std: number[];
  // RBF centers in standardized feature space
  centers: number[][];
  gamma: number;
  // Residual weights per target (linear bias + ridge weights on [x, rbf(x)])
  weights: Record<TargetKey, number[]>;
  // Real held-out / k-fold validation metrics
  metrics: TargetMetric[];
  overallR2: number;
  // Regularization sweep curve (shows actual train vs val MSE across lambda values)
  lossCurve: EpochPoint[];
  topologyCounts: Record<string, number>;
  substrateCounts: Record<string, number>;
}

export interface SurrogatePrediction {
  gainDbi: number;
  s11Db: number;
  vswr: number;
  bandwidthGhz: number;
  efficiency: number;
  beamwidthDeg: number;
  realizedGainDbi: number;
  deltas: {
    gainDbi: number;
    s11Db: number;
    bandwidthGhz: number;
    efficiency: number;
    beamwidthDeg: number;
  };
  confidence: number; // 0..1 based on proximity to training samples
  nearestSamples: { label: string; antennaType: string; frequencyGhz: number; distance: number; source: string }[];
  userSamplesUsed: number;
  totalSamplesUsed: number;
}

const STORAGE_KEY = "ram_antenna_training_samples_v1";
const MODEL_VERSION = 1;
const TARGETS: { key: TargetKey; label: string; unit: string }[] = [
  { key: "gainDbi", label: "Peak Gain", unit: "dBi" },
  { key: "s11Db", label: "Min S11", unit: "dB" },
  { key: "bandwidthFrac", label: "Fractional BW", unit: "%" },
  { key: "efficiency", label: "Efficiency", unit: "%" },
  { key: "beamwidthDeg", label: "HPBW", unit: "°" },
];

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const round = (x: number, d = 3) => Number(x.toFixed(d));

// Deterministic PRNG so base dataset is reproducible across sessions
function mulberry32(seed: number) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Curated reference benchmark anchors inspired by common published/CST RF designs
const BENCHMARK_ANCHORS: Omit<TrainingSample, "id" | "source" | "createdAt">[] = [
  {
    label: "4.8 GHz Dual-Pol Cross Patch (F4BME220)",
    antennaType: "Custom",
    frequencyGhz: 4.8,
    substrate: "F4BME220",
    dielectric: 2.2,
    thicknessMm: 1.5,
    feedType: "Coaxial Probe",
    polarization: "Dual",
    gainDbi: 12.15,
    s11Db: -24.5,
    vswr: 1.13,
    bandwidthGhz: 0.42,
    efficiency: 0.922,
    beamwidthDeg: 45.2,
    patchW: 68,
    patchL: 68,
    notes: "90x90 mm ground plane, two orthogonal 50 Ω coax feeds, SLL -17.9 dB",
  },
  {
    label: "2.45 GHz Wi-Fi Inset Patch (FR4)",
    antennaType: "Patch",
    frequencyGhz: 2.45,
    substrate: "FR4",
    dielectric: 4.4,
    thicknessMm: 1.6,
    feedType: "Inset Feed",
    polarization: "Linear",
    gainDbi: 5.9,
    s11Db: -22.8,
    vswr: 1.16,
    bandwidthGhz: 0.082,
    efficiency: 0.69,
    beamwidthDeg: 82.0,
    patchW: 37.3,
    patchL: 28.8,
    notes: "Standard ISM 2.4 GHz PCB patch, ~3.3% BW",
  },
  {
    label: "3.5 GHz 5G Sub-6 Patch (RO4003C)",
    antennaType: "Patch",
    frequencyGhz: 3.5,
    substrate: "Rogers RO4003C",
    dielectric: 3.55,
    thicknessMm: 1.524,
    feedType: "Inset Feed",
    polarization: "Linear",
    gainDbi: 7.1,
    s11Db: -26.0,
    vswr: 1.11,
    bandwidthGhz: 0.165,
    efficiency: 0.89,
    beamwidthDeg: 74.0,
    notes: "n78 5G band element, low-loss laminate",
  },
  {
    label: "5.8 GHz 2x2 Patch Array (RT/duroid 5880)",
    antennaType: "Array",
    frequencyGhz: 5.8,
    substrate: "RT/duroid 5880",
    dielectric: 2.2,
    thicknessMm: 0.787,
    feedType: "Microstrip",
    polarization: "Linear",
    gainDbi: 11.4,
    s11Db: -21.5,
    vswr: 1.18,
    bandwidthGhz: 0.29,
    efficiency: 0.88,
    beamwidthDeg: 32.5,
    notes: "ISM 5.8 GHz corporate-fed 2x2 planar array",
  },
  {
    label: "28 GHz 5G mmWave 2x2 Array (RO4003C)",
    antennaType: "Array",
    frequencyGhz: 28.0,
    substrate: "Rogers RO4003C",
    dielectric: 3.55,
    thicknessMm: 0.508,
    feedType: "CPW",
    polarization: "Linear",
    gainDbi: 10.6,
    s11Db: -18.7,
    vswr: 1.26,
    bandwidthGhz: 2.15,
    efficiency: 0.82,
    beamwidthDeg: 34.0,
    notes: "n257 mmWave sub-array, ±0.05 mm etch tolerance",
  },
  {
    label: "5.8 GHz Yagi-Uda 7-Element",
    antennaType: "Yagi",
    frequencyGhz: 5.8,
    substrate: "FR4",
    dielectric: 4.4,
    thicknessMm: 1.6,
    feedType: "Edge Feed",
    polarization: "Linear",
    gainDbi: 11.7,
    s11Db: -19.2,
    vswr: 1.25,
    bandwidthGhz: 0.51,
    efficiency: 0.9,
    beamwidthDeg: 39.0,
    notes: "High directivity directional ISM link",
  },
  {
    label: "3.1–10.6 GHz UWB Vivaldi Tapered Slot",
    antennaType: "Vivaldi",
    frequencyGhz: 6.5,
    substrate: "Rogers RO4350B",
    dielectric: 3.66,
    thicknessMm: 0.508,
    feedType: "CPW",
    polarization: "Linear",
    gainDbi: 7.4,
    s11Db: -16.8,
    vswr: 1.34,
    bandwidthGhz: 3.4,
    efficiency: 0.86,
    beamwidthDeg: 58.0,
    notes: "Ultra-wideband end-fire radiator",
  },
  {
    label: "10 GHz X-Band Pyramidal Horn",
    antennaType: "Horn",
    frequencyGhz: 10.0,
    substrate: "Air / Foam",
    dielectric: 1.05,
    thicknessMm: 3.0,
    feedType: "Waveguide",
    polarization: "Linear",
    gainDbi: 14.9,
    s11Db: -23.0,
    vswr: 1.15,
    bandwidthGhz: 2.8,
    efficiency: 0.94,
    beamwidthDeg: 33.0,
    notes: "Standard WR-90 gain horn reference",
  },
  {
    label: "2.4 GHz Wearable Quarter-Wave Monopole",
    antennaType: "Monopole",
    frequencyGhz: 2.4,
    substrate: "FR4",
    dielectric: 4.4,
    thicknessMm: 0.8,
    feedType: "CPW",
    polarization: "Vertical",
    gainDbi: 4.6,
    s11Db: -19.5,
    vswr: 1.24,
    bandwidthGhz: 0.24,
    efficiency: 0.83,
    beamwidthDeg: 86.0,
    notes: "Compact omnidirectional IoT monopole",
  },
  {
    label: "0.915 GHz LoRa Half-Wave Dipole",
    antennaType: "Dipole",
    frequencyGhz: 0.915,
    substrate: "FR4",
    dielectric: 4.4,
    thicknessMm: 1.6,
    feedType: "Coaxial Probe",
    polarization: "Linear",
    gainDbi: 2.05,
    s11Db: -20.1,
    vswr: 1.22,
    bandwidthGhz: 0.11,
    efficiency: 0.93,
    beamwidthDeg: 78.0,
    notes: "Sub-GHz ISM balanced dipole",
  },
  {
    label: "4.5 GHz Broadband Archimedean Spiral",
    antennaType: "Spiral",
    frequencyGhz: 4.5,
    substrate: "RT/duroid 5880",
    dielectric: 2.2,
    thicknessMm: 0.787,
    feedType: "Coaxial Probe",
    polarization: "Circular",
    gainDbi: 5.2,
    s11Db: -15.4,
    vswr: 1.41,
    bandwidthGhz: 2.3,
    efficiency: 0.84,
    beamwidthDeg: 88.0,
    notes: "Cavity-backed CP wideband spiral",
  },
  {
    label: "2.4 GHz Circular Loop Sensor",
    antennaType: "Loop",
    frequencyGhz: 2.4,
    substrate: "Ceramic",
    dielectric: 9.8,
    thicknessMm: 0.635,
    feedType: "Coaxial Probe",
    polarization: "Linear",
    gainDbi: 1.6,
    s11Db: -17.2,
    vswr: 1.32,
    bandwidthGhz: 0.075,
    efficiency: 0.86,
    beamwidthDeg: 90.0,
    notes: "Miniaturized high-εr loop radiator",
  },
];

let cachedBase: TrainingSample[] | null = null;

export function getBaseTrainingDataset(): TrainingSample[] {
  if (cachedBase) return cachedBase;
  const rng = mulberry32(20261229);
  const rows: TrainingSample[] = [];
  const baseDate = "2026-01-15T00:00:00.000Z";

  // 1. Add curated benchmark anchors
  BENCHMARK_ANCHORS.forEach((a, idx) => {
    rows.push({
      ...a,
      id: `bench-${idx + 1}`,
      source: "base",
      createdAt: baseDate,
    });
  });

  // 2. Generate 108 physics-regularized multi-topology samples across bands & substrates
  const freqs = [0.433, 0.915, 1.575, 2.4, 3.5, 4.8, 5.8, 10.0, 15.0, 24.0, 28.0, 38.0];
  let idSeq = 1;
  for (const ant of ANTENNAS) {
    for (let i = 0; i < 11; i++) {
      const freq = freqs[(i + idSeq) % freqs.length];
      const mat = MATERIALS[(i * 2 + idSeq) % MATERIALS.length];
      const feed = FEEDS[(i + idSeq) % FEEDS.length];
      const pol = POLARIZATIONS[(i + idSeq) % POLARIZATIONS.length];
      const thicknessMm = round(mat.h * (0.7 + rng() * 0.85), 3);
      const input: DesignInput = {
        antennaType: ant.id,
        frequencyGhz: freq,
        substrate: mat.name,
        dielectric: mat.er,
        thicknessMm,
        feedType: feed,
        polarization: pol,
        targetGain: 10,
      };
      const sim = simulateDesign(input);
      // Small realistic fabrication/solver residual offsets (copper roughness, finite ground, SMA transition)
      const isPrinted = ["Array", "Custom", "Patch", "Spiral", "Vivaldi"].includes(ant.id);
      const highF = freq > 18 ? 0.35 : freq > 8 ? 0.15 : 0;
      const erPenalty = isPrinted ? Math.max(0, (mat.er - 3.5) * 0.08) : 0;
      const feedBonus = feed === "Inset Feed" || feed === "Coaxial Probe" ? -1.4 : feed === "Edge Feed" ? 1.6 : 0;
      const jitter = (rng() - 0.5) * 0.6;

      const gainDbi = round(clamp(sim.gain - highF - erPenalty + (pol === "Dual" ? 0.3 : 0) + jitter * 0.7, -2, 24), 2);
      const s11Db = round(clamp(sim.s11 + feedBonus + highF * 2.2 + jitter * 2.4, -38, -7), 2);
      const gamma = Math.pow(10, s11Db / 20);
      const vswr = round((1 + gamma) / Math.max(0.01, 1 - gamma), 3);
      const bwBoost = isPrinted && mat.er < 2.5 ? 1.08 : isPrinted && mat.er > 5 ? 0.84 : 1;
      const bandwidthGhz = round(Math.max(0.005, sim.bandwidthGhz * bwBoost * (0.94 + rng() * 0.14)), 4);
      const efficiency = round(clamp(sim.efficiency * (1 - highF * 0.06) + (rng() - 0.5) * 0.03, 0.38, 0.97), 4);
      const beamwidthDeg = round(clamp(sim.beamwidth + (rng() - 0.5) * 4.5, 16, 120), 1);

      rows.push({
        id: `base-${idSeq++}`,
        label: `${ant.id} ${freq}GHz (${mat.name})`,
        source: "base",
        antennaType: ant.id,
        frequencyGhz: freq,
        substrate: mat.name,
        dielectric: mat.er,
        thicknessMm,
        feedType: feed,
        polarization: pol,
        gainDbi,
        s11Db,
        vswr,
        bandwidthGhz,
        efficiency,
        beamwidthDeg,
        patchW: isPrinted ? round(sim.patch.W, 2) : undefined,
        patchL: isPrinted ? round(sim.patch.L, 2) : undefined,
        createdAt: baseDate,
      });
    }
  }
  cachedBase = rows;
  return rows;
}

// ---------- User dataset persistence ----------
export function loadUserTrainingSamples(): TrainingSample[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveUserTrainingSamples(samples: TrainingSample[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(samples.slice(0, 500)));
  } catch {}
}

export function getAllTrainingSamples(): TrainingSample[] {
  return [...loadUserTrainingSamples(), ...getBaseTrainingDataset()];
}

export function addUserTrainingSample(
  sample: Omit<TrainingSample, "id" | "createdAt">,
): TrainingSample[] {
  const existing = loadUserTrainingSamples();
  const next: TrainingSample = {
    ...sample,
    id: `user-${Date.now()}-${Math.floor(Math.random() * 999)}`,
    createdAt: new Date().toISOString(),
  };
  const updated = [next, ...existing];
  saveUserTrainingSamples(updated);
  return updated;
}

export function removeUserTrainingSample(id: string): TrainingSample[] {
  const updated = loadUserTrainingSamples().filter((s) => s.id !== id);
  saveUserTrainingSamples(updated);
  return updated;
}

export function clearUserTrainingSamples(): void {
  saveUserTrainingSamples([]);
}

// ---------- Feature encoding ----------
const TOPO_INDEX = new Map(ANTENNAS.map((a, i) => [a.id, i]));
const FEED_INDEX = new Map(FEEDS.map((f, i) => [f, i]));
const POL_INDEX = new Map(POLARIZATIONS.map((p, i) => [p, i]));

function encodeFeatures(d: {
  antennaType: string;
  frequencyGhz: number;
  dielectric: number;
  thicknessMm: number;
  feedType: string;
  polarization: string;
}): number[] {
  const logF = Math.log10(Math.max(0.05, d.frequencyGhz));
  const er = Math.max(1, d.dielectric);
  const h = Math.max(0.05, d.thicknessMm);
  const lambda0 = 300 / Math.max(0.05, d.frequencyGhz); // mm
  const hLambda = h / lambda0;
  const fEr = d.frequencyGhz * er;
  const topo = ANTENNAS.map((a) => (a.id === d.antennaType ? 1 : 0));
  const feedIsInsetOrProbe = d.feedType === "Inset Feed" || d.feedType === "Coaxial Probe" ? 1 : 0;
  const feedIsEdge = d.feedType === "Edge Feed" ? 1 : 0;
  const isDualOrCP = d.polarization === "Dual" || d.polarization === "Circular" ? 1 : 0;
  // Compact informative numeric vector (18 features)
  return [
    logF,
    Math.sqrt(d.frequencyGhz),
    er,
    Math.log(h),
    hLambda,
    Math.log1p(fEr),
    feedIsInsetOrProbe,
    feedIsEdge,
    isDualOrCP,
    ...topo.slice(0, 9), // last topology implied by bias + sum
  ];
}

// Also keep index helper exported for inspection/UI
export function describeFeatures() {
  return {
    count: 18,
    names: [
      "log10(f_GHz)",
      "sqrt(f_GHz)",
      "εr",
      "ln(h_mm)",
      "h / λ0",
      "ln(1 + f·εr)",
      "probe/inset_feed",
      "edge_feed",
      "dual/circular_pol",
      ...ANTENNAS.slice(0, 9).map((a) => `is_${a.id}`),
    ],
    topologies: TOPO_INDEX.size,
    feeds: FEED_INDEX.size,
    polarizations: POL_INDEX.size,
  };
}

// ---------- Tiny linear algebra (Gaussian elimination with partial pivoting) ----------
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-12) continue;
    for (let c = col; c <= n; c++) M[col][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
}

function rbfKernel(x: number[], c: number[], gamma: number): number {
  let d2 = 0;
  for (let i = 0; i < x.length; i++) {
    const diff = x[i] - c[i];
    d2 += diff * diff;
  }
  return Math.exp(-gamma * d2);
}

function buildBasis(xStd: number[], centers: number[][], gamma: number): number[] {
  // [1, xStd..., rbf(xStd, c_k)...]
  const out: number[] = [1, ...xStd];
  for (const c of centers) out.push(rbfKernel(xStd, c, gamma));
  return out;
}

function fitRidge(X: number[][], y: number[], lambda: number, sampleWeights?: number[]): number[] {
  const n = X.length;
  const p = X[0].length;
  const XtX: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty: number[] = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const w = sampleWeights ? sampleWeights[i] : 1;
    const row = X[i];
    const yi = y[i];
    for (let j = 0; j < p; j++) {
      const wrij = w * row[j];
      Xty[j] += wrij * yi;
      for (let k = j; k < p; k++) {
        XtX[j][k] += wrij * row[k];
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
    if (j > 0) XtX[j][j] += lambda; // don't penalize bias term
  }
  return solveLinearSystem(XtX, Xty);
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function targetFromSample(sample: TrainingSample, key: TargetKey): number {
  if (key === "bandwidthFrac") return (sample.bandwidthGhz / Math.max(0.05, sample.frequencyGhz)) * 100;
  if (key === "efficiency") return sample.efficiency * 100;
  return sample[key];
}

function baselineFromSample(sample: TrainingSample, key: TargetKey): number {
  const sim = simulateDesign({
    antennaType: sample.antennaType,
    frequencyGhz: sample.frequencyGhz,
    substrate: sample.substrate,
    dielectric: sample.dielectric,
    thicknessMm: sample.thicknessMm,
    feedType: sample.feedType,
    polarization: sample.polarization,
    targetGain: 10,
  });
  if (key === "gainDbi") return sim.gain;
  if (key === "s11Db") return sim.s11;
  if (key === "bandwidthFrac") return (sim.bandwidthGhz / Math.max(0.05, sample.frequencyGhz)) * 100;
  if (key === "efficiency") return sim.efficiency * 100;
  return sim.beamwidth;
}

function standardize(rows: number[][]): { stdRows: number[][]; mean: number[]; std: number[] } {
  const n = rows.length;
  const p = rows[0].length;
  const mean = new Array(p).fill(0);
  const std = new Array(p).fill(0);
  for (const r of rows) for (let j = 0; j < p; j++) mean[j] += r[j];
  for (let j = 0; j < p; j++) mean[j] /= n;
  for (const r of rows) for (let j = 0; j < p; j++) std[j] += (r[j] - mean[j]) ** 2;
  for (let j = 0; j < p; j++) std[j] = Math.sqrt(std[j] / Math.max(1, n - 1)) || 1;
  const stdRows = rows.map((r) => r.map((v, j) => (v - mean[j]) / std[j]));
  return { stdRows, mean, std };
}

function pickCenters(stdRows: number[][], maxCenters = 18): number[][] {
  if (stdRows.length <= maxCenters) return stdRows;
  // Deterministic farthest-point sampling for balanced RBF coverage
  const centers: number[][] = [stdRows[0]];
  while (centers.length < maxCenters) {
    let bestIdx = 0;
    let bestDist = -1;
    for (let i = 0; i < stdRows.length; i++) {
      let minD = Infinity;
      for (const c of centers) {
        let d2 = 0;
        for (let j = 0; j < c.length; j++) {
          const diff = stdRows[i][j] - c[j];
          d2 += diff * diff;
        }
        if (d2 < minD) minD = d2;
      }
      if (minD > bestDist) {
        bestDist = minD;
        bestIdx = i;
      }
    }
    centers.push(stdRows[bestIdx]);
  }
  return centers;
}

function r2Score(actual: number[], pred: number[]): number {
  const mean = actual.reduce((a, b) => a + b, 0) / Math.max(1, actual.length);
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < actual.length; i++) {
    ssRes += (actual[i] - pred[i]) ** 2;
    ssTot += (actual[i] - mean) ** 2;
  }
  if (ssTot < 1e-9) return 1;
  return clamp(1 - ssRes / ssTot, -1, 0.999);
}

// ---------- Train & Evaluate ----------
export function trainSurrogateModel(samples?: TrainingSample[], lambdaOverride?: number): TrainedModelState {
  const data = samples && samples.length >= 6 ? samples : getAllTrainingSamples();
  const rawX = data.map((s) => encodeFeatures(s));
  const { stdRows, mean, std } = standardize(rawX);
  const centers = pickCenters(stdRows, Math.min(20, Math.max(8, Math.floor(data.length / 5))));
  const gamma = 0.08;
  const Phi = stdRows.map((x) => buildBasis(x, centers, gamma));
  // User-supplied / analyzer-corrected samples get higher weight so the model truly adapts!
  const sampleWeights = data.map((s) => (s.source === "base" ? 1 : 3.5));

  // Regularization sweep for honest train vs validation curve (80/20 deterministic split)
  const lambdas = [0.05, 0.15, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0];
  const trainIdx: number[] = [];
  const valIdx: number[] = [];
  data.forEach((_, i) => ((i % 5 === 0 ? valIdx : trainIdx).push(i)));

  const residualsByTarget = {} as Record<TargetKey, number[]>;
  const baselinesByTarget = {} as Record<TargetKey, number[]>;
  const actualsByTarget = {} as Record<TargetKey, number[]>;
  for (const t of TARGETS) {
    actualsByTarget[t.key] = data.map((s) => targetFromSample(s, t.key));
    baselinesByTarget[t.key] = data.map((s) => baselineFromSample(s, t.key));
    residualsByTarget[t.key] = actualsByTarget[t.key].map((v, i) => v - baselinesByTarget[t.key][i]);
  }

  // Compute normalized loss curve on Gain + S11 residuals
  const lossCurve: EpochPoint[] = lambdas.map((lam, idx) => {
    const Xtr = trainIdx.map((i) => Phi[i]);
    const Wtr = trainIdx.map((i) => sampleWeights[i]);
    let trLoss = 0;
    let vaLoss = 0;
    for (const key of ["gainDbi", "s11Db", "bandwidthFrac"] as TargetKey[]) {
      const ytr = trainIdx.map((i) => residualsByTarget[key][i]);
      const w = fitRidge(Xtr, ytr, lam, Wtr);
      const scale = key === "s11Db" ? 9 : key === "bandwidthFrac" ? 4 : 1;
      for (const i of trainIdx) trLoss += ((dot(Phi[i], w) - residualsByTarget[key][i]) ** 2) / scale;
      for (const i of valIdx) vaLoss += ((dot(Phi[i], w) - residualsByTarget[key][i]) ** 2) / scale;
    }
    return {
      step: idx + 1,
      lambda: lam,
      trainLoss: round(trLoss / Math.max(1, trainIdx.length * 3), 4),
      valLoss: round(vaLoss / Math.max(1, valIdx.length * 3), 4),
    };
  });

  // Select lambda with lowest validation loss (unless user overrides)
  const bestPoint = lossCurve.reduce((a, b) => (b.valLoss < a.valLoss ? b : a));
  const bestLambda = lambdaOverride ?? bestPoint.lambda;

  // Evaluate 5-fold cross-validation metrics using bestLambda
  const metrics: TargetMetric[] = TARGETS.map(({ key, label, unit }) => {
    const preds = new Array(data.length).fill(0);
    const folds = 5;
    for (let fold = 0; fold < folds; fold++) {
      const fTrain = data.map((_, i) => i).filter((i) => i % folds !== fold);
      const fVal = data.map((_, i) => i).filter((i) => i % folds === fold);
      const w = fitRidge(
        fTrain.map((i) => Phi[i]),
        fTrain.map((i) => residualsByTarget[key][i]),
        bestLambda,
        fTrain.map((i) => sampleWeights[i]),
      );
      for (const i of fVal) {
        preds[i] = baselinesByTarget[key][i] + dot(Phi[i], w);
      }
    }
    const actual = actualsByTarget[key];
    const base = baselinesByTarget[key];
    let absErr = 0;
    let baseAbsErr = 0;
    let sqErr = 0;
    for (let i = 0; i < data.length; i++) {
      const e = Math.abs(actual[i] - preds[i]);
      absErr += e;
      baseAbsErr += Math.abs(actual[i] - base[i]);
      sqErr += e * e;
    }
    return {
      key,
      label,
      unit,
      mae: round(absErr / data.length, 3),
      rmse: round(Math.sqrt(sqErr / data.length), 3),
      r2: round(r2Score(actual, preds), 3),
      baselineMae: round(baseAbsErr / data.length, 3),
    };
  });

  // Fit final production weights on all samples
  const weights = {} as Record<TargetKey, number[]>;
  for (const t of TARGETS) {
    weights[t.key] = fitRidge(Phi, residualsByTarget[t.key], bestLambda, sampleWeights);
  }

  const topologyCounts: Record<string, number> = {};
  const substrateCounts: Record<string, number> = {};
  let userSamples = 0;
  for (const s of data) {
    if (s.source !== "base") userSamples++;
    topologyCounts[s.antennaType] = (topologyCounts[s.antennaType] || 0) + 1;
    substrateCounts[s.substrate] = (substrateCounts[s.substrate] || 0) + 1;
  }

  return {
    version: MODEL_VERSION,
    architecture: "Residual Ridge + RBF Surrogate (Physics + Learned Delta)",
    trainedAt: new Date().toISOString(),
    totalSamples: data.length,
    baseSamples: data.length - userSamples,
    userSamples,
    featureCount: rawX[0].length,
    lambda: bestLambda,
    mean,
    std,
    centers,
    gamma,
    weights,
    metrics,
    overallR2: round(metrics.reduce((s, m) => s + m.r2, 0) / metrics.length, 3),
    lossCurve,
    topologyCounts,
    substrateCounts,
  };
}

let cachedModelKey = "";
let cachedModel: TrainedModelState | null = null;

export function getOrTrainModel(forceRetrain = false): { model: TrainedModelState; samples: TrainingSample[] } {
  const samples = getAllTrainingSamples();
  const key = `${samples.length}:${samples[0]?.id || ""}:${samples.filter((s) => s.source !== "base").length}`;
  if (!forceRetrain && cachedModel && cachedModelKey === key) {
    return { model: cachedModel, samples };
  }
  const model = trainSurrogateModel(samples);
  cachedModel = model;
  cachedModelKey = key;
  return { model, samples };
}

// ---------- Prediction ----------
export function predictWithTrainedModel(design: DesignInput | Design): SurrogatePrediction {
  const { model, samples } = getOrTrainModel();
  const sim = simulateDesign(design);
  const xRaw = encodeFeatures(design);
  const xStd = xRaw.map((v, i) => (v - model.mean[i]) / (model.std[i] || 1));
  const phi = buildBasis(xStd, model.centers, model.gamma);

  const baseGain = sim.gain;
  const baseS11 = sim.s11;
  const baseBwFrac = (sim.bandwidthGhz / Math.max(0.05, design.frequencyGhz)) * 100;
  const baseEff = sim.efficiency * 100;
  const baseBeam = sim.beamwidth;

  const predGain = round(clamp(baseGain + dot(phi, model.weights.gainDbi), -2, 26), 2);
  const predS11 = round(clamp(baseS11 + dot(phi, model.weights.s11Db), -42, -4), 2);
  const predBwFrac = clamp(baseBwFrac + dot(phi, model.weights.bandwidthFrac), 0.5, 95);
  const predBwGhz = round((predBwFrac / 100) * design.frequencyGhz, 4);
  const predEff = round(clamp((baseEff + dot(phi, model.weights.efficiency)) / 100, 0.25, 0.99), 4);
  const predBeam = round(clamp(baseBeam + dot(phi, model.weights.beamwidthDeg), 12, 135), 1);

  const gamma = Math.pow(10, predS11 / 20);
  const predVswr = round((1 + gamma) / Math.max(0.01, 1 - gamma), 3);
  const mismatchLoss = 10 * Math.log10(Math.max(0.01, 1 - gamma * gamma));
  const realizedGainDbi = round(predGain + mismatchLoss, 2);

  // Compute nearest neighbors in standardized feature space for explainability & confidence
  const scored = samples.map((s) => {
    const sx = encodeFeatures(s).map((v, i) => (v - model.mean[i]) / (model.std[i] || 1));
    let d2 = 0;
    for (let i = 0; i < sx.length; i++) d2 += (xStd[i] - sx[i]) ** 2;
    return { sample: s, dist: Math.sqrt(d2) };
  });
  scored.sort((a, b) => a.dist - b.dist);
  const nearest = scored.slice(0, 3).map(({ sample, dist }) => ({
    label: sample.label,
    antennaType: sample.antennaType,
    frequencyGhz: sample.frequencyGhz,
    distance: round(dist, 2),
    source: sample.source,
  }));
  const minDist = scored[0]?.dist ?? 5;
  const confidence = round(clamp(Math.exp(-minDist * 0.22), 0.35, 0.98), 2);

  return {
    gainDbi: predGain,
    s11Db: predS11,
    vswr: predVswr,
    bandwidthGhz: predBwGhz,
    efficiency: predEff,
    beamwidthDeg: predBeam,
    realizedGainDbi,
    deltas: {
      gainDbi: round(predGain - baseGain, 2),
      s11Db: round(predS11 - baseS11, 2),
      bandwidthGhz: round(predBwGhz - sim.bandwidthGhz, 4),
      efficiency: round(predEff - sim.efficiency, 4),
      beamwidthDeg: round(predBeam - baseBeam, 1),
    },
    confidence,
    nearestSamples: nearest,
    userSamplesUsed: model.userSamples,
    totalSamplesUsed: model.totalSamples,
  };
}

// Parse CSV or JSON training dataset uploaded by the user
export function parseTrainingDataset(text: string, fileName: string): TrainingSample[] {
  const now = new Date().toISOString();
  const trimmed = text.trim();
  if (!trimmed) return [];
  if (fileName.toLowerCase().endsWith(".json") || trimmed.startsWith("[") || trimmed.startsWith("{")) {
    const parsed = JSON.parse(trimmed);
    const arr = Array.isArray(parsed) ? parsed : Array.isArray(parsed.samples) ? parsed.samples : [parsed];
    return arr
      .filter((r: Record<string, unknown>) => Number(r.frequencyGhz) > 0)
      .map((r: Record<string, unknown>, i: number) => ({
        id: `imp-${Date.now()}-${i}`,
        label: String(r.label || r.name || `${r.antennaType || "Patch"} ${r.frequencyGhz}GHz`),
        source: "imported" as const,
        antennaType: ANTENNAS.some((a) => a.id === r.antennaType) ? String(r.antennaType) : "Patch",
        frequencyGhz: clamp(Number(r.frequencyGhz) || 2.4, 0.1, 40),
        substrate: String(r.substrate || "FR4"),
        dielectric: clamp(Number(r.dielectric ?? r.er) || 4.4, 1, 30),
        thicknessMm: clamp(Number(r.thicknessMm ?? r.h) || 1.6, 0.05, 10),
        feedType: String(r.feedType || "Inset Feed"),
        polarization: String(r.polarization || "Linear"),
        gainDbi: Number(r.gainDbi ?? r.gain) || 6.5,
        s11Db: Number(r.s11Db ?? r.s11) || -18,
        vswr: Number(r.vswr) || 1.29,
        bandwidthGhz: Number(r.bandwidthGhz ?? r.bw) || 0.1,
        efficiency: Number(r.efficiency ?? 0.8) > 1 ? Number(r.efficiency) / 100 : Number(r.efficiency ?? 0.8),
        beamwidthDeg: Number(r.beamwidthDeg ?? r.hpbw) || 70,
        notes: r.notes ? String(r.notes) : undefined,
        createdAt: now,
      }));
  }
  // CSV format
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#"));
  if (lines.length < 2) return [];
  const header = lines[0].split(",").map((h) => h.trim().toLowerCase());
  const idx = (...keys: string[]) => header.findIndex((h) => keys.some((k) => h.includes(k)));
  const iType = idx("type", "topology", "antenna");
  const iFreq = idx("freq", "f0");
  const iSub = idx("sub", "material");
  const iEr = idx("er", "dielectric", "perm");
  const iH = idx("thick", "height", "h_mm");
  const iFeed = idx("feed");
  const iPol = idx("pol");
  const iGain = idx("gain");
  const iS11 = idx("s11", "return");
  const iBw = idx("bw", "band");
  const iEff = idx("eff");
  const iBeam = idx("beam", "hpbw");
  const iLabel = idx("label", "name");
  if (iFreq < 0) return [];
  const out: TrainingSample[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    const f = Number(cols[iFreq]);
    if (!Number.isFinite(f) || f < 0.05) continue;
    const rawType = cols[iType] || "Patch";
    const matched = ANTENNAS.find((a) => rawType.toLowerCase().includes(a.id.toLowerCase()))?.id || "Patch";
    const s11 = iS11 >= 0 && Number.isFinite(Number(cols[iS11])) ? Number(cols[iS11]) : -18;
    const g = Math.pow(10, Math.min(-0.1, s11) / 20);
    const effRaw = iEff >= 0 ? Number(cols[iEff]) : 0.85;
    out.push({
      id: `imp-${Date.now()}-${i}`,
      label: (iLabel >= 0 && cols[iLabel]) || `${matched} ${f}GHz`,
      source: "imported",
      antennaType: matched,
      frequencyGhz: clamp(f, 0.1, 40),
      substrate: (iSub >= 0 && cols[iSub]) || "FR4",
      dielectric: iEr >= 0 && Number.isFinite(Number(cols[iEr])) ? clamp(Number(cols[iEr]), 1, 30) : 4.4,
      thicknessMm: iH >= 0 && Number.isFinite(Number(cols[iH])) ? clamp(Number(cols[iH]), 0.05, 10) : 1.6,
      feedType: (iFeed >= 0 && cols[iFeed]) || "Inset Feed",
      polarization: (iPol >= 0 && cols[iPol]) || "Linear",
      gainDbi: iGain >= 0 && Number.isFinite(Number(cols[iGain])) ? Number(cols[iGain]) : 6.5,
      s11Db: s11,
      vswr: round((1 + g) / Math.max(0.01, 1 - g), 3),
      bandwidthGhz: iBw >= 0 && Number.isFinite(Number(cols[iBw])) ? Number(cols[iBw]) : 0.1,
      efficiency: effRaw > 1 ? clamp(effRaw / 100, 0.1, 0.99) : clamp(effRaw || 0.85, 0.1, 0.99),
      beamwidthDeg: iBeam >= 0 && Number.isFinite(Number(cols[iBeam])) ? Number(cols[iBeam]) : 70,
      createdAt: now,
    });
  }
  return out;
}

export function exportTrainingDatasetCsv(samples: TrainingSample[]): string {
  const header =
    "label,source,antennaType,frequencyGhz,substrate,dielectric,thicknessMm,feedType,polarization,gainDbi,s11Db,vswr,bandwidthGhz,efficiency,beamwidthDeg";
  const rows = samples.map((s) =>
    [
      `"${s.label.replace(/"/g, '""')}"`,
      s.source,
      s.antennaType,
      s.frequencyGhz,
      `"${s.substrate}"`,
      s.dielectric,
      s.thicknessMm,
      `"${s.feedType}"`,
      `"${s.polarization}"`,
      s.gainDbi,
      s.s11Db,
      s.vswr,
      s.bandwidthGhz,
      s.efficiency,
      s.beamwidthDeg,
    ].join(","),
  );
  return [header, ...rows].join("\n");
}
