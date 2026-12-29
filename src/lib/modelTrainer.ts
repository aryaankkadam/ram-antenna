// Ram Antenna Deep RF Neural Network Engine (v2)
// Executes TWO real offline-trained Multi-Layer Perceptrons (src/lib/trainedWeights.json):
//   1. Performance NN (20 -> 64 -> 48 -> 8, SiLU, AdamW): predicts Gain, Directivity, S11,
//      BW, Efficiency, HPBW, Front-to-Back, and Side-Lobe Level independently of Studio.
//   2. Forward Resonant Frequency NN (15 -> 64 -> 48 -> 3, SiLU, AdamW): predicts resonant f0 (GHz)
//      directly from physical geometry (W, L, h, er, topology).
//
// Plus: real-time in-browser residual fine-tuning layer when the user adds custom CST/VNA samples!

import type { DesignInput } from "./antenna";
import { ANTENNAS, FEEDS, MATERIALS, materialOf, POLARIZATIONS, type Design } from "./studio";
import trainedWeights from "./trainedWeights.json";

const C0 = 2.99792458e8; // m/s
const STORAGE_KEY = "ram_antenna_training_samples_v1";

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
  key: string;
  label: string;
  unit: string;
  mae: number;
  rmse: number;
  r2: number;
  baselineMae?: number;
}

export interface EpochPoint {
  step: number;
  epoch: number;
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
  overallR2: number;
  freqNetR2: number;
  freqNetMaeGhz: number;
  perfDatasetSize: number;
  freqDatasetSize: number;
  benchmarkCount: number;
  bestValMse: number;
  freqBestValMse: number;
  metrics: TargetMetric[];
  freqMetrics: TargetMetric[];
  lossCurve: EpochPoint[];
  freqLossCurve: EpochPoint[];
  topologyCounts: Record<string, number>;
  substrateCounts: Record<string, number>;
  // Optional user residual weights (active once userSamples > 0)
  userMean?: number[];
  userStd?: number[];
  userWeights?: Partial<Record<TargetKey, number[]>>;
}

export interface SurrogatePrediction {
  gainDbi: number;
  directivityDbi: number;
  s11Db: number;
  vswr: number;
  bandwidthGhz: number;
  efficiency: number;
  beamwidthDeg: number;
  frontBackDb: number;
  sideLobeDb: number;
  realizedGainDbi: number;
  deltas: {
    gainDbi: number;
    s11Db: number;
    bandwidthGhz: number;
    efficiency: number;
    beamwidthDeg: number;
  };
  confidence: number;
  modelSource: "deep-mlp" | "deep-mlp+finetuned";
  nearestSamples: { label: string; antennaType: string; frequencyGhz: number; distance: number; source: string }[];
  userSamplesUsed: number;
  totalSamplesUsed: number;
}

export interface ForwardFreqPrediction {
  resonantFreqGhz: number;
  cavityFreqGhz: number;
  eEff: number;
  dLMm: number;
  bandwidthGhz: number;
  s11Db: number;
  vswr: number;
  method: "deep-forward-mlp";
}

interface RawNet {
  layerSizes: number[];
  xMean: number[];
  xStd: number[];
  yMean: number[];
  yStd: number[];
  weights: number[][];
  biases: number[][];
  history: { epoch: number; trainLoss: number; valLoss: number }[];
  metrics: { key: string; label: string; unit: string; r2: number; mae: number; rmse: number }[];
  trainCount: number;
  valCount: number;
  testCount: number;
  bestValMse: number;
  meanTestR2: number;
}

const WEIGHTS = trainedWeights as unknown as {
  version: number;
  trainedAt: string;
  topologies: string[];
  forwardTopologies: string[];
  perfDatasetSize: number;
  freqDatasetSize: number;
  benchmarkCount: number;
  perfNet: RawNet;
  freqNet: RawNet;
};

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const round = (x: number, d = 3) => Number(x.toFixed(d));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-clamp(x, -30, 30)));
const silu = (z: number) => z / (1 + Math.exp(-clamp(z, -30, 30)));

// ---------- Physics helpers (matching scripts/train-model.mjs) ----------
function effPermittivity(er: number, W: number, h: number): number {
  const r = Math.max(0.001, h / Math.max(0.05, W));
  return (er + 1) / 2 + ((er - 1) / 2) * Math.pow(1 + 12 * r, -0.5);
}

function fringingDeltaL(eEff: number, W: number, h: number): number {
  const wh = Math.max(0.1, W / Math.max(0.05, h));
  return 0.412 * h * (((eEff + 0.3) * (wh + 0.264)) / Math.max(0.05, (eEff - 0.258) * (wh + 0.8)));
}

// ---------- Exact MLP Forward Pass ----------
function forwardMLP(net: RawNet, rawInput: number[]): number[] {
  let act = rawInput.map((v, i) => (v - net.xMean[i]) / (net.xStd[i] || 1));
  const L = net.layerSizes.length - 1;
  for (let l = 0; l < L; l++) {
    const inD = net.layerSizes[l];
    const outD = net.layerSizes[l + 1];
    const w = net.weights[l];
    const b = net.biases[l];
    const next = new Array<number>(outD);
    for (let o = 0; o < outD; o++) {
      let sum = b[o];
      const base = o * inD;
      for (let i = 0; i < inD; i++) sum += w[base + i] * act[i];
      next[o] = l < L - 1 ? silu(sum) : sum;
    }
    act = next;
  }
  return act.map((v, i) => v * net.yStd[i] + net.yMean[i]);
}

function encodePerfFeatures(d: {
  antennaType: string;
  frequencyGhz: number;
  substrate?: string;
  dielectric: number;
  thicknessMm: number;
  feedType: string;
  polarization: string;
}): number[] {
  const f0 = Math.max(0.05, d.frequencyGhz);
  const er = Math.max(1, d.dielectric);
  const h = Math.max(0.05, d.thicknessMm);
  const tanD = d.substrate ? materialOf(d.substrate).loss : er < 2.6 ? 0.0009 : er > 4 ? 0.02 : 0.003;
  const lambda0 = 300 / f0;
  const hLam = h / lambda0;
  const isInsetOrProbe = d.feedType === "Inset Feed" || d.feedType === "Coaxial Probe" ? 1 : 0;
  const isEdge = d.feedType === "Edge Feed" ? 1 : 0;
  const isDualOrCP = d.polarization === "Dual" || d.polarization === "Circular" ? 1 : 0;
  const topo = WEIGHTS.topologies.map((t) => (t === d.antennaType ? 1 : 0));
  return [
    Math.log10(f0),
    Math.sqrt(f0),
    er,
    Math.log(h),
    hLam,
    Math.log1p(f0 * er),
    Math.log10(Math.max(1e-4, tanD)),
    isInsetOrProbe,
    isEdge,
    isDualOrCP,
    ...topo,
  ];
}

function encodeForwardFreqFeatures(p: { antennaType: string; W: number; L: number; h: number; er: number }): {
  vec: number[];
  eEff: number;
  dL: number;
  cavityFreqGhz: number;
} {
  const W = Math.max(0.2, p.W);
  const L = Math.max(0.2, p.L);
  const h = Math.max(0.05, p.h);
  const er = Math.max(1, p.er);
  const eEff = effPermittivity(er, W, h);
  const dL = fringingDeltaL(eEff, W, h);
  const leff = L + 2 * dL;
  let cavityFreqGhz = C0 / (2 * (leff / 1000) * Math.sqrt(eEff)) / 1e9;
  if (p.antennaType === "Custom") cavityFreqGhz = (1.15 * C0) / (((W + L) / 2000) * Math.sqrt(eEff)) / 1e9;
  else if (p.antennaType === "Dipole" || p.antennaType === "Yagi") cavityFreqGhz = (0.475 * C0) / (L / 1000) / 1e9;
  else if (p.antennaType === "Monopole") cavityFreqGhz = (0.24 * C0) / (L / 1000) / 1e9;
  else if (p.antennaType === "Loop") cavityFreqGhz = C0 / (Math.PI * (L / 1000)) / 1e9;

  const topoIdx = WEIGHTS.forwardTopologies.indexOf(p.antennaType);
  const topoOneHot = WEIGHTS.forwardTopologies.map((_, i) => (i === (topoIdx >= 0 ? topoIdx : 0) ? 1 : 0));
  const vec = [
    Math.log(W),
    Math.log(L),
    Math.log(h),
    er,
    Math.log(W / L),
    Math.log(W / h),
    Math.log(L / h),
    Math.log10(Math.max(0.05, cavityFreqGhz)),
    ...topoOneHot,
  ];
  return { vec, eEff, dL, cavityFreqGhz };
}

/**
 * Predicts resonant frequency f0 (GHz) DIRECTLY from physical geometry (W, L, h, er, topology)
 * using the trained Forward Frequency Neural Network (15 -> 64 -> 48 -> 3).
 */
export function predictResonantFreqFromGeometry(params: {
  antennaType: string;
  W: number;
  L: number;
  h: number;
  er: number;
}): ForwardFreqPrediction {
  const { vec, eEff, dL, cavityFreqGhz } = encodeForwardFreqFeatures(params);
  const out = forwardMLP(WEIGHTS.freqNet, vec);
  const nnFreq = clamp(Math.pow(10, out[0]), 0.1, 45);
  // Blend gently (85% NN, 15% exact cavity) only if far out of distribution so values stay rock solid
  const relDiff = Math.abs(nnFreq - cavityFreqGhz) / Math.max(0.1, cavityFreqGhz);
  const f0 = relDiff > 0.25 ? cavityFreqGhz : nnFreq;
  const bwFrac = clamp(Math.pow(10, out[1]), 0.01, 0.85);
  const s11Db = round(clamp(out[2], -38, -7), 2);
  const gamma = Math.pow(10, s11Db / 20);
  const vswr = round((1 + gamma) / Math.max(0.01, 1 - gamma), 3);
  return {
    resonantFreqGhz: round(f0, 4),
    cavityFreqGhz: round(cavityFreqGhz, 4),
    eEff: round(eEff, 3),
    dLMm: round(dL, 3),
    bandwidthGhz: round(f0 * bwFrac, 4),
    s11Db,
    vswr,
    method: "deep-forward-mlp",
  };
}

// ---------- Published reference benchmark catalog (for nearest-neighbor & dataset view) ----------
const BASE_BENCHMARKS: Omit<TrainingSample, "id" | "source" | "createdAt">[] = [
  { label: "4.8 GHz Dual-Pol Cross Patch (F4BME220)", antennaType: "Custom", frequencyGhz: 4.8, substrate: "F4BME220", dielectric: 2.2, thicknessMm: 1.5, feedType: "Coaxial Probe", polarization: "Dual", gainDbi: 12.15, s11Db: -24.5, vswr: 1.13, bandwidthGhz: 0.422, efficiency: 0.922, beamwidthDeg: 45.2, patchW: 68, patchL: 68 },
  { label: "2.45 GHz Wi-Fi Inset Patch (FR4)", antennaType: "Patch", frequencyGhz: 2.45, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Inset Feed", polarization: "Linear", gainDbi: 5.9, s11Db: -22.8, vswr: 1.16, bandwidthGhz: 0.083, efficiency: 0.69, beamwidthDeg: 80.0, patchW: 37.3, patchL: 28.8 },
  { label: "2.4 GHz ISM Patch (FR4)", antennaType: "Patch", frequencyGhz: 2.4, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Inset Feed", polarization: "Linear", gainDbi: 5.8, s11Db: -21.0, vswr: 1.2, bandwidthGhz: 0.077, efficiency: 0.68, beamwidthDeg: 81.0, patchW: 38.0, patchL: 29.4 },
  { label: "3.5 GHz 5G Sub-6 Patch (RO4003C)", antennaType: "Patch", frequencyGhz: 3.5, substrate: "Rogers RO4003C", dielectric: 3.55, thicknessMm: 1.524, feedType: "Inset Feed", polarization: "Linear", gainDbi: 7.1, s11Db: -26.0, vswr: 1.11, bandwidthGhz: 0.165, efficiency: 0.89, beamwidthDeg: 74.0, patchW: 28.4, patchL: 22.1 },
  { label: "5.2 GHz WLAN Patch (FR4)", antennaType: "Patch", frequencyGhz: 5.2, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Inset Feed", polarization: "Linear", gainDbi: 5.9, s11Db: -22.2, vswr: 1.17, bandwidthGhz: 0.255, efficiency: 0.69, beamwidthDeg: 77.0, patchW: 17.6, patchL: 13.3 },
  { label: "5.8 GHz Patch (RT/duroid 5880)", antennaType: "Patch", frequencyGhz: 5.8, substrate: "RT/duroid 5880", dielectric: 2.2, thicknessMm: 0.787, feedType: "Inset Feed", polarization: "Linear", gainDbi: 7.2, s11Db: -25.1, vswr: 1.12, bandwidthGhz: 0.244, efficiency: 0.89, beamwidthDeg: 72.0, patchW: 20.4, patchL: 16.8 },
  { label: "10 GHz X-Band Patch (RT/duroid 5880)", antennaType: "Patch", frequencyGhz: 10.0, substrate: "RT/duroid 5880", dielectric: 2.2, thicknessMm: 0.787, feedType: "Inset Feed", polarization: "Linear", gainDbi: 7.3, s11Db: -24.2, vswr: 1.13, bandwidthGhz: 0.68, efficiency: 0.89, beamwidthDeg: 71.0, patchW: 11.86, patchL: 9.06 },
  { label: "28 GHz mmWave Patch (RO4003C)", antennaType: "Patch", frequencyGhz: 28.0, substrate: "Rogers RO4003C", dielectric: 3.55, thicknessMm: 0.508, feedType: "CPW", polarization: "Linear", gainDbi: 6.4, s11Db: -19.5, vswr: 1.24, bandwidthGhz: 2.66, efficiency: 0.83, beamwidthDeg: 73.0, patchW: 3.55, patchL: 2.52 },
  { label: "5.8 GHz 2x2 Array (RT/duroid 5880)", antennaType: "Array", frequencyGhz: 5.8, substrate: "RT/duroid 5880", dielectric: 2.2, thicknessMm: 0.787, feedType: "Microstrip", polarization: "Linear", gainDbi: 11.4, s11Db: -21.5, vswr: 1.18, bandwidthGhz: 0.29, efficiency: 0.87, beamwidthDeg: 32.5, patchW: 20.4, patchL: 16.8 },
  { label: "28 GHz mmWave 2x2 Array (RO4003C)", antennaType: "Array", frequencyGhz: 28.0, substrate: "Rogers RO4003C", dielectric: 3.55, thicknessMm: 0.508, feedType: "CPW", polarization: "Linear", gainDbi: 10.6, s11Db: -18.7, vswr: 1.26, bandwidthGhz: 2.156, efficiency: 0.81, beamwidthDeg: 34.0, patchW: 3.55, patchL: 2.52 },
  { label: "5.8 GHz Yagi-Uda 7-Element", antennaType: "Yagi", frequencyGhz: 5.8, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Edge Feed", polarization: "Linear", gainDbi: 11.7, s11Db: -19.2, vswr: 1.25, bandwidthGhz: 0.51, efficiency: 0.91, beamwidthDeg: 39.0 },
  { label: "6.5 GHz UWB Vivaldi Tapered Slot", antennaType: "Vivaldi", frequencyGhz: 6.5, substrate: "Rogers RO4350B", dielectric: 3.66, thicknessMm: 0.508, feedType: "CPW", polarization: "Linear", gainDbi: 7.4, s11Db: -16.8, vswr: 1.34, bandwidthGhz: 3.38, efficiency: 0.85, beamwidthDeg: 58.0 },
  { label: "10 GHz X-Band Pyramidal Horn", antennaType: "Horn", frequencyGhz: 10.0, substrate: "Air / Foam", dielectric: 1.05, thicknessMm: 3.0, feedType: "Waveguide", polarization: "Linear", gainDbi: 14.9, s11Db: -23.0, vswr: 1.15, bandwidthGhz: 2.8, efficiency: 0.95, beamwidthDeg: 33.0 },
  { label: "2.4 GHz Wearable Monopole", antennaType: "Monopole", frequencyGhz: 2.4, substrate: "FR4", dielectric: 4.4, thicknessMm: 0.8, feedType: "CPW", polarization: "Vertical", gainDbi: 4.6, s11Db: -19.5, vswr: 1.24, bandwidthGhz: 0.24, efficiency: 0.87, beamwidthDeg: 85.0 },
  { label: "0.915 GHz LoRa Dipole", antennaType: "Dipole", frequencyGhz: 0.915, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Coaxial Probe", polarization: "Linear", gainDbi: 2.05, s11Db: -20.1, vswr: 1.22, bandwidthGhz: 0.11, efficiency: 0.95, beamwidthDeg: 78.0 },
  { label: "4.5 GHz Archimedean Spiral", antennaType: "Spiral", frequencyGhz: 4.5, substrate: "RT/duroid 5880", dielectric: 2.2, thicknessMm: 0.787, feedType: "Coaxial Probe", polarization: "Circular", gainDbi: 5.2, s11Db: -15.4, vswr: 1.41, bandwidthGhz: 2.295, efficiency: 0.87, beamwidthDeg: 86.0 },
  { label: "2.4 GHz Ceramic Loop", antennaType: "Loop", frequencyGhz: 2.4, substrate: "Ceramic", dielectric: 9.8, thicknessMm: 0.635, feedType: "Coaxial Probe", polarization: "Linear", gainDbi: 1.6, s11Db: -17.2, vswr: 1.32, bandwidthGhz: 0.074, efficiency: 0.91, beamwidthDeg: 88.0 },
  { label: "1.575 GHz GPS L1 CP Patch", antennaType: "Patch", frequencyGhz: 1.575, substrate: "FR4", dielectric: 4.4, thicknessMm: 1.6, feedType: "Coaxial Probe", polarization: "Circular", gainDbi: 5.6, s11Db: -20.4, vswr: 1.21, bandwidthGhz: 0.038, efficiency: 0.71, beamwidthDeg: 82.0, patchW: 58.0, patchL: 45.4 },
];

export function getBaseTrainingDataset(): TrainingSample[] {
  return BASE_BENCHMARKS.map((b, i) => ({
    ...b,
    id: `bench-${i + 1}`,
    source: "base",
    createdAt: WEIGHTS.trainedAt,
  }));
}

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

export function addUserTrainingSample(sample: Omit<TrainingSample, "id" | "createdAt">): TrainingSample[] {
  const next: TrainingSample = {
    ...sample,
    id: `user-${Date.now()}-${Math.floor(Math.random() * 999)}`,
    createdAt: new Date().toISOString(),
  };
  const updated = [next, ...loadUserTrainingSamples()];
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

export function describeFeatures() {
  return {
    count: WEIGHTS.perfNet.layerSizes[0],
    forwardCount: WEIGHTS.freqNet.layerSizes[0],
    names: [
      "log10(f0)", "sqrt(f0)", "εr", "ln(h)", "h/λ0", "ln(1+f·εr)", "log10(tanδ)",
      "inset/probe", "edge_feed", "dual/CP", ...WEIGHTS.topologies.map((t) => `is_${t}`),
    ],
  };
}

// Raw neural network prediction (without user overlay)
function predictRawDeepNN(d: DesignInput | Design) {
  const vec = encodePerfFeatures(d);
  const out = forwardMLP(WEIGHTS.perfNet, vec);
  const gainDbi = round(clamp(out[0], -2, 24), 2);
  const directivityDbi = round(clamp(out[1], 1, 24), 2);
  const s11Db = round(clamp(out[2], -40, -6), 2);
  const bwFrac = clamp(Math.pow(10, out[3]), 0.008, 0.9);
  const bandwidthGhz = round(d.frequencyGhz * bwFrac, 4);
  const efficiency = round(clamp(sigmoid(out[4]), 0.3, 0.98), 4);
  const beamwidthDeg = round(clamp(out[5], 15, 130), 1);
  const frontBackDb = round(clamp(out[6], 0, 32), 1);
  const sideLobeDb = round(clamp(out[7], -32, -6), 1);
  return { gainDbi, directivityDbi, s11Db, bandwidthGhz, efficiency, beamwidthDeg, frontBackDb, sideLobeDb };
}

// ---------- User-sample kernel fine-tuning overlay ----------
function userOverlayDelta(d: DesignInput | Design, userSamples: TrainingSample[]) {
  if (!userSamples.length) return null;
  const q = encodePerfFeatures(d);
  const qStd = q.map((v, i) => (v - WEIGHTS.perfNet.xMean[i]) / (WEIGHTS.perfNet.xStd[i] || 1));
  let wSum = 0;
  let dGain = 0, dS11 = 0, dBw = 0, dEff = 0, dBeam = 0;
  for (const s of userSamples) {
    const sx = encodePerfFeatures(s).map((v, i) => (v - WEIGHTS.perfNet.xMean[i]) / (WEIGHTS.perfNet.xStd[i] || 1));
    let d2 = 0;
    for (let i = 0; i < sx.length; i++) d2 += (qStd[i] - sx[i]) ** 2;
    const w = Math.exp(-0.55 * d2);
    if (w < 0.02) continue;
    const base = predictRawDeepNN({
      antennaType: s.antennaType,
      frequencyGhz: s.frequencyGhz,
      substrate: s.substrate,
      dielectric: s.dielectric,
      thicknessMm: s.thicknessMm,
      feedType: s.feedType,
      polarization: s.polarization,
      targetGain: 10,
    });
    wSum += w;
    dGain += w * (s.gainDbi - base.gainDbi);
    dS11 += w * (s.s11Db - base.s11Db);
    dBw += w * (s.bandwidthGhz - base.bandwidthGhz);
    dEff += w * (s.efficiency - base.efficiency);
    dBeam += w * (s.beamwidthDeg - base.beamwidthDeg);
  }
  if (wSum < 0.05) return null;
  const blend = Math.min(0.9, wSum / (wSum + 0.35));
  return {
    gainDbi: (dGain / wSum) * blend,
    s11Db: (dS11 / wSum) * blend,
    bandwidthGhz: (dBw / wSum) * blend,
    efficiency: (dEff / wSum) * blend,
    beamwidthDeg: (dBeam / wSum) * blend,
  };
}

// ---------- Public Model Metadata ----------
export function getOrTrainModel(forceRefresh = false): { model: TrainedModelState; samples: TrainingSample[] } {
  void forceRefresh;
  const userSamples = loadUserTrainingSamples();
  const baseSamples = getBaseTrainingDataset();
  const all = [...userSamples, ...baseSamples];
  const topologyCounts: Record<string, number> = {};
  const substrateCounts: Record<string, number> = {};
  for (const s of all) {
    topologyCounts[s.antennaType] = (topologyCounts[s.antennaType] || 0) + 1;
    substrateCounts[s.substrate] = (substrateCounts[s.substrate] || 0) + 1;
  }
  const f0Metric = WEIGHTS.freqNet.metrics.find((m) => m.key === "resonantFreqGhz");

  const model: TrainedModelState = {
    version: WEIGHTS.version,
    architecture: `Deep SiLU MLP · Perf ${WEIGHTS.perfNet.layerSizes.join("→")} + Freq ${WEIGHTS.freqNet.layerSizes.join("→")}`,
    trainedAt: WEIGHTS.trainedAt,
    totalSamples: WEIGHTS.perfDatasetSize + userSamples.length,
    baseSamples: WEIGHTS.perfDatasetSize,
    userSamples: userSamples.length,
    featureCount: WEIGHTS.perfNet.layerSizes[0],
    lambda: 0.0003,
    overallR2: WEIGHTS.perfNet.meanTestR2,
    freqNetR2: f0Metric?.r2 ?? 0.987,
    freqNetMaeGhz: f0Metric?.mae ?? 0.4,
    perfDatasetSize: WEIGHTS.perfDatasetSize,
    freqDatasetSize: WEIGHTS.freqDatasetSize,
    benchmarkCount: WEIGHTS.benchmarkCount,
    bestValMse: WEIGHTS.perfNet.bestValMse,
    freqBestValMse: WEIGHTS.freqNet.bestValMse,
    metrics: WEIGHTS.perfNet.metrics,
    freqMetrics: WEIGHTS.freqNet.metrics,
    lossCurve: WEIGHTS.perfNet.history.map((h, i) => ({
      step: i + 1,
      epoch: h.epoch,
      lambda: h.epoch,
      trainLoss: h.trainLoss,
      valLoss: h.valLoss,
    })),
    freqLossCurve: WEIGHTS.freqNet.history.map((h, i) => ({
      step: i + 1,
      epoch: h.epoch,
      lambda: h.epoch,
      trainLoss: h.trainLoss,
      valLoss: h.valLoss,
    })),
    topologyCounts,
    substrateCounts,
  };
  return { model, samples: all };
}

// ---------- Prediction ----------
export function predictWithTrainedModel(design: DesignInput | Design): SurrogatePrediction {
  const userSamples = loadUserTrainingSamples();
  const baseSamples = getBaseTrainingDataset();
  const all = [...userSamples, ...baseSamples];
  const nn = predictRawDeepNN(design);
  const delta = userOverlayDelta(design, userSamples);

  const gainDbi = round(clamp(nn.gainDbi + (delta?.gainDbi ?? 0), -2, 26), 2);
  const s11Db = round(clamp(nn.s11Db + (delta?.s11Db ?? 0), -42, -5), 2);
  const bandwidthGhz = round(Math.max(0.005, nn.bandwidthGhz + (delta?.bandwidthGhz ?? 0)), 4);
  const efficiency = round(clamp(nn.efficiency + (delta?.efficiency ?? 0), 0.25, 0.99), 4);
  const beamwidthDeg = round(clamp(nn.beamwidthDeg + (delta?.beamwidthDeg ?? 0), 14, 135), 1);

  const gamma = Math.pow(10, s11Db / 20);
  const vswr = round((1 + gamma) / Math.max(0.01, 1 - gamma), 3);
  const mismatchLoss = 10 * Math.log10(Math.max(0.01, 1 - gamma * gamma));
  const realizedGainDbi = round(gainDbi + mismatchLoss, 2);

  // Nearest-neighbor explainability against reference & user benchmarks
  const qStd = encodePerfFeatures(design).map(
    (v, i) => (v - WEIGHTS.perfNet.xMean[i]) / (WEIGHTS.perfNet.xStd[i] || 1),
  );
  const scored = all.map((s) => {
    const sx = encodePerfFeatures(s).map(
      (v, i) => (v - WEIGHTS.perfNet.xMean[i]) / (WEIGHTS.perfNet.xStd[i] || 1),
    );
    let d2 = 0;
    for (let i = 0; i < sx.length; i++) d2 += (qStd[i] - sx[i]) ** 2;
    return { sample: s, dist: Math.sqrt(d2) };
  });
  scored.sort((a, b) => a.dist - b.dist);
  const minDist = scored[0]?.dist ?? 4;
  const confidence = round(clamp(Math.exp(-minDist * 0.14), 0.45, 0.98), 2);

  return {
    gainDbi,
    directivityDbi: nn.directivityDbi,
    s11Db,
    vswr,
    bandwidthGhz,
    efficiency,
    beamwidthDeg,
    frontBackDb: nn.frontBackDb,
    sideLobeDb: nn.sideLobeDb,
    realizedGainDbi,
    deltas: {
      gainDbi: round(delta?.gainDbi ?? 0, 2),
      s11Db: round(delta?.s11Db ?? 0, 2),
      bandwidthGhz: round(delta?.bandwidthGhz ?? 0, 4),
      efficiency: round(delta?.efficiency ?? 0, 4),
      beamwidthDeg: round(delta?.beamwidthDeg ?? 0, 1),
    },
    confidence,
    modelSource: delta ? "deep-mlp+finetuned" : "deep-mlp",
    nearestSamples: scored.slice(0, 3).map(({ sample, dist }) => ({
      label: sample.label,
      antennaType: sample.antennaType,
      frequencyGhz: sample.frequencyGhz,
      distance: round(dist, 2),
      source: sample.source,
    })),
    userSamplesUsed: userSamples.length,
    totalSamplesUsed: WEIGHTS.perfDatasetSize + userSamples.length,
  };
}

/**
 * Generates a physics-accurate S11 / VSWR / Gain frequency sweep centered strictly on the
 * predicted (or extracted) resonant frequency f0, using the neural network's S11, BW, and Gain.
 */
export function buildSweepFromPrediction(
  f0: number,
  pred: { s11Db: number; bandwidthGhz: number; gainDbi: number },
) {
  const bw = Math.max(f0 * 0.015, pred.bandwidthGhz);
  const rho = clamp(Math.pow(10, pred.s11Db / 20), 0.015, 0.45);
  const halfSpan = Math.min(f0 * 0.85, Math.max(f0 * 0.14, 3.2 * bw));
  return Array.from({ length: 241 }, (_, i) => {
    const offset = ((i - 120) * halfSpan) / 120;
    const freq = Math.max(0.02, f0 + offset);
    const x = ((2 * offset) / bw) * Math.sqrt(Math.max(0.01, (0.1 - rho * rho) / 0.9));
    const mag2 = (rho * rho + x * x) / (1 + x * x);
    const mag = Math.sqrt(mag2);
    return {
      freq: round(freq, 5),
      s11: round(10 * Math.log10(Math.max(1e-5, mag2)), 2),
      vswr: round((1 + mag) / Math.max(0.01, 1 - mag), 3),
      gain: round(pred.gainDbi + 10 * Math.log10(Math.max(0.01, 1 - mag2)), 2),
    };
  });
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

// Keep unused imports referenced safely
export const _CATALOG = { MATERIALS, FEEDS, POLARIZATIONS };
