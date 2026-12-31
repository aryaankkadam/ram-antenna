// Client-side helpers to talk directly to the Shri Ram APS Local Bridge on the user's PC.
import type { TouchstoneResult } from "./touchstone";

export const DEFAULT_BRIDGE_URL = "http://127.0.0.1:8765";

export type Solver = "matlab" | "cst";
export type LinkTarget = Solver | "both";
export type Pair = { address: string; code: string };
export interface DeviceInfo {
  installed: boolean;
  connected?: boolean;
  version?: string | null;
  method?: string;
  batch?: boolean;
  busy?: boolean;
  error?: string;
}
export interface BridgeHealth {
  ok: boolean;
  realBridge: boolean;
  bridgeVersion: string;
  hostname: string;
  matlab: DeviceInfo;
  cst: DeviceInfo;
}
export interface Connection {
  ok: boolean;
  real: boolean;
  version?: string;
  method?: string;
  batch?: boolean;
  note?: string;
}
export interface RunResult {
  ok: boolean;
  real: boolean;
  submittedScript?: string;
  submittedName?: string;
  images?: string[];
  jobDir?: string;
  output?: string;
  durationSec?: number;
  summary?: string;
  log?: string[];
  s11?: { freq: number; s11: number }[];
  s22?: { freq: number; s11: number }[];
  farfield?: { theta: number; db: number }[];
  frequency?: number;
  port?: string;
  quantity?: string;
  jobId?: string;
}

export class BridgeFailure extends Error {
  constructor(
    message: string,
    readonly failure: "offline" | "unpaired" | "timeout" | "request" | "application" = "application",
  ) {
    super(message);
  }
}

export function localBridgeAddress(value: string) {
  let url: URL;
  try {
    url = new URL(value.trim());
  } catch {
    throw new BridgeFailure("Enter a valid local address, like http://127.0.0.1:8765.", "request");
  }
  if (
    url.protocol !== "http:" ||
    !["127.0.0.1", "localhost"].includes(url.hostname) ||
    !url.port ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== "/"
  ) {
    throw new BridgeFailure(
      "Use a loopback HTTP address and port, such as http://127.0.0.1:8765.",
      "request",
    );
  }
  return url.origin;
}

const allowedCommands = new Set([
  "/health",
  "/status",
  "/disconnect",
  "/cst/project",
  "/matlab/connect",
  "/cst/connect",
  "/matlab/run",
  "/cst/run",
]);

// Desktop traffic goes straight from the browser to the loopback agent. The
// temporary code exists only in memory and the request header, never in a URL.
export async function bridgeRequest<T>(
  address: string,
  code: string,
  command: string,
  payload?: unknown,
  timeoutMs = 9000,
  signal?: AbortSignal,
  monitorGhz?: number,
): Promise<T> {
  const origin = localBridgeAddress(address);
  if (!allowedCommands.has(command)) throw new BridgeFailure("Unknown desktop operation.", "request");
  if (!/^[a-zA-Z0-9_-]{1,160}$/.test(code.trim()))
    throw new BridgeFailure("Enter the pairing code printed by the desktop kit.", "unpaired");
  const controller = new AbortController();
  const stop = () => controller.abort();
  const timer = setTimeout(stop, timeoutMs);
  if (signal?.aborted) stop();
  signal?.addEventListener("abort", stop, { once: true });
  const binary = command === "/cst/project" && payload instanceof Blob;
  try {
    const response = await fetch(origin + command, {
      method: payload === undefined ? "GET" : "POST",
      headers: {
        "X-Novaa-Pair": code.trim(),
        ...(binary && monitorGhz ? { "X-Novaa-Frequency": String(monitorGhz) } : {}),
        "Content-Type": binary ? "application/octet-stream" : "application/json",
      },
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      referrerPolicy: "no-referrer",
      signal: controller.signal,
      body: binary ? payload : payload === undefined ? undefined : JSON.stringify(payload),
    });
    if (response.status === 401 || response.status === 403)
      throw new BridgeFailure(
        "Pairing failed. Copy the current code from the desktop terminal and try again.",
        "unpaired",
      );
    const data = await response.json().catch(() => null);
    if (!data || typeof data !== "object")
      throw new BridgeFailure("This address did not return an Shri Ram APS bridge response.", "offline");
    if (!response.ok || data.ok === false || data.error) {
      const message = data.error || data.output || "The desktop application did not complete this operation.";
      throw new BridgeFailure(
        String(message).slice(0, 1500),
        response.status === 409 ? "request" : "application",
      );
    }
    return data;
  } catch (e) {
    if (e instanceof BridgeFailure) throw e;
    if (controller.signal.aborted)
      throw new BridgeFailure(
        "The request timed out. Check the application before retrying; a desktop job may still be running.",
        "timeout",
      );
    throw new BridgeFailure(
      "Bridge unreachable. Run the desktop kit on this computer and allow local network access. If the site is embedded, open it in a new tab.",
      "offline",
    );
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
  }
}

function toVec(arr: number[]) {
  return "[" + arr.map((v) => Number(v.toFixed(4))).join(", ") + "]";
}

/** Real MATLAB script that plots Touchstone S-parameter data in genuine MATLAB figures */
export function buildMatlabFromTouchstone(ts: TouchstoneResult, title: string): string {
  title = title.replace(/[^a-zA-Z0-9_ .-]/g, "_").slice(0, 100);
  const lines: string[] = [
    `% Shri Ram APS — Real MATLAB plot of Touchstone data: ${title}`,
    `f_GHz = ${toVec(ts.freqsGhz)};`,
    `S11 = ${toVec(ts.s11Db)};`,
  ];
  if (ts.s21Db) lines.push(`S21 = ${toVec(ts.s21Db)};`);
  lines.push(
    "figure('Name', 'S-Parameters', 'Color', 'w', 'Position', [100 100 960 540]);",
    "plot(f_GHz, S11, 'Color', [0 0 0.8], 'LineWidth', 2); hold on; grid on;",
  );
  if (ts.s21Db) lines.push("plot(f_GHz, S21, 'Color', [0.85 0.45 0], 'LineWidth', 2);");
  lines.push(
    `ylim([-40 0]); xlim([${ts.freqsGhz[0].toFixed(3)} ${ts.freqsGhz[ts.freqsGhz.length - 1].toFixed(3)}]);`,
    "xlabel('Frequency / GHz'); ylabel('dB');",
    "title('S-Parameters [Magnitude in dB]');",
    `legend('S1,1'${ts.s21Db ? ", 'S2,1'" : ""}, 'Location', 'northeast');`,
    `fprintf('Real Touchstone data (%s) plotted in MATLAB.\\n', '${title.replace(/'/g, "")}');`,
    `fprintf('Min S11 = %.2f dB at %.4f GHz, BW(-10dB) = %.4f GHz, min VSWR = %.3f\\n', min(S11), f_GHz(find(S11==min(S11),1)), ${ts.bw10DbGhz}, ${ts.minVsWR});`,
  );
  return lines.join("\n");
}

/** Real MATLAB script that plots CST solver results (S11 + Farfield polar) inside MATLAB */
export function buildMatlabFromCST(
  s11: { freq: number; s11: number }[],
  farfield: { theta: number; db: number }[],
  f0Ghz: number,
): string {
  const lines: string[] = [];
  if (s11.length >= 2) {
    lines.push(
      `freq = ${toVec(s11.map((p) => p.freq))};`,
      `s11 = ${toVec(s11.map((p) => p.s11))};`,
      "figure('Name', 'S-Parameters', 'Color', 'w', 'Position', [100 100 960 540]);",
      "plot(freq, s11, 'Color', [0 0 0.8], 'LineWidth', 2); grid on; hold on;",
      "yline(-10, '--r', '-10 dB Spec');",
      "xlabel('Frequency / GHz'); ylabel('dB'); title('S-Parameters [Magnitude in dB] — from CST Studio');",
      `fprintf('CST result plotted in MATLAB: min S11 = %.2f dB at %.4f GHz\\n', min(s11), freq(find(s11==min(s11),1)));`,
    );
  }
  if (farfield.length >= 2) {
    lines.push(
      `theta = ${toVec(farfield.map((p) => p.theta))};`,
      `fdb = ${toVec(farfield.map((p) => p.db))};`,
      "figure('Name', 'Farfield', 'Color', 'w', 'Position', [150 150 760 680]);",
      "polarplot(deg2rad(theta), fdb, 'Color', [0.88 0.02 0], 'LineWidth', 2);",
      `title(sprintf('CST farfield cut (f = ${f0Ghz.toFixed(2)} GHz)'));`,
      "rlim([-20 max(1, max(fdb)+1)]);",
    );
  }
  if (lines.length === 0) lines.push("disp('No CST curve arrays were provided.');");
  return lines.join("\n");
}

/** Single-element MoM check. Do not silently substitute fitted curves for a missing toolbox. */
export function buildAntennaToolboxScript(
  freqGhz: number,
  er: number,
  hMm: number,
  patchL: number,
  patchW: number,
  tanDelta = 0.0007,
): string {
  const f0 = freqGhz * 1e9;
  return `% Shri Ram APS | Rectangular patch element | MATLAB Antenna Toolbox
% One probe-driven element (not an array, slots or a dual-feed model).
if isempty(which('patchMicrostrip'))
    error('Install and license MATLAB Antenna Toolbox to solve this patch.');
end
f0 = ${f0.toExponential(9)};  % Hz
L = ${(patchL / 1000).toFixed(10)}; W = ${(patchW / 1000).toFixed(10)};
h = ${(hMm / 1000).toFixed(10)};
assert(L>0 && W>0 && h>0, 'Choose positive patch and dielectric dimensions');
substrate = dielectric('FR4');
substrate.EpsilonR = ${er}; substrate.LossTangent = ${tanDelta}; substrate.Thickness = h;
ant = patchMicrostrip('Length',L,'Width',W,'GroundPlaneLength',1.6*L, ...
  'GroundPlaneWidth',1.6*W,'Height',h,'Substrate',substrate,'FeedOffset',[0.2*L 0]);
f = linspace(f0*0.80, f0*1.20, 61);
sp = sparameters(ant,f);
reflection = squeeze(sp.Parameters(1,1,:));
S11 = 20*log10(max(abs(reflection),eps));
novaa_patch_samples = [f(:)/1e9 S11(:)];
[best,k] = min(S11);
fprintf('Patch element: minimum S11 = %.2f dB at %.5f GHz\\n',best,f(k)/1e9);
figure('Color','w','Name','Patch S-parameters');plot(f/1e9,S11,'LineWidth',2);
yline(-10,'--'); grid on; xlabel('Frequency / GHz');ylabel('S11 (dB)');title('Input reflection');
% At theta = 0 the antenna points along +Z; complete the cut using azimuth -90.
elevation = -90:2:90;
front = pattern(ant,f0,90,elevation,'Type','gain');
back = pattern(ant,f0,-90,elevation,'Type','gain');
back = back(:); cut = [flipud(front(:)); back(2:end)];
figure('Color','w','Name','Patch gain');
polarplot(deg2rad(0:2:360),cut,'LineWidth',1.8);
ax = gca; ax.ThetaZeroLocation='top'; ax.ThetaDir='clockwise';
title(sprintf('Patch element gain (phi=90 deg, f=%.3f GHz)',f0/1e9));
`;
}

export interface MatlabVerifyInput {
  fileName: string;
  antennaType: string;
  f0Ghz: number;
  er: number;
  tanDelta: number;
  hMm: number;
  patchW: number;
  patchL: number;
  groundW: number;
  groundL: number;
  feedWidth50Mm?: number;
  insetDepthMm?: number;
  lambda0Mm?: number;
  lambdaGMm?: number;
  predS11Db: number;
  predS12Db: number;
  predS21Db?: number;
  predS22Db?: number;
  predVswr?: number;
  predVswr2?: number;
  predBw10Mhz?: number;
  predBw6Mhz?: number;
  fLowGhz?: number;
  fHighGhz?: number;
  fractionalBwPct?: number;
  gammaMag?: number;
  mismatchLossDb?: number;
  refPowerPct?: number;
  acceptedPowerPct?: number;
  predGainDbi: number;
  predRealizedGainDbi?: number;
  predDirDbi: number;
  radEffPct?: number;
  totEffPct?: number;
  predHpbwE: number;
  predHpbwH: number;
  frontBackDb?: number;
  sideLobeDb?: number;
  axialRatioDb?: number;
  xpdDb?: number;
  effectiveApertureCm2?: number;
  farFieldFraunhoferM?: number;
  nearFieldReactiveCm?: number;
  rRadOhm?: number;
  rLossOhm?: number;
  qRad?: number;
  qDiel?: number;
  qCond?: number;
  qSw?: number;
  qTotal?: number;
  freqsGhz: number[];
  s11Curve: number[];
  s12Curve: number[];
  s21Curve: number[];
  s22Curve: number[];
  vswrCurve?: number[];
  vswr2Curve?: number[];
  gainCurve?: number[];
  radEffCurve?: number[];
  totEffCurve?: number[];
  realCurve?: number[];
  imagCurve?: number[];
  phaseCurve?: number[];
  eCutDb: number[];
  hCutDb: number[];
  isMeasured: boolean;
  sourceLabel?: string;
}

/**
 * Produces a strictly valid MATLAB script filename:
 * starts with a letter, contains only [A-Za-z0-9_], ends with .m.
 */
export function toMatlabFileName(raw: string, fallback = "shri_ram_aps_result"): string {
  const cleaned = (raw || "")
    .replace(/\.[^/.]+$/, "")
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
  const base = cleaned || fallback;
  return /^[A-Za-z]/.test(base) ? `${base}.m` : `ant_${base}.m`;
}

/**
 * Generates a complete, standalone MATLAB script reproducing ALL website results:
 * S11/S12/S21/S22, VSWR, Bandwidth, Gain, Directivity, Realized Gain, Efficiency,
 * HPBW E/H, F/B, SLL, Axial Ratio, XPD, Aeff, Far-Field/Near-Field, Rrad/Rloss,
 * Q-factors, Dimensions, 2D S-parameter/VSWR/Gain/Efficiency plots, E/H Polar Cuts,
 * 3D Radiation Pattern, AND optional real Antenna Toolbox MoM verification overlay.
 */
export function buildMatlabVerifyScript(v: MatlabVerifyInput): string {
  const safeName = v.fileName.replace(/['\r\n]/g, "").replace(/[^a-zA-Z0-9_ .-]/g, "_").slice(0, 80);
  const f0 = Math.max(0.05, v.f0Ghz);
  const fLow = Math.max(0.08, f0 * 0.8);
  const fHigh = f0 * 1.2;
  const s21 = v.predS21Db ?? v.predS12Db;
  const s22 = v.predS22Db ?? v.predS11Db + 0.5;
  const gamma = v.gammaMag ?? Math.pow(10, Math.min(0, v.predS11Db) / 20);
  const vswr1 = v.predVswr ?? (1 + gamma) / Math.max(0.01, 1 - gamma);
  const g2 = Math.pow(10, Math.min(0, s22) / 20);
  const vswr2 = v.predVswr2 ?? (1 + g2) / Math.max(0.01, 1 - g2);
  const mismatch = v.mismatchLossDb ?? -10 * Math.log10(Math.max(0.01, 1 - gamma * gamma));
  const refPct = v.refPowerPct ?? 100 * gamma * gamma;
  const accPct = v.acceptedPowerPct ?? 100 - refPct;
  const realizedGain = v.predRealizedGainDbi ?? v.predGainDbi - mismatch;
  const radEff = v.radEffPct ?? Math.min(99, Math.max(10, 100 * Math.pow(10, (v.predGainDbi - v.predDirDbi) / 10)));
  const totEff = v.totEffPct ?? radEff * (1 - gamma * gamma);
  const bw10Mhz = v.predBw10Mhz ?? f0 * 30;
  const bw6Mhz = v.predBw6Mhz ?? bw10Mhz * 1.63;
  const fL = v.fLowGhz ?? Math.max(0.02, f0 - bw10Mhz / 2000);
  const fH = v.fHighGhz ?? f0 + bw10Mhz / 2000;
  const fracBw = v.fractionalBwPct ?? (bw10Mhz / (f0 * 1000)) * 100;
  const fb = v.frontBackDb ?? 16.0;
  const sll = v.sideLobeDb ?? -16.8;
  const ar = v.axialRatioDb ?? 28.0;
  const xpd = v.xpdDb ?? 18.5;
  const lambda0M = 0.299792458 / f0;
  const lambda0Mm = v.lambda0Mm ?? lambda0M * 1000;
  const lambdaGMm = v.lambdaGMm ?? lambda0Mm / Math.sqrt(Math.max(1, v.er));
  const gainLin = Math.pow(10, v.predGainDbi / 10);
  const dirLin = Math.pow(10, v.predDirDbi / 10);
  const aEff = v.effectiveApertureCm2 ?? (gainLin * lambda0M * lambda0M * 1e4) / (4 * Math.PI);
  const ffM = v.farFieldFraunhoferM ?? (2 * (0.65 * lambda0M) ** 2) / lambda0M;
  const nfCm = v.nearFieldReactiveCm ?? 0.62 * Math.sqrt((0.65 * lambda0M) ** 3 / lambda0M) * 100;
  const rRad = v.rRadOhm ?? 50 * (radEff / 100);
  const rLoss = v.rLossOhm ?? 50 * (1 - radEff / 100);
  const feedW = v.feedWidth50Mm ?? 3.0;
  const insetY = v.insetDepthMm ?? v.patchL * 0.29;
  const srcNote =
    v.sourceLabel ||
    (v.isMeasured
      ? "Measured sweep + analytical radiation"
      : "Real CST+openEMS ML v4 (f0/BW) + analytical EM (S12/radiation)");

  const vswrVec =
    v.vswrCurve && v.vswrCurve.length === v.freqsGhz.length
      ? v.vswrCurve
      : v.s11Curve.map((s) => {
          const gg = Math.pow(10, Math.min(-0.05, s) / 20);
          return Number(((1 + gg) / Math.max(0.01, 1 - gg)).toFixed(3));
        });
  const gainVec =
    v.gainCurve && v.gainCurve.length === v.freqsGhz.length
      ? v.gainCurve
      : v.s11Curve.map((s) => {
          const gg2 = Math.pow(10, Math.min(0, s) / 10);
          return Number((v.predGainDbi + 10 * Math.log10(Math.max(0.01, 1 - gg2))).toFixed(2));
        });
  const radEffVec =
    v.radEffCurve && v.radEffCurve.length === v.freqsGhz.length
      ? v.radEffCurve
      : v.s11Curve.map(() => Number(radEff.toFixed(1)));
  const totEffVec =
    v.totEffCurve && v.totEffCurve.length === v.freqsGhz.length
      ? v.totEffCurve
      : v.s11Curve.map((s) => {
          const gg2 = Math.pow(10, Math.min(0, s) / 10);
          return Number((radEff * (1 - gg2)).toFixed(1));
        });
  const vswr2Vec =
    v.vswr2Curve && v.vswr2Curve.length === v.freqsGhz.length
      ? v.vswr2Curve
      : v.s22Curve.map((s) => {
          const gg = Math.pow(10, Math.min(-0.05, s) / 20);
          return Number(((1 + gg) / Math.max(0.01, 1 - gg)).toFixed(3));
        });
  const phaseVec =
    v.phaseCurve && v.phaseCurve.length === v.freqsGhz.length
      ? v.phaseCurve
      : v.freqsGhz.map((f, i) => {
          const off = f - f0;
          const bwG = Math.max(f0 * 0.008, bw10Mhz / 1000);
          const rho1 = Math.max(0.012, Math.min(0.72, Math.pow(10, Math.min(-0.1, v.s11Curve[i] ?? v.predS11Db) / 20)));
          const x1 = (2 * off) / bwG;
          return Number((((Math.atan2(x1, rho1) - Math.atan(x1)) * 180) / Math.PI).toFixed(2));
        });
  const realVec =
    v.realCurve && v.realCurve.length === v.freqsGhz.length
      ? v.realCurve
      : v.s11Curve.map((s, i) => {
          const mag = Math.pow(10, Math.min(-0.05, s) / 20);
          const ph = ((phaseVec[i] ?? 0) * Math.PI) / 180;
          const gr = mag * Math.cos(ph);
          const gi = mag * Math.sin(ph);
          const den = Math.max(0.02, (1 - gr) * (1 - gr) + gi * gi);
          return Number(Math.max(2, Math.min(450, (50 * (1 - gr * gr - gi * gi)) / den)).toFixed(2));
        });
  const imagVec =
    v.imagCurve && v.imagCurve.length === v.freqsGhz.length
      ? v.imagCurve
      : v.s11Curve.map((s, i) => {
          const mag = Math.pow(10, Math.min(-0.05, s) / 20);
          const ph = ((phaseVec[i] ?? 0) * Math.PI) / 180;
          const gr = mag * Math.cos(ph);
          const gi = mag * Math.sin(ph);
          const den = Math.max(0.02, (1 - gr) * (1 - gr) + gi * gi);
          return Number(Math.max(-350, Math.min(350, (100 * gi) / den)).toFixed(2));
        });

  const builderBlock =
    v.antennaType === "Dipole"
      ? `    ant = dipole('Length', ${(0.475 * lambda0M).toFixed(6)}, 'Width', ${(0.015 * lambda0M).toFixed(6)});`
      : v.antennaType === "Monopole"
        ? `    ant = monopole('Height', ${(0.24 * lambda0M).toFixed(6)}, 'GroundPlaneLength', ${(0.65 * lambda0M).toFixed(6)}, 'GroundPlaneWidth', ${(0.65 * lambda0M).toFixed(6)});`
        : v.antennaType === "Loop"
          ? `    ant = loopCircular('Radius', ${(0.155 * lambda0M).toFixed(6)});`
          : `    sub = dielectric('Name', 'RamAntennaSub', 'EpsilonR', ${v.er}, 'LossTangent', ${v.tanDelta}, 'Thickness', ${(v.hMm / 1000).toFixed(7)});
    ant = patchMicrostrip('Length', ${(v.patchL / 1000).toFixed(7)}, 'Width', ${(v.patchW / 1000).toFixed(7)}, ...
        'Height', ${(v.hMm / 1000).toFixed(7)}, 'Substrate', sub, ...
        'GroundPlaneLength', ${(Math.max(v.groundL, v.patchL * 1.6) / 1000).toFixed(7)}, ...
        'GroundPlaneWidth', ${(Math.max(v.groundW, v.patchW * 1.6) / 1000).toFixed(7)}, ...
        'FeedOffset', [${((0.2 * v.patchL) / 1000).toFixed(7)} 0]);`;

  const qLines =
    v.qTotal !== undefined
      ? `fprintf('  Q-Factors (Qr / Qd / Qc / Qsw / Qt) : %.2f / %.1f / %.1f / %.1f / %.2f\\n', ${v.qRad ?? 0}, ${v.qDiel ?? 0}, ${v.qCond ?? 0}, ${v.qSw ?? 0}, ${v.qTotal});`
      : `% Q-factors available when running from Analyzer report`;

  return `% =========================================================================
% Shri Ram APS - Full Result & Radiation Script for MATLAB
% Design / File : ${safeName} (${v.antennaType} @ ${f0.toFixed(4)} GHz)
% Provenance    : ${srcNote}
% Generates the EXACT same S-parameters, VSWR, Impedance, Phase, Gain,
% Efficiency, HPBW, Q-factors, E/H-plane cuts, and 3D radiation pattern
% shown on the website.
% If Antenna Toolbox is installed, also runs a separate MoM verification.
% =========================================================================

clearvars; clc; close all;

% --- Resonant & Sweep Arrays (from website result) ---
f0_GHz = ${f0.toFixed(5)};
f_vec  = ${toVec(v.freqsGhz)};
S11_dB = ${toVec(v.s11Curve)};
S12_dB = ${toVec(v.s12Curve)};
S21_dB = ${toVec(v.s21Curve)};
S22_dB = ${toVec(v.s22Curve)};
VSWR_1 = ${toVec(vswrVec)};
VSWR_2 = ${toVec(vswr2Vec)};
Gain_f = ${toVec(gainVec)};
Eff_r  = ${toVec(radEffVec)};
Eff_t  = ${toVec(totEffVec)};
Z_real = ${toVec(realVec)};
Z_imag = ${toVec(imagVec)};
S11_ph = ${toVec(phaseVec)};

% --- E-Plane (phi=0 deg) & H-Plane (phi=90 deg) Radiation Cuts (dBi) ---
theta_deg = 0:360;
theta_rad = deg2rad(theta_deg);
E_cut_dBi = ${toVec(v.eCutDb)};
H_cut_dBi = ${toVec(v.hCutDb)};

% --- Print Complete Parameter Summary (matches website 1:1) ---
fprintf('\\n=================================================================\\n');
fprintf(' SHRI RAM APS FULL REPORT : %s (%s)\\n', '${safeName}', '${v.antennaType}');
fprintf(' Provenance              : %s\\n', '${srcNote}');
fprintf('=================================================================\\n');
fprintf(' [Multi-Port S-Parameters & Matching]\\n');
fprintf('  Resonant Frequency f0               : %.4f GHz\\n', f0_GHz);
fprintf('  -10 dB Band (fL - fH)               : %.4f - %.4f GHz (%.1f MHz, %.2f%%)\\n', ${fL.toFixed(4)}, ${fH.toFixed(4)}, ${bw10Mhz.toFixed(1)}, ${fracBw.toFixed(2)});
fprintf('  -6 dB Bandwidth (VSWR <= 3)         : %.1f MHz\\n', ${bw6Mhz.toFixed(1)});
fprintf('  S11 (Port 1) / Return Loss          : %.2f dB / %.2f dB\\n', ${v.predS11Db.toFixed(2)}, ${Math.abs(v.predS11Db).toFixed(2)});
fprintf('  S12 (Isolation) / S21 (Coupling)    : %.2f dB / %.2f dB\\n', ${v.predS12Db.toFixed(2)}, ${s21.toFixed(2)});
fprintf('  S22 (Port 2 Reflection)             : %.2f dB\\n', ${s22.toFixed(2)});
fprintf('  VSWR (Port 1 / Port 2)              : %.3f:1 / %.3f:1\\n', ${vswr1.toFixed(3)}, ${vswr2.toFixed(3)});
fprintf('  |Gamma| / Mismatch Loss             : %.4f / %.3f dB\\n', ${gamma.toFixed(4)}, ${mismatch.toFixed(3)});
fprintf('  Reflected / Accepted Power          : %.2f%% / %.2f%%\\n', ${refPct.toFixed(2)}, ${accPct.toFixed(2)});
fprintf('\\n [Radiation Parameters]\\n');
fprintf('  Peak Directivity                    : %.2f dBi (%.2fx linear)\\n', ${v.predDirDbi.toFixed(2)}, ${dirLin.toFixed(2)});
fprintf('  IEEE Peak Gain                      : %.2f dBi (%.2fx linear)\\n', ${v.predGainDbi.toFixed(2)}, ${gainLin.toFixed(2)});
fprintf('  Realized Gain (incl. mismatch)      : %.2f dBi\\n', ${realizedGain.toFixed(2)});
fprintf('  Radiation / Total Efficiency        : %.1f%% / %.1f%%\\n', ${radEff.toFixed(1)}, ${totEff.toFixed(1)});
fprintf('  HPBW E-Plane (phi=0) / H-Plane (90) : %.1f deg / %.1f deg\\n', ${v.predHpbwE.toFixed(1)}, ${v.predHpbwH.toFixed(1)});
fprintf('  Front-to-Back (F/B) / SLL           : %.1f dB / %.1f dB\\n', ${fb.toFixed(1)}, ${sll.toFixed(1)});
fprintf('  Axial Ratio / XPD                   : %.1f dB / %.1f dB\\n', ${ar.toFixed(1)}, ${xpd.toFixed(1)});
fprintf('  Effective Aperture Aeff             : %.2f cm^2\\n', ${aEff.toFixed(2)});
fprintf('  Far-Field (2D^2/lam0) / Near-Field  : %.3f m / %.2f cm\\n', ${ffM.toFixed(3)}, ${nfCm.toFixed(2)});
fprintf('  R_rad / R_loss (50 ohm ref)         : %.2f ohm / %.2f ohm\\n', ${rRad.toFixed(2)}, ${rLoss.toFixed(2)});
${qLines}
fprintf('\\n [Physical Geometry & Substrate]\\n');
fprintf('  er / tan(delta) / h                 : %.3f / %.5f / %.3f mm\\n', ${v.er}, ${v.tanDelta}, ${v.hMm});
fprintf('  lambda0 / lambda_g                  : %.2f mm / %.2f mm\\n', ${lambda0Mm.toFixed(2)}, ${lambdaGMm.toFixed(2)});
fprintf('  Radiator W x L                      : %.2f x %.2f mm\\n', ${v.patchW.toFixed(2)}, ${v.patchL.toFixed(2)});
fprintf('  Ground Plane Wg x Lg                : %.2f x %.2f mm\\n', ${v.groundW.toFixed(2)}, ${v.groundL.toFixed(2)});
fprintf('  50-ohm Feed Width / Inset y0        : %.2f mm / %.2f mm\\n', ${feedW.toFixed(2)}, ${insetY.toFixed(2)});
fprintf('=================================================================\\n\\n');

% --- Figure 1: Multi-Port S-Parameters (S11, S12, S21, S22) ---
figure('Name', 'S-Parameters (S11/S12/S21/S22)', 'Color', 'w', 'Position', [60 120 960 520]);
plot(f_vec, S11_dB, 'LineWidth', 2.2, 'Color', [0.95 0.35 0.1]); hold on; grid on;
plot(f_vec, S22_dB, '--', 'LineWidth', 1.7, 'Color', [0.85 0.62 0.05]);
plot(f_vec, S12_dB, 'LineWidth', 1.9, 'Color', [0.08 0.68 0.42]);
plot(f_vec, S21_dB, ':', 'LineWidth', 1.8, 'Color', [0.15 0.45 0.92]);
yline(-10, '--k', '-10 dB match'); yline(-20, ':g', '-20 dB iso');
xline(f0_GHz, '-.', sprintf('f0 = %.3f GHz', f0_GHz), 'Color', [0.45 0.45 0.45]);
xlabel('Frequency (GHz)'); ylabel('Magnitude (dB)');
title('Multi-Port S-Parameters - ${safeName}');
legend('S11 (Port 1)', 'S22 (Port 2)', 'S12 (Isolation)', 'S21 (Coupling)', 'Location', 'best');

% --- Figure 2: VSWR, Realized Gain, Efficiency & Return Loss ---
figure('Name', 'VSWR, Gain & Efficiency', 'Color', 'w', 'Position', [100 100 1080 680]);
subplot(2,2,1);
plot(f_vec, VSWR_1, 'LineWidth', 2, 'Color', [0.1 0.55 0.9]); grid on; hold on;
yline(2, '--r', 'VSWR 2:1');
ylim([1 max(4, min(10, max(VSWR_1)))]);
xlabel('Frequency (GHz)'); ylabel('VSWR'); title('VSWR vs Frequency');

subplot(2,2,2);
plot(f_vec, Gain_f, 'LineWidth', 2, 'Color', [0.08 0.68 0.42]); grid on;
xlabel('Frequency (GHz)'); ylabel('Realized Gain (dBi)');
title(sprintf('Realized Gain (Peak %.2f dBi)', ${realizedGain.toFixed(2)}));

subplot(2,2,3);
plot(f_vec, Eff_r, 'LineWidth', 2, 'Color', [0.15 0.45 0.92]); hold on; grid on;
plot(f_vec, Eff_t, '--', 'LineWidth', 2, 'Color', [0.95 0.35 0.1]);
ylim([0 100]); xlabel('Frequency (GHz)'); ylabel('Efficiency (%%)');
legend('Radiation Eff.', 'Total Eff.', 'Location', 'best');
title(sprintf('Efficiency (Rad %.1f%% / Tot %.1f%%)', ${radEff.toFixed(1)}, ${totEff.toFixed(1)}));

subplot(2,2,4);
plot(f_vec, -S11_dB, 'LineWidth', 2, 'Color', [0.58 0.3 0.85]); grid on; hold on;
yline(10, '--k', '10 dB RL');
xlabel('Frequency (GHz)'); ylabel('Return Loss (dB)');
title(sprintf('Return Loss (Peak %.2f dB)', ${Math.abs(v.predS11Db).toFixed(2)}));

% --- Figure 3: Polar E-Plane & H-Plane Radiation Cuts (dBi) ---
figure('Name', 'Radiation Pattern Cuts (E & H)', 'Color', 'w', 'Position', [140 120 760 660]);
polarplot(theta_rad, E_cut_dBi, 'LineWidth', 2.2, 'Color', [0.95 0.32 0.1]); hold on;
polarplot(theta_rad, H_cut_dBi, 'LineWidth', 2.0, 'Color', [0.12 0.48 0.92]);
ax = gca; ax.ThetaZeroLocation = 'top'; ax.ThetaDir = 'clockwise';
rlim([${(v.predGainDbi - 28).toFixed(1)} ${(v.predGainDbi + 2).toFixed(1)}]);
legend('E-plane (phi=0 deg)', 'H-plane (phi=90 deg)', 'Location', 'southoutside');
title(sprintf('Radiation Pattern @ %.3f GHz | Gain %.2f dBi | Dir %.2f dBi | HPBW E/H %.1f/%.1f deg', ...
    f0_GHz, ${v.predGainDbi.toFixed(2)}, ${v.predDirDbi.toFixed(2)}, ${v.predHpbwE.toFixed(1)}, ${v.predHpbwH.toFixed(1)}));

% --- Figure 4: 3D Radiation Pattern (built from website E/H cuts) ---
phi_deg = 0:5:360;
th3_deg = 0:4:180;
[PH, TH] = meshgrid(deg2rad(phi_deg), deg2rad(th3_deg));
e_half = interp1(theta_deg, E_cut_dBi, th3_deg, 'linear', min(E_cut_dBi));
h_half = interp1(theta_deg, H_cut_dBi, th3_deg, 'linear', min(H_cut_dBi));
floor_dBi = ${v.predGainDbi.toFixed(2)} - 28;
G3_dBi = (e_half(:) * (cos(PH(1,:)).^2)) + (h_half(:) * (sin(PH(1,:)).^2));
R_mag  = max(0.05, G3_dBi - floor_dBi);
X3 = R_mag .* sin(TH) .* cos(PH);
Y3 = R_mag .* sin(TH) .* sin(PH);
Z3 = R_mag .* cos(TH);
figure('Name', '3D Radiation Pattern (Gain dBi)', 'Color', 'w', 'Position', [180 120 820 660]);
surf(X3, Y3, Z3, G3_dBi, 'EdgeColor', 'none');
colormap(jet); cb = colorbar; ylabel(cb, 'Gain (dBi)');
clim([floor_dBi ${v.predGainDbi.toFixed(2)}]);
axis equal tight; grid on; view(38, 26); shading interp;
xlabel('X'); ylabel('Y'); zlabel('Z (Boresight)');
title(sprintf('3D Radiation Pattern @ %.3f GHz | Gain %.2f dBi | Eff %.1f%% | F/B %.1f dB', ...
    f0_GHz, ${v.predGainDbi.toFixed(2)}, ${radEff.toFixed(1)}, ${fb.toFixed(1)}));

% --- Figure 5: Input Impedance (Re/Im Zin), S11 Phase & Port 2 VSWR ---
figure('Name', 'Impedance, Phase & Port 2 VSWR', 'Color', 'w', 'Position', [220 140 1080 620]);
subplot(2,2,1);
plot(f_vec, Z_real, 'LineWidth', 2, 'Color', [0.05 0.38 0.85]); hold on; grid on;
yline(50, '--k', '50 ohm');
xlabel('Frequency (GHz)'); ylabel('Re(Z_{in}) (ohm)');
title('Input Resistance Re(Z_{in})');

subplot(2,2,2);
plot(f_vec, Z_imag, 'LineWidth', 2, 'Color', [0.9 0.25 0.15]); hold on; grid on;
yline(0, '--k', '0 ohm');
xlabel('Frequency (GHz)'); ylabel('Im(Z_{in}) (ohm)');
title('Input Reactance Im(Z_{in})');

subplot(2,2,3);
plot(f_vec, S11_ph, 'LineWidth', 2, 'Color', [0.48 0.22 0.8]); grid on;
xlabel('Frequency (GHz)'); ylabel('Phase (deg)');
title('S11 Phase Response');

subplot(2,2,4);
plot(f_vec, VSWR_2, 'LineWidth', 2, 'Color', [0.85 0.55 0.05]); hold on; grid on;
yline(2, '--r', 'VSWR 2:1');
ylim([1 max(4, min(10, max(VSWR_2)))]);
xlabel('Frequency (GHz)'); ylabel('VSWR_2');
title('Port 2 VSWR vs Frequency');

% --- Optional Separate Full-Wave Verification (if Antenna Toolbox exists) ---
if ~isempty(which('patchMicrostrip'))
    fprintf('Running separate Antenna Toolbox MoM calculation for cross-check...\\n');
${builderBlock}
    figure('Name', 'Antenna Toolbox 3D Geometry', 'Color', 'w');
    show(ant);
    title('3D Antenna Geometry (${v.antennaType})');
    f_sim = linspace(${(fLow * 1e9).toExponential(5)}, ${(fHigh * 1e9).toExponential(5)}, 51);
    sp = sparameters(ant, f_sim);
    s11_ml = 20 * log10(max(abs(squeeze(sp.Parameters(1,1,:))), eps));
    [s11_min_ml, idx_ml] = min(s11_ml);
    f0_ml = f_sim(idx_ml) / 1e9;
    dir_ml = max(pattern(ant, f0_ml * 1e9, 0, -90:5:90, 'Type', 'directivity'));
    gain_ml = max(pattern(ant, f0_ml * 1e9, 0, -90:5:90, 'Type', 'gain'));

    fprintf('\\n%-22s | %-12s | %-12s | %-10s\\n', 'Metric', 'Website', 'MATLAB MoM', 'Delta');
    fprintf('%s\\n', repmat('-', 1, 64));
    fprintf('%-22s | %9.4f GHz | %9.4f GHz | %+6.2f%%\\n', 'Resonant f0', f0_GHz, f0_ml, (f0_ml - f0_GHz) / f0_GHz * 100);
    fprintf('%-22s | %9.2f dB  | %9.2f dB  | %+6.2f dB\\n', 'Min S11', ${v.predS11Db.toFixed(2)}, s11_min_ml, s11_min_ml - ${v.predS11Db.toFixed(2)});
    fprintf('%-22s | %9.2f dBi | %9.2f dBi | %+6.2f dB\\n', 'Peak Directivity', ${v.predDirDbi.toFixed(2)}, dir_ml, dir_ml - ${v.predDirDbi.toFixed(2)});
    fprintf('%-22s | %9.2f dBi | %9.2f dBi | %+6.2f dB\\n', 'Peak Gain', ${v.predGainDbi.toFixed(2)}, gain_ml, gain_ml - ${v.predGainDbi.toFixed(2)});

    figure('Name', 'Website vs MATLAB MoM S11', 'Color', 'w', 'Position', [200 180 960 500]);
    plot(f_vec, S11_dB, '--', 'LineWidth', 2, 'Color', [0.95 0.35 0.1]); hold on; grid on;
    plot(f_sim / 1e9, s11_ml, 'LineWidth', 2.2, 'Color', [0.05 0.3 0.85]);
    yline(-10, '--k', '-10 dB Spec');
    xlabel('Frequency (GHz)'); ylabel('S11 (dB)');
    title(sprintf('Cross-Check: Website (%.3f GHz) vs MATLAB MoM (%.3f GHz)', f0_GHz, f0_ml));
    legend('Website Result', 'Antenna Toolbox MoM', 'Location', 'best');

    figure('Name', 'Antenna Toolbox 3D Pattern', 'Color', 'w');
    pattern(ant, f0_ml * 1e9);
    title(sprintf('MATLAB MoM 3D Pattern @ %.3f GHz (Gain %.2f dBi)', f0_ml, gain_ml));
end
`;
}


