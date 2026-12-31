// Exact antenna prototype fabrication calculator + CST Studio VBA macro (.bas) generator.

import { calculatePatch } from "./antenna";
import { materialOf, type Design, type Results } from "./studio";

export interface PrototypeSpec {
  topology: string;
  frequencyGhz: number;
  lambda0Mm: number;
  lambdaGMm: number;
  substrate: string;
  er: number;
  tanDelta: number;
  thicknessMm: number;
  copperMm: number;
  totalBoardMm: number;
  // Main radiator dimensions
  patchW: number;
  patchL: number;
  leffMm: number;
  dLMm: number;
  eEff: number;
  // Feed & ground dimensions
  groundW: number;
  groundL: number;
  feedWidth50Mm: number;
  insetDepthMm: number;
  insetGapMm: number;
  feedOffsetMm: number;
  // Topology-specific summary rows
  keyDims: { label: string; value: string; note: string }[];
  bom: { item: string; spec: string; qty: string }[];
  buildSteps: string[];
  toleranceMm: string;
  connector: string;
}

const r2 = (x: number) => Number(x.toFixed(2));
const r3 = (x: number) => Number(x.toFixed(3));

/**
 * Hammerstad-Jensen closed-form 50 Ω microstrip trace width Wf (mm).
 */
export function microstripWidth50Ohm(er: number, hMm: number, z0 = 50): number {
  const A = (z0 / 60) * Math.sqrt((er + 1) / 2) + ((er - 1) / (er + 1)) * (0.23 + 0.11 / er);
  const wOverH_narrow = (8 * Math.exp(A)) / (Math.exp(2 * A) - 2);
  if (wOverH_narrow <= 2) return Math.max(0.1, hMm * wOverH_narrow);
  const B = (377 * Math.PI) / (2 * z0 * Math.sqrt(er));
  const wOverH_wide =
    (2 / Math.PI) *
    (B - 1 - Math.log(2 * B - 1) + ((er - 1) / (2 * er)) * (Math.log(B - 1) + 0.39 - 0.61 / er));
  return Math.max(0.1, hMm * wOverH_wide);
}

export function buildPrototypeSpec(design: Design, result: Results): PrototypeSpec {
  const f = design.frequencyGhz;
  const mat = materialOf(design.substrate);
  const er = design.dielectric;
  const h = design.thicknessMm;
  const cu = f > 20 ? 0.0175 : 0.035;
  const p = calculatePatch(f, er, h);
  const wf = r3(microstripWidth50Ohm(er, h, 50));
  const insetGap = r2(Math.max(0.4, Math.min(2.0, wf * 0.45)));
  // Approximate 50 Ω inset depth for rectangular patch (~L/3.3 typical starting point)
  const insetDepth = r2(p.L * 0.31);
  const groundMargin = Math.max(6 * h, 0.25 * p.lambdaG);
  const gW = r2(design.antennaType === "Array" ? 2 * p.W + 0.55 * p.lambda0 + 2 * groundMargin : p.W + 2 * groundMargin);
  const gL = r2(design.antennaType === "Array" ? 2 * p.L + 0.55 * p.lambda0 + 2 * groundMargin : p.L + 2 * groundMargin);
  const tol = f >= 24 ? "±0.03 mm (laser / high-precision RF etch)" : f >= 8 ? "±0.05 mm" : "±0.10 mm";
  const connector =
    f >= 24 ? "2.92 mm (K-type) end-launch" : f >= 10 ? "SMA 18 GHz edge-launch" : design.feedType === "Coaxial Probe" ? "SMA panel probe (50 Ω)" : "SMA edge-launch (50 Ω)";

  let keyDims: PrototypeSpec["keyDims"] = [];
  if (design.antennaType === "Patch") {
    keyDims = [
      { label: "Patch Width (W)", value: `${r2(p.W)} mm`, note: "Radiating edge width" },
      { label: "Patch Length (L)", value: `${r2(p.L)} mm`, note: "Resonant half-wave edge" },
      { label: "Ground Plane (Wg × Lg)", value: `${gW} × ${gL} mm`, note: "≥6h extension per side" },
      { label: "50 Ω Feed Width (Wf)", value: `${wf} mm`, note: "Hammerstad-Jensen microstrip" },
      { label: "Inset Depth (y0)", value: `${insetDepth} mm`, note: "Start near 0.31·L, tune ±0.5 mm" },
      { label: "Inset Gap (g)", value: `${insetGap} mm`, note: "Notch clearance each side" },
      { label: "Effective εeff / λg", value: `${r2(p.eEff)} / ${r2(p.lambdaG)} mm`, note: `λ0 = ${r2(p.lambda0)} mm` },
      { label: "Fringing ΔL", value: `${r3(p.dL)} mm`, note: `Leff = ${r2(p.Leff)} mm` },
    ];
  } else if (design.antennaType === "Array") {
    const pitch = r2(0.55 * p.lambda0);
    keyDims = [
      { label: "Element Patch (W × L)", value: `${r2(p.W)} × ${r2(p.L)} mm`, note: "4 identical patches (2×2)" },
      { label: "Element Spacing (d)", value: `${pitch} mm`, note: "0.55·λ0 (avoids grating lobes)" },
      { label: "Total Ground (Wg × Lg)", value: `${gW} × ${gL} mm`, note: "Corporate feed margin" },
      { label: "50 Ω Trunk Line (Wf)", value: `${wf} mm`, note: "Main input line" },
      { label: "100 Ω Branch Line", value: `${r3(microstripWidth50Ohm(er, h, 100))} mm`, note: "T-junction power splitter" },
      { label: "70.7 Ω λ/4 Match", value: `${r3(microstripWidth50Ohm(er, h, 70.7))} × ${r2(p.lambdaG / 4)} mm`, note: "Quarter-wave transformer" },
    ];
  } else if (design.antennaType === "Custom") {
    const crossSpan = r2(p.lambdaG * 1.15);
    const armW = r2(crossSpan * 0.38);
    keyDims = [
      { label: "Cross Span (S × S)", value: `${crossSpan} × ${crossSpan} mm`, note: "Orthogonal dual-pol arms" },
      { label: "Arm Width (Wa)", value: `${armW} mm`, note: "Controls cross-pol & BW" },
      { label: "Ground Plane", value: `${r2(crossSpan * 1.32)} × ${r2(crossSpan * 1.32)} mm`, note: "Reference ≈1.44·λ0" },
      { label: "Feed Probe Offset", value: `${r2(crossSpan * 0.19)} mm`, note: "Two orthogonal 50 Ω ports" },
      { label: "Substrate / h", value: `${design.substrate} · ${h} mm`, note: `εr=${er}, tanδ=${mat.loss}` },
      { label: "Guided λg", value: `${r2(p.lambdaG)} mm`, note: `Free-space λ0 = ${r2(p.lambda0)} mm` },
    ];
  } else if (design.antennaType === "Dipole") {
    keyDims = [
      { label: "Total Length", value: `${r2(0.475 * p.lambda0)} mm`, note: "Includes end-effect trim" },
      { label: "Single Arm", value: `${r2(0.2375 * p.lambda0)} mm`, note: "Two symmetrical arms" },
      { label: "Feed Gap", value: `${r2(Math.max(1.0, 0.015 * p.lambda0))} mm`, note: "Center differential feed" },
      { label: "Wire / Trace Width", value: `${r2(Math.max(0.8, 0.02 * p.lambda0))} mm`, note: "Wider = broader BW" },
    ];
  } else if (design.antennaType === "Monopole") {
    keyDims = [
      { label: "Radiator Height", value: `${r2(0.24 * p.lambda0)} mm`, note: "Quarter-wave monopole" },
      { label: "Ground Diameter", value: `${r2(0.65 * p.lambda0)} mm`, note: "Minimum image plane" },
      { label: "50 Ω Feed Width", value: `${wf} mm`, note: "CPW / microstrip feed" },
      { label: "Free-space λ0", value: `${r2(p.lambda0)} mm`, note: `At ${f} GHz` },
    ];
  } else if (design.antennaType === "Yagi") {
    keyDims = [
      { label: "Reflector", value: `${r2(0.505 * p.lambda0)} mm`, note: "Behind driven element" },
      { label: "Driven Element", value: `${r2(0.475 * p.lambda0)} mm`, note: "50 Ω folded/split feed" },
      { label: "Director 1–5", value: `${r2(0.44 * p.lambda0)} → ${r2(0.4 * p.lambda0)} mm`, note: "Tapered lengths" },
      { label: "Boom Length", value: `${r2(1.4 * p.lambda0)} mm`, note: "0.2–0.25·λ0 spacing" },
    ];
  } else if (design.antennaType === "Horn") {
    keyDims = [
      { label: "Aperture Width (A)", value: `${r2(1.9 * p.lambda0)} mm`, note: "H-plane flare" },
      { label: "Aperture Height (B)", value: `${r2(1.45 * p.lambda0)} mm`, note: "E-plane flare" },
      { label: "Flare Length", value: `${r2(2.2 * p.lambda0)} mm`, note: "Low phase error" },
      { label: "Feed Waveguide", value: `${r2(0.72 * p.lambda0)} × ${r2(0.34 * p.lambda0)} mm`, note: "TE10 dominant mode" },
    ];
  } else if (design.antennaType === "Vivaldi") {
    keyDims = [
      { label: "Board Width × Length", value: `${r2(0.65 * p.lambda0)} × ${r2(0.95 * p.lambda0)} mm`, note: "End-fire taper" },
      { label: "Mouth Opening", value: `${r2(0.5 * p.lambda0)} mm`, note: "Sets lowest frequency" },
      { label: "Throat Slot Width", value: `${r2(Math.max(0.25, 0.012 * p.lambda0))} mm`, note: "Sets highest frequency" },
      { label: "50 Ω Microstrip", value: `${wf} mm`, note: "Radial stub balun" },
    ];
  } else if (design.antennaType === "Spiral") {
    keyDims = [
      { label: "Outer Diameter", value: `${r2(0.42 * p.lambda0)} mm`, note: "Sets lower band edge" },
      { label: "Inner Diameter", value: `${r2(Math.max(1.2, 0.04 * p.lambda0))} mm`, note: "Center balun feed" },
      { label: "Arm Width / Gap", value: `${r2(Math.max(0.4, 0.018 * p.lambda0))} mm`, note: "Self-complementary" },
      { label: "Cavity Backing", value: `${r2(0.25 * p.lambda0)} mm`, note: "Absorber-lined for unidirectional" },
    ];
  } else {
    keyDims = [
      { label: "Loop Diameter", value: `${r2(0.31 * p.lambda0)} mm`, note: "1λ circumference resonance" },
      { label: "Loop Perimeter", value: `${r2(p.lambda0)} mm`, note: `At ${f} GHz` },
      { label: "Trace / Wire Width", value: `${r2(Math.max(0.8, 0.025 * p.lambda0))} mm`, note: "Low ohmic loss" },
      { label: "Feed Gap", value: `${r2(Math.max(1.0, 0.02 * p.lambda0))} mm`, note: "Match via stub or capacitor" },
    ];
  }

  const bom: PrototypeSpec["bom"] = [
    { item: "Laminate Substrate", spec: `${design.substrate} (εr=${er}, tanδ=${mat.loss}, h=${h} mm)`, qty: "1 board" },
    { item: "Copper Cladding", spec: `${cu === 0.035 ? "1 oz (35 µm)" : "0.5 oz (17.5 µm)"} double-sided`, qty: "Top + Bottom" },
    { item: "RF Connector", spec: connector, qty: design.antennaType === "Custom" ? "2 pcs" : "1 pc" },
    { item: "Mounting Hardware", spec: "M2.5 / nylon standoffs (non-conductive)", qty: "4 pcs" },
    { item: "Fab Tolerance", spec: tol, qty: "PCB Spec" },
  ];

  const buildSteps = [
    `Fabricate copper pattern on ${design.substrate} (h=${h} mm, εr=${er}) keeping tolerance within ${tol}.`,
    `Verify board continuity (DC open between patch and ground for inset/edge feed; verify solder fillet on ${connector}).`,
    `Connect calibrated VNA (SOLT 1-port) across ${(f * 0.7).toFixed(2)}–${(f * 1.3).toFixed(2)} GHz and measure S11 & VSWR.`,
    `If measured resonance f0 is LOW, trim radiator length by ~1% per +1% shift needed. If S11 is shallow, adjust inset depth/stub in 0.5 mm steps.`,
    `Record actual S11/S12 (.s1p / .s2p / .csv) and upload back into Ram Analyzer to compare measured vs predicted curves.`,
  ];

  return {
    topology: design.antennaType,
    frequencyGhz: f,
    lambda0Mm: r2(p.lambda0),
    lambdaGMm: r2(p.lambdaG),
    substrate: design.substrate,
    er,
    tanDelta: mat.loss,
    thicknessMm: h,
    copperMm: cu,
    totalBoardMm: r3(h + cu * 2),
    patchW: r2(p.W),
    patchL: r2(p.L),
    leffMm: r2(p.Leff),
    dLMm: r3(p.dL),
    eEff: r3(p.eEff),
    groundW: gW,
    groundL: gL,
    feedWidth50Mm: wf,
    insetDepthMm: insetDepth,
    insetGapMm: insetGap,
    feedOffsetMm: r2(p.L * 0.2),
    keyDims,
    bom,
    buildSteps,
    toleranceMm: tol,
    connector,
  };
}

/**
 * Generates a real, runnable CST Studio Suite VBA macro (.bas) from any design prototype.
 */
export function generateCstMacro(design: Design, spec: PrototypeSpec): string {
  const fMin = Math.max(0.1, Number((spec.frequencyGhz * 0.7).toFixed(3)));
  const fMax = Number((spec.frequencyGhz * 1.3).toFixed(3));
  return `' Shri Ram APS Studio — Auto-generated CST Microwave Studio VBA Macro
' Prototype: ${design.name} (${design.antennaType}) @ ${spec.frequencyGhz} GHz
' Substrate: ${spec.substrate} (er=${spec.er}, tanD=${spec.tanDelta}, h=${spec.thicknessMm} mm)
' NOTE: Starting geometry template. Run solver & inspect mesh/monitors before fabrication.

Sub Main()
  ' Store parametric dimensions (mm)
  StoreParameter "f0", "${spec.frequencyGhz}"
  StoreParameter "W", "${spec.patchW}"
  StoreParameter "L", "${spec.patchL}"
  StoreParameter "Wg", "${spec.groundW}"
  StoreParameter "Lg", "${spec.groundL}"
  StoreParameter "h", "${spec.thicknessMm}"
  StoreParameter "cu", "${spec.copperMm}"
  StoreParameter "Wf", "${spec.feedWidth50Mm}"
  StoreParameter "y0", "${spec.insetDepthMm}"
  StoreParameter "gap", "${spec.insetGapMm}"

  With Units
    .Geometry "mm"
    .Frequency "GHz"
    .Time "ns"
  End With

  Solver.FrequencyRange "${fMin}", "${fMax}"

  ' Define substrate material
  With Material
    .Reset
    .Name "${spec.substrate.replace(/[^A-Za-z0-9_]/g, "_")}"
    .Type "Normal"
    .Epsilon "${spec.er}"
    .Mue "1.0"
    .TanD "${spec.tanDelta}"
    .TanDFreq "${spec.frequencyGhz}"
    .TanDGiven "True"
    .Colour "0.18", "0.52", "0.42"
    .Create
  End With

  ' Bottom ground plane (PEC/Copper)
  With Brick
    .Reset
    .Name "ground"
    .Component "antenna"
    .Material "PEC"
    .Xrange "-Wg/2", "Wg/2"
    .Yrange "-Lg/2", "Lg/2"
    .Zrange "-cu", "0"
    .Create
  End With

  ' Dielectric substrate
  With Brick
    .Reset
    .Name "substrate"
    .Component "antenna"
    .Material "${spec.substrate.replace(/[^A-Za-z0-9_]/g, "_")}"
    .Xrange "-Wg/2", "Wg/2"
    .Yrange "-Lg/2", "Lg/2"
    .Zrange "0", "h"
    .Create
  End With

  ' Top radiating element
  With Brick
    .Reset
    .Name "patch"
    .Component "antenna"
    .Material "PEC"
    .Xrange "-W/2", "W/2"
    .Yrange "-L/2", "L/2"
    .Zrange "h", "h+cu"
    .Create
  End With

  ' Microstrip feed line
  With Brick
    .Reset
    .Name "feedline"
    .Component "antenna"
    .Material "PEC"
    .Xrange "-Wf/2", "Wf/2"
    .Yrange "-Lg/2", "-L/2+y0"
    .Zrange "h", "h+cu"
    .Create
  End With

  ' Inset feed clearance notch
  With Brick
    .Reset
    .Name "inset_cut"
    .Component "antenna"
    .Material "Vacuum"
    .Xrange "-Wf/2-gap", "Wf/2+gap"
    .Yrange "-L/2", "-L/2+y0"
    .Zrange "h", "h+cu"
    .Create
  End With
  Solid.Subtract "antenna:patch", "antenna:inset_cut"
  Solid.Add "antenna:patch", "antenna:feedline"

  ' Open (add space) radiation boundaries
  With Boundary
    .Xmin "expanded open"
    .Xmax "expanded open"
    .Ymin "expanded open"
    .Ymax "expanded open"
    .Zmin "expanded open"
    .Zmax "expanded open"
  End With

  ' 50-Ohm Discrete Port at microstrip feed edge
  With DiscretePort
    .Reset
    .PortNumber "1"
    .Type "SParameter"
    .Impedance "50.0"
    .Voltage "1.0"
    .Current "1.0"
    .SetP1 "False", "0", "-Lg/2", "0"
    .SetP2 "False", "0", "-Lg/2", "h+cu"
    .InvertDirection "False"
    .LocalCoordinates "False"
    .Monitor "True"
    .Create
  End With

  ' Farfield & E-field monitors at resonant frequency
  With Monitor
    .Reset
    .Name "farfield (f=${spec.frequencyGhz})"
    .Domain "Frequency"
    .FieldType "Farfield"
    .MonitorValue "${spec.frequencyGhz}"
    .Create
  End With
  With Monitor
    .Reset
    .Name "e-field (f=${spec.frequencyGhz})"
    .Domain "Frequency"
    .FieldType "Efield"
    .MonitorValue "${spec.frequencyGhz}"
    .Create
  End With

  Plot.ZoomToStructure
  ' Save project as .cst file in current CST workspace
  SaveAs "${(design.name || "shri_ram_aps_antenna").replace(/[^A-Za-z0-9_-]/g, "_")}.cst", "False"
End Sub
`;
}

/**
 * Generates a complete, runnable MATLAB Antenna Toolbox (.m) project script
 * that builds the exact 3D antenna geometry, plots S11/VSWR, impedance, and
 * 3D/E-H radiation patterns, and saves the workspace.
 */
export function generateMatlabProjectScript(design: Design, spec: PrototypeSpec, result: Results): string {
  const f0Hz = `${spec.frequencyGhz}e9`;
  const fMinHz = `${Math.max(0.05, Number((spec.frequencyGhz * 0.7).toFixed(3)))}e9`;
  const fMaxHz = `${Number((spec.frequencyGhz * 1.3).toFixed(3))}e9`;
  const rawSlug = (design.name || `${design.antennaType}_${spec.frequencyGhz}GHz`)
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 42);
  const slug = /^[A-Za-z]/.test(rawSlug) ? rawSlug : `ant_${rawSlug || "project"}`;

  const antennaBuilder = (() => {
    switch (design.antennaType) {
      case "Dipole":
        return `ant = dipole('Length', L, 'Width', Wf);`;
      case "FoldedDipole":
        return `ant = dipoleFolded('Length', L, 'Width', Wf, 'Spacing', Wf * 2);`;
      case "Monopole":
      case "Whip":
        return `ant = monopole('Height', L/2, 'Width', Wf, 'GroundPlaneLength', Lg, 'GroundPlaneWidth', Wg);`;
      case "Yagi":
        return `ant = design(yagiUda, f0);`;
      case "LogPeriodic":
        return `ant = design(lpda, f0);`;
      case "Helical":
        return `ant = design(helix, f0);`;
      case "Biconical":
        return `ant = design(biconical, f0);`;
      case "Spiral":
        return `ant = design(spiralArchimedean, f0);`;
      case "Loop":
      case "RFID":
      case "NFC":
        return `ant = design(loopCircular, f0);`;
      case "Horn":
        return `ant = design(horn, f0);`;
      case "CorrugatedHorn":
        return `ant = design(hornCorrugated, f0);`;
      case "Parabolic":
      case "Cassegrain":
        return `ant = design(reflectorParabolic, f0);`;
      case "Vivaldi":
        return `ant = design(vivaldi, f0);`;
      case "Bowtie":
        return `ant = design(bowtieTriangular, f0);`;
      case "PIFA":
        return `ant = design(pifa, f0);`;
      case "Meander":
        return `ant = design(dipoleMeander, f0);`;
      case "Fractal":
        return `ant = design(fractalKoch, f0);`;
      case "Array":
      case "PhasedArray":
      case "MIMO":
      case "MassiveMIMO":
        return [
          `elem = patchMicrostrip('Length', L, 'Width', W, 'Height', h, 'Substrate', sub, 'GroundPlaneLength', Lg, 'GroundPlaneWidth', Wg);`,
          `d_sp = 0.55 * (2.99792458e8 / f0);`,
          `ant = rectangularArray('Element', elem, 'Size', [2 2], 'RowSpacing', d_sp, 'ColumnSpacing', d_sp);`,
        ].join("\n");
      case "InsetPatch":
        return `ant = patchMicrostripInsetfed('Length', L, 'Width', W, 'Height', h, 'Substrate', sub, 'GroundPlaneLength', Lg, 'GroundPlaneWidth', Wg, 'NotchLength', y0, 'NotchWidth', gap, 'StripLineWidth', Wf);`;
      default:
        return `ant = patchMicrostrip('Length', L, 'Width', W, 'Height', h, 'Substrate', sub, 'GroundPlaneLength', Lg, 'GroundPlaneWidth', Wg, 'FeedOffset', [-L/2 + y0, 0]);`;
    }
  })();

  return `%% Shri Ram APS — MATLAB Antenna Toolbox 3D Project Script
% Project   : ${design.name || design.antennaType} (${design.antennaType})
% Frequency : ${spec.frequencyGhz} GHz | Substrate: ${spec.substrate} (er=${spec.er}, tanD=${spec.tanDelta}, h=${spec.thicknessMm} mm)
% Studio/Analyzer Est.: S11=${result.s11} dB, VSWR=${result.vswr}:1, Gain=${result.gain} dBi, BW=${(result.bandwidthGhz * 1000).toFixed(1)} MHz

clear; clc; close all;

f0   = ${f0Hz};
freqs = linspace(${fMinHz}, ${fMaxHz}, 61);

% Physical geometry (meters)
W   = ${spec.patchW}e-3;
L   = ${spec.patchL}e-3;
Wg  = ${spec.groundW}e-3;
Lg  = ${spec.groundL}e-3;
h   = ${spec.thicknessMm}e-3;
Wf  = ${spec.feedWidth50Mm}e-3;
y0  = ${spec.insetDepthMm}e-3;
gap = ${spec.insetGapMm}e-3;

% Dielectric substrate
sub = dielectric('Name', '${spec.substrate.replace(/'/g, "")}', ...
                 'EpsilonR', ${spec.er}, ...
                 'LossTangent', ${spec.tanDelta}, ...
                 'Thickness', h);

% Build 3D antenna model
${antennaBuilder}

% 1. 3D Antenna Geometry
figure('Name', 'Shri Ram APS — 3D Antenna Geometry');
show(ant);
title('${design.antennaType} @ ${spec.frequencyGhz} GHz (${spec.substrate})');

% 2. S-Parameters (S11 in dB) & VSWR
S = sparameters(ant, freqs, 50);
s11_db = 20*log10(abs(squeeze(S.Parameters(1,1,:))));
[min_s11, idx_min] = min(s11_db);
f_res_ghz = freqs(idx_min) / 1e9;

figure('Name', 'Shri Ram APS — Return Loss S11');
plot(freqs/1e9, s11_db, 'LineWidth', 2); grid on; hold on;
yline(-10, '--r', '-10 dB Reference');
xlabel('Frequency (GHz)'); ylabel('S_{11} (dB)');
title(sprintf('${design.antennaType} S11 (Min %.2f dB @ %.3f GHz)', min_s11, f_res_ghz));

% 3. Input Impedance
figure('Name', 'Shri Ram APS — Input Impedance');
impedance(ant, freqs);

% 4. 3D Radiation Pattern & E/H Plane Cuts
figure('Name', 'Shri Ram APS — 3D Radiation Pattern');
pattern(ant, f0);

figure('Name', 'Shri Ram APS — E-Plane & H-Plane Cuts');
subplot(1,2,1); patternAzimuth(ant, f0); title('Azimuth (H-Plane)');
subplot(1,2,2); patternElevation(ant, f0); title('Elevation (E-Plane)');

fprintf('MATLAB Antenna Toolbox Summary:\\n');
fprintf('  Resonant f0 : %.4f GHz\\n', f_res_ghz);
fprintf('  Min S11     : %.2f dB\\n', min_s11);
save('${slug}_matlab_project.mat', 'ant', 'S', 'freqs', 's11_db', 'f_res_ghz', 'min_s11');
`;
}

