import type { ImageFeatures } from "./fileExtractor";

export interface AntennaBandPreset {
  label: string;
  freqGhz: number;
}

export interface AntennaProfile {
  id: string;
  name: string;
  category: string;
  designFormula: string;
  typicalGainDbi: string;
  typicalBandwidth: string;
  polarization: string;
  visualSignature: string;
  typicalBands: AntennaBandPreset[];
}

export const ANTENNA_RESEARCH_DB: Record<string, AntennaProfile> = {
  Patch: {
    id: "Patch",
    name: "Microstrip Patch Antenna",
    category: "Planar Resonant PCB",
    designFormula: "L ≈ c / (2·f0·√ε_eff) − 2ΔL,  W ≈ c / (2·f0)·√(2/(εr+1))",
    typicalGainDbi: "5.5 – 8.0 dBi",
    typicalBandwidth: "2% – 6% (−10 dB)",
    polarization: "Linear (or Circular with corner/dual feed)",
    visualSignature: "Rectangular or square copper/metallic patch over green/blue dielectric substrate with microstrip or coaxial feed.",
    typicalBands: [
      { label: "2.45 GHz · Wi-Fi / ISM", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "5.80 GHz · ISM / UAV", freqGhz: 5.8 },
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
    ],
  },
  Array: {
    id: "Array",
    name: "Planar Patch Array (2×2 / 4×4)",
    category: "High-Gain Phased / Corporate Array",
    designFormula: "d ≈ 0.5–0.85 λ0 element spacing;  G_array ≈ G_elem + 10·log10(N)",
    typicalGainDbi: "11.0 – 18.0 dBi",
    typicalBandwidth: "3% – 10%",
    polarization: "Linear / Dual-Linear",
    visualSignature: "Repeated symmetric grid of copper patches connected by corporate power-divider feed lines.",
    typicalBands: [
      { label: "2.45 GHz · ISM Array", freqGhz: 2.45 },
      { label: "4.80 GHz · C-Band", freqGhz: 4.8 },
      { label: "5.80 GHz · FWA Link", freqGhz: 5.8 },
      { label: "28.0 GHz · 5G mmWave", freqGhz: 28.0 },
    ],
  },
  Yagi: {
    id: "Yagi",
    name: "Yagi-Uda Directional Array",
    category: "Parasitic End-Fire Array",
    designFormula: "Driven L ≈ 0.47 λ0,  Reflector ≈ 0.50 λ0,  Directors ≈ 0.43 λ0",
    typicalGainDbi: "8.0 – 15.0 dBi",
    typicalBandwidth: "5% – 15%",
    polarization: "Linear",
    visualSignature: "Elongated boom with parallel dipole elements (reflector + driven + directors) and wide aspect ratio.",
    typicalBands: [
      { label: "0.433 GHz · UHF ISM", freqGhz: 0.433 },
      { label: "0.915 GHz · LoRa", freqGhz: 0.915 },
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
    ],
  },
  Vivaldi: {
    id: "Vivaldi",
    name: "Vivaldi Tapered-Slot Antenna",
    category: "Ultra-Wideband Traveling-Wave",
    designFormula: "Exponential slot y(x) = c1·e^(R·x) + c2;  Aperture W_min ≈ λ_max / 2",
    typicalGainDbi: "6.0 – 11.0 dBi",
    typicalBandwidth: "100%+ (UWB, multi-octave)",
    polarization: "Linear (End-Fire)",
    visualSignature: "Flared exponential slot cut into copper cladding on PCB, symmetric along the longitudinal axis.",
    typicalBands: [
      { label: "3.50 GHz · UWB Low", freqGhz: 3.5 },
      { label: "6.85 GHz · UWB Center", freqGhz: 6.85 },
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
    ],
  },
  Horn: {
    id: "Horn",
    name: "Pyramidal / Conical Horn",
    category: "Waveguide Aperture",
    designFormula: "G ≈ 10·log10(4π·η_a·A·B / λ0²),  η_a ≈ 0.51",
    typicalGainDbi: "12.0 – 22.0 dBi",
    typicalBandwidth: "30% – 50% (Waveguide band)",
    polarization: "Linear / Dual-Pol",
    visualSignature: "Metallic flared 3D waveguide funnel with rectangular or circular aperture.",
    typicalBands: [
      { label: "5.80 GHz · C-Band", freqGhz: 5.8 },
      { label: "10.0 GHz · X-Band WR-90", freqGhz: 10.0 },
      { label: "28.0 GHz · Ka-Band", freqGhz: 28.0 },
    ],
  },
  Spiral: {
    id: "Spiral",
    name: "Archimedean / Equiangular Spiral",
    category: "Frequency-Independent Circularly Polarized",
    designFormula: "f_min ≈ c / (π·D_outer·√ε_eff),  f_max ≈ c / (π·d_inner·√ε_eff)",
    typicalGainDbi: "3.0 – 6.5 dBic",
    typicalBandwidth: "100%+ (3:1 to 10:1)",
    polarization: "Circular (RHCP / LHCP)",
    visualSignature: "Concentric wound copper arms in a square/circular layout with high radial symmetry.",
    typicalBands: [
      { label: "1.575 GHz · GPS L1", freqGhz: 1.575 },
      { label: "2.45 GHz · S-Band", freqGhz: 2.45 },
      { label: "5.80 GHz · C-Band", freqGhz: 5.8 },
    ],
  },
  Dipole: {
    id: "Dipole",
    name: "Half-Wave Dipole Antenna",
    category: "Balanced Wire / Printed Dipole",
    designFormula: "L_total ≈ 0.475 · λ0 = 142.5 / f0(MHz) m",
    typicalGainDbi: "2.15 dBi (Omnidirectional)",
    typicalBandwidth: "8% – 15%",
    polarization: "Linear",
    visualSignature: "Two symmetric collinear arms fed at the center gap.",
    typicalBands: [
      { label: "0.915 GHz · ISM", freqGhz: 0.915 },
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
      { label: "5.80 GHz · ISM", freqGhz: 5.8 },
    ],
  },
  Monopole: {
    id: "Monopole",
    name: "Quarter-Wave Monopole",
    category: "Unbalanced Whip / Printed Monopole",
    designFormula: "L ≈ λ0 / 4 = 71.25 / f0(MHz) m over ground plane",
    typicalGainDbi: "2.0 – 5.15 dBi",
    typicalBandwidth: "10% – 25% (Planar UWB higher)",
    polarization: "Linear",
    visualSignature: "Single radiating stub/rod above a partial or full ground plane.",
    typicalBands: [
      { label: "0.868 GHz · Sub-GHz", freqGhz: 0.868 },
      { label: "2.45 GHz · BLE / Wi-Fi", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G Sub-6", freqGhz: 3.5 },
    ],
  },
  Loop: {
    id: "Loop",
    name: "Resonant / Split-Ring Loop",
    category: "Magnetic / Perimeter Loop",
    designFormula: "Circumference C ≈ λ0 / √ε_eff (resonant loop)",
    typicalGainDbi: "1.5 – 3.5 dBi",
    typicalBandwidth: "3% – 8%",
    polarization: "Linear / Omnidirectional",
    visualSignature: "Closed or split square/circular conductive ring enclosing dielectric.",
    typicalBands: [
      { label: "0.433 GHz · Telemetry", freqGhz: 0.433 },
      { label: "0.915 GHz · RFID", freqGhz: 0.915 },
      { label: "2.45 GHz · IoT", freqGhz: 2.45 },
    ],
  },
  Custom: {
    id: "Custom",
    name: "Custom / Cross-Polarized Planar",
    category: "Multi-Mode / Slotted Planar",
    designFormula: "Effective electrical path ≈ λg / 2 per resonant mode",
    typicalGainDbi: "5.0 – 9.0 dBi",
    typicalBandwidth: "4% – 15%",
    polarization: "Dual-Linear / Circular",
    visualSignature: "Symmetric slotted or cross-shaped copper geometry on PCB.",
    typicalBands: [
      { label: "2.45 GHz · Dual-Band", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "5.80 GHz · ISM", freqGhz: 5.8 },
    ],
  },
};

export interface VisualRecognitionResult {
  topology: string;
  confidence: number;
  reasons: string[];
  profile: AntennaProfile;
  recommendedFreqGhz: number;
  recommendedBandLabel: string;
}

function pickRecommendedBand(
  topology: string,
  features?: ImageFeatures,
): { freqGhz: number; label: string } {
  const isBlueLowEr = (features?.blueSubstrateRatio ?? 0) > 0.1;
  const isGreenPcb = (features?.greenPcbRatio ?? 0) > 0.08;
  const highEdge = (features?.edgeDensity ?? 0) > 0.14;

  if (topology === "Patch") {
    return isBlueLowEr
      ? { freqGhz: 5.8, label: "5.80 GHz · Low-εr PTFE / ISM" }
      : { freqGhz: 2.45, label: "2.45 GHz · Wi-Fi / ISM" };
  }
  if (topology === "Array") {
    if (isBlueLowEr && highEdge) return { freqGhz: 28.0, label: "28.0 GHz · 5G mmWave" };
    return isBlueLowEr
      ? { freqGhz: 5.8, label: "5.80 GHz · FWA Link" }
      : { freqGhz: 4.8, label: "4.80 GHz · C-Band" };
  }
  if (topology === "Yagi") {
    return isGreenPcb
      ? { freqGhz: 2.45, label: "2.45 GHz · Printed PCB Yagi" }
      : { freqGhz: 0.915, label: "0.915 GHz · LoRa / UHF" };
  }
  if (topology === "Vivaldi") return { freqGhz: 6.85, label: "6.85 GHz · UWB Center" };
  if (topology === "Horn") return { freqGhz: 10.0, label: "10.0 GHz · X-Band WR-90" };
  if (topology === "Spiral") {
    return isGreenPcb
      ? { freqGhz: 2.45, label: "2.45 GHz · S-Band" }
      : { freqGhz: 1.575, label: "1.575 GHz · GPS L1" };
  }
  if (topology === "Loop") return { freqGhz: 0.915, label: "0.915 GHz · RFID / Sub-GHz" };
  const profile = ANTENNA_RESEARCH_DB[topology] ?? ANTENNA_RESEARCH_DB.Patch;
  return profile.typicalBands[0] ?? { freqGhz: 2.45, label: "2.45 GHz" };
}

export function recognizeAntennaFromVisuals(
  features: ImageFeatures | undefined,
  fileName: string,
  explicitTopology?: string,
): VisualRecognitionResult {
  const fn = fileName.toLowerCase();
  const reasons: string[] = [];
  const finish = (topology: string, confidence: number): VisualRecognitionResult => {
    const profile = ANTENNA_RESEARCH_DB[topology] ?? ANTENNA_RESEARCH_DB.Patch;
    const band = pickRecommendedBand(topology, features);
    return {
      topology,
      confidence,
      reasons,
      profile,
      recommendedFreqGhz: band.freqGhz,
      recommendedBandLabel: band.label,
    };
  };

  if (explicitTopology && ANTENNA_RESEARCH_DB[explicitTopology]) {
    reasons.push(`Matched explicit topology keyword in file/OCR (${explicitTopology}).`);
    return finish(explicitTopology, 0.94);
  }

  // Filename cues
  const fnMap: [RegExp, string, string][] = [
    [/array|2x2|4x4|mimo/, "Array", "Filename indicates multi-element Array/MIMO."],
    [/yagi/, "Yagi", "Filename indicates Yagi-Uda."],
    [/vivaldi|taper/, "Vivaldi", "Filename indicates Vivaldi tapered-slot."],
    [/horn|wr90|waveguide/, "Horn", "Filename indicates Waveguide Horn."],
    [/spiral/, "Spiral", "Filename indicates Spiral antenna."],
    [/monopole|whip/, "Monopole", "Filename indicates Monopole."],
    [/dipole/, "Dipole", "Filename indicates Dipole."],
    [/loop|srr/, "Loop", "Filename indicates Loop/Split-Ring."],
    [/patch|microstrip/, "Patch", "Filename indicates Microstrip Patch."],
  ];
  for (const [re, topo, msg] of fnMap) {
    if (re.test(fn)) {
      reasons.push(msg);
      return finish(topo, 0.88);
    }
  }

  // Pure pixel-geometry classification when no text/filename label exists
  if (features) {
    const { aspectRatio, symmetryX, symmetryY, copperRatio, greenPcbRatio, edgeDensity, imageKind } = features;

    if (aspectRatio >= 1.75 && copperRatio < 0.08) {
      reasons.push(`Elongated ${aspectRatio}:1 aspect ratio with sparse metallic profile → Yagi-Uda / Dipole.`);
      return finish(aspectRatio >= 2.0 ? "Yagi" : "Dipole", 0.72);
    }

    if (symmetryX > 0.86 && symmetryY > 0.86 && edgeDensity > 0.08 && copperRatio > 0.05) {
      const topo = aspectRatio > 1.25 ? "Array" : "Patch";
      reasons.push(
        `High dual-axis symmetry (${(symmetryX * 100).toFixed(0)}% X, ${(symmetryY * 100).toFixed(0)}% Y) with ${(copperRatio * 100).toFixed(1)}% copper area → ${topo}.`,
      );
      return finish(topo, 0.76);
    }

    if (symmetryX > 0.8 && symmetryY < 0.75 && copperRatio > 0.06) {
      reasons.push(
        `Strong horizontal symmetry (${(symmetryX * 100).toFixed(0)}%) with directional longitudinal asymmetry (${(symmetryY * 100).toFixed(0)}%) → Vivaldi / Monopole.`,
      );
      const topo = edgeDensity > 0.07 ? "Vivaldi" : "Monopole";
      return finish(topo, 0.68);
    }

    if (copperRatio > 0.04 || greenPcbRatio > 0.08) {
      reasons.push(
        `Planar PCB cues detected (${(copperRatio * 100).toFixed(1)}% copper, ${(greenPcbRatio * 100).toFixed(1)}% green mask) → Microstrip Patch.`,
      );
      return finish("Patch", 0.74);
    }

    if (imageKind === "cad_viewport") {
      reasons.push("3D EM solver viewport detected; matched Microstrip Patch reference.");
      return finish("Patch", 0.58);
    }
  }

  reasons.push("Standard planar Microstrip Patch reference profile.");
  return finish("Patch", 0.5);
}
