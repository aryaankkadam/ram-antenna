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
  SlotPatch: {
    id: "SlotPatch",
    name: "U-Slot / E-Shaped Patch Antenna",
    category: "Broadband Planar PCB",
    designFormula: "Dual-mode coupling: L_patch ≈ 0.48λg, L_slot ≈ λg/2",
    typicalGainDbi: "6.0 – 8.0 dBi",
    typicalBandwidth: "6% – 18% (−10 dB)",
    polarization: "Linear / Dual-Pol",
    visualSignature: "Rectangular copper patch with internal U-shaped, E-shaped, or H-shaped slot cutout.",
    typicalBands: [
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "5.80 GHz · ISM", freqGhz: 5.8 },
    ],
  },
  InsetPatch: {
    id: "InsetPatch",
    name: "Inset-Fed Microstrip Patch",
    category: "Impedance-Matched Planar PCB",
    designFormula: "y0 = (L/π)·acos(√(50 / R_in,edge)),  L ≈ c/(2·f0·√ε_eff)−2ΔL",
    typicalGainDbi: "6.0 – 7.8 dBi",
    typicalBandwidth: "2.5% – 5% (−10 dB)",
    polarization: "Linear",
    visualSignature: "Microstrip patch with two symmetric feed-line notch cutouts extending inward from the radiating edge.",
    typicalBands: [
      { label: "2.45 GHz · ISM", freqGhz: 2.45 },
      { label: "5.80 GHz · ISM", freqGhz: 5.8 },
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
    ],
  },
  PIFA: {
    id: "PIFA",
    name: "Planar Inverted-F Antenna (PIFA)",
    category: "Compact Grounded Planar",
    designFormula: "L1 + L2 ≈ λ0 / (4·√ε_eff) with shorting pin/wall",
    typicalGainDbi: "2.0 – 4.5 dBi",
    typicalBandwidth: "6% – 14%",
    polarization: "Linear / Hybrid",
    visualSignature: "Compact raised or PCB radiator with a shorting pin/tab near one corner and feed pin nearby.",
    typicalBands: [
      { label: "0.915 GHz · Cellular/IoT", freqGhz: 0.915 },
      { label: "2.45 GHz · BLE / Wi-Fi", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G Sub-6", freqGhz: 3.5 },
    ],
  },
  Meander: {
    id: "Meander",
    name: "Meander-Line Compact Antenna",
    category: "Electrically Small PCB Trace",
    designFormula: "Total unfolded trace length L_trace ≈ 0.25–0.5 λg",
    typicalGainDbi: "0.5 – 3.0 dBi",
    typicalBandwidth: "4% – 8%",
    polarization: "Linear",
    visualSignature: "Serpentine / zig-zagging thin copper trace printed on FR-4 or ceramic carrier.",
    typicalBands: [
      { label: "0.433 GHz · Sub-GHz", freqGhz: 0.433 },
      { label: "0.868 GHz · LoRa EU", freqGhz: 0.868 },
      { label: "2.45 GHz · BLE", freqGhz: 2.45 },
    ],
  },
  Fractal: {
    id: "Fractal",
    name: "Sierpinski / Koch Fractal Antenna",
    category: "Multi-Band Self-Similar Planar",
    designFormula: "f_n = f0 · δ^n (scale factor δ across fractal iterations)",
    typicalGainDbi: "4.0 – 6.5 dBi",
    typicalBandwidth: "10% – 25% (Multi-band)",
    polarization: "Linear / Dual",
    visualSignature: "Self-similar triangular (Sierpinski), snowflake (Koch), or Minkowski iterated copper geometry.",
    typicalBands: [
      { label: "1.80 GHz · Multi-band", freqGhz: 1.8 },
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
      { label: "5.80 GHz · WLAN", freqGhz: 5.8 },
    ],
  },
  Bowtie: {
    id: "Bowtie",
    name: "Planar Bowtie Broadband Dipole",
    category: "Wideband Planar Dipole",
    designFormula: "Flare angle α ∈ [45°, 90°],  Arm length L ≈ 0.35 λ_low",
    typicalGainDbi: "3.5 – 5.5 dBi",
    typicalBandwidth: "25% – 60%",
    polarization: "Linear",
    visualSignature: "Two opposing triangular copper flares meeting at a central feed gap.",
    typicalBands: [
      { label: "2.45 GHz · ISM", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G", freqGhz: 3.5 },
      { label: "6.85 GHz · UWB", freqGhz: 6.85 },
    ],
  },
  Slot: {
    id: "Slot",
    name: "Resonant Slot / Aperture Antenna",
    category: "Complementary Planar Slot",
    designFormula: "Slot length L_s ≈ λg / 2 = c / (2·f0·√((εr+1)/2))",
    typicalGainDbi: "4.0 – 6.0 dBi",
    typicalBandwidth: "8% – 15%",
    polarization: "Linear (Orthogonal to slot)",
    visualSignature: "Narrow rectangular or ring slot cut out of a large metallic ground plane.",
    typicalBands: [
      { label: "2.45 GHz · ISM", freqGhz: 2.45 },
      { label: "5.80 GHz · C-Band", freqGhz: 5.8 },
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
    ],
  },
  FoldedDipole: {
    id: "FoldedDipole",
    name: "Folded Dipole (300 Ω Balanced)",
    category: "Balanced Wire / Printed Loop-Dipole",
    designFormula: "L ≈ 0.48 λ0,  Z_in ≈ 4 · Z_dipole ≈ 292 Ω",
    typicalGainDbi: "2.15 – 2.5 dBi",
    typicalBandwidth: "15% – 25%",
    polarization: "Linear",
    visualSignature: "Parallel closed-loop two-wire dipole fed at the center of one leg.",
    typicalBands: [
      { label: "0.433 GHz · UHF", freqGhz: 0.433 },
      { label: "0.915 GHz · ISM", freqGhz: 0.915 },
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
    ],
  },
  LogPeriodic: {
    id: "LogPeriodic",
    name: "Log-Periodic Dipole Array (LPDA)",
    category: "Frequency-Independent Directional",
    designFormula: "L_{n+1}/L_n = d_{n+1}/d_n = τ ∈ [0.80, 0.92]",
    typicalGainDbi: "7.0 – 10.5 dBi",
    typicalBandwidth: "60% – 150% (Multi-octave)",
    polarization: "Linear",
    visualSignature: "Series of progressively scaled dipole elements along a central boom/feed line.",
    typicalBands: [
      { label: "0.915 GHz · Wideband", freqGhz: 0.915 },
      { label: "2.45 GHz · EMC/Test", freqGhz: 2.45 },
      { label: "5.80 GHz · Broadband", freqGhz: 5.8 },
    ],
  },
  Helical: {
    id: "Helical",
    name: "Axial-Mode Helical Antenna",
    category: "Traveling-Wave Circularly Polarized",
    designFormula: "C ≈ λ0,  S ≈ 0.25 λ0,  G ≈ 15·N·(C/λ0)²·(S/λ0)",
    typicalGainDbi: "10.0 – 15.0 dBic",
    typicalBandwidth: "35% – 55% (Axial Ratio < 3 dB)",
    polarization: "Circular (RHCP / LHCP)",
    visualSignature: "Coiled helical wire/conductor winding above a circular or square ground cup.",
    typicalBands: [
      { label: "0.437 GHz · CubeSat UHF", freqGhz: 0.437 },
      { label: "1.575 GHz · GNSS", freqGhz: 1.575 },
      { label: "2.45 GHz · FPV / S-Band", freqGhz: 2.45 },
    ],
  },
  Biconical: {
    id: "Biconical",
    name: "Biconical Omnidirectional Antenna",
    category: "Ultra-Wideband EMC / Reference",
    designFormula: "Z0 = 120·ln(cot(θ_cone / 4))",
    typicalGainDbi: "1.5 – 3.0 dBi",
    typicalBandwidth: "80% – 140%",
    polarization: "Linear (Vertical)",
    visualSignature: "Two symmetric opposing cones or conical wire cages meeting at the center feed.",
    typicalBands: [
      { label: "0.915 GHz · EMC", freqGhz: 0.915 },
      { label: "2.45 GHz · Wideband", freqGhz: 2.45 },
      { label: "5.80 GHz · Broadband", freqGhz: 5.8 },
    ],
  },
  Whip: {
    id: "Whip",
    name: "Quarter-Wave / 5/8λ Whip",
    category: "Vertical Monopole / Mobile",
    designFormula: "L = 0.25 λ0 (or 0.625 λ0) above vehicle/chassis ground",
    typicalGainDbi: "2.15 – 4.2 dBi",
    typicalBandwidth: "10% – 18%",
    polarization: "Vertical",
    visualSignature: "Slender vertical metallic rod or spring-base whip above a small base connector.",
    typicalBands: [
      { label: "0.433 GHz · Telemetry", freqGhz: 0.433 },
      { label: "0.915 GHz · LoRa", freqGhz: 0.915 },
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
    ],
  },
  CorrugatedHorn: {
    id: "CorrugatedHorn",
    name: "Corrugated Conical Horn",
    category: "Low-Sidelobe Waveguide Feed",
    designFormula: "λ/4 circumferential slots suppress cross-pol; η_a ≈ 0.62",
    typicalGainDbi: "15.0 – 22.0 dBi",
    typicalBandwidth: "40% – 60%",
    polarization: "Linear / Dual-Pol (Ultra-low XPD)",
    visualSignature: "Conical waveguide horn with concentric internal choke/corrugation rings.",
    typicalBands: [
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
      { label: "28.0 GHz · Ka-Band", freqGhz: 28.0 },
      { label: "38.0 GHz · mmWave", freqGhz: 38.0 },
    ],
  },
  Parabolic: {
    id: "Parabolic",
    name: "Parabolic Reflector Dish",
    category: "High-Gain Reflector Aperture",
    designFormula: "G = 10·log10(η_a · (π·D / λ0)²),  HPBW ≈ 70·λ0 / D",
    typicalGainDbi: "24.0 – 38.0 dBi",
    typicalBandwidth: "20% – 35% (Feed-limited)",
    polarization: "Linear / Dual / Circular",
    visualSignature: "Large concave parabolic dish with a central or offset feed horn on tripod struts.",
    typicalBands: [
      { label: "5.80 GHz · PtP Backhaul", freqGhz: 5.8 },
      { label: "12.0 GHz · Ku-Band Sat", freqGhz: 12.0 },
      { label: "28.0 GHz · Ka-Band", freqGhz: 28.0 },
    ],
  },
  Cassegrain: {
    id: "Cassegrain",
    name: "Cassegrain Dual-Reflector Dish",
    category: "Deep-Space / High-Gain Dual Reflector",
    designFormula: "Main paraboloid D + hyperbolic sub-reflector; η_a ≈ 0.65",
    typicalGainDbi: "28.0 – 42.0 dBi",
    typicalBandwidth: "20% – 30%",
    polarization: "Dual-Pol / Circular",
    visualSignature: "Parabolic main dish with a secondary hyperbolic sub-reflector mounted at the focus.",
    typicalBands: [
      { label: "12.0 GHz · Ku-Band", freqGhz: 12.0 },
      { label: "20.0 GHz · Ka-Band", freqGhz: 20.0 },
      { label: "32.0 GHz · Deep Space", freqGhz: 32.0 },
    ],
  },
  LeakyWave: {
    id: "LeakyWave",
    name: "Periodic Leaky-Wave Antenna",
    category: "Frequency-Scanning Traveling Wave",
    designFormula: "sin(θ_beam) ≈ β_n / k0 = (β0 + 2πn/p) / k0",
    typicalGainDbi: "10.0 – 16.0 dBi",
    typicalBandwidth: "15% – 30% (Beam-scanning)",
    polarization: "Linear",
    visualSignature: "Long periodic modulated microstrip/SIW waveguide line with radiating slots or stubs.",
    typicalBands: [
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
      { label: "24.0 GHz · Radar", freqGhz: 24.0 },
      { label: "60.0 GHz · V-Band", freqGhz: 60.0 },
    ],
  },
  DRA: {
    id: "DRA",
    name: "Dielectric Resonator Antenna (DRA)",
    category: "3D Ceramic Resonator",
    designFormula: "TE111/HEM11δ mode: f0 ∝ c / (2·a·√εr) with high Q & low metal loss",
    typicalGainDbi: "5.0 – 8.0 dBi",
    typicalBandwidth: "8% – 20%",
    polarization: "Linear / Circular",
    visualSignature: "3D rectangular or cylindrical high-εr ceramic block seated on a ground plane.",
    typicalBands: [
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "5.80 GHz · ISM", freqGhz: 5.8 },
      { label: "28.0 GHz · mmWave", freqGhz: 28.0 },
    ],
  },
  PhasedArray: {
    id: "PhasedArray",
    name: "Active Electronically Steered Phased Array",
    category: "Beamforming 2D Array",
    designFormula: "Δφ = (2π·d/λ0)·sin(θ0),  G ≈ N_elem · G_elem · cos(θ0)",
    typicalGainDbi: "14.0 – 24.0 dBi",
    typicalBandwidth: "5% – 12%",
    polarization: "Dual-Linear / Circular",
    visualSignature: "Dense uniform 2D lattice of patch/dipole elements with phase-shifter feed network.",
    typicalBands: [
      { label: "3.50 GHz · 5G", freqGhz: 3.5 },
      { label: "10.0 GHz · X-Band Radar", freqGhz: 10.0 },
      { label: "28.0 GHz · 5G FR2", freqGhz: 28.0 },
    ],
  },
  MIMO: {
    id: "MIMO",
    name: "Multi-Port MIMO Antenna (2×2 / 4×4)",
    category: "High-Isolation Diversity Array",
    designFormula: "ECC < 0.05,  |S21| < −20 dB via DGS/neutralization line",
    typicalGainDbi: "5.0 – 9.0 dBi",
    typicalBandwidth: "6% – 15%",
    polarization: "Orthogonal / Diversity",
    visualSignature: "Multiple orthogonally oriented radiating elements on a single PCB with decoupling slots.",
    typicalBands: [
      { label: "2.45 GHz · Wi-Fi", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "5.80 GHz · Wi-Fi 6E", freqGhz: 5.8 },
    ],
  },
  MassiveMIMO: {
    id: "MassiveMIMO",
    name: "Massive MIMO Base-Station Panel (64T64R)",
    category: "5G Sub-6 / mmWave Panel",
    designFormula: "64–256 dual-polarized sub-arrays at λ0/2 spacing",
    typicalGainDbi: "18.0 – 25.0 dBi",
    typicalBandwidth: "8% – 15%",
    polarization: "±45° Dual-Slant",
    visualSignature: "Large rectangular panel of ±45° cross-dipole or patch sub-arrays.",
    typicalBands: [
      { label: "3.50 GHz · 5G n78", freqGhz: 3.5 },
      { label: "4.80 GHz · n79", freqGhz: 4.8 },
      { label: "28.0 GHz · mmWave", freqGhz: 28.0 },
    ],
  },
  Reflectarray: {
    id: "Reflectarray",
    name: "Planar Microstrip Reflectarray",
    category: "Flat High-Gain Spatial Array",
    designFormula: "Phase compensation φ_i = k0·(R_i − r_i·u0) via variable patch size",
    typicalGainDbi: "22.0 – 32.0 dBi",
    typicalBandwidth: "8% – 15%",
    polarization: "Linear / Circular",
    visualSignature: "Flat grid of variably sized patches/rings illuminated by an offset feed horn.",
    typicalBands: [
      { label: "10.0 GHz · X-Band", freqGhz: 10.0 },
      { label: "28.0 GHz · Ka-Band", freqGhz: 28.0 },
      { label: "60.0 GHz · V-Band", freqGhz: 60.0 },
    ],
  },
  Metamaterial: {
    id: "Metamaterial",
    name: "Metamaterial / EBG / CSRR Antenna",
    category: "Periodic Sub-Wavelength Unit-Cell",
    designFormula: "SRR/CSRR negative-μ/ε dispersion shifts f0 below λg/2",
    typicalGainDbi: "6.5 – 11.0 dBi",
    typicalBandwidth: "5% – 15%",
    polarization: "Linear / Circular",
    visualSignature: "Patch or waveguide loaded with periodic split-ring resonators (SRR) or mushroom EBG cells.",
    typicalBands: [
      { label: "2.45 GHz · ISM", freqGhz: 2.45 },
      { label: "3.50 GHz · 5G", freqGhz: 3.5 },
      { label: "5.80 GHz · WLAN", freqGhz: 5.8 },
    ],
  },
  RFID: {
    id: "RFID",
    name: "UHF RFID Tag / Reader Antenna",
    category: "Conjugate-Matched Compact Tag",
    designFormula: "Z_ant = Z_chip* (conjugate match, e.g., 18 + j140 Ω)",
    typicalGainDbi: "1.5 – 3.0 dBi",
    typicalBandwidth: "4% – 8% (860–960 MHz)",
    polarization: "Linear / Circular",
    visualSignature: "T-match meandered aluminum/copper inlay dipole on thin PET/FR-4.",
    typicalBands: [
      { label: "0.868 GHz · ETSI UHF", freqGhz: 0.868 },
      { label: "0.915 GHz · FCC UHF", freqGhz: 0.915 },
      { label: "2.45 GHz · Active Tag", freqGhz: 2.45 },
    ],
  },
  NFC: {
    id: "NFC",
    name: "13.56 MHz NFC Planar Spiral Coil",
    category: "Inductive Near-Field Coupling",
    designFormula: "f0 = 1 / (2π·√(L_coil · C_tune)) = 13.56 MHz",
    typicalGainDbi: "−12 – +0.5 dBi (Near-field)",
    typicalBandwidth: "6% – 10% (Q ≈ 10–25)",
    polarization: "Magnetic Normal (H_z)",
    visualSignature: "Multi-turn rectangular or circular planar copper spiral coil on PCB/FPC.",
    typicalBands: [
      { label: "0.01356 GHz · 13.56 MHz NFC", freqGhz: 0.01356 },
      { label: "0.433 GHz · LF/UHF", freqGhz: 0.433 },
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

  // Filename cues across all 34 antenna topologies
  const fnMap: [RegExp, string, string][] = [
    [/massive[-_ ]?mimo|64t64r/, "MassiveMIMO", "Filename indicates Massive MIMO panel."],
    [/mimo|diversity|2port|4port/, "MIMO", "Filename indicates Multi-Port MIMO."],
    [/phased[-_ ]?array|beamform/, "PhasedArray", "Filename indicates Phased Array."],
    [/reflectarray/, "Reflectarray", "Filename indicates Reflectarray."],
    [/array|2x2|4x4/, "Array", "Filename indicates multi-element Array."],
    [/slot[-_ ]?patch|u[-_ ]?slot|e[-_ ]?patch/, "SlotPatch", "Filename indicates Slotted Patch."],
    [/inset/, "InsetPatch", "Filename indicates Inset-Fed Patch."],
    [/pifa|inverted[-_ ]?f/, "PIFA", "Filename indicates PIFA."],
    [/meander|serpentine/, "Meander", "Filename indicates Meander-Line."],
    [/fractal|sierpinski|koch/, "Fractal", "Filename indicates Fractal antenna."],
    [/bowtie|bow[-_ ]?tie/, "Bowtie", "Filename indicates Bowtie."],
    [/metamaterial|ebg|csrr|srr/, "Metamaterial", "Filename indicates Metamaterial/EBG."],
    [/leaky[-_ ]?wave|lwa/, "LeakyWave", "Filename indicates Leaky-Wave."],
    [/dra|dielectric[-_ ]?resonator/, "DRA", "Filename indicates Dielectric Resonator."],
    [/corrugated[-_ ]?horn/, "CorrugatedHorn", "Filename indicates Corrugated Horn."],
    [/cassegrain/, "Cassegrain", "Filename indicates Cassegrain Reflector."],
    [/parabolic|dish/, "Parabolic", "Filename indicates Parabolic Dish."],
    [/log[-_ ]?periodic|lpda/, "LogPeriodic", "Filename indicates Log-Periodic Dipole Array."],
    [/helical|helix/, "Helical", "Filename indicates Helical antenna."],
    [/biconical/, "Biconical", "Filename indicates Biconical antenna."],
    [/folded[-_ ]?dipole/, "FoldedDipole", "Filename indicates Folded Dipole."],
    [/rfid/, "RFID", "Filename indicates RFID tag/reader."],
    [/nfc|13\.56/, "NFC", "Filename indicates NFC coil."],
    [/whip/, "Whip", "Filename indicates Whip antenna."],
    [/yagi/, "Yagi", "Filename indicates Yagi-Uda."],
    [/vivaldi|taper/, "Vivaldi", "Filename indicates Vivaldi tapered-slot."],
    [/horn|wr90|waveguide/, "Horn", "Filename indicates Waveguide Horn."],
    [/spiral/, "Spiral", "Filename indicates Spiral antenna."],
    [/monopole/, "Monopole", "Filename indicates Monopole."],
    [/dipole/, "Dipole", "Filename indicates Dipole."],
    [/slot/, "Slot", "Filename indicates Slot antenna."],
    [/loop/, "Loop", "Filename indicates Loop antenna."],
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
