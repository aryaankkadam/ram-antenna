import type { DesignInput, simulateDesign } from "./antenna";

export type Tab =
  | "studio"
  | "designer"
  | "analyzer"
  | "projects"
  | "integrations"
  | "paper"
  | "organizer"
  | "models"
  | "anaconda";
export type Results = ReturnType<typeof simulateDesign>;
export type Design = DesignInput & { name: string };
export interface SavedDesign {
  id: number;
  name: string;
  antennaType: string;
  frequencyGhz: number;
  substrate: string;
  gainDbi: number | null;
  efficiency: number | null;
  s11Db: number | null;
  vswr: number | null;
  bandwidthGhz: number | null;
  params: Design | null;
  createdAt: string;
}
export const ANTENNAS = [
  // Planar / PCB / Integrated
  { id: "Array", name: "Microstrip Patch Array", description: "2×2 or N×M planar corporate-fed array" },
  { id: "Patch", name: "Microstrip Patch", description: "Low-profile rectangular resonant patch" },
  { id: "PIFA", name: "Planar Inverted-F (PIFA)", description: "Compact mobile/IoT shorted planar radiator" },
  { id: "IFA", name: "Inverted-F Antenna (IFA)", description: "PCB trace monopole with shunt stub match" },
  { id: "Slot", name: "Slot / Aperture Antenna", description: "Half-wave slot cut into ground plane" },
  { id: "Meander", name: "Meander-Line Antenna", description: "Electrically small folded PCB trace" },
  { id: "Fractal", name: "Fractal (Sierpinski / Koch)", description: "Self-similar multiband planar geometry" },
  { id: "DRA", name: "Dielectric Resonator (DRA)", description: "Low-loss high-εr ceramic resonator" },
  { id: "Wearable", name: "Wearable / Textile Patch", description: "Flexible felt/polyimide body-worn radiator" },
  { id: "MIMO", name: "MIMO / Diversity Array", description: "Multi-port decoupled wireless array" },
  { id: "Metasurface", name: "RIS / Metasurface Array", description: "Periodic unit-cell phase-gradient surface" },
  { id: "Custom", name: "Cross / Dual-Pol Patch", description: "Two orthogonal dual-polarized arms" },
  // Wire & Omnidirectional
  { id: "Dipole", name: "Half-Wave Dipole", description: "Two balanced quarter-wave arms" },
  { id: "FoldedDipole", name: "Folded Dipole", description: "High-impedance 300Ω balanced loop dipole" },
  { id: "Monopole", name: "Quarter-Wave Monopole", description: "Vertical radiator above ground plane" },
  { id: "Whip", name: "Whip / Ground-Plane", description: "Flexible λ/4 or 5λ/8 resonant whip" },
  { id: "Loop", name: "Loop / Split-Ring", description: "Resonant circular or square magnetic loop" },
  { id: "Helical", name: "Helical (Axial / Normal)", description: "Circularly polarized end-fire helix" },
  { id: "Discone", name: "Discone Antenna", description: "Ultra-wideband omnidirectional VHF/UHF" },
  { id: "Collinear", name: "Collinear Array", description: "Stacked omnidirectional high-gain vertical" },
  // Directional & Traveling-Wave
  { id: "Yagi", name: "Yagi-Uda", description: "Parasitic boom with reflector & directors" },
  { id: "LPDA", name: "Log-Periodic Dipole (LPDA)", description: "Frequency-independent directional boom" },
  { id: "Vivaldi", name: "Vivaldi Tapered-Slot", description: "UWB exponential flared planar radiator" },
  { id: "Rhombic", name: "Rhombic Traveling-Wave", description: "High-gain HF/VHF diamond wire array" },
  { id: "Beverage", name: "Beverage Wave Antenna", description: "Low-noise directional long-wire" },
  { id: "Turnstile", name: "Turnstile / Crossed Dipole", description: "Quadrature-fed omnidirectional CP" },
  // Aperture & Reflector
  { id: "Horn", name: "Pyramidal Horn", description: "Wideband directional waveguide aperture" },
  { id: "Parabolic", name: "Parabolic Dish Reflector", description: "High-gain prime-focus microwave dish" },
  { id: "Cassegrain", name: "Cassegrain Dual-Reflector", description: "Hyperbolic sub-reflector satellite dish" },
  { id: "WaveguideSlot", name: "Waveguide Slot Array", description: "Slotted rectangular waveguide radar array" },
  { id: "CavitySlot", name: "Cavity-Backed Slot", description: "Unidirectional aerospace flush aperture" },
  // Broadband / UWB
  { id: "Spiral", name: "Archimedean Spiral", description: "Broadband circularly polarized radiator" },
  { id: "Biconical", name: "Biconical Broadband", description: "Symmetric wide-angle EMC/UWB cones" },
  { id: "Bowtie", name: "Bowtie Planar Dipole", description: "Triangular wideband printed dipole" },
];
export const MATERIALS = [
  { name: "F4BME220", er: 2.2, h: 1.5, loss: 0.0007 },
  { name: "FR4", er: 4.4, h: 1.6, loss: 0.02 },
  { name: "Rogers RO4003C", er: 3.55, h: 0.508, loss: 0.0027 },
  { name: "RT/duroid 5880", er: 2.2, h: 0.787, loss: 0.0009 },
  { name: "Rogers RO4350B", er: 3.66, h: 0.508, loss: 0.0037 },
  { name: "Air / Foam", er: 1.05, h: 3, loss: 0.0002 },
  { name: "Ceramic", er: 9.8, h: 0.635, loss: 0.001 },
];
export const FEEDS = ["Coaxial Probe", "Microstrip", "Inset Feed", "Edge Feed", "Waveguide", "CPW"];
export const POLARIZATIONS = ["Linear", "Circular", "Dual", "Vertical", "Horizontal"];
export const DEFAULT_DESIGN: Design = {
  name: "Patch Array 01",
  antennaType: "Array",
  frequencyGhz: 4.8,
  substrate: "F4BME220",
  thicknessMm: 1.5,
  dielectric: 2.2,
  feedType: "Coaxial Probe",
  polarization: "Linear",
  targetGain: 10,
};
export const typeName = (type: string) => ANTENNAS.find((t) => t.id === type)?.name || type;
export const materialOf = (name: string) => MATERIALS.find((s) => s.name === name) || MATERIALS[1];
export function designFromProject(p: SavedDesign): Design {
  const m = materialOf(p.substrate);
  return {
    ...DEFAULT_DESIGN,
    thicknessMm: m.h,
    dielectric: m.er,
    ...p.params,
    name: p.name,
    antennaType: p.antennaType,
    frequencyGhz: p.frequencyGhz,
    substrate: p.substrate,
    feedType: p.params?.feedType === "50Ω Microstrip" ? "Microstrip" : p.params?.feedType || "Coaxial Probe",
  };
}
export function checkDesign(d: DesignInput) {
  if (!ANTENNAS.some((t) => t.id === d?.antennaType)) return "Select an antenna type.";
  if (!Number.isFinite(d.frequencyGhz) || d.frequencyGhz < 0.1 || d.frequencyGhz > 40)
    return "Set the frequency between 0.1 and 40 GHz.";
  if (!Number.isFinite(d.thicknessMm) || d.thicknessMm < 0.05 || d.thicknessMm > 10)
    return "Set a thickness between 0.05 and 10 mm.";
  if (!Number.isFinite(d.targetGain) || d.targetGain < -10 || d.targetGain > 60)
    return "Set a target gain between −10 and 60 dBi.";
  if (
    typeof d.feedType !== "string" ||
    typeof d.polarization !== "string" ||
    typeof d.substrate !== "string" ||
    !Number.isFinite(d.dielectric) ||
    d.dielectric < 1 ||
    d.dielectric > 30
  )
    return "Check the material and feed settings.";
  return "";
}
export function downloadText(fileName: string, contents: string, type = "text/plain") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([contents], { type }));
  link.download = fileName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
export function fileSlug(name: string) {
  return name.replace(/[^a-z0-9.-]+/gi, "_").slice(0, 100) || "Shri Ram APS";
}
export function ghz(f: number) {
  return f.toFixed(3).replace(/0$/, "");
}
export function db(n: number, digits = 2) {
  return n.toFixed(digits).replace("-", "−");
}
export const kitUrl = "downloads/Ram_OptionA_Kit.zip";
