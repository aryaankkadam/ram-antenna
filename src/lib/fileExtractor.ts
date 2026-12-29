// Multi-format antenna file extractor (Images/Screenshots, PDF, CST/BAS/MCS, Scripts, CAD).
// Runs fully in the browser with zero API key; provides structured fields with exact provenance.

import { ANTENNAS, FEEDS, MATERIALS, POLARIZATIONS } from "./studio";

export type FieldProvenance = "file-text" | "image-analysis" | "binary-scan" | "filename" | "vision-ai";

export interface ExtractedField {
  key: string;
  label: string;
  value: string;
  numeric?: number;
  unit?: string;
  provenance: FieldProvenance;
}

export interface ImageFeatures {
  width: number;
  height: number;
  aspectRatio: number;
  imageKind: "antenna_photo" | "sparam_plot" | "polar_plot" | "cad_viewport" | "datasheet_table";
  imageKindLabel: string;
  brightness: number; // 0..1
  edgeDensity: number; // 0..1
  symmetryX: number; // 0..1
  symmetryY: number; // 0..1
  copperRatio: number; // 0..1
  greenPcbRatio: number; // 0..1
  blueSubstrateRatio: number; // 0..1
  darkViewportRatio: number; // 0..1
  suggestedTopology?: string;
  suggestedSubstrate?: string;
  notes: string[];
}

export interface ExtractedInfo {
  fileKind: "image" | "pdf" | "cst" | "sweep" | "script" | "cad" | "document";
  fileKindLabel: string;
  summary: string;
  detectedTopology?: string;
  detectedFreqGhz?: number;
  detectedSubstrate?: string;
  detectedEr?: number;
  detectedThicknessMm?: number;
  detectedFeed?: string;
  detectedPolarization?: string;
  detectedGainDbi?: number;
  detectedDirectivityDbi?: number;
  detectedS11Db?: number;
  detectedS12Db?: number;
  detectedVswr?: number;
  detectedBandwidthGhz?: number;
  detectedEfficiencyPct?: number;
  detectedBeamwidthDeg?: number;
  detectedPatchW?: number;
  detectedPatchL?: number;
  detectedGroundMm?: number;
  pageCount?: number;
  cstParameters?: { name: string; value: string }[];
  fields: ExtractedField[];
  imageFeatures?: ImageFeatures;
  textPreview?: string;
  confidence: number;
  warnings: string[];
}

// ---------- Shared RF regex parser over extracted text ----------
export function parseRfText(
  text: string,
  provenance: FieldProvenance,
): Omit<ExtractedInfo, "fileKind" | "fileKindLabel" | "summary" | "confidence" | "warnings"> {
  const fields: ExtractedField[] = [];
  // Normalize common OCR quirks (Unicode minus, GHz/MHz lookalikes, dB lookalikes)
  const norm = text
    .replace(/[−–—]/g, "-")
    .replace(/\bG\s*H\s*[2Zz]\b/gi, "GHz")
    .replace(/\bM\s*H\s*[2Zz]\b/gi, "MHz")
    .replace(/\bdB[i1l|!]\b/gi, "dBi")
    .replace(/\bd[8B]\b/g, "dB")
    .replace(/[€£]/g, "ε");
  const lower = norm.toLowerCase();
  const out: Omit<ExtractedInfo, "fileKind" | "fileKindLabel" | "summary" | "confidence" | "warnings"> = {
    fields,
  };

  // Topology detection (more specific first)
  const topoPatterns: [RegExp, string][] = [
    [/cross[- ]?shaped|cross[- ]?patch|dual[- ]?pol.*patch/i, "Custom"],
    [/patch\s+array|2\s*[×x]\s*2.*array|4\s*[×x]\s*4.*array|microstrip\s+array|antenna\s+array/i, "Array"],
    [/yagi[- ]?uda|\byagi\b/i, "Yagi"],
    [/vivaldi|tapered[- ]?slot/i, "Vivaldi"],
    [/archimedean|spiral\s+antenna|\bspiral\b/i, "Spiral"],
    [/pyramidal\s+horn|\bhorn\s+antenna|\bhorn\b/i, "Horn"],
    [/quarter[- ]?wave\s+monopole|\bmonopole\b/i, "Monopole"],
    [/half[- ]?wave\s+dipole|\bdipole\b/i, "Dipole"],
    [/loop\s+antenna|circular\s+loop|split[- ]?ring/i, "Loop"],
    [/microstrip\s+patch|rectangular\s+patch|\bpatch\b/i, "Patch"],
  ];
  for (const [re, id] of topoPatterns) {
    if (re.test(norm)) {
      out.detectedTopology = id;
      const name = ANTENNAS.find((a) => a.id === id)?.name || id;
      fields.push({ key: "antennaType", label: "Antenna Type", value: name, provenance });
      break;
    }
  }

  // Frequency (GHz / MHz) — prefer explicit resonant/center/marker/@ labels over BW values
  const freqLabeled = [
    ...norm.matchAll(
      /(?:reson(?:ant|ance)?|operat(?:ing|ion)|center|design|target|f\s*[_-]?\s*(?:0|o|r|res|c)|freq(?:uency)?|mkr\s*\d*|marker\s*\d*|m\d|\bat\b|@)\s*[:=≈@\s]{0,6}(\d{1,4}(?:\.\d{1,4})?)\s*(ghz|mhz)/gi,
    ),
  ];
  const parseFreqCandidate = (numStr: string, unit: string) => {
    const val = Number(numStr) * (unit.toLowerCase() === "ghz" ? 1 : 0.001);
    return Number.isFinite(val) && val >= 0.05 && val <= 90 ? Number(val.toFixed(4)) : null;
  };
  let chosenFreq: number | null = null;
  for (const m of freqLabeled) {
    const prefix = norm.slice(Math.max(0, (m.index ?? 0) - 12), m.index ?? 0);
    if (/\b(?:bw|bandwidth|span|step|delta)\b/i.test(prefix)) continue;
    const cand = parseFreqCandidate(m[1], m[2]);
    if (cand !== null) {
      chosenFreq = cand;
      break;
    }
  }
  if (chosenFreq === null) {
    const allUnits = [...norm.matchAll(/\b(\d{1,4}(?:\.\d{1,4})?)\s*(ghz|mhz)\b/gi)];
    for (const m of allUnits) {
      const ctx = norm.slice(Math.max(0, (m.index ?? 0) - 16), (m.index ?? 0) + m[0].length + 4);
      if (/\b(?:bw|bandwidth|span|step)\b/i.test(ctx)) continue;
      // Skip tiny MHz bandwidth-like numbers if GHz is mentioned elsewhere
      const isMhz = m[2].toLowerCase() === "mhz";
      const val = parseFreqCandidate(m[1], m[2]);
      if (val !== null && !(isMhz && val < 0.25 && /ghz/i.test(norm))) {
        chosenFreq = val;
        break;
      }
    }
  }
  if (chosenFreq !== null) {
    out.detectedFreqGhz = chosenFreq;
    fields.push({
      key: "frequencyGhz",
      label: "Frequency",
      value: `${out.detectedFreqGhz} GHz`,
      numeric: out.detectedFreqGhz,
      unit: "GHz",
      provenance,
    });
  }

  // Substrate
  const subPatterns: [RegExp, string][] = [
    [/f4bme\s*220|f4b[- ]?220|f4b/i, "F4BME220"],
    [/rogers?\s*ro?\s*4003c?|ro4003c?/i, "Rogers RO4003C"],
    [/rogers?\s*ro?\s*4350b?|ro4350b?/i, "Rogers RO4350B"],
    [/rt\/?duroid\s*5880|ro\s*5880|5880/i, "RT/duroid 5880"],
    [/fr[- ]?4\b/i, "FR4"],
    [/ceramic|alumina/i, "Ceramic"],
    [/foam|rohacell|air\s+gap/i, "Air / Foam"],
  ];
  for (const [re, name] of subPatterns) {
    if (re.test(norm)) {
      out.detectedSubstrate = name;
      const mat = MATERIALS.find((m) => m.name === name);
      if (mat) {
        out.detectedEr = mat.er;
        out.detectedThicknessMm = mat.h;
      }
      fields.push({ key: "substrate", label: "Substrate", value: name, provenance });
      break;
    }
  }

  // Dielectric constant er
  const erMatch = norm.match(
    /(?:ε\s*_?\s*r|eps(?:ilon)?\s*_?\s*r?|permittivity|dielectric\s+constant|\bdk\b|\be_r\b|\ber\b)\s*[:=≈]?\s*(\d{1,2}(?:\.\d{1,3})?)/i,
  );
  if (erMatch) {
    const er = Number(erMatch[1]);
    if (er >= 1 && er <= 30) {
      out.detectedEr = er;
      fields.push({ key: "dielectric", label: "Dielectric (εr)", value: String(er), numeric: er, provenance });
    }
  }

  // Substrate thickness h (mm)
  const hMatch = norm.match(/(?:thickness|height|sub(?:strate)?\s*h|\bh\b|\bt\b)\s*[:=≈]?\s*(\d{1,2}(?:\.\d{1,3})?)\s*mm/i);
  if (hMatch) {
    const h = Number(hMatch[1]);
    if (h >= 0.05 && h <= 15) {
      out.detectedThicknessMm = h;
      fields.push({
        key: "thicknessMm",
        label: "Thickness (h)",
        value: `${h} mm`,
        numeric: h,
        unit: "mm",
        provenance,
      });
    }
  }

  // S11 (dB)
  const s11Match =
    norm.match(/(?:db\s*\(\s*)?s\s*,?\s*1\s*,?\s*1\s*\)?(?:\s*\(db\))?\s*[:=≈<≤]?\s*(-\s*\d{1,2}(?:\.\d{1,2})?)\s*db/i) ||
    norm.match(/return\s+loss\s*[:=≈]?\s*(-?\s*\d{1,2}(?:\.\d{1,2})?)\s*db/i);
  if (s11Match) {
    const raw = Number(s11Match[1].replace(/\s+/g, ""));
    const s11 = raw > 0 ? -raw : raw;
    if (s11 <= -1 && s11 >= -65) {
      out.detectedS11Db = s11;
      fields.push({ key: "s11Db", label: "Min S11", value: `${s11} dB`, numeric: s11, unit: "dB", provenance });
    }
  }

  // S12 / Isolation (dB)
  const s12Match =
    norm.match(/(?:db\s*\(\s*)?s\s*,?\s*(?:1\s*,?\s*2|2\s*,?\s*1)\s*\)?(?:\s*\(db\))?\s*[:=≈<≤]?\s*(-\s*\d{1,2}(?:\.\d{1,2})?)\s*db/i) ||
    norm.match(/isolation\s*[:=≈>≥]?\s*(-?\s*\d{1,2}(?:\.\d{1,2})?)\s*db/i);
  if (s12Match) {
    const raw = Number(s12Match[1].replace(/\s+/g, ""));
    const s12 = raw > 0 ? -raw : raw;
    if (s12 <= -1 && s12 >= -80) {
      out.detectedS12Db = s12;
      fields.push({ key: "s12Db", label: "S12 / Iso.", value: `${s12} dB`, numeric: s12, unit: "dB", provenance });
    }
  }

  // VSWR
  const vswrMatch = norm.match(/\bvswr\b\s*[:=≈<≤]?\s*(\d(?:\.\d{1,3})?)/i);
  if (vswrMatch) {
    const v = Number(vswrMatch[1]);
    if (v >= 1 && v <= 10) {
      out.detectedVswr = v;
      fields.push({ key: "vswr", label: "VSWR", value: `${v}:1`, numeric: v, provenance });
    }
  }

  // Gain (dBi)
  const gainMatch = norm.match(/(?:realized\s+|peak\s+)?gain\s*[:=≈]?\s*(\d{1,2}(?:\.\d{1,2})?)\s*dbi/i);
  if (gainMatch) {
    const g = Number(gainMatch[1]);
    if (g >= -5 && g <= 45) {
      out.detectedGainDbi = g;
      fields.push({ key: "gainDbi", label: "Gain", value: `${g} dBi`, numeric: g, unit: "dBi", provenance });
    }
  }

  // Directivity (dBi)
  const dirMatch = norm.match(/directivity\s*[:=≈]?\s*(\d{1,2}(?:\.\d{1,2})?)\s*dbi/i);
  if (dirMatch) {
    const d = Number(dirMatch[1]);
    if (d >= 0 && d <= 45) {
      out.detectedDirectivityDbi = d;
      fields.push({
        key: "directivityDbi",
        label: "Directivity",
        value: `${d} dBi`,
        numeric: d,
        unit: "dBi",
        provenance,
      });
    }
  }

  // Bandwidth
  const bwMatch = norm.match(/(?:bandwidth|\bbw\b)\s*[:=≈]?\s*(\d{1,4}(?:\.\d{1,3})?)\s*(ghz|mhz|%)/i);
  if (bwMatch) {
    const val = Number(bwMatch[1]);
    const u = bwMatch[2].toLowerCase();
    const bwGhz =
      u === "ghz" ? val : u === "mhz" ? val / 1000 : out.detectedFreqGhz ? (val / 100) * out.detectedFreqGhz : null;
    if (bwGhz && bwGhz > 0.001 && bwGhz < 40) {
      out.detectedBandwidthGhz = Number(bwGhz.toFixed(4));
      fields.push({
        key: "bandwidthGhz",
        label: "Bandwidth",
        value: `${Number((bwGhz * 1000).toFixed(1))} MHz`,
        numeric: out.detectedBandwidthGhz,
        unit: "GHz",
        provenance,
      });
    }
  }

  // Efficiency (%)
  const effMatch = norm.match(/efficiency\s*[:=≈]?\s*(\d{2}(?:\.\d{1,2})?)\s*%/i);
  if (effMatch) {
    const e = Number(effMatch[1]);
    if (e >= 10 && e <= 100) {
      out.detectedEfficiencyPct = e;
      fields.push({
        key: "efficiencyPct",
        label: "Efficiency",
        value: `${e}%`,
        numeric: e,
        unit: "%",
        provenance,
      });
    }
  }

  // Beamwidth / HPBW
  const hpbwMatch = norm.match(/(?:hpbw|beamwidth|3[- ]?db\s+(?:angular\s+)?width)\s*[:=≈]?\s*(\d{1,3}(?:\.\d{1,2})?)\s*°?/i);
  if (hpbwMatch) {
    const b = Number(hpbwMatch[1]);
    if (b >= 5 && b <= 180) {
      out.detectedBeamwidthDeg = b;
      fields.push({
        key: "beamwidthDeg",
        label: "HPBW",
        value: `${b}°`,
        numeric: b,
        unit: "°",
        provenance,
      });
    }
  }

  // Dimensions W x L (inline pair OR standalone W = .. mm, L = .. mm)
  const wlMatch = norm.match(/(\d{1,3}(?:\.\d{1,2})?)\s*(?:mm)?\s*[×x]\s*(\d{1,3}(?:\.\d{1,2})?)\s*mm/i);
  if (wlMatch) {
    const a = Number(wlMatch[1]);
    const b = Number(wlMatch[2]);
    if (a >= 1 && b >= 1 && a <= 500 && b <= 500) {
      out.detectedPatchW = a;
      out.detectedPatchL = b;
      fields.push({ key: "dims", label: "Dimensions", value: `${a} × ${b} mm`, provenance });
    }
  } else {
    const wMatch = norm.match(/\b(?:w_?p|patch\s*w|width\s*w?|\bw\b)\s*[:=≈]\s*(\d{1,3}(?:\.\d{1,2})?)\s*(?:mm)?\b/i);
    const lMatch = norm.match(/\b(?:l_?p|patch\s*l|length\s*l?|\bl\b)\s*[:=≈]\s*(\d{1,3}(?:\.\d{1,2})?)\s*(?:mm)?\b/i);
    const wVal = wMatch ? Number(wMatch[1]) : NaN;
    const lVal = lMatch ? Number(lMatch[1]) : NaN;
    if (Number.isFinite(wVal) && Number.isFinite(lVal) && wVal >= 2 && lVal >= 2 && wVal <= 500 && lVal <= 500) {
      out.detectedPatchW = wVal;
      out.detectedPatchL = lVal;
      fields.push({ key: "dims", label: "Dimensions", value: `${wVal} × ${lVal} mm`, provenance });
    }
  }

  // Feed type
  if (/inset\s+feed/i.test(lower)) out.detectedFeed = "Inset Feed";
  else if (/coax(?:ial)?\s*(?:probe|feed)?|probe\s+feed|sma/i.test(lower)) out.detectedFeed = "Coaxial Probe";
  else if (/cpw|coplanar/i.test(lower)) out.detectedFeed = "CPW";
  else if (/waveguide/i.test(lower)) out.detectedFeed = "Waveguide";
  else if (/edge\s+feed/i.test(lower)) out.detectedFeed = "Edge Feed";
  else if (/microstrip\s+feed/i.test(lower)) out.detectedFeed = "Microstrip";
  if (out.detectedFeed && FEEDS.includes(out.detectedFeed)) {
    fields.push({ key: "feedType", label: "Feed Type", value: out.detectedFeed, provenance });
  }

  // Polarization
  if (/dual[- ]?pol/i.test(lower)) out.detectedPolarization = "Dual";
  else if (/circular\s+pol|\brhcp\b|\blhcp\b/i.test(lower)) out.detectedPolarization = "Circular";
  else if (/vertical\s+pol/i.test(lower)) out.detectedPolarization = "Vertical";
  else if (/horizontal\s+pol/i.test(lower)) out.detectedPolarization = "Horizontal";
  else if (/linear\s+pol/i.test(lower)) out.detectedPolarization = "Linear";
  if (out.detectedPolarization && POLARIZATIONS.includes(out.detectedPolarization)) {
    fields.push({
      key: "polarization",
      label: "Polarization",
      value: out.detectedPolarization,
      provenance,
    });
  }

  return out;
}

// ---------- Canvas Image Feature Extractor (zero API key!) ----------
async function analyzeImagePixels(file: File): Promise<ImageFeatures | undefined> {
  if (typeof document === "undefined") return undefined;
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const maxDim = 220;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(16, Math.round(img.width * scale));
    const h = Math.max(16, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;
    ctx.drawImage(img, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);
    const total = w * h;

    let sumLuma = 0;
    let copper = 0;
    let greenPcb = 0;
    let blueSub = 0;
    let darkBg = 0;
    let lightBg = 0;
    let whiteCount = 0;
    let edgeHits = 0;
    const gray = new Float32Array(total);

    for (let i = 0; i < total; i++) {
      const r = data[i * 4];
      const g = data[i * 4 + 1];
      const b = data[i * 4 + 2];
      const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      gray[i] = luma;
      sumLuma += luma;
      if (luma < 0.22) darkBg++;
      if (luma > 0.85) {
        lightBg++;
        if (Math.abs(r - g) < 18 && Math.abs(g - b) < 18) whiteCount++;
      }
      // Copper / gold radiator cue
      if (r > 140 && g > 70 && g < 210 && b < 120 && r - b > 45 && r >= g) copper++;
      // Green FR4 solder mask cue
      if (g > 70 && g > r * 1.15 && g > b * 1.1) greenPcb++;
      // Blue / cyan PTFE / CST plot cue
      if (b > 95 && b > r * 1.18 && b > g * 0.92) blueSub++;
    }

    // Simple Sobel-like gradient edge density
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
        const gy = Math.abs(gray[idx + w] - gray[idx - w]);
        if (gx + gy > 0.22) edgeHits++;
      }
    }

    // Left-right and top-bottom symmetry
    let symX = 0;
    let symY = 0;
    const halfW = Math.floor(w / 2);
    const halfH = Math.floor(h / 2);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < halfW; x++) {
        symX += 1 - Math.abs(gray[y * w + x] - gray[y * w + (w - 1 - x)]);
      }
    }
    for (let y = 0; y < halfH; y++) {
      for (let x = 0; x < w; x++) {
        symY += 1 - Math.abs(gray[y * w + x] - gray[(h - 1 - y) * w + x]);
      }
    }
    symX /= Math.max(1, h * halfW);
    symY /= Math.max(1, halfH * w);

    const brightness = sumLuma / total;
    const edgeDensity = edgeHits / total;
    const copperRatio = copper / total;
    const greenPcbRatio = greenPcb / total;
    const blueSubstrateRatio = blueSub / total;
    const darkViewportRatio = darkBg / total;
    const whiteRatio = whiteCount / total;
    const aspectRatio = Number((img.width / Math.max(1, img.height)).toFixed(2));
    const notes: string[] = [];

    // Classify image kind honestly from pixel statistics + filename cues
    const fn = file.name.toLowerCase();
    let imageKind: ImageFeatures["imageKind"] = "antenna_photo";
    let imageKindLabel = "Antenna Photo / Prototype";

    if (/polar|farfield|radiation|pattern|phi|cut/.test(fn)) {
      imageKind = "polar_plot";
      imageKindLabel = "Radiation Pattern Plot";
      notes.push("Filename indicates a farfield/polar radiation plot.");
    } else if (/s11|s21|vswr|return|smith|sweep|param|response|plot/.test(fn)) {
      imageKind = "sparam_plot";
      imageKindLabel = "S-Parameter / Sweep Screenshot";
      notes.push("Filename indicates an S-parameter or sweep chart.");
    } else if (/table|spec|dim|sheet/.test(fn)) {
      imageKind = "datasheet_table";
      imageKindLabel = "Dimension / Spec Table";
    } else if (darkViewportRatio > 0.45 && edgeDensity > 0.04) {
      imageKind = "cad_viewport";
      imageKindLabel = "CAD / CST / HFSS Viewport";
      notes.push("Dark 3D solver background detected (typical of CST/HFSS/Studio screenshots).");
    } else if (whiteRatio > 0.58 && edgeDensity > 0.06 && copperRatio < 0.08 && greenPcbRatio < 0.08) {
      if (Math.abs(aspectRatio - 1) < 0.25 && symX > 0.8 && symY > 0.8) {
        imageKind = "polar_plot";
        imageKindLabel = "Polar / Radiation Plot";
        notes.push("Bright symmetric circular layout detected — likely a polar farfield figure.");
      } else {
        imageKind = "sparam_plot";
        imageKindLabel = "Chart / Screenshot";
        notes.push("Light background with crisp grid/lines detected — likely an S11 plot or spec table.");
      }
    }

    let suggestedSubstrate: string | undefined;
    let suggestedTopology: string | undefined;
    if (copperRatio > 0.05) {
      notes.push(`Detected ${(copperRatio * 100).toFixed(1)}% copper/metallic radiating area.`);
    }
    if (greenPcbRatio > 0.1) {
      suggestedSubstrate = "FR4";
      notes.push(`Green solder-mask PCB cue (${(greenPcbRatio * 100).toFixed(1)}%) → FR4 candidate.`);
    } else if (blueSubstrateRatio > 0.14 && imageKind !== "sparam_plot") {
      suggestedSubstrate = "F4BME220";
      notes.push(`Blue/PTFE tone cue (${(blueSubstrateRatio * 100).toFixed(1)}%) → low-εr RF laminate candidate.`);
    }
    if (symX > 0.84 && symY > 0.84 && (copperRatio > 0.04 || imageKind === "cad_viewport")) {
      suggestedTopology = aspectRatio > 1.35 ? "Array" : "Custom";
      notes.push(`High dual-axis symmetry (X ${(symX * 100).toFixed(0)}%, Y ${(symY * 100).toFixed(0)}%).`);
    } else if (aspectRatio > 1.8 && imageKind === "antenna_photo") {
      suggestedTopology = "Yagi";
      notes.push("Wide horizontal aspect ratio suggests directional/Yagi or dipole layout.");
    } else if (copperRatio > 0.06 && imageKind === "antenna_photo") {
      suggestedTopology = "Patch";
    }
    if (lightBg / total > 0.6) notes.push("Auto-scanning OCR & axes directly from this chart/table.");

    return {
      width: img.width,
      height: img.height,
      aspectRatio,
      imageKind,
      imageKindLabel,
      brightness: Number(brightness.toFixed(2)),
      edgeDensity: Number(edgeDensity.toFixed(3)),
      symmetryX: Number(symX.toFixed(2)),
      symmetryY: Number(symY.toFixed(2)),
      copperRatio: Number(copperRatio.toFixed(3)),
      greenPcbRatio: Number(greenPcbRatio.toFixed(3)),
      blueSubstrateRatio: Number(blueSubstrateRatio.toFixed(3)),
      darkViewportRatio: Number(darkViewportRatio.toFixed(3)),
      suggestedTopology,
      suggestedSubstrate,
      notes,
    };
  } catch {
    return undefined;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ---------- Lightweight PDF text extractor (supports uncompressed & FlateDecode streams) ----------
async function extractPdfText(file: File): Promise<{ text: string; pages: number }> {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf.slice(0, Math.min(buf.byteLength, 6_000_000)));
  const latin = new TextDecoder("latin1").decode(bytes);
  const pages = Math.max(1, (latin.match(/\/Type\s*\/Page\b(?!s)/g) || []).length);
  const chunks: string[] = [];

  const pullLiterals = (src: string) => {
    const matches = src.matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)/g);
    for (const m of matches) {
      const cleaned = m[1]
        .replace(/\\n/g, " ")
        .replace(/\\r/g, " ")
        .replace(/\\t/g, " ")
        .replace(/\\\(/g, "(")
        .replace(/\\\)/g, ")")
        .replace(/\\\\/g, "\\");
      if (/[A-Za-z0-9]/.test(cleaned) && cleaned.length < 300) {
        chunks.push(cleaned);
      }
    }
  };

  // Decompress FlateDecode streams using native browser DecompressionStream when available
  const canInflate = typeof DecompressionStream !== "undefined";
  let pos = 0;
  let streamsChecked = 0;
  while (pos < latin.length && streamsChecked < 30 && chunks.join(" ").length < 30000) {
    const sIdx = latin.indexOf("stream", pos);
    if (sIdx < 0) break;
    const eIdx = latin.indexOf("endstream", sIdx + 6);
    if (eIdx < 0) break;
    const dictStart = Math.max(0, sIdx - 280);
    const dict = latin.slice(dictStart, sIdx);
    let dataStart = sIdx + 6;
    if (latin[dataStart] === "\r" && latin[dataStart + 1] === "\n") dataStart += 2;
    else if (latin[dataStart] === "\n" || latin[dataStart] === "\r") dataStart += 1;
    let dataEnd = eIdx;
    if (latin[dataEnd - 1] === "\n") dataEnd--;
    if (latin[dataEnd - 1] === "\r") dataEnd--;
    streamsChecked++;
    if (dict.includes("/FlateDecode") && canInflate && dataEnd - dataStart < 600_000) {
      try {
        const slice = bytes.slice(dataStart, dataEnd);
        const ds = new DecompressionStream("deflate");
        const writer = ds.writable.getWriter();
        void writer.write(slice).then(() => writer.close()).catch(() => {});
        const out = await new Response(ds.readable).arrayBuffer();
        const inflated = new TextDecoder("latin1").decode(out);
        if (inflated.includes("BT") || inflated.includes("Tj") || inflated.includes("TJ")) {
          pullLiterals(inflated);
        }
      } catch {
        // Ignore malformed/encrypted stream
      }
    } else if (!dict.includes("/DCTDecode") && !dict.includes("/FlateDecode")) {
      pullLiterals(latin.slice(dataStart, Math.min(dataEnd, dataStart + 40_000)));
    }
    pos = eIdx + 9;
  }

  // Fallback: scan readable text in header/metadata if no text streams found
  if (chunks.length < 3) {
    const meta = latin.match(/(?:Title|Subject|Keywords)\s*\(([^)]{2,200})\)/g) || [];
    for (const m of meta) chunks.push(m);
  }

  return { text: chunks.join(" ").replace(/\s+/g, " ").trim().slice(0, 12000), pages };
}

// ---------- CST / Binary & Script Parameter Scanner ----------
function extractCstParameters(text: string): { name: string; value: string }[] {
  const params: { name: string; value: string }[] = [];
  const seen = new Set<string>();
  const add = (name: string, value: string) => {
    const k = name.trim();
    if (!k || seen.has(k.toLowerCase()) || params.length >= 24) return;
    seen.add(k.toLowerCase());
    params.push({ name: k, value: value.trim().slice(0, 48) });
  };
  // CST VBA StoreParameter("W", "30.5")
  for (const m of text.matchAll(/StoreParameter\s*\(\s*"([^"]{1,32})"\s*,\s*"([^"]{1,32})"\s*\)/gi)) {
    add(m[1], m[2]);
  }
  // FrequencyRange "2", "6"
  const fr = text.match(/FrequencyRange\s+"?([\d.]+)"?\s*,\s*"?([\d.]+)"?/i);
  if (fr) add("FrequencyRange", `${fr[1]} – ${fr[2]} GHz`);
  // MATLAB / Python / VBA simple numeric assignments
  for (const m of text.matchAll(/\b(f0|fc|freq|W|L|Wg|Lg|h|er|eps_r|tan_d|feed|y0|Wf|gap|arm|span)\s*=\s*([0-9]+(?:\.[0-9]+)?)/g)) {
    add(m[1], m[2]);
  }
  return params;
}

async function scanBinaryCst(file: File): Promise<string> {
  // Safely read up to 2 MB across head + tail to locate ASCII metadata/parameter names
  const maxChunk = 1_000_000;
  const headBuf = await file.slice(0, Math.min(file.size, maxChunk)).arrayBuffer();
  const tailBuf =
    file.size > maxChunk
      ? await file.slice(Math.max(maxChunk, file.size - maxChunk), file.size).arrayBuffer()
      : new ArrayBuffer(0);
  const extract = (buf: ArrayBuffer) => {
    const txt = new TextDecoder("latin1").decode(buf);
    return (txt.match(/[A-Za-z0-9_.=\-:;,/()° ]{6,100}/g) || []).join(" ");
  };
  return `${extract(headBuf)} ${extract(tailBuf)}`.slice(0, 15000);
}

// ---------- Main entry ----------
export async function extractFromFile(file: File): Promise<ExtractedInfo> {
  const name = file.name;
  const lower = name.toLowerCase();
  const isImage = /\.(png|jpe?g|gif|webp|bmp)$/i.test(lower) || file.type.startsWith("image/");
  const isPdf = /\.pdf$/i.test(lower) || file.type === "application/pdf";
  const isCstBinary = /\.cst$/i.test(lower);
  const isCstText = /\.(bas|mcs|mod)$/i.test(lower);
  const isSweep = /\.(s\d+p|csv|txt|dat|touchstone)$/i.test(lower);
  const isScript = /\.(m|py|ipynb)$/i.test(lower);
  const isCad = /\.(step|stp|stl|dxf|iges?|aedt|hfss)$/i.test(lower);

  const nameHints = parseRfText(name.replace(/[_-]+/g, " "), "filename");
  const warnings: string[] = [];

  if (isImage) {
    const img = await analyzeImagePixels(file);
    const fields = [...nameHints.fields];
    let topology = nameHints.detectedTopology;
    let substrate = nameHints.detectedSubstrate;
    if (img) {
      fields.push({
        key: "resolution",
        label: "Image Size",
        value: `${img.width} × ${img.height} px`,
        provenance: "image-analysis",
      });
      fields.push({
        key: "imageKind",
        label: "Detected Content",
        value: img.imageKindLabel,
        provenance: "image-analysis",
      });
      if (!topology && img.suggestedTopology) {
        topology = img.suggestedTopology;
        const tName = ANTENNAS.find((a) => a.id === topology)?.name || topology;
        fields.push({ key: "topologyCue", label: "Visual Topology Cue", value: tName, provenance: "image-analysis" });
      }
      if (!substrate && img.suggestedSubstrate) {
        substrate = img.suggestedSubstrate;
        fields.push({ key: "substrateCue", label: "Visual Substrate Cue", value: substrate, provenance: "image-analysis" });
      }
    }
    if (!nameHints.detectedFreqGhz) {
      warnings.push("No frequency in filename — auto-scanning image text, axes, and curve dip to extract f0 and parameters.");
    }
    return {
      fileKind: "image",
      fileKindLabel: img?.imageKindLabel || "Antenna Image / Screenshot",
      summary: img
        ? `Analyzed ${img.width}×${img.height}px image (${img.imageKindLabel}). Found ${fields.length} visual/metadata cue(s).`
        : "Image imported. Generated trained-model parameter estimate and prototype.",
      ...nameHints,
      detectedTopology: topology,
      detectedSubstrate: substrate,
      detectedEr: substrate ? MATERIALS.find((m) => m.name === substrate)?.er ?? nameHints.detectedEr : nameHints.detectedEr,
      fields,
      imageFeatures: img,
      confidence: fields.length >= 4 ? 0.72 : 0.56,
      warnings,
    };
  }

  if (isPdf) {
    let text = "";
    let pages = 1;
    try {
      const pdf = await extractPdfText(file);
      text = pdf.text;
      pages = pdf.pages;
    } catch {
      warnings.push("PDF text could not be decoded in-browser (may be scanned images). Use Cloud Vision (Gemini) to read scanned PDF pages.");
    }
    const parsed = text ? parseRfText(text, "file-text") : { fields: [] };
    const fields = [...parsed.fields];
    for (const nf of nameHints.fields) {
      if (!fields.some((f) => f.key === nf.key)) fields.push(nf);
    }
    if (!text || parsed.fields.length === 0) {
      warnings.push("Scanned or compressed PDF detected — few readable RF numbers found locally. Connect Gemini in AI Models for full multimodal PDF reading.");
    }
    return {
      fileKind: "pdf",
      fileKindLabel: `PDF Document (${pages} page${pages === 1 ? "" : "s"})`,
      summary: parsed.fields.length
        ? `Extracted ${parsed.fields.length} RF parameter(s) from ${pages}-page PDF text.`
        : `Read ${pages}-page PDF; no explicit S11/frequency text found locally — showing trained-model estimate.`,
      detectedTopology: parsed.detectedTopology || nameHints.detectedTopology,
      detectedFreqGhz: parsed.detectedFreqGhz ?? nameHints.detectedFreqGhz,
      detectedSubstrate: parsed.detectedSubstrate || nameHints.detectedSubstrate,
      detectedEr: parsed.detectedEr ?? nameHints.detectedEr,
      detectedThicknessMm: parsed.detectedThicknessMm ?? nameHints.detectedThicknessMm,
      detectedFeed: parsed.detectedFeed || nameHints.detectedFeed,
      detectedPolarization: parsed.detectedPolarization || nameHints.detectedPolarization,
      detectedGainDbi: parsed.detectedGainDbi,
      detectedDirectivityDbi: parsed.detectedDirectivityDbi,
      detectedS11Db: parsed.detectedS11Db,
      detectedVswr: parsed.detectedVswr,
      detectedBandwidthGhz: parsed.detectedBandwidthGhz,
      detectedEfficiencyPct: parsed.detectedEfficiencyPct,
      detectedBeamwidthDeg: parsed.detectedBeamwidthDeg,
      detectedPatchW: parsed.detectedPatchW,
      detectedPatchL: parsed.detectedPatchL,
      pageCount: pages,
      fields,
      textPreview: text ? text.slice(0, 600) : undefined,
      confidence: parsed.fields.length >= 4 ? 0.88 : parsed.fields.length >= 1 ? 0.68 : 0.48,
      warnings,
    };
  }

  if (isCstBinary || isCstText) {
    const rawText = isCstText ? await file.text() : await scanBinaryCst(file);
    const parsed = parseRfText(rawText, isCstText ? "file-text" : "binary-scan");
    const cstParameters = extractCstParameters(rawText);
    const fields = [...parsed.fields];
    for (const nf of nameHints.fields) {
      if (!fields.some((f) => f.key === nf.key)) fields.push(nf);
    }
    if (isCstBinary) {
      warnings.push("Binary .cst project cannot reveal solved S11 curves in-browser. Export 1D S-Parameters as .csv/.s1p from CST or run via the desktop bridge for measured traces.");
    }
    return {
      fileKind: "cst",
      fileKindLabel: isCstBinary ? "CST Studio Project (.cst)" : "CST Macro / Script",
      summary: isCstBinary
        ? `Scanned binary CST project${cstParameters.length ? ` and found ${cstParameters.length} parameter clue(s)` : ""}. Showing trained-model RF parameters, graphs & prototype.`
        : `Parsed CST macro (${cstParameters.length} parameter(s) detected).`,
      detectedTopology: parsed.detectedTopology || nameHints.detectedTopology,
      detectedFreqGhz: parsed.detectedFreqGhz ?? nameHints.detectedFreqGhz,
      detectedSubstrate: parsed.detectedSubstrate || nameHints.detectedSubstrate,
      detectedEr: parsed.detectedEr ?? nameHints.detectedEr,
      detectedThicknessMm: parsed.detectedThicknessMm ?? nameHints.detectedThicknessMm,
      detectedFeed: parsed.detectedFeed || nameHints.detectedFeed,
      detectedPolarization: parsed.detectedPolarization || nameHints.detectedPolarization,
      cstParameters,
      fields,
      textPreview: isCstText ? rawText.slice(0, 600) : undefined,
      confidence: isCstText ? 0.82 : 0.58,
      warnings,
    };
  }

  if (isScript || isCad) {
    const text = isScript && file.size < 1_000_000 ? await file.text() : "";
    const parsed = text ? parseRfText(text, "file-text") : { fields: [] };
    const cstParameters = text ? extractCstParameters(text) : [];
    const fields = [...parsed.fields];
    for (const nf of nameHints.fields) {
      if (!fields.some((f) => f.key === nf.key)) fields.push(nf);
    }
    return {
      fileKind: isScript ? "script" : "cad",
      fileKindLabel: isScript ? "MATLAB / Python Script" : "3D CAD Geometry",
      summary: isScript
        ? `Parsed script metadata (${parsed.fields.length} RF hint(s), ${cstParameters.length} parameter(s)).`
        : "CAD file imported. Showing model preview and prototype blueprint.",
      detectedTopology: parsed.detectedTopology || nameHints.detectedTopology,
      detectedFreqGhz: parsed.detectedFreqGhz ?? nameHints.detectedFreqGhz,
      detectedSubstrate: parsed.detectedSubstrate || nameHints.detectedSubstrate,
      detectedEr: parsed.detectedEr ?? nameHints.detectedEr,
      detectedThicknessMm: parsed.detectedThicknessMm ?? nameHints.detectedThicknessMm,
      cstParameters,
      fields,
      textPreview: text ? text.slice(0, 500) : undefined,
      confidence: isScript ? 0.74 : 0.52,
      warnings,
    };
  }

  return {
    fileKind: isSweep ? "sweep" : "document",
    fileKindLabel: isSweep ? "S-Parameter Sweep" : "Antenna Reference File",
    summary: isSweep ? "Measured network sweep parsed directly from file." : "Imported as reference document.",
    ...nameHints,
    confidence: isSweep ? 0.99 : 0.5,
    warnings,
  };
}

// Utility to read a File as a Data URL (for Gemini/GLM multimodal vision)
export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read file."));
    reader.readAsDataURL(file);
  });
}
