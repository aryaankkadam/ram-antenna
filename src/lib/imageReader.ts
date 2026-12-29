// Real in-browser S11 plot curve digitizer + lazy OCR reader (zero API key required).
// Combines Canvas trace detection with Tesseract.js OCR so uploaded screenshots of
// CST / HFSS / MATLAB / VNA plots or tables yield real resonant frequency (f0), S11,
// dimensions (W, L, h, er), and substrate without copying Studio/Designer defaults.

import { parseRfText, type ExtractedField } from "./fileExtractor";

export interface PlotTraceReading {
  detected: boolean;
  box?: { x0: number; y0: number; x1: number; y1: number; w: number; h: number };
  traceColor?: string;
  sampleCount: number;
  xDipNorm?: number; // 0 = left axis, 1 = right axis
  yDipNorm?: number; // 0 = top axis (0 dB), 1 = bottom axis (min dB)
  dipPoints?: { x: number; y: number }[]; // normalized 0..1 curve preview
  confidence: number;
  note: string;
}

export interface OcrReading {
  ok: boolean;
  text: string;
  axisMinGhz?: number;
  axisMaxGhz?: number;
  markerFreqGhz?: number;
  markerS11Db?: number;
  fields: ExtractedField[];
  detectedTopology?: string;
  detectedFreqGhz?: number;
  detectedSubstrate?: string;
  detectedEr?: number;
  detectedThicknessMm?: number;
  detectedPatchW?: number;
  detectedPatchL?: number;
  detectedS11Db?: number;
  detectedVswr?: number;
  detectedGainDbi?: number;
  detectedBandwidthGhz?: number;
  detectedEfficiencyPct?: number;
  detectedBeamwidthDeg?: number;
  error?: string;
}

/**
 * Pure-Canvas S-parameter curve digitizer.
 * Detects the chart frame and locates the lowest dip (resonance) of the dominant colored curve.
 */
export async function digitizePlotImage(file: File): Promise<PlotTraceReading> {
  if (typeof document === "undefined") {
    return { detected: false, sampleCount: 0, confidence: 0, note: "Browser canvas unavailable." };
  }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const maxW = 420;
    const scale = Math.min(1, maxW / Math.max(img.width, img.height));
    const w = Math.max(60, Math.round(img.width * scale));
    const h = Math.max(40, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return { detected: false, sampleCount: 0, confidence: 0, note: "Canvas 2D unavailable." };
    ctx.drawImage(img, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);

    // Determine whether plot background is light (CST/MATLAB/paper) or dark (VNA/Studio)
    let sumLuma = 0;
    const total = w * h;
    for (let i = 0; i < total; i++) {
      sumLuma += (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
    }
    const isLight = sumLuma / total > 0.52;

    // 1. Estimate inner plot frame by scanning for dominant straight axis lines
    const colEdge = new Float32Array(w);
    const rowEdge = new Float32Array(h);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const idx = (y * w + x) * 4;
        const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
        const isLine = isLight ? lum < 0.72 : lum > 0.34;
        if (isLine) {
          colEdge[x] += 1;
          rowEdge[y] += 1;
        }
      }
    }

    const pickBorder = (arr: Float32Array, len: number, fromStart: boolean) => {
      const limit = Math.floor(len * 0.38);
      let best = fromStart ? Math.floor(len * 0.1) : Math.floor(len * 0.9);
      let bestScore = -1;
      for (let i = 2; i < limit; i++) {
        const pos = fromStart ? i : len - 1 - i;
        if (arr[pos] > bestScore) {
          bestScore = arr[pos];
          best = pos;
        }
      }
      return bestScore > len * 0.22 ? best : fromStart ? Math.floor(len * 0.1) : Math.floor(len * 0.92);
    };

    const x0 = pickBorder(colEdge, w, true);
    const x1 = Math.max(x0 + 30, pickBorder(colEdge, w, false));
    const y0 = pickBorder(rowEdge, h, true);
    const y1 = Math.max(y0 + 30, pickBorder(rowEdge, h, false));
    const bw = x1 - x0;
    const bh = y1 - y0;

    // 2. Scan inside plot box for saturated trace pixels (bucketed by hue)
    const hueBuckets = new Int32Array(12);
    const bucketPts: { x: number; y: number }[][] = Array.from({ length: 12 }, () => []);
    for (let y = y0 + 2; y < y1 - 2; y++) {
      for (let x = x0 + 2; x < x1 - 2; x++) {
        const idx = (y * w + x) * 4;
        const r = data[idx] / 255;
        const g = data[idx + 1] / 255;
        const b = data[idx + 2] / 255;
        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        const sat = mx - mn;
        if (sat < 0.28 || mx < 0.25) continue;
        let hue = 0;
        if (mx === r) hue = ((g - b) / sat + (g < b ? 6 : 0)) / 6;
        else if (mx === g) hue = ((b - r) / sat + 2) / 6;
        else hue = ((r - g) / sat + 4) / 6;
        const bin = Math.min(11, Math.floor(hue * 12));
        hueBuckets[bin]++;
        bucketPts[bin].push({ x, y });
      }
    }

    // Pick hue bin with widest horizontal coverage (true curve trace beats markers/badges)
    let bestBin = -1;
    let bestScore = 0;
    for (let bin = 0; bin < 12; bin++) {
      const pts = bucketPts[bin];
      if (pts.length < 25) continue;
      let minX = w, maxX = 0;
      for (const p of pts) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
      }
      const span = (maxX - minX) / Math.max(1, bw);
      const score = span * Math.min(pts.length, bw * 5);
      if (span > 0.3 && score > bestScore) {
        bestScore = score;
        bestBin = bin;
      }
    }

    if (bestBin < 0) {
      return {
        detected: false,
        sampleCount: 0,
        confidence: 0,
        note: "No continuous colored S11 trace curve detected (image may be a photo or black-and-white figure).",
      };
    }

    const hueNames = ["Red", "Orange", "Amber", "Yellow-Green", "Green", "Teal", "Cyan", "Sky Blue", "Blue", "Indigo", "Purple", "Magenta"];
    const pts = bucketPts[bestBin];
    // For each x column, take the median y pixel of the curve
    const byCol = new Map<number, number[]>();
    for (const p of pts) {
      const list = byCol.get(p.x);
      if (list) list.push(p.y);
      else byCol.set(p.x, [p.y]);
    }
    const curve: { x: number; y: number }[] = [];
    let dipX = 0.5;
    let dipY = 0;
    const cols = Array.from(byCol.keys()).sort((a, b) => a - b);
    for (const cx of cols) {
      const ys = byCol.get(cx)!.sort((a, b) => a - b);
      const medY = ys[Math.floor(ys.length / 2)];
      const nx = (cx - x0) / Math.max(1, bw);
      const ny = (medY - y0) / Math.max(1, bh); // larger ny = lower on chart = deeper S11 dip!
      curve.push({ x: Number(nx.toFixed(3)), y: Number(ny.toFixed(3)) });
      // Ignore extreme left/right 3% border noise
      if (nx >= 0.03 && nx <= 0.97 && ny > dipY) {
        dipY = ny;
        dipX = nx;
      }
    }

    const downsampled = curve.filter((_, i) => i % Math.max(1, Math.floor(curve.length / 60)) === 0);
    return {
      detected: curve.length >= 20,
      box: { x0, y0, x1, y1, w: bw, h: bh },
      traceColor: hueNames[bestBin],
      sampleCount: curve.length,
      xDipNorm: Number(dipX.toFixed(3)),
      yDipNorm: Number(dipY.toFixed(3)),
      dipPoints: downsampled,
      confidence: curve.length > bw * 0.45 && dipY > 0.35 ? 0.78 : 0.52,
      note: `Digitized ${hueNames[bestBin]} trace (${curve.length} columns): deepest dip at ${(dipX * 100).toFixed(1)}% along X-axis, ${(dipY * 100).toFixed(0)}% down Y-axis.`,
    };
  } catch {
    return { detected: false, sampleCount: 0, confidence: 0, note: "Could not inspect image pixels." };
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Extracts likely X-axis frequency range (min/max GHz) and marker readings from OCR text.
 */
function parseAxisAndMarkers(text: string): {
  axisMinGhz?: number;
  axisMaxGhz?: number;
  markerFreqGhz?: number;
  markerS11Db?: number;
} {
  const out: {
    axisMinGhz?: number;
    axisMaxGhz?: number;
    markerFreqGhz?: number;
    markerS11Db?: number;
  } = {};

  // Marker style: "m1 2.45 GHz -23.4 dB" or "f=4.80GHz, S11=-26.2dB" or "(3.5, -24.1)"
  const mPair = text.match(
    /(?:m\d|marker|f0?|freq)?[^\n\d]{0,10}(\d{1,2}(?:\.\d{1,3})?)\s*(?:ghz)?[,;\s]+([−-]\s*\d{1,2}(?:\.\d{1,2})?)\s*(?:db)?/i,
  );
  if (mPair) {
    const f = Number(mPair[1]);
    const s = Number(mPair[2].replace("−", "-").replace(/\s+/g, ""));
    if (f >= 0.1 && f <= 45 && s <= -5 && s >= -60) {
      out.markerFreqGhz = f;
      out.markerS11Db = s;
    }
  }

  // Axis frequency line detection: look for >= 3 ascending numbers on a line mentioning GHz/Freq
  const lines = text.split(/\r?\n/);
  let bestSeq: number[] = [];
  for (const line of lines) {
    if (/db|vswr|gain|theta|phi|mm/i.test(line)) continue;
    const nums = (line.match(/\b\d{1,2}(?:\.\d{1,2})?\b/g) || [])
      .map(Number)
      .filter((n) => n >= 0 && n <= 45);
    if (nums.length < 3) continue;
    let ascending = true;
    for (let i = 1; i < nums.length; i++) {
      if (nums[i] <= nums[i - 1]) {
        ascending = false;
        break;
      }
    }
    if (ascending && nums[nums.length - 1] - nums[0] >= 0.2 && nums.length > bestSeq.length) {
      if (/ghz|freq/i.test(line) || nums.length >= 4) bestSeq = nums;
    }
  }
  if (bestSeq.length >= 3) {
    out.axisMinGhz = bestSeq[0];
    out.axisMaxGhz = bestSeq[bestSeq.length - 1];
  }
  return out;
}

/**
 * Lazy in-browser OCR using Tesseract.js (only downloaded when triggered; zero initial bundle weight).
 */
export async function runBrowserOcr(
  file: File,
  onProgress?: (pct: number) => void,
): Promise<OcrReading> {
  try {
    const tesseract = await import("tesseract.js");
    const worker = await tesseract.createWorker("eng", 1, {
      logger: (m: { status?: string; progress?: number }) => {
        if (m.status === "recognizing text" && typeof m.progress === "number" && onProgress) {
          onProgress(Math.round(m.progress * 100));
        }
      },
    });
    const res = await worker.recognize(file);
    await worker.terminate();
    const rawText = String(res?.data?.text || "").trim();
    const parsed = parseRfText(rawText, "image-analysis");
    const markers = parseAxisAndMarkers(rawText);

    const fields: ExtractedField[] = [...parsed.fields];
    if (markers.markerFreqGhz && !parsed.detectedFreqGhz) {
      fields.push({
        key: "ocrMarkerFreq",
        label: "OCR Marker f0",
        value: `${markers.markerFreqGhz} GHz`,
        numeric: markers.markerFreqGhz,
        unit: "GHz",
        provenance: "image-analysis",
      });
    }
    if (markers.markerS11Db && !parsed.detectedS11Db) {
      fields.push({
        key: "ocrMarkerS11",
        label: "OCR Marker S11",
        value: `${markers.markerS11Db} dB`,
        numeric: markers.markerS11Db,
        unit: "dB",
        provenance: "image-analysis",
      });
    }
    if (markers.axisMinGhz !== undefined && markers.axisMaxGhz !== undefined) {
      fields.push({
        key: "ocrAxis",
        label: "OCR Freq Axis",
        value: `${markers.axisMinGhz} – ${markers.axisMaxGhz} GHz`,
        provenance: "image-analysis",
      });
    }

    return {
      ok: true,
      text: rawText.slice(0, 1500),
      ...markers,
      fields,
      detectedTopology: parsed.detectedTopology,
      detectedFreqGhz: parsed.detectedFreqGhz ?? markers.markerFreqGhz,
      detectedSubstrate: parsed.detectedSubstrate,
      detectedEr: parsed.detectedEr,
      detectedThicknessMm: parsed.detectedThicknessMm,
      detectedPatchW: parsed.detectedPatchW,
      detectedPatchL: parsed.detectedPatchL,
      detectedS11Db: parsed.detectedS11Db ?? markers.markerS11Db,
      detectedVswr: parsed.detectedVswr,
      detectedGainDbi: parsed.detectedGainDbi,
      detectedBandwidthGhz: parsed.detectedBandwidthGhz,
      detectedEfficiencyPct: parsed.detectedEfficiencyPct,
      detectedBeamwidthDeg: parsed.detectedBeamwidthDeg,
    };
  } catch (e) {
    return {
      ok: false,
      text: "",
      fields: [],
      error: e instanceof Error ? e.message : "In-browser OCR unavailable (check network or use Cloud Vision).",
    };
  }
}
