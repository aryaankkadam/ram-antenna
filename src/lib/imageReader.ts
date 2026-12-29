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
  curvePoints?: { x: number; y: number }[]; // denser curve for -10 dB crossing measurement
  confidence: number;
  note: string;
}

export interface OcrReading {
  ok: boolean;
  text: string;
  axisMinGhz?: number;
  axisMaxGhz?: number;
  axisMinDb?: number;
  axisMaxDb?: number;
  markerFreqGhz?: number;
  markerS11Db?: number;
  fields: ExtractedField[];
  detectedTopology?: string;
  detectedFreqGhz?: number;
  detectedSubstrate?: string;
  detectedEr?: number;
  detectedThicknessMm?: number;
  detectedFeed?: string;
  detectedPolarization?: string;
  detectedPatchW?: number;
  detectedPatchL?: number;
  detectedS11Db?: number;
  detectedS12Db?: number;
  detectedVswr?: number;
  detectedGainDbi?: number;
  detectedDirectivityDbi?: number;
  detectedBandwidthGhz?: number;
  detectedEfficiencyPct?: number;
  detectedBeamwidthDeg?: number;
  error?: string;
}

export interface PlotOcrFusion {
  f0Ghz?: number;
  s11Db?: number;
  bandwidthGhz?: number;
  source?: "ocr-text" | "ocr-plot";
  note?: string;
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
    const maxW = 480;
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
        if (sat < 0.26 || mx < 0.24) continue;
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
      let minX = w,
        maxX = 0;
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

    let traceLabel = bestBin >= 0 ? [
      "Red",
      "Orange",
      "Amber",
      "Yellow-Green",
      "Green",
      "Teal",
      "Cyan",
      "Sky Blue",
      "Blue",
      "Indigo",
      "Purple",
      "Magenta",
    ][bestBin] : "";
    let pts = bestBin >= 0 ? bucketPts[bestBin] : [];

    // Monochrome / black-ink / white-trace fallback for B&W IEEE/MATLAB/CST plots
    if (bestBin < 0) {
      const monoPts: { x: number; y: number }[] = [];
      for (let y = y0 + 4; y < y1 - 4; y++) {
        // Skip horizontal gridlines
        if (rowEdge[y] > bw * 0.45) continue;
        for (let x = x0 + 4; x < x1 - 4; x++) {
          if (colEdge[x] > bh * 0.45) continue;
          const idx = (y * w + x) * 4;
          const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
          if (isLight ? lum < 0.36 : lum > 0.72) {
            monoPts.push({ x, y });
          }
        }
      }
      if (monoPts.length >= 25) {
        pts = monoPts;
        traceLabel = isLight ? "Monochrome Dark" : "Monochrome Light";
      }
    }

    if (pts.length < 20) {
      return {
        detected: false,
        sampleCount: 0,
        confidence: 0,
        note: "No continuous S11 trace curve detected (image may be a 3D CAD view or antenna photo).",
      };
    }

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
    const curvePoints = curve.filter((_, i) => i % Math.max(1, Math.floor(curve.length / 160)) === 0);
    return {
      detected: curve.length >= 20,
      box: { x0, y0, x1, y1, w: bw, h: bh },
      traceColor: traceLabel,
      sampleCount: curve.length,
      xDipNorm: Number(dipX.toFixed(3)),
      yDipNorm: Number(dipY.toFixed(3)),
      dipPoints: downsampled,
      curvePoints,
      confidence: curve.length > bw * 0.45 && dipY > 0.35 ? 0.78 : 0.52,
      note: `Digitized ${traceLabel} trace (${curve.length} columns): deepest dip at ${(dipX * 100).toFixed(1)}% along X-axis, ${(dipY * 100).toFixed(0)}% down Y-axis.`,
    };
  } catch {
    return { detected: false, sampleCount: 0, confidence: 0, note: "Could not inspect image pixels." };
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Extracts likely X-axis frequency range (min/max GHz), Y-axis dB range (min/max dB),
 * and marker readings from OCR text (CST, HFSS, VNA, MATLAB).
 */
function parseAxisAndMarkers(text: string): {
  axisMinGhz?: number;
  axisMaxGhz?: number;
  axisMinDb?: number;
  axisMaxDb?: number;
  markerFreqGhz?: number;
  markerS11Db?: number;
} {
  const out: {
    axisMinGhz?: number;
    axisMaxGhz?: number;
    axisMinDb?: number;
    axisMaxDb?: number;
    markerFreqGhz?: number;
    markerS11Db?: number;
  } = {};

  const norm = text
    .replace(/[−–—]/g, "-")
    .replace(/\bG\s*H\s*[2Zz]\b/gi, "GHz")
    .replace(/\bM\s*H\s*[2Zz]\b/gi, "MHz")
    .replace(/\bd[8B]\b/g, "dB");

  // Marker style: "m1 2.45 GHz -23.4 dB", "o 1: 4.800 GHz, -24.5 dB", "Mkr1 3.5 GHz -18 dB", "X: 2.45 Y: -23.4"
  const mPair =
    norm.match(
      /(?:m\d|marker\s*\d*|mkr\s*\d*|o\s*\d+:|f0?|freq(?:uency)?)?[^\n\d]{0,12}(\d{1,2}(?:\.\d{1,4})?)\s*(?:ghz)?[,;\s]+(-\s*\d{1,2}(?:\.\d{1,2})?)\s*(?:db)?/i,
    ) ||
    norm.match(/x\s*[:=]\s*(\d{1,2}(?:\.\d{1,4})?)[^\n-]{0,20}y\s*[:=]\s*(-\s*\d{1,2}(?:\.\d{1,2})?)/i);
  if (mPair) {
    const f = Number(mPair[1]);
    const s = Number(mPair[2].replace(/\s+/g, ""));
    if (f >= 0.1 && f <= 45 && s <= -5 && s >= -65) {
      out.markerFreqGhz = f;
      out.markerS11Db = s;
    }
  }

  // Axis frequency line detection: look for >= 3 ascending numbers on a line (GHz or MHz)
  const lines = norm.split(/\r?\n/);
  const fullIsMhz = /\bmhz\b/i.test(norm) && !/\bghz\b/i.test(norm);
  let bestSeq: number[] = [];
  for (const rawLine of lines) {
    if (/vswr|gain|theta|phi|\bmm\b/i.test(rawLine)) continue;
    // Strip leading negative Y-axis tick (e.g. "-30  1  2  3  4  5") so X-axis is not skipped
    const line = rawLine.replace(/^\s*-\s*\d+(?:\.\d+)?\s+/, " ");
    const lineIsMhz = /\bmhz\b/i.test(line) || fullIsMhz;
    const rawNums = (line.match(/\b\d{1,5}(?:\.\d{1,3})?\b/g) || []).map(Number);
    const nums = rawNums
      .map((n) => (lineIsMhz || n >= 100 ? Number((n * 0.001).toFixed(4)) : n))
      .filter((n) => Number.isFinite(n) && n >= 0 && n <= 45);
    if (nums.length < 3) continue;
    let ascending = true;
    for (let i = 1; i < nums.length; i++) {
      if (nums[i] <= nums[i - 1]) {
        ascending = false;
        break;
      }
    }
    if (ascending && nums[nums.length - 1] - nums[0] >= 0.08 && nums.length > bestSeq.length) {
      if (/ghz|mhz|freq/i.test(line) || nums.length >= 4) bestSeq = nums;
    }
  }
  if (bestSeq.length >= 3) {
    out.axisMinGhz = bestSeq[0];
    out.axisMaxGhz = bestSeq[bestSeq.length - 1];
  }

  // Detect Y-axis dB ticks (e.g. 0, -5, -10, -15, -20, -30, -40)
  const negDbTicks = (norm.match(/(?:^|[\s,(])(-\s*[1-6]?\d)(?:\.\d)?(?=[\s,)]|$|dB)/gim) || [])
    .map((t) => Number(t.replace(/^[\s,(]+/, "").replace(/\s+/g, "")))
    .filter((n) => Number.isFinite(n) && n <= -5 && n >= -60 && n % 5 === 0);
  const uniqDb = Array.from(new Set(negDbTicks)).sort((a, b) => a - b);
  if (uniqDb.length >= 2) {
    out.axisMinDb = uniqDb[0];
    out.axisMaxDb = /\b0\s*(?:dB)?\b/.test(norm) ? 0 : Math.min(0, uniqDb[uniqDb.length - 1] + 5);
  }

  return out;
}

/**
 * Fuse digitized S11 curve + OCR readings into best direct f0, S11, and -10 dB BW estimate.
 */
export function estimateFromPlotAndOcr(
  plotTrace?: PlotTraceReading,
  ocr?: OcrReading,
): PlotOcrFusion {
  if (!ocr) return {};
  if (ocr.detectedFreqGhz && ocr.detectedFreqGhz >= 0.1 && ocr.detectedFreqGhz <= 45) {
    return {
      f0Ghz: ocr.detectedFreqGhz,
      s11Db: ocr.detectedS11Db,
      bandwidthGhz: ocr.detectedBandwidthGhz,
      source: "ocr-text",
      note: `Read f0 = ${ocr.detectedFreqGhz} GHz directly from image text.`,
    };
  }
  if (
    ocr.axisMinGhz !== undefined &&
    ocr.axisMaxGhz !== undefined &&
    ocr.axisMaxGhz > ocr.axisMinGhz &&
    plotTrace?.detected &&
    plotTrace.xDipNorm !== undefined
  ) {
    const span = ocr.axisMaxGhz - ocr.axisMinGhz;
    const fEst = Number((ocr.axisMinGhz + plotTrace.xDipNorm * span).toFixed(3));
    if (fEst >= 0.1 && fEst <= 45) {
      let s11Est = ocr.detectedS11Db;
      let bwEst = ocr.detectedBandwidthGhz;
      if (ocr.axisMinDb !== undefined && ocr.axisMaxDb !== undefined && ocr.axisMaxDb > ocr.axisMinDb) {
        const ySpanDb = ocr.axisMaxDb - ocr.axisMinDb;
        if (s11Est === undefined && plotTrace.yDipNorm !== undefined) {
          const calcS11 = Number((ocr.axisMaxDb - plotTrace.yDipNorm * ySpanDb).toFixed(2));
          if (calcS11 <= -3 && calcS11 >= -60) s11Est = calcS11;
        }
        // Estimate -10 dB crossing width around the deepest dip when curve points are available
        if (bwEst === undefined && plotTrace.curvePoints && plotTrace.curvePoints.length >= 10 && ocr.axisMinDb < -10) {
          const y10Norm = (ocr.axisMaxDb - -10) / ySpanDb;
          const dipIdx = plotTrace.curvePoints.reduce(
            (best, pt, idx, arr) => (Math.abs(pt.x - plotTrace.xDipNorm!) < Math.abs(arr[best].x - plotTrace.xDipNorm!) ? idx : best),
            0,
          );
          if (plotTrace.curvePoints[dipIdx].y > y10Norm) {
            let left = dipIdx;
            while (left > 0 && plotTrace.curvePoints[left].y >= y10Norm) left--;
            let right = dipIdx;
            while (right < plotTrace.curvePoints.length - 1 && plotTrace.curvePoints[right].y >= y10Norm) right++;
            const bwNorm = plotTrace.curvePoints[right].x - plotTrace.curvePoints[left].x;
            const calcBw = Number((bwNorm * span).toFixed(4));
            if (calcBw >= 0.005 && calcBw < span * 0.95) bwEst = calcBw;
          }
        }
      }
      return {
        f0Ghz: fEst,
        s11Db: s11Est,
        bandwidthGhz: bwEst,
        source: "ocr-plot",
        note: `Digitized S11 plot dip on ${ocr.axisMinGhz}–${ocr.axisMaxGhz} GHz axis: f0 ≈ ${fEst} GHz${s11Est !== undefined ? `, S11 ≈ ${s11Est} dB` : ""}${bwEst !== undefined ? `, BW ≈ ${(bwEst * 1000).toFixed(0)} MHz` : ""}.`,
      };
    }
  }
  return {
    s11Db: ocr.detectedS11Db,
    bandwidthGhz: ocr.detectedBandwidthGhz,
  };
}

/**
 * Prepare an image canvas optimized for OCR: upscale small screenshots,
 * grayscale contrast stretch, and invert dark CST/HFSS/VNA backgrounds.
 */
async function prepareOcrCanvas(file: File, cropBottomRatio?: number): Promise<HTMLCanvasElement | File> {
  if (typeof document === "undefined") return file;
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const sy = cropBottomRatio ? Math.floor(img.height * (1 - cropBottomRatio)) : 0;
    const sh = Math.max(20, img.height - sy);
    const longSide = Math.max(img.width, sh);
    const targetLong = cropBottomRatio ? 1500 : 1300;
    const scale = longSide < 900 ? Math.min(2.8, targetLong / Math.max(1, longSide)) : Math.min(1, 1800 / longSide);
    const w = Math.max(100, Math.round(img.width * scale));
    const h = Math.max(60, Math.round(sh * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return file;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, sy, img.width, sh, 0, 0, w, h);

    const imgData = ctx.getImageData(0, 0, w, h);
    const { data } = imgData;
    const total = w * h;
    let sumLuma = 0;
    let minLuma = 255;
    let maxLuma = 0;
    for (let i = 0; i < total; i++) {
      const l = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
      sumLuma += l;
      if (l < minLuma) minLuma = l;
      if (l > maxLuma) maxLuma = l;
    }
    const isDark = sumLuma / total < 118;
    const range = Math.max(40, maxLuma - minLuma);
    for (let i = 0; i < total; i++) {
      const l = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
      let stretched = ((l - minLuma) / range) * 255;
      if (isDark) stretched = 255 - stretched;
      // Gentle S-curve contrast boost for crisp axis labels
      const c = Math.max(0, Math.min(255, Math.round((stretched - 128) * 1.35 + 128)));
      data[i * 4] = c;
      data[i * 4 + 1] = c;
      data[i * 4 + 2] = c;
      data[i * 4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return canvas;
  } catch {
    return file;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Lazy in-browser OCR using Tesseract.js (only downloaded when triggered; zero initial bundle weight).
 */
export async function runBrowserOcr(
  file: File,
  onProgress?: (pct: number) => void,
): Promise<OcrReading> {
  try {
    const [tesseract, source] = await Promise.all([
      import("tesseract.js"),
      prepareOcrCanvas(file),
    ]);
    const worker = await tesseract.createWorker("eng", 1, {
      logger: (m: { status?: string; progress?: number }) => {
        if (m.status === "recognizing text" && typeof m.progress === "number" && onProgress) {
          onProgress(Math.round(m.progress * 100));
        }
      },
    });
    const res = await worker.recognize(source);
    let rawText = String(res?.data?.text || "").trim();
    const firstParsed = parseRfText(rawText, "image-analysis");
    const firstMarkers = parseAxisAndMarkers(rawText);
    if (!firstParsed.detectedFreqGhz && firstMarkers.axisMinGhz === undefined) {
      const axisCrop = await prepareOcrCanvas(file, 0.32);
      const axisRes = await worker.recognize(axisCrop);
      const axisText = String(axisRes?.data?.text || "").trim();
      if (axisText) rawText = `${rawText}\n${axisText}`.trim();
    }
    await worker.terminate();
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
      detectedFeed: parsed.detectedFeed,
      detectedPolarization: parsed.detectedPolarization,
      detectedPatchW: parsed.detectedPatchW,
      detectedPatchL: parsed.detectedPatchL,
      detectedS11Db: parsed.detectedS11Db ?? markers.markerS11Db,
      detectedS12Db: parsed.detectedS12Db,
      detectedVswr: parsed.detectedVswr,
      detectedGainDbi: parsed.detectedGainDbi,
      detectedDirectivityDbi: parsed.detectedDirectivityDbi,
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
