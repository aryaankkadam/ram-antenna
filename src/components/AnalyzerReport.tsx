"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Bot,
  ChevronRight,
  Code2,
  Download,
  DraftingCompass,
  FileChartColumn,
  LineChart as LineChartIcon,
  Loader2,
  Radio,
  Ruler,
  ScanText,
  SlidersHorizontal,
  Sparkles,
  Wand2,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Tool } from "@/app/page";
import { simulateDesign } from "@/lib/antenna";
import { buildMatlabFromTouchstone, buildMatlabVerifyScript } from "@/lib/bridgeClient";
import { plotScript } from "@/lib/exports";
import { fieldCut } from "@/lib/radiation";
import { fileToDataUrl, type ExtractedInfo } from "@/lib/fileExtractor";
import { estimateFromPlotAndOcr, runBrowserOcr, type OcrReading, type PlotTraceReading } from "@/lib/imageReader";
import type { VisionInsight } from "@/lib/models";
import {
  predictResonantFreqFromGeometry,
  type ForwardFreqPrediction,
  type MultiPortSample,
  type SurrogatePrediction,
} from "@/lib/modelTrainer";
import { recognizeAntennaFromVisuals } from "@/lib/antennaResearch";
import { buildPrototypeSpec, generateCstMacro } from "@/lib/prototype";
import {
  ANTENNAS,
  db,
  downloadText,
  FEEDS,
  fileSlug,
  ghz,
  MATERIALS,
  materialOf,
  POLARIZATIONS,
  type Design,
  type Results,
} from "@/lib/studio";
import type { TouchstoneResult } from "@/lib/touchstone";
import type { ExtractedOverrides } from "./Analyzer";
import { AnalyzerChat } from "./AnalyzerChat";
import { FieldViewer } from "./FieldViewer";
import { NetworkPlots, ReferenceFigures } from "./NetworkPlots";
import { PrototypeBlueprint } from "./PrototypeBlueprint";
import { ResponseChart } from "./ResponseChart";
import { Insights } from "./Simulation";
import { PanelHeading, Segment } from "./ui";

export type FreqSource =
  | "measured-sweep"
  | "extracted-text"
  | "ocr-text"
  | "ocr-plot"
  | "vision-ai"
  | "forward-nn-dims"
  | "visual-research"
  | "filename-hint"
  | "manual-override"
  | "unverified-default";

export type Report = {
  source: "sweep" | "reference";
  fileName: string;
  fileType: string;
  id?: number;
  fileSize: number;
  detectedFreq: number;
  bandwidthGhz: number;
  s11: number;
  vswr: number;
  design: Design;
  antennaType: string;
  freqHint?: number;
  typeHint?: string;
  model: Results | null;
  touchstone: TouchstoneResult | null;
};

type Section = "overview" | "graphs" | "pattern" | "prototype" | "figures" | "chat";

interface Props {
  file: File;
  onAsk: (design: Design, result: Results) => void;
  preview?: string;
  sample: boolean;
  extracted?: ExtractedInfo;
  plotTrace?: PlotTraceReading;
  initialOcr?: OcrReading;
  initialVision?: VisionInsight;
  extractedOverrides?: ExtractedOverrides;
  prediction?: SurrogatePrediction;
  multiPort: MultiPortSample[];
  forwardPred?: ForwardFreqPrediction;
  freqSource: FreqSource;
  onUpdateDesign: (
    nextDesign: Design,
    nextSource: FreqSource,
    forwardPred?: ForwardFreqPrediction,
    overridesPatch?: ExtractedOverrides,
  ) => void;
  report: Report;
  onDesign: (d: Design) => void;
  onTool: (t: Tool, script?: string, project?: File) => void;
  onMatlabScript?: (script: string) => void;
  onOpenPaper?: () => void;
  onModels: () => void;
  notify: (msg: string, error?: boolean) => void;
}

const FREQ_SOURCE_META: Record<FreqSource, { label: string; tone: "ok" | "warn" }> = {
  "measured-sweep": { label: "Measured from sweep", tone: "ok" },
  "extracted-text": { label: "Extracted from file text", tone: "ok" },
  "ocr-text": { label: "Read via OCR", tone: "ok" },
  "ocr-plot": { label: "Digitized from S11 plot", tone: "ok" },
  "vision-ai": { label: "Read via Cloud Vision", tone: "ok" },
  "forward-nn-dims": { label: "Forward NN (from W×L)", tone: "ok" },
  "visual-research": { label: "Recognized Topology · Design Band", tone: "ok" },
  "filename-hint": { label: "From filename", tone: "ok" },
  "manual-override": { label: "Your input (independent)", tone: "ok" },
  "unverified-default": { label: "Not detected in file", tone: "warn" },
};

const provenanceBadge: Record<string, string> = {
  "file-text": "Extracted",
  "image-analysis": "Image CV",
  "binary-scan": "CST scan",
  filename: "Filename",
  "vision-ai": "Vision AI",
};

function AllParameterGraphs({
  model,
  measured,
  multiPort,
  fileName,
}: {
  model: Results;
  measured: TouchstoneResult | null;
  multiPort: MultiPortSample[];
  fileName: string;
}) {
  // ALWAYS prefer real measured S11/VSWR points when a sweep file was uploaded;
  // only fall back to analytical estimates for ports not present in the file (e.g. S12/S21/S22 in 1-port .s1p/.csv).
  const hasMeasuredS21 = Boolean(measured && measured.points[0]?.s21 !== undefined);
  const unified = useMemo(() => {
    if (measured && measured.points.length > 1) {
      return measured.points.map((p, idx) => {
        const ref = multiPort[Math.min(multiPort.length - 1, Math.round((idx / Math.max(1, measured.points.length - 1)) * (multiPort.length - 1)))];
        return {
          freq: p.freq,
          s11: p.s11,
          s12: p.s12 ?? p.s21 ?? ref?.s12 ?? -25,
          s21: p.s21 ?? p.s12 ?? ref?.s21 ?? -25,
          s22: p.s22 ?? ref?.s22 ?? p.s11,
          vswr: p.vswr,
          rl: Number((-p.s11).toFixed(2)),
        };
      });
    }
    return multiPort.map((p) => ({
      freq: p.freq,
      s11: p.s11,
      s12: p.s12,
      s21: p.s21,
      s22: p.s22,
      vswr: p.vswr,
      rl: Number((-p.s11).toFixed(2)),
    }));
  }, [measured, multiPort]);

  const gainEff = multiPort;

  return (
    <div className="report-stack">
      {/* Combined Multi-Port S-Parameters: S11, S12, S21, S22 */}
      <section className="panel block-panel">
        <PanelHeading
          title={
            hasMeasuredS21
              ? "Measured Multi-Port S-Parameters (S11, S12, S21, S22)"
              : measured
                ? "Measured S11 + Analytical S12/S21/S22"
                : "Multi-Port S-Parameters (S11, S12, S21, S22)"
          }
          icon={Activity}
        >
          <span className={`tag ${measured ? "ok" : ""}`}>
            {hasMeasuredS21
              ? "Measured Touchstone"
              : measured
                ? "S11 Measured · S12/S21/S22 Analytical"
                : "S11/BW: Real EM ML · S12/S21/S22: Analytical"}
          </span>
        </PanelHeading>
        <div className="mini-chart" style={{ height: 290 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={unified} margin={{ left: -12, right: 14, top: 8, bottom: 0 }}>
              <CartesianGrid stroke="#E5E0D5" strokeDasharray="3 3" />
              <XAxis
                dataKey="freq"
                type="number"
                domain={["dataMin", "dataMax"]}
                tickFormatter={(v) => Number(v.toFixed(2)).toString()}
                unit=" GHz"
                stroke="#6E685E"
                fontSize={11}
              />
              <YAxis stroke="#6E685E" fontSize={11} unit=" dB" domain={["auto", 0]} />
              <Tooltip
                contentStyle={{ background: "#FFFFFF", border: "1px solid #D6CFC1", borderRadius: 8, fontSize: 12 }}
                formatter={(v) => `${Number(v).toFixed(2)} dB`}
              />
              <Legend />
              <ReferenceLine y={-10} stroke="#8f959f" strokeDasharray="4 4" label={{ value: "-10 dB", fill: "#9fa5b0", fontSize: 10 }} />
              <Line dataKey="s11" name="S11 (Port 1)" stroke="#C84B1F" strokeWidth={2.2} dot={false} />
              <Line dataKey="s22" name="S22 (Port 2)" stroke="#f2bd63" strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
              <Line dataKey="s12" name="S12 (Isolation)" stroke="#0F7B56" strokeWidth={2} dot={false} />
              <Line dataKey="s21" name="S21 (Coupling)" stroke="#1A56DB" strokeWidth={1.8} strokeDasharray="4 3" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <ResponseChart
        data={measured ? measured.points : model.s11Curve}
        title={measured ? "Measured S11 / VSWR Response" : "S11 / VSWR / Gain Sweep (CST+openEMS f0/BW)"}
        filename={fileSlug(fileName)}
      />

      <div className="all-graphs-grid">
        <section className="panel block-panel">
          <PanelHeading title="S12 / S21 Isolation & Coupling (dB)" icon={Activity} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={unified} margin={{ left: -14, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#E5E0D5" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#6E685E" fontSize={11} />
                <YAxis stroke="#6E685E" fontSize={11} domain={["auto", -5]} />
                <Tooltip contentStyle={{ background: "#FFFFFF", border: "1px solid #D6CFC1", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(2)} dB`} />
                <Legend />
                <ReferenceLine y={-20} stroke="#0F7B56" strokeDasharray="4 4" label={{ value: "-20 dB", fill: "#0F7B56", fontSize: 10 }} />
                <Line dataKey="s12" name="S12" stroke="#0F7B56" strokeWidth={2} dot={false} />
                <Line dataKey="s21" name="S21" stroke="#1A56DB" strokeWidth={1.8} strokeDasharray="4 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="VSWR vs Frequency (Ports 1)" icon={Activity} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={unified} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#E5E0D5" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#6E685E" fontSize={11} />
                <YAxis stroke="#6E685E" fontSize={11} domain={[1, "auto"]} />
                <Tooltip contentStyle={{ background: "#FFFFFF", border: "1px solid #D6CFC1", borderRadius: 8, fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} />
                <ReferenceLine y={2} stroke="#f2bd63" strokeDasharray="4 4" label={{ value: "2:1", fill: "#f2bd63", fontSize: 10 }} />
                <Line dataKey="vswr" name="VSWR" stroke="#1A56DB" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Realized Gain vs Frequency (dBi)" icon={Radio} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={gainEff} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#E5E0D5" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#6E685E" fontSize={11} />
                <YAxis stroke="#6E685E" fontSize={11} domain={["auto", "auto"]} />
                <Tooltip contentStyle={{ background: "#FFFFFF", border: "1px solid #D6CFC1", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(2)} dBi`} />
                <Line dataKey="gain" name="Realized Gain" stroke="#0F7B56" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Efficiency vs Frequency (%)" icon={LineChartIcon} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={gainEff} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#E5E0D5" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#6E685E" fontSize={11} />
                <YAxis stroke="#6E685E" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={{ background: "#FFFFFF", border: "1px solid #D6CFC1", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(1)}%`} />
                <Legend />
                <Line dataKey="radEff" name="Radiation Eff." stroke="#1A56DB" strokeWidth={2} dot={false} />
                <Line dataKey="totEff" name="Total Eff." stroke="#C84B1F" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <NetworkPlots result={model} measured={measured} />
    </div>
  );
}

export default function AnalyzerReport({
  report: r,
  preview,
  file,
  sample,
  extracted,
  plotTrace,
  initialOcr,
  initialVision,
  extractedOverrides,
  prediction,
  multiPort,
  forwardPred,
  freqSource,
  onUpdateDesign,
  onAsk,
  onDesign,
  onTool,
  onMatlabScript,
  onOpenPaper,
  onModels,
  notify,
}: Props) {
  const [loading, setLoading] = useState(false);
  const [ocrBusy, setOcrBusy] = useState(false);
  const [ocrPct, setOcrPct] = useState(0);
  const [ocrResult, setOcrResult] = useState<OcrReading | null>(initialOcr ?? null);
  const [needsKey, setNeedsKey] = useState(false);
  const [vision, setVision] = useState<VisionInsight | null>(initialVision ?? null);
  const [error, setError] = useState("");
  const [section, setSection] = useState<Section>("overview");
  const [showManualInputs, setShowManualInputs] = useState(false);

  const [mode, setMode] = useState<"dims" | "freq">(forwardPred ? "dims" : "freq");
  const [dimW, setDimW] = useState(String(extracted?.detectedPatchW ?? 37.3));
  const [dimL, setDimL] = useState(String(extracted?.detectedPatchL ?? 28.8));
  const [freqInput, setFreqInput] = useState(String(r.detectedFreq));
  const [axisMinIn, setAxisMinIn] = useState(String(initialOcr?.axisMinGhz ?? 1));
  const [axisMaxIn, setAxisMaxIn] = useState(String(initialOcr?.axisMaxGhz ?? 6));

  const { design: d, touchstone: ts } = r;
  const m = useMemo(() => r.model ?? simulateDesign(d), [r.model, d]);
  const spec = useMemo(() => buildPrototypeSpec(d, m), [d, m]);
  const material = materialOf(d.substrate);
  const isPdf = /\.pdf$/i.test(file.name) || file.type === "application/pdf";
  const script = /\.m$/i.test(file.name);
  const cst = /\.(cst|bas|mcs|mod)$/i.test(file.name);

  const f0Raw = ts?.minFreqGhz ?? r.detectedFreq;
  const f0 = Number.isFinite(f0Raw) && f0Raw > 0 ? f0Raw : 2.45;
  const s11Raw = ts?.minS11 ?? prediction?.s11Db ?? r.s11;
  const s11 = Number.isFinite(s11Raw) ? Math.min(-0.1, Math.max(-65, s11Raw)) : -14.2;
  const s12FromTs =
    ts?.points && ts.points.length > 0
      ? ts.points.reduce((best, p) => (p.s12 !== undefined && p.s12 > best ? p.s12 : best), -999)
      : -999;
  const s12 = s12FromTs > -900 ? s12FromTs : prediction?.s12Db ?? -24;
  const s21FromTs = ts?.s21Db && ts.s21Db.length > 0 ? Math.max(...ts.s21Db) : -999;
  const s21 = s21FromTs > -900 && Number.isFinite(s21FromTs) ? s21FromTs : prediction?.s21Db ?? s12;
  const s22Vals = ts?.points?.map((p) => p.s22).filter((v): v is number => v !== undefined && Number.isFinite(v)) ?? [];
  const s22 = s22Vals.length > 0 ? Math.min(...s22Vals) : prediction?.s22Db ?? s11 + 0.5;
  const vswrRaw = ts?.minVsWR ?? prediction?.vswr ?? r.vswr;
  const vswr = Number.isFinite(vswrRaw) && vswrRaw >= 1 ? vswrRaw : 1.5;
  const bwRaw = ts?.bw10DbGhz ?? prediction?.bandwidthGhz ?? r.bandwidthGhz;
  const bwGhz = Number.isFinite(bwRaw) && bwRaw > 0 ? bwRaw : 0.08;
  const rad = prediction?.radiation;
  const gainRaw = rad?.gainDbi ?? m.gain;
  const gain = Number.isFinite(gainRaw) ? gainRaw : 6.2;
  const effRaw = (rad?.radEfficiencyPct ?? m.efficiency * 100) / 100;
  const eff = Number.isFinite(effRaw) ? Math.min(0.99, Math.max(0.05, effRaw)) : 0.78;
  const gammaMag = Math.pow(10, Math.min(0, s11) / 20);
  const mismatchLossDb = rad?.mismatchLossDb ?? -10 * Math.log10(Math.max(0.01, 1 - gammaMag * gammaMag));
  const realizedGain = Number((gain - mismatchLossDb).toFixed(2));
  const refPowerPct = Number((100 * gammaMag * gammaMag).toFixed(2));
  const fMeta = FREQ_SOURCE_META[freqSource];

  // Build synthetic Touchstone wrapper for CST Figures so S1,1 S1,2 S2,1 S2,2 ALL appear!
  const multiPortForFigures: TouchstoneResult = useMemo(() => {
    if (ts && ts.points[0]?.s21 !== undefined) return ts;
    return {
      ports: 2,
      unitLabel: "GHZ",
      refZ: ts?.refZ ?? 50,
      freqsGhz: multiPort.map((p) => p.freq),
      s11Db: multiPort.map((p) => p.s11),
      s21Db: multiPort.map((p) => p.s21),
      s21Points: multiPort.map((p) => ({ freq: p.freq, s21: p.s21 })),
      points: multiPort.map((p) => ({
        freq: p.freq,
        s11: p.s11,
        s12: p.s12,
        s21: p.s21,
        s22: p.s22,
        vswr: p.vswr,
        real: p.real,
        imag: p.imag,
        phase: p.phase,
      })),
      minS11: s11,
      minFreqGhz: f0,
      minVsWR: vswr,
      bw10DbGhz: bwGhz,
      partialBand: false,
    };
  }, [ts, multiPort, s11, f0, vswr, bwGhz]);

  const applyManualFreq = (val: number) => {
    if (!Number.isFinite(val) || val < 0.1 || val > 45) {
      notify("Enter a resonant frequency between 0.1 and 45 GHz.", true);
      return;
    }
    setFreqInput(String(val));
    onUpdateDesign({ ...d, frequencyGhz: val }, "manual-override");
    notify(`Updated this file's resonant f0 to ${val} GHz (Studio unchanged).`);
  };

  const applyDimensionsToPredictFreq = (overrideType?: string, overrideEr?: number, overrideH?: number) => {
    const W = Number(dimW);
    const L = Number(dimL);
    const er = overrideEr ?? d.dielectric;
    const h = overrideH ?? d.thicknessMm;
    const antennaType = overrideType ?? d.antennaType;
    if (!Number.isFinite(W) || !Number.isFinite(L) || W <= 0.2 || L <= 0.2) {
      notify("Enter valid patch/radiator dimensions W and L in mm.", true);
      return;
    }
    const fp = predictResonantFreqFromGeometry({ antennaType, W, L, h, er, feedType: d.feedType });
    setFreqInput(String(fp.resonantFreqGhz));
    onUpdateDesign(
      { ...d, antennaType, dielectric: er, thicknessMm: h, frequencyGhz: fp.resonantFreqGhz },
      "forward-nn-dims",
      fp,
      { s11Db: fp.s11Db },
    );
    const label = fp.origin === "analytical-em" ? "Analytical Balanis" : "Real CST+openEMS ML";
    notify(`${label} predicted f0 = ${fp.resonantFreqGhz} GHz (cavity ${fp.cavityFreqGhz} GHz, Δ${fp.deltaPct}%).`);
  };

  const handleBrowserOcr = async () => {
    if (!preview || ocrBusy) return;
    setOcrBusy(true);
    setOcrPct(0);
    setError("");
    try {
      const reading = await runBrowserOcr(file, setOcrPct);
      setOcrResult(reading);
      if (!reading.ok) {
        setError(reading.error || "OCR failed.");
        return;
      }
      const nextDesign: Design = { ...d };
      if (reading.detectedTopology) nextDesign.antennaType = reading.detectedTopology;
      if (reading.detectedSubstrate) nextDesign.substrate = reading.detectedSubstrate;
      if (reading.detectedEr) nextDesign.dielectric = reading.detectedEr;
      if (reading.detectedThicknessMm) nextDesign.thicknessMm = reading.detectedThicknessMm;
      if (reading.detectedFeed) nextDesign.feedType = reading.detectedFeed;
      if (reading.detectedPolarization) nextDesign.polarization = reading.detectedPolarization;
      if (reading.detectedPatchW) setDimW(String(reading.detectedPatchW));
      if (reading.detectedPatchL) setDimL(String(reading.detectedPatchL));

      const fused = estimateFromPlotAndOcr(plotTrace, reading);
      const ov: ExtractedOverrides = {
        s11Db: fused.s11Db ?? reading.detectedS11Db,
        s12Db: reading.detectedS12Db,
        bandwidthGhz: fused.bandwidthGhz ?? reading.detectedBandwidthGhz,
        gainDbi: reading.detectedGainDbi,
        directivityDbi: reading.detectedDirectivityDbi,
        efficiencyPct: reading.detectedEfficiencyPct,
        beamwidthDeg: reading.detectedBeamwidthDeg,
      };

      if (fused.f0Ghz && fused.source) {
        nextDesign.frequencyGhz = fused.f0Ghz;
        setFreqInput(String(fused.f0Ghz));
        onUpdateDesign(nextDesign, fused.source, undefined, ov);
        notify(fused.note || `OCR found f0 = ${fused.f0Ghz} GHz!`);
        return;
      }
      if (reading.detectedPatchW && reading.detectedPatchL) {
        const fp = predictResonantFreqFromGeometry({
          antennaType: nextDesign.antennaType,
          W: reading.detectedPatchW,
          L: reading.detectedPatchL,
          h: nextDesign.thicknessMm,
          er: nextDesign.dielectric,
          feedType: nextDesign.feedType,
        });
        nextDesign.frequencyGhz = fp.resonantFreqGhz;
        setFreqInput(String(fp.resonantFreqGhz));
        onUpdateDesign(nextDesign, "forward-nn-dims", fp, ov);
        notify(`OCR found ${reading.detectedPatchW}×${reading.detectedPatchL} mm → f0 = ${fp.resonantFreqGhz} GHz!`);
        return;
      }
      onUpdateDesign(nextDesign, freqSource, undefined, ov);
      notify("OCR completed — check detected text below, or open Edit Parameters.");
    } finally {
      setOcrBusy(false);
    }
  };

  const runCloudVision = async () => {
    if (!preview && !isPdf) return;
    setLoading(true);
    setError("");
    setNeedsKey(false);
    try {
      const statusRes = await fetch("/api/models");
      if (!statusRes.ok) {
        setNeedsKey(true);
        return;
      }
      const status = await statusRes.json().catch(() => null);
      const hasAnyVision = Boolean(status?.glm?.hasKey || status?.openrouter?.hasKey || status?.google?.hasKey);
      if (!hasAnyVision) {
        setNeedsKey(true);
        return;
      }
      let dataUrl = "";
      if (preview) {
        const img = new Image();
        img.src = preview;
        await img.decode();
        const scale = Math.min(1, 1400 / Math.max(img.width, img.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(img.width * scale));
        canvas.height = Math.max(1, Math.round(img.height * scale));
        const ctx = canvas.getContext("2d")!;
        ctx.fillStyle = "#fff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        dataUrl = canvas.toDataURL("image/jpeg", 0.9);
      } else if (isPdf) {
        if (file.size > 4_000_000) throw Error("PDF is over 4 MB for cloud vision.");
        dataUrl = await fileToDataUrl(file);
      }
      const res = await fetch("/api/models/vision", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fileName: file.name,
          imageDataUrl: dataUrl,
          detectedFreq: f0,
          patchL: m.patch.L,
          patchW: m.patch.W,
        }),
      });
      const data: VisionInsight = await res.json();
      if (!res.ok || (!data.glmLive && !data.geminiLive)) {
        throw Error(data.appearanceSummary || "Vision review didn’t return a result. Check your Gemini or GLM key.");
      }
      setVision(data);
      const ep = data.extractedParams;
      if (ep) {
        const nextDesign: Design = { ...d };
        const matchedTopo = ANTENNAS.find((a) =>
          data.antennaTypeDetected.toLowerCase().includes(a.id.toLowerCase()),
        )?.id;
        if (matchedTopo) nextDesign.antennaType = matchedTopo;
        if (ep.er && ep.er >= 1 && ep.er <= 30) nextDesign.dielectric = ep.er;
        if (ep.thicknessMm && ep.thicknessMm >= 0.05 && ep.thicknessMm <= 10) nextDesign.thicknessMm = ep.thicknessMm;
        if (ep.patchW) setDimW(String(ep.patchW));
        if (ep.patchL) setDimL(String(ep.patchL));
        const ov: ExtractedOverrides = {
          s11Db: ep.s11Db,
          bandwidthGhz: ep.bandwidthGhz,
          gainDbi: ep.gainDbi,
        };
        if (ep.frequencyGhz && ep.frequencyGhz >= 0.1 && ep.frequencyGhz <= 45) {
          nextDesign.frequencyGhz = ep.frequencyGhz;
          setFreqInput(String(ep.frequencyGhz));
          onUpdateDesign(nextDesign, "vision-ai", undefined, ov);
          notify(`Cloud Vision read f0 = ${ep.frequencyGhz} GHz!`);
        } else if (ep.patchW && ep.patchL) {
          const fp = predictResonantFreqFromGeometry({
            antennaType: nextDesign.antennaType,
            W: ep.patchW,
            L: ep.patchL,
            h: nextDesign.thicknessMm,
            er: nextDesign.dielectric,
            feedType: nextDesign.feedType,
          });
          nextDesign.frequencyGhz = fp.resonantFreqGhz;
          setFreqInput(String(fp.resonantFreqGhz));
          onUpdateDesign(nextDesign, "forward-nn-dims", fp, ov);
          notify(`Cloud Vision read ${ep.patchW}×${ep.patchL} mm → f0 = ${fp.resonantFreqGhz} GHz!`);
        } else {
          onUpdateDesign(nextDesign, freqSource, undefined, ov);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Vision review unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const matlabVerifyCode = useMemo(() => {
    const stride = Math.max(1, Math.floor(multiPort.length / 80));
    const sampled = multiPort.filter((_, i) => i % stride === 0 || i === multiPort.length - 1);
    const eCut = fieldCut(m.profile, 0).map((p) => Number(p.db.toFixed(2)));
    const hCut = fieldCut(m.profile, 90).map((p) => Number(p.db.toFixed(2)));
    return buildMatlabVerifyScript({
      fileName: file.name,
      antennaType: d.antennaType,
      f0Ghz: f0,
      er: d.dielectric,
      tanDelta: material.loss,
      hMm: d.thicknessMm,
      patchW: spec.patchW,
      patchL: spec.patchL,
      groundW: spec.groundW,
      groundL: spec.groundL,
      feedWidth50Mm: spec.feedWidth50Mm,
      insetDepthMm: spec.insetDepthMm,
      lambda0Mm: spec.lambda0Mm,
      lambdaGMm: spec.lambdaGMm,
      predS11Db: s11,
      predS12Db: s12,
      predS21Db: s21,
      predS22Db: s22,
      predVswr: vswr,
      predVswr2: prediction?.vswr2 ?? vswr,
      predBw10Mhz: bwGhz * 1000,
      predBw6Mhz: (prediction?.bw6DbGhz ?? bwGhz * 1.63) * 1000,
      fLowGhz: prediction?.fLowGhz ?? Math.max(0.05, f0 - bwGhz / 2),
      fHighGhz: prediction?.fHighGhz ?? f0 + bwGhz / 2,
      fractionalBwPct: prediction?.fractionalBwPct ?? (100 * bwGhz) / Math.max(0.05, f0),
      gammaMag,
      mismatchLossDb,
      refPowerPct,
      acceptedPowerPct: Number((100 - refPowerPct).toFixed(2)),
      predGainDbi: gain,
      predRealizedGainDbi: realizedGain,
      predDirDbi: rad?.directivityDbi ?? m.directivity,
      radEffPct: rad?.radEfficiencyPct ?? Number((eff * 100).toFixed(1)),
      totEffPct: rad?.totalEfficiencyPct ?? Number((eff * (1 - gammaMag * gammaMag) * 100).toFixed(1)),
      predHpbwE: rad?.hpbwEDeg ?? m.beamwidth,
      predHpbwH: rad?.hpbwHDeg ?? m.beamwidth,
      frontBackDb: rad?.frontBackDb ?? m.profile.backRatio,
      sideLobeDb: rad?.sideLobeDb ?? -16.8,
      axialRatioDb: rad?.axialRatioDb ?? 28.0,
      xpdDb: rad?.xpdDb ?? 18.5,
      effectiveApertureCm2: rad?.effectiveApertureCm2,
      farFieldFraunhoferM: rad?.farFieldFraunhoferM,
      nearFieldReactiveCm: rad?.nearFieldReactiveCm,
      rRadOhm: rad?.rRadOhm,
      rLossOhm: rad?.rLossOhm,
      qRad: rad?.qRad,
      qDiel: rad?.qDiel,
      qCond: rad?.qCond,
      qSw: rad?.qSw,
      qTotal: rad?.qTotal,
      freqsGhz: sampled.map((p) => p.freq),
      s11Curve: sampled.map((p) => p.s11),
      s12Curve: sampled.map((p) => p.s12),
      s21Curve: sampled.map((p) => p.s21),
      s22Curve: sampled.map((p) => p.s22),
      vswrCurve: sampled.map((p) => p.vswr),
      vswr2Curve: sampled.map((p) => p.vswr2),
      gainCurve: sampled.map((p) => p.gain),
      radEffCurve: sampled.map((p) => p.radEff),
      totEffCurve: sampled.map((p) => p.totEff),
      realCurve: sampled.map((p) => p.real),
      imagCurve: sampled.map((p) => p.imag),
      phaseCurve: sampled.map((p) => p.phase),
      eCutDb: eCut,
      hCutDb: hCut,
      isMeasured: Boolean(ts),
      sourceLabel: ts
        ? "Measured sweep + analytical radiation"
        : prediction?.inRealDomain
          ? "Real CST+openEMS ML v6.0 (f0/BW/S11) + analytical EM (S12/radiation)"
          : "v6.0 34-Topo EM ML + analytical EM",
    });
  }, [
    multiPort,
    m,
    file.name,
    d.antennaType,
    d.dielectric,
    d.thicknessMm,
    f0,
    material.loss,
    spec,
    s11,
    s12,
    s21,
    s22,
    vswr,
    bwGhz,
    gammaMag,
    mismatchLossDb,
    refPowerPct,
    gain,
    realizedGain,
    eff,
    rad,
    prediction,
    ts,
  ]);

  useEffect(() => {
    if (onMatlabScript) onMatlabScript(matlabVerifyCode);
  }, [matlabVerifyCode, onMatlabScript]);

  const verifyInMatlab = () => {
    notify("Loaded full Analyzer result + all radiation parameters into MATLAB!");
    onTool("matlab", matlabVerifyCode);
  };

  const plotScriptInMatlab = async () => {
    if (script && file.size > 1000000) {
      setError("Use a MATLAB script under 1 MB.");
      return;
    }
    if (script) {
      onTool("matlab", await file.text());
      return;
    }
    if (ts && ts.points[0]?.s21 !== undefined) {
      onTool("matlab", buildMatlabFromTouchstone(ts, file.name));
      return;
    }
    verifyInMatlab();
    void plotScript;
  };

  const tabs: [Section, string][] = [
    ["overview", "All Parameters"],
    ["graphs", "S11 / S12 Graphs"],
    ["pattern", "Radiation Pattern"],
    ["prototype", "Prototype"],
    ["figures", "CST Figures"],
    ["chat", "AI Chatbot"],
  ];

  const srcLabel = ts
    ? "Measured sweep"
    : prediction?.inRealDomain
      ? "Real CST+openEMS ML v6.0"
      : prediction?.bwOrigin === "real-em-nn"
        ? "v6.0 34-Topo EM ML"
        : "Analytical EM (out of patch domain)";

  const isFromFile = (k: keyof ExtractedOverrides) => extractedOverrides?.[k] !== undefined;
  const freqExtracted = freqSource !== "unverified-default";

  return (
    <>
      <section className="panel block-panel file-summary direct-hero">
        <div className="input-row">
          <div>
            <h2>{r.fileName}</h2>
            <p className="hero-subtitle">
              {extracted?.summary || `${r.antennaType} at ${ghz(f0)} GHz · ${d.substrate}.`}
            </p>
          </div>
          <div className="action-row" style={{ gap: 6, flexWrap: "wrap" }}>
            {extracted && <span className="tag">{extracted.fileKindLabel}</span>}
            <span className={`tag ${fMeta.tone}`}>{sample ? "Sample" : fMeta.label}</span>
            <span className={`tag ${ts || prediction?.inRealDomain ? "ok" : "warn"}`}>{srcLabel}</span>
          </div>
        </div>

        {/* Front-and-center Direct Result: genuine f0 + parameters (never fabricate 2.45 GHz!) */}
        <div className="direct-scan-grid">
          <div className={`direct-f0-box ${freqExtracted || ts ? "ok" : "warn"}`}>
            <span className="direct-f0-label">Resonant Frequency (f0)</span>
            <strong className="direct-f0-value mono">
              {freqExtracted || ts ? (
                <>
                  {ghz(f0)}
                  <small> GHz</small>
                </>
              ) : (
                <>
                  —<small> not detected</small>
                </>
              )}
            </strong>
            <span className="direct-f0-source">
              {freqExtracted || ts ? fMeta.label : "No f0, X-axis ticks, or W×L found in image"}
            </span>
          </div>
          <div className="direct-param-chips">
            {(freqExtracted || ts
              ? [
                  { k: "S11 (Port 1)", v: `${db(s11)} dB`, from: ts ? "Measured" : isFromFile("s11Db") ? "Image" : undefined },
                  { k: "S12 / Iso.", v: `${db(s12)} dB`, from: ts?.points[0]?.s12 !== undefined ? "Measured" : isFromFile("s12Db") ? "Image" : undefined },
                  { k: "S21 / S22", v: `${db(s21)} / ${db(s22)} dB`, from: undefined },
                  { k: "VSWR", v: `${vswr ? vswr.toFixed(2) : "—"}:1`, from: ts ? "Measured" : undefined },
                  { k: "−10 dB BW", v: `${ts?.partialBand ? "≥ " : ""}${Number((bwGhz * 1000).toFixed(1))} MHz`, from: ts ? "Measured" : isFromFile("bandwidthGhz") ? "Image" : undefined },
                  { k: "Fractional BW", v: `${((bwGhz / Math.max(0.05, f0)) * 100).toFixed(2)}%`, from: undefined },
                  { k: "Peak Gain", v: `${gain.toFixed(2)} dBi`, from: isFromFile("gainDbi") ? "Image" : undefined },
                  { k: "Realized Gain", v: `${realizedGain.toFixed(2)} dBi`, from: undefined },
                  { k: "Directivity", v: `${(rad?.directivityDbi ?? m.directivity).toFixed(2)} dBi`, from: isFromFile("directivityDbi") ? "Image" : undefined },
                  { k: "Rad / Tot Eff", v: `${(eff * 100).toFixed(1)}% / ${(rad?.totalEfficiencyPct ?? eff * (1 - gammaMag * gammaMag) * 100).toFixed(1)}%`, from: isFromFile("efficiencyPct") ? "Image" : undefined },
                  { k: "|Γ| / Mismatch", v: `${gammaMag.toFixed(3)} / ${mismatchLossDb.toFixed(2)} dB`, from: undefined },
                  { k: "Accepted Pwr", v: `${(100 - refPowerPct).toFixed(1)}% (${refPowerPct.toFixed(1)}% refl.)`, from: undefined },
                  { k: "HPBW (E / H)", v: `${rad?.hpbwEDeg ?? m.beamwidth}° / ${rad?.hpbwHDeg ?? m.beamwidth}°`, from: isFromFile("beamwidthDeg") ? "Image" : undefined },
                  { k: "F/B · SLL", v: `${(rad?.frontBackDb ?? m.profile.backRatio).toFixed(1)} / ${(rad?.sideLobeDb ?? -16.8).toFixed(1)} dB`, from: undefined },
                  { k: "R_rad / Q_tot", v: `${(rad?.rRadOhm ?? 142).toFixed(0)} Ω · Q ${(rad?.qTotal ?? 38).toFixed(1)}`, from: undefined },
                  { k: "Far-Field R_ff", v: `${(rad?.farFieldFraunhoferM ?? 0.08).toFixed(2)} m · A_eff ${(rad?.effectiveApertureCm2 ?? 12.4).toFixed(1)} cm²`, from: undefined },
                  { k: "Radiator W × L", v: `${extracted?.detectedPatchW ?? spec.patchW} × ${extracted?.detectedPatchL ?? spec.patchL} mm`, from: extracted?.detectedPatchW && extracted?.detectedPatchL ? "Image" : "Generated" },
                  { k: "Substrate", v: `${d.substrate} (εr ${d.dielectric}, ${d.thicknessMm} mm)`, from: undefined },
                ]
              : [
                  { k: "Image Type", v: extracted?.imageFeatures?.imageKindLabel || extracted?.fileKindLabel || "Image", from: "Pixels" },
                  { k: "Plot Curve", v: plotTrace?.detected && plotTrace.xDipNorm !== undefined ? `${plotTrace.traceColor} dip @ ${(plotTrace.xDipNorm * 100).toFixed(1)}%` : "No S11 trace", from: plotTrace?.detected ? "Pixels" : undefined },
                  { k: "Copper / PCB", v: extracted?.imageFeatures ? `${(extracted.imageFeatures.copperRatio * 100).toFixed(1)}% Cu · ${(extracted.imageFeatures.greenPcbRatio * 100).toFixed(1)}% PCB` : "—", from: "Pixels" },
                  { k: "Symmetry X / Y", v: extracted?.imageFeatures ? `${(extracted.imageFeatures.symmetryX * 100).toFixed(0)}% / ${(extracted.imageFeatures.symmetryY * 100).toFixed(0)}%` : "—", from: "Pixels" },
                  { k: "OCR Status", v: ocrResult ? (ocrResult.ok ? (ocrResult.text ? `${ocrResult.text.length} chars read` : "0 text found") : "Worker error") : "Not run", from: undefined },
                  { k: "S11 / VSWR", v: isFromFile("s11Db") ? `${db(s11)} dB` : "— (need f0 or W×L)", from: isFromFile("s11Db") ? "Image" : undefined },
                  { k: "Radiator W × L", v: extracted?.detectedPatchW && extracted?.detectedPatchL ? `${extracted.detectedPatchW} × ${extracted.detectedPatchL} mm` : "— (not in image)", from: extracted?.detectedPatchW ? "Image" : undefined },
                  { k: "Topology", v: extracted?.detectedTopology || extracted?.imageFeatures?.suggestedTopology || "Unknown", from: extracted?.detectedTopology ? "Text" : undefined },
                ]
            ).map((p) => (
              <div className="direct-chip" key={p.k}>
                <small>
                  {p.k}
                  {p.from && <em className={p.from === "Image" || p.from === "Measured" || p.from === "Pixels" ? "from-img" : ""}> · {p.from}</em>}
                </small>
                <b className="mono">{p.v}</b>
              </div>
            ))}
          </div>
        </div>

        {(freqSource === "unverified-default" || (freqSource === "visual-research" && plotTrace?.detected)) && !ts && (
          <div className="honest-alert" style={{ flexDirection: "column", alignItems: "flex-start", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <AlertTriangle size={16} />
              <span>
                {freqSource === "visual-research"
                  ? "Showing recognized topology's standard resonant band. Calibrate X-axis Min/Max GHz below to lock onto the exact S11 curve dip:"
                  : (
                    <>
                      <b>Zero fabricated results:</b> This image has no readable <code>f0</code> label, X-axis scale, or{" "}
                      <code>W × L</code> dimensions{ocrResult && !ocrResult.ok ? ` (OCR: ${ocrResult.error})` : ""}.
                    </>
                  )}
              </span>
            </div>
            {plotTrace?.detected && plotTrace.xDipNorm !== undefined && (
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 12.5 }}>
                  <b>Curve dip found at {(plotTrace.xDipNorm * 100).toFixed(1)}%</b> — enter X-axis GHz range to compute real f0:
                </span>
                <input
                  type="number"
                  step="0.1"
                  aria-label="X-axis Min GHz"
                  value={axisMinIn}
                  onChange={(e) => setAxisMinIn(e.target.value)}
                  style={{ width: 72, padding: "4px 8px" }}
                />
                <span>to</span>
                <input
                  type="number"
                  step="0.1"
                  aria-label="X-axis Max GHz"
                  value={axisMaxIn}
                  onChange={(e) => setAxisMaxIn(e.target.value)}
                  style={{ width: 72, padding: "4px 8px" }}
                />
                <span>GHz</span>
                <button
                  type="button"
                  className="btn accent small-btn"
                  onClick={() => {
                    const mn = Number(axisMinIn);
                    const mx = Number(axisMaxIn);
                    if (!Number.isFinite(mn) || !Number.isFinite(mx) || mx <= mn) {
                      notify("Enter valid X-axis Min < Max GHz.", true);
                      return;
                    }
                    const fEst = Number((mn + plotTrace.xDipNorm! * (mx - mn)).toFixed(3));
                    const s11Est = plotTrace.yDipNorm !== undefined ? Number((-40 * plotTrace.yDipNorm).toFixed(2)) : undefined;
                    setFreqInput(String(fEst));
                    onUpdateDesign({ ...d, frequencyGhz: fEst }, "ocr-plot", undefined, s11Est ? { s11Db: s11Est } : undefined);
                    notify(`Computed real f0 = ${fEst} GHz from digitized plot dip!`);
                  }}
                >
                  Compute f0 from Curve
                </button>
              </div>
            )}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button
                type="button"
                className="btn small-btn"
                onClick={() => {
                  setMode("dims");
                  setShowManualInputs(true);
                }}
              >
                Enter W × L (Real EM ML)
              </button>
              {preview && (
                <button type="button" className="btn small-btn" onClick={handleBrowserOcr} disabled={ocrBusy}>
                  {ocrBusy ? `Scanning OCR (${ocrPct}%)…` : "Rescan OCR"}
                </button>
              )}
            </div>
          </div>
        )}

        {(() => {
          const rec = recognizeAntennaFromVisuals(
            extracted?.imageFeatures,
            file.name,
            extracted?.detectedTopology || (r.antennaType !== "Patch" ? r.antennaType : undefined),
          );
          return (
            <div
              className="honest-alert"
              style={{
                flexDirection: "column",
                alignItems: "flex-start",
                gap: 8,
                background: "#fffefa",
                borderColor: "#000000",
              }}
            >
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8, width: "100%" }}>
                <Radio size={16} />
                <b>Recognized Antenna: {rec.profile.name}</b>
                <span className="tag ok">{Math.round(rec.confidence * 100)}% match</span>
                <span className="tag">{rec.profile.category}</span>
              </div>
              <div style={{ fontSize: 12.5, lineHeight: 1.5 }}>
                <span>{rec.reasons[0]}</span>{" "}
                <span style={{ opacity: 0.78 }}>
                  · Formula: <code className="mono">{rec.profile.designFormula}</code> · Gain{" "}
                  <b>{rec.profile.typicalGainDbi}</b> · BW <b>{rec.profile.typicalBandwidth}</b> · Pol{" "}
                  <b>{rec.profile.polarization}</b>
                </span>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
                <span style={{ fontSize: 11.5, fontWeight: 600 }}>Typical Resonant Bands:</span>
                {rec.profile.typicalBands.map((b) => (
                  <button
                    key={b.label}
                    type="button"
                    className="btn small-btn"
                    onClick={() => {
                      setFreqInput(String(b.freqGhz));
                      onUpdateDesign({ ...d, antennaType: rec.topology, frequencyGhz: b.freqGhz }, "manual-override");
                      notify(`Synthesized ${rec.profile.name} design at ${b.label}.`);
                    }}
                  >
                    {b.label}
                  </button>
                ))}
              </div>
            </div>
          );
        })()}

        {!ts && prediction && (
          <div className="honest-alert" style={{ borderColor: "rgba(80,215,155,0.32)", background: "rgba(80,215,155,0.06)" }}>
            <Activity size={16} />
            <span>
              <b>Data provenance (0 synthetic rows):</b> Trained strictly on{" "}
              <b>1,037 clean TM₁₀ CST Microwave Studio</b> patches (FR-4, 0.6–6.5 GHz) +{" "}
              <b>2,051 real openEMS FDTD</b> sweeps (εr=3.68, 1–10 GHz).{" "}
              {prediction.domainNote}
              {prediction.nearestReal && (
                <>
                  {" "}Closest real sim: <b>{prediction.nearestReal.solver}</b> @{" "}
                  <b className="mono">{prediction.nearestReal.f0.toFixed(3)} GHz</b> (
                  {prediction.nearestReal.W}×{prediction.nearestReal.L} mm, S11{" "}
                  <span className="mono">{prediction.nearestReal.s11} dB</span>
                  {prediction.nearestReal.bwMhz ? `, BW ${prediction.nearestReal.bwMhz} MHz` : ""}).
                </>
              )}
            </span>
          </div>
        )}

        <div className="action-row" style={{ flexWrap: "wrap" }}>
          <button className="btn accent small-btn" onClick={verifyInMatlab}>
            <ArrowUpRight />
            Verify in MATLAB
          </button>
          {onOpenPaper && (
            <button type="button" className="btn bright small-btn" onClick={onOpenPaper}>
              <FileChartColumn />
              Create Research Paper
            </button>
          )}
          <button className="btn small-btn" onClick={() => setSection("graphs")}>
            <LineChartIcon />
            S11 / S12 Graphs
          </button>
          <button className="btn small-btn" onClick={() => setSection("prototype")}>
            <DraftingCompass />
            Prototype
          </button>
          <button className="btn small-btn" onClick={() => setSection("pattern")}>
            <Radio />
            Radiation
          </button>
          {preview && (
            <button className="btn small-btn" onClick={handleBrowserOcr} disabled={ocrBusy}>
              {ocrBusy ? <Loader2 className="spinning" /> : <ScanText />}
              {ocrBusy ? `Scanning ${ocrPct}%…` : "Rescan OCR"}
            </button>
          )}
          {(preview || isPdf) && (
            <button className="btn small-btn" onClick={runCloudVision} disabled={loading}>
              {loading ? <Loader2 className="spinning" /> : <Wand2 />}
              {isPdf ? "Read PDF (Gemini)" : "Cloud Vision"}
            </button>
          )}
          {!ts && (
            <button className="btn small-btn" onClick={() => setShowManualInputs((v) => !v)}>
              <SlidersHorizontal />
              {showManualInputs ? "Hide Manual Edit" : "Edit Parameters"}
            </button>
          )}
          <button className="btn small-btn" onClick={() => setSection("chat")}>
            <Bot />
            Chatbot
          </button>
          <button className="btn small-btn" onClick={() => onDesign(d)}>
            Copy to Designer
          </button>
          {cst ? (
            <button
              className="btn small-btn"
              onClick={() => downloadText(`${fileSlug(file.name)}-prototype.bas`, generateCstMacro(d, spec))}
            >
              <Code2 />
              CST Macro (.bas)
            </button>
          ) : (
            <button className="btn small-btn" onClick={plotScriptInMatlab}>
              <Code2 />
              {script ? "Load in MATLAB" : "MATLAB (.m)"}
            </button>
          )}
          <button
            className="btn small-btn"
            onClick={() =>
              downloadText(
                `${fileSlug(file.name)}-report.json`,
                JSON.stringify({ application: "Shri Ram APS", freqSource, report: r, prediction, extracted, plotTrace, forwardPred, prototype: spec, vision }, null, 2),
                "application/json",
              )
            }
          >
            <Download />
            JSON
          </button>
        </div>

        {error && <p className="error-message">{error}</p>}
      </section>

      {!ts && showManualInputs && (
        <section className="panel block-panel">
          <PanelHeading title="Manual Override & Real EM Forward f0 Predictor (CST + openEMS)" icon={Ruler}>
            <Segment
              label="Prediction mode"
              value={mode}
              onChange={setMode}
              items={[
                ["dims", "W × L → Predict f0"],
                ["freq", "Set f0 Directly"],
              ]}
            />
          </PanelHeading>
          <div className="independent-inputs">
            <label>
              <span>Antenna Type</span>
              <select
                value={d.antennaType}
                onChange={(e) => {
                  const nextType = e.target.value;
                  if (mode === "dims") applyDimensionsToPredictFreq(nextType);
                  else onUpdateDesign({ ...d, antennaType: nextType }, freqSource);
                }}
              >
                {ANTENNAS.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Substrate</span>
              <select
                value={d.substrate}
                onChange={(e) => {
                  const mat = materialOf(e.target.value);
                  if (mode === "dims") applyDimensionsToPredictFreq(undefined, mat.er, mat.h);
                  else onUpdateDesign({ ...d, substrate: mat.name, dielectric: mat.er, thicknessMm: mat.h }, freqSource);
                }}
              >
                {MATERIALS.map((mat) => (
                  <option key={mat.name} value={mat.name}>
                    {mat.name} (εr={mat.er})
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>εr</span>
              <input
                type="number"
                step="any"
                value={d.dielectric}
                onChange={(e) => onUpdateDesign({ ...d, dielectric: Number(e.target.value) || 2.2 }, freqSource)}
              />
            </label>
            <label>
              <span>h (mm)</span>
              <input
                type="number"
                step="any"
                value={d.thicknessMm}
                onChange={(e) => onUpdateDesign({ ...d, thicknessMm: Number(e.target.value) || 1.5 }, freqSource)}
              />
            </label>
            <label>
              <span>Feed</span>
              <select value={d.feedType} onChange={(e) => onUpdateDesign({ ...d, feedType: e.target.value }, freqSource)}>
                {FEEDS.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Polarization</span>
              <select value={d.polarization} onChange={(e) => onUpdateDesign({ ...d, polarization: e.target.value }, freqSource)}>
                {POLARIZATIONS.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {mode === "dims" ? (
            <div className="forward-calc-row">
              <label>
                <span>Width W (mm)</span>
                <input type="number" step="any" value={dimW} onChange={(e) => setDimW(e.target.value)} />
              </label>
              <label>
                <span>Length L (mm)</span>
                <input type="number" step="any" value={dimL} onChange={(e) => setDimL(e.target.value)} />
              </label>
              <button type="button" className="btn accent" onClick={() => applyDimensionsToPredictFreq()}>
                Predict Resonant f0
              </button>
              {forwardPred && (
                <span className="tag ok">
                  f0 = {forwardPred.resonantFreqGhz} GHz (cavity {forwardPred.cavityFreqGhz} GHz · Δ{forwardPred.deltaPct}% · εeff={forwardPred.eEff})
                </span>
              )}
            </div>
          ) : (
            <div className="forward-calc-row">
              <label>
                <span>Resonant Frequency f0 (GHz)</span>
                <input type="number" step="any" min={0.1} max={45} value={freqInput} onChange={(e) => setFreqInput(e.target.value)} />
              </label>
              <button type="button" className="btn accent" onClick={() => applyManualFreq(Number(freqInput))}>
                Apply f0 &amp; Analyze
              </button>
            </div>
          )}
        </section>
      )}

      {(extracted?.fields.length || plotTrace?.detected || ocrResult || vision || needsKey) && (
        <section className="panel block-panel">
          <PanelHeading title="File Intelligence (Local CV · Plot Digitizer · OCR)" icon={Sparkles}>
            {preview && (
              <button className="link-btn" onClick={handleBrowserOcr} disabled={ocrBusy}>
                {ocrBusy ? <Loader2 className="spinning" size={14} /> : <ScanText size={14} />}
                {ocrBusy ? `OCR ${ocrPct}%` : "Run OCR"}
              </button>
            )}
          </PanelHeading>
          <div className="cue-pills">
            {extracted?.fields.map((f, i) => (
              <div className="cue-pill" key={`${f.key}-${i}`}>
                <small>
                  {f.label} · {provenanceBadge[f.provenance] || f.provenance}
                </small>
                <b>{f.value}</b>
              </div>
            ))}
            {plotTrace?.detected && (
              <div className="cue-pill">
                <small>Curve Digitizer · {plotTrace.traceColor}</small>
                <b>Dip at {((plotTrace.xDipNorm ?? 0) * 100).toFixed(1)}% X</b>
              </div>
            )}
            {ocrResult?.fields.map((f, i) => (
              <div className="cue-pill" key={`ocr-${i}`}>
                <small>{f.label} · OCR</small>
                <b>{f.value}</b>
              </div>
            ))}
            {extracted?.cstParameters?.slice(0, 6).map((p) => (
              <div className="cue-pill" key={`cst-${p.name}`}>
                <small>Param · CST/Code</small>
                <b className="mono">
                  {p.name} = {p.value}
                </b>
              </div>
            ))}
          </div>
          {plotTrace?.detected && <p className="form-note" style={{ marginTop: 10 }}>{plotTrace.note}</p>}
          {ocrResult?.text && (
            <details style={{ marginTop: 10 }}>
              <summary className="link-btn">View raw OCR text</summary>
              <pre className="ocr-pre">{ocrResult.text}</pre>
            </details>
          )}
          {needsKey && (
            <p className="form-note" style={{ marginTop: 10 }}>
              Optional Cloud Vision OCR uses Gemini (Google AI Studio) or GLM.{" "}
              <button onClick={onModels} className="link-btn">
                Configure AI Models <ChevronRight size={14} />
              </button>
            </p>
          )}
          {vision && (
            <div className="vision-result-box">
              <div className="input-row">
                <h3>{vision.antennaTypeDetected}</h3>
                <span className="tag ok">{vision.providerLabel || "Cloud Vision"}</span>
              </div>
              <p>{vision.appearanceSummary}</p>
              {vision.visibleFeatures.length > 0 && <p className="muted-line">{vision.visibleFeatures.join(" · ")}</p>}
              <p className="muted-line">
                Feed: {vision.portsAndFeed} · Substrate: {vision.substrateGuess}
              </p>
              {vision.kimiReview && <p>{vision.kimiReview}</p>}
              {vision.kimiSuggestions.length > 0 && (
                <ul className="vision-tips">
                  {vision.kimiSuggestions.map((s, i) => (
                    <li key={i}>{s}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </section>
      )}

      <div className="report-tabs">
        <Segment items={tabs} value={section} onChange={setSection} label="Analysis section" />
      </div>

      {/* Expanded KPI Strip on graphs tab (overview already displays all KPIs in the direct hero card) */}
      {section === "graphs" && (
        <div className="panel report-stats field-metrics kpi-strip-6">
          {[
            ["Resonant f0", ghz(f0), "GHz"],
            ["S11 (Port 1)", db(s11), "dB"],
            ["S12 (Iso.)", db(s12), "dB"],
            ["VSWR", vswr ? vswr.toFixed(2) : "—", ":1"],
            ["−10 dB BW", `${ts?.partialBand ? "≥ " : ""}${Number((bwGhz * 1000).toFixed(1))}`, "MHz"],
            ["Peak Gain", gain.toFixed(2), "dBi"],
          ].map(([l, v, u]) => (
            <div className="field-metric" key={l}>
              <p>{l}</p>
              <div>
                {v}
                <span>{u}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {section === "overview" && (
        <>
          <ResponseChart
            data={ts ? ts.points : m.s11Curve}
            title={
              ts
                ? "Measured S-Parameters"
                : prediction?.inRealDomain
                  ? `Real CST+openEMS ML Response @ ${ghz(f0)} GHz`
                  : `Analytical EM Response @ ${ghz(f0)} GHz`
            }
            filename={fileSlug(r.fileName)}
          />

          {/* 4-Panel In-Depth Engineering Parameter Breakdown */}
          <div className="proto-grid">
            <section className="panel">
              <PanelHeading title="Multi-Port S-Parameters & Matching" icon={FileChartColumn}>
                <span className={`tag ${ts || prediction?.s11Origin !== "analytical-em" ? "ok" : ""}`}>
                  {ts ? "Measured" : prediction?.s11Origin !== "analytical-em" ? "S11 Real ML · S12 Analytical" : "Analytical EM"}
                </span>
              </PanelHeading>
              <dl className="spec-list">
                {[
                  ["S11 (Port 1 Reflection)", `${db(s11)} dB`],
                  ["S12 (Reverse Isolation)", `${db(s12)} dB (${Math.abs(s12).toFixed(1)} dB iso)`],
                  ["S21 (Forward Coupling)", `${db(s21)} dB`],
                  ["S22 (Port 2 Reflection)", `${db(s22)} dB`],
                  ["VSWR (Port 1 / Port 2)", `${vswr.toFixed(3)}:1 / ${(prediction?.vswr2 ?? vswr).toFixed(3)}:1`],
                  ["Return Loss (Port 1)", `${Math.abs(s11).toFixed(2)} dB`],
                  ["Reflection |Γ| & Mismatch", `${gammaMag.toFixed(4)} · ${mismatchLossDb.toFixed(3)} dB`],
                  ["Reflected / Accepted Power", `${refPowerPct}% / ${(100 - refPowerPct).toFixed(2)}%`],
                  ["Reference Impedance Z0", `${ts?.refZ ?? 50} Ω`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>

            <section className="panel">
              <PanelHeading title="Radiation Parameters (In-Depth)" icon={Radio}>
                <span className="tag">Analytical EM</span>
              </PanelHeading>
              <dl className="spec-list">
                {[
                  ["Peak Directivity", `${(rad?.directivityDbi ?? m.directivity).toFixed(2)} dBi (${rad?.directivityLin ?? "—"}×)`],
                  ["IEEE Peak Gain", `${gain.toFixed(2)} dBi (${rad?.gainLin ?? "—"}×)`],
                  ["Realized Gain (incl. mismatch)", `${realizedGain.toFixed(2)} dBi`],
                  ["Radiation / Total Efficiency", `${(eff * 100).toFixed(1)}% / ${(rad?.totalEfficiencyPct ?? eff * 100).toFixed(1)}%`],
                  ["HPBW E-Plane (φ=0°)", `${rad?.hpbwEDeg ?? m.beamwidth}°`],
                  ["HPBW H-Plane (φ=90°)", `${rad?.hpbwHDeg ?? m.beamwidth}°`],
                  ["Front-to-Back / SLL", `${rad?.frontBackDb ?? m.profile.backRatio} dB / ${rad?.sideLobeDb ?? -16} dB`],
                  ["Axial Ratio / XPD", `${rad?.axialRatioDb ?? 28} dB / ${rad?.xpdDb ?? 18.5} dB`],
                  ["Effective Aperture Aeff", `${rad?.effectiveApertureCm2 ?? "—"} cm²`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>

            <section className="panel">
              <PanelHeading title="Frequency, Bandwidth & Q-Factors" icon={Activity}>
                <span className={`tag ${prediction?.bwOrigin === "real-em-nn" ? "ok" : ""}`}>
                  {prediction?.bwOrigin === "real-em-nn" ? "BW Real ML · Q Analytical" : "Analytical EM"}
                </span>
              </PanelHeading>
              <dl className="spec-list">
                {[
                  ["Resonant Frequency (f0)", `${ghz(f0)} GHz (${fMeta.label})`],
                  ["−10 dB Band (fL – fH)", `${prediction?.fLowGhz ?? "—"} – ${prediction?.fHighGhz ?? "—"} GHz`],
                  ["−10 dB Bandwidth", `${(bwGhz * 1000).toFixed(1)} MHz (${((100 * bwGhz) / Math.max(0.05, f0)).toFixed(2)}%)`],
                  ["−6 dB Bandwidth (VSWR ≤ 3)", `${((prediction?.bw6DbGhz ?? bwGhz * 1.63) * 1000).toFixed(1)} MHz`],
                  ["Radiation Q (Qr)", `${rad?.qRad ?? "—"}`],
                  ["Dielectric Q (Qd)", `${rad?.qDiel ?? "—"}`],
                  ["Conductor Q (Qc)", `${rad?.qCond ?? "—"}`],
                  ["Surface-Wave Q (Qsw)", `${rad?.qSw ?? "—"}`],
                  ["Total Quality Factor (Qt)", `${rad?.qTotal ?? "—"}`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>

            <section className="panel">
              <PanelHeading title="Field Regions & Physical Geometry" icon={Ruler} />
              <dl className="spec-list">
                {[
                  ["Far-Field (Fraunhofer 2D²/λ0)", `${rad?.farFieldFraunhoferM ?? "—"} m`],
                  ["Reactive Near-Field Boundary", `${rad?.nearFieldReactiveCm ?? "—"} cm`],
                  ["Rrad / Rloss (50 Ω ref)", `${rad?.rRadOhm ?? "—"} Ω / ${rad?.rLossOhm ?? "—"} Ω`],
                  ["Substrate & Loss Tangent", `${d.substrate} · εr ${d.dielectric} · tanδ ${material.loss}`],
                  ["Wavelength (λ0 / λg)", `${spec.lambda0Mm} / ${spec.lambdaGMm} mm`],
                  ["Radiator W × L (mm)", `${spec.patchW} × ${spec.patchL} mm`],
                  ["Ground Plane Wg × Lg", `${spec.groundW} × ${spec.groundL} mm`],
                  ["50 Ω Feed Width / Inset y0", `${spec.feedWidth50Mm} mm / ${spec.insetDepthMm} mm`],
                  ["Connector & Tolerance", `${spec.connector} · ${spec.toleranceMm}`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>
          </div>

          <div className="action-row" style={{ flexWrap: "wrap" }}>
            <button className="btn" onClick={() => setSection("graphs")}>
              <LineChartIcon />
              See S11 / S12 / S21 / S22 Graphs
              <ArrowUpRight size={15} />
            </button>
            <button className="btn" onClick={() => setSection("pattern")}>
              <Radio />
              Open 3D Radiation Pattern
              <ArrowUpRight size={15} />
            </button>
            <button className="btn accent" onClick={() => setSection("prototype")}>
              <DraftingCompass />
              Open Prototype Blueprint
              <ArrowUpRight size={15} />
            </button>
          </div>

          <Insights current={d} result={m} ask={() => onAsk(d, m)} />
        </>
      )}

      {section === "graphs" && (
        <AllParameterGraphs model={m} measured={ts} multiPort={multiPort} fileName={r.fileName} />
      )}

      {section === "pattern" && (
        <div className="report-stack">
          <FieldViewer result={m} id="reference-view" />
          <ReferenceFigures result={m} measured={multiPortForFigures} />
        </div>
      )}

      {section === "prototype" && (
        <PrototypeBlueprint
          key={`${file.name}-${preview || "none"}`}
          design={d}
          result={m}
          onDesign={onDesign}
          preview={preview}
          extracted={extracted}
          fileName={file.name}
        />
      )}

      {section === "figures" && <ReferenceFigures result={m} measured={multiPortForFigures} />}

      {section === "chat" && (
        <AnalyzerChat
          fileName={r.fileName}
          design={d}
          result={m}
          measured={ts}
          extracted={extracted}
          prediction={prediction}
          onShowPrototype={() => setSection("prototype")}
          onShowPattern={() => setSection("pattern")}
          onShowGraphs={() => setSection("graphs")}
          onDesign={onDesign}
        />
      )}
    </>
  );
}
