"use client";

import { useMemo, useState } from "react";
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
  GraduationCap,
  LineChart as LineChartIcon,
  Loader2,
  Radio,
  Ruler,
  ScanText,
  Sparkles,
  Wand2,
} from "lucide-react";
import {
  CartesianGrid,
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
import { buildMatlabFromTouchstone } from "@/lib/bridgeClient";
import { plotScript } from "@/lib/exports";
import { fileToDataUrl, type ExtractedInfo } from "@/lib/fileExtractor";
import { runBrowserOcr, type OcrReading, type PlotTraceReading } from "@/lib/imageReader";
import type { VisionInsight } from "@/lib/models";
import {
  predictResonantFreqFromGeometry,
  type ForwardFreqPrediction,
  type SurrogatePrediction,
} from "@/lib/modelTrainer";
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
  prediction?: SurrogatePrediction;
  forwardPred?: ForwardFreqPrediction;
  freqSource: FreqSource;
  onUpdateDesign: (
    nextDesign: Design,
    nextSource: FreqSource,
    forwardPred?: ForwardFreqPrediction,
    s11Override?: number,
  ) => void;
  report: Report;
  onDesign: (d: Design) => void;
  onTool: (t: Tool, script?: string, project?: File) => void;
  onModels: () => void;
  onTeachModel: () => void;
  notify: (msg: string, error?: boolean) => void;
}

const FREQ_SOURCE_META: Record<FreqSource, { label: string; tone: "ok" | "warn" }> = {
  "measured-sweep": { label: "Measured from sweep", tone: "ok" },
  "extracted-text": { label: "Extracted from file text", tone: "ok" },
  "ocr-text": { label: "Read via OCR", tone: "ok" },
  "ocr-plot": { label: "Digitized from S11 plot", tone: "ok" },
  "vision-ai": { label: "Read via Cloud Vision", tone: "ok" },
  "forward-nn-dims": { label: "Forward NN (from W×L)", tone: "ok" },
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

function AllParameterGraphs({ model, measured, fileName }: { model: Results; measured: TouchstoneResult | null; fileName: string }) {
  const sweep: { freq: number; s11: number; vswr: number }[] = (measured ? measured.points : model.s11Curve).map(
    (p) => ({ freq: p.freq, s11: p.s11, vswr: p.vswr }),
  );
  const gainData = model.s11Curve;
  const effData = model.s11Curve.map((p) => {
    const gamma2 = Math.pow(10, Math.min(0, p.s11) / 10);
    const radPct = Number((model.efficiency * 100).toFixed(1));
    return {
      freq: p.freq,
      rad: radPct,
      total: Number((radPct * (1 - gamma2)).toFixed(1)),
    };
  });

  return (
    <div className="report-stack">
      <ResponseChart
        data={measured ? measured.points : model.s11Curve}
        title={measured ? "Measured S11 / VSWR Response" : "Deep NN S11 / VSWR / Gain Sweep"}
        filename={fileSlug(fileName)}
      />
      <div className="all-graphs-grid">
        <section className="panel block-panel">
          <PanelHeading title="VSWR vs Frequency" icon={Activity} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sweep} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} domain={[1, "auto"]} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} formatter={(v) => Number(v).toFixed(3)} />
                <ReferenceLine y={2} stroke="#f2bd63" strokeDasharray="4 4" label={{ value: "2:1", fill: "#f2bd63", fontSize: 10 }} />
                <Line dataKey="vswr" name="VSWR" stroke="#66c9ff" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Realized Gain vs Frequency (dBi)" icon={Radio} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={gainData} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} domain={["auto", "auto"]} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(2)} dBi`} />
                <Line dataKey="gain" name="Realized Gain" stroke="#50d79b" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Efficiency vs Frequency (%)" icon={LineChartIcon} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={effData} margin={{ left: -16, right: 10, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(1)}%`} />
                <Line dataKey="rad" name="Radiation Eff." stroke="#61b1ff" strokeWidth={2} dot={false} />
                <Line dataKey="total" name="Total Eff." stroke="#ff783c" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Return Loss (dB)" icon={Activity} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={sweep.map((p) => ({ freq: p.freq, rl: Number((-p.s11).toFixed(2)) }))}
                margin={{ left: -16, right: 10, top: 8, bottom: 0 }}
              >
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="freq" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => Number(v.toFixed(2)).toString()} stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} formatter={(v) => `${Number(v).toFixed(2)} dB`} />
                <ReferenceLine y={10} stroke="#50d79b" strokeDasharray="4 4" label={{ value: "10 dB", fill: "#50d79b", fontSize: 10 }} />
                <Line dataKey="rl" name="Return Loss" stroke="#b0a2ff" strokeWidth={2} dot={false} />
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
  prediction,
  forwardPred,
  freqSource,
  onUpdateDesign,
  onAsk,
  onDesign,
  onTool,
  onModels,
  onTeachModel,
  notify,
}: Props) {
  const [loading, setLoading] = useState(false);
  const [ocrBusy, setOcrBusy] = useState(false);
  const [ocrPct, setOcrPct] = useState(0);
  const [ocrResult, setOcrResult] = useState<OcrReading | null>(null);
  const [needsKey, setNeedsKey] = useState(false);
  const [vision, setVision] = useState<VisionInsight | null>(null);
  const [error, setError] = useState("");
  const [section, setSection] = useState<Section>("overview");

  // Independent Analyzer tuning inputs (NEVER synced from Studio/Designer!)
  const [mode, setMode] = useState<"dims" | "freq">(forwardPred ? "dims" : "freq");
  const [dimW, setDimW] = useState(String(extracted?.detectedPatchW ?? 37.3));
  const [dimL, setDimL] = useState(String(extracted?.detectedPatchL ?? 28.8));
  const [freqInput, setFreqInput] = useState(String(r.detectedFreq));

  const { design: d, touchstone: ts } = r;
  const m = useMemo(() => r.model ?? simulateDesign(d), [r.model, d]);
  const spec = useMemo(() => buildPrototypeSpec(d, m), [d, m]);
  const material = materialOf(d.substrate);
  const isPdf = /\.pdf$/i.test(file.name) || file.type === "application/pdf";
  const script = /\.m$/i.test(file.name);
  const cst = /\.(cst|bas|mcs|mod)$/i.test(file.name);

  const f0 = ts?.minFreqGhz ?? r.detectedFreq;
  const s11 = ts?.minS11 ?? prediction?.s11Db ?? r.s11;
  const vswr = ts?.minVsWR ?? prediction?.vswr ?? r.vswr;
  const bwGhz = ts?.bw10DbGhz ?? prediction?.bandwidthGhz ?? r.bandwidthGhz;
  const gain = prediction?.gainDbi ?? m.gain;
  const eff = prediction?.efficiency ?? m.efficiency;
  const hpbw = prediction?.beamwidthDeg ?? m.beamwidth;
  const gammaMag = Math.pow(10, Math.min(0, s11) / 20);
  const mismatchLossDb = -10 * Math.log10(Math.max(0.01, 1 - gammaMag * gammaMag));
  const realizedGain = Number((gain - mismatchLossDb).toFixed(2));
  const refPowerPct = Number((100 * gammaMag * gammaMag).toFixed(2));
  const fMeta = FREQ_SOURCE_META[freqSource];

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
    const fp = predictResonantFreqFromGeometry({ antennaType, W, L, h, er });
    setFreqInput(String(fp.resonantFreqGhz));
    onUpdateDesign(
      { ...d, antennaType, dielectric: er, thicknessMm: h, frequencyGhz: fp.resonantFreqGhz },
      "forward-nn-dims",
      fp,
      fp.s11Db,
    );
    notify(`Forward NN predicted f0 = ${fp.resonantFreqGhz} GHz from ${W}×${L} mm (cavity ${fp.cavityFreqGhz} GHz).`);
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
      if (reading.detectedPatchW) setDimW(String(reading.detectedPatchW));
      if (reading.detectedPatchL) setDimL(String(reading.detectedPatchL));

      // Priority A: explicit resonant frequency read by OCR
      if (reading.detectedFreqGhz && reading.detectedFreqGhz >= 0.1 && reading.detectedFreqGhz <= 45) {
        nextDesign.frequencyGhz = reading.detectedFreqGhz;
        setFreqInput(String(reading.detectedFreqGhz));
        onUpdateDesign(nextDesign, "ocr-text", undefined, reading.detectedS11Db);
        notify(`OCR found f0 = ${reading.detectedFreqGhz} GHz!`);
        return;
      }
      // Priority B: OCR read X-axis frequency range + Canvas digitized the S11 dip!
      if (
        reading.axisMinGhz !== undefined &&
        reading.axisMaxGhz !== undefined &&
        plotTrace?.detected &&
        plotTrace.xDipNorm !== undefined
      ) {
        const fEst = Number(
          (reading.axisMinGhz + plotTrace.xDipNorm * (reading.axisMaxGhz - reading.axisMinGhz)).toFixed(3),
        );
        if (fEst >= 0.1 && fEst <= 45) {
          nextDesign.frequencyGhz = fEst;
          setFreqInput(String(fEst));
          onUpdateDesign(nextDesign, "ocr-plot", undefined, reading.detectedS11Db);
          notify(`Digitized S11 plot dip: f0 ≈ ${fEst} GHz (axis ${reading.axisMinGhz}–${reading.axisMaxGhz} GHz)!`);
          return;
        }
      }
      // Priority C: OCR read physical dimensions W x L -> Forward Frequency NN!
      if (reading.detectedPatchW && reading.detectedPatchL) {
        const fp = predictResonantFreqFromGeometry({
          antennaType: nextDesign.antennaType,
          W: reading.detectedPatchW,
          L: reading.detectedPatchL,
          h: nextDesign.thicknessMm,
          er: nextDesign.dielectric,
        });
        nextDesign.frequencyGhz = fp.resonantFreqGhz;
        setFreqInput(String(fp.resonantFreqGhz));
        onUpdateDesign(nextDesign, "forward-nn-dims", fp, reading.detectedS11Db);
        notify(`OCR found ${reading.detectedPatchW}×${reading.detectedPatchL} mm → Forward NN f0 = ${fp.resonantFreqGhz} GHz!`);
        return;
      }
      notify("OCR completed — check extracted text below, or enter W×L / f0 directly.");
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
      const status = await fetch("/api/models").then((res) => res.json());
      const hasAnyVision = Boolean(status.glm?.hasKey || status.openrouter?.hasKey || status.google?.hasKey);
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
      // Automatically apply real extracted numbers from Cloud Vision to this independent report!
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
        if (ep.frequencyGhz && ep.frequencyGhz >= 0.1 && ep.frequencyGhz <= 45) {
          nextDesign.frequencyGhz = ep.frequencyGhz;
          setFreqInput(String(ep.frequencyGhz));
          onUpdateDesign(nextDesign, "vision-ai", undefined, ep.s11Db);
          notify(`Cloud Vision read f0 = ${ep.frequencyGhz} GHz & updated this report!`);
        } else if (ep.patchW && ep.patchL) {
          const fp = predictResonantFreqFromGeometry({
            antennaType: nextDesign.antennaType,
            W: ep.patchW,
            L: ep.patchL,
            h: nextDesign.thicknessMm,
            er: nextDesign.dielectric,
          });
          nextDesign.frequencyGhz = fp.resonantFreqGhz;
          setFreqInput(String(fp.resonantFreqGhz));
          onUpdateDesign(nextDesign, "forward-nn-dims", fp, ep.s11Db);
          notify(`Cloud Vision read ${ep.patchW}×${ep.patchL} mm → Forward NN f0 = ${fp.resonantFreqGhz} GHz!`);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Vision review unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const plotScriptInMatlab = async () => {
    if (script && file.size > 1000000) {
      setError("Use a MATLAB script under 1 MB.");
      return;
    }
    const code = script ? await file.text() : ts ? buildMatlabFromTouchstone(ts, file.name) : plotScript(m, "matlab");
    onTool("matlab", code);
  };

  const tabs: [Section, string][] = [
    ["overview", "All Parameters"],
    ["graphs", "All Graphs"],
    ["pattern", "Radiation Pattern"],
    ["prototype", "Prototype"],
    ["figures", "CST Figures"],
    ["chat", "AI Chatbot"],
  ];

  const srcLabel = ts ? "Measured sweep" : prediction?.modelSource === "deep-mlp+finetuned" ? "Deep NN + Your Data" : "Deep MLP v2";

  return (
    <>
      <section className="panel block-panel file-summary">
        <div className="input-row">
          <h2>{r.fileName}</h2>
          <div className="action-row" style={{ gap: 6, flexWrap: "wrap" }}>
            {extracted && <span className="tag">{extracted.fileKindLabel}</span>}
            <span className={`tag ${fMeta.tone}`}>{sample ? "Sample" : fMeta.label}</span>
            <span className="tag ok">{srcLabel}</span>
          </div>
        </div>

        {/* Honest banner when file contained no readable resonant frequency */}
        {freqSource === "unverified-default" && !ts && (
          <div className="honest-alert">
            <AlertTriangle size={16} />
            <span>
              <strong>Resonant frequency was not found inside this file yet</strong> — so we are{" "}
              <b>NOT</b> copying Studio/Designer’s design. Click <b>Read Text / Plot (OCR)</b>
              {preview ? ", run Cloud Vision," : ""} or enter physical dimensions (<b>W × L mm</b>) below so the
              trained <b>Forward Frequency NN (R² = 0.9972)</b> computes the true <b>f0</b>!
            </span>
          </div>
        )}

        <p>
          {extracted?.summary || `${r.antennaType} at ${ghz(f0)} GHz · ${d.substrate}.`} Independent from Studio &amp;
          Designer — changing Studio never alters this report.
        </p>

        <div className="action-row" style={{ flexWrap: "wrap" }}>
          {preview && (
            <button className="btn accent small-btn" onClick={handleBrowserOcr} disabled={ocrBusy}>
              {ocrBusy ? <Loader2 className="spinning" /> : <ScanText />}
              {ocrBusy ? `Reading OCR ${ocrPct}%…` : "Read Text / Plot (OCR)"}
            </button>
          )}
          {(preview || isPdf) && (
            <button className="btn small-btn" onClick={runCloudVision} disabled={loading}>
              {loading ? <Loader2 className="spinning" /> : <Wand2 />}
              {isPdf ? "Read PDF (Gemini)" : "Cloud Vision OCR"}
            </button>
          )}
          <button className="btn small-btn" onClick={() => setSection("prototype")}>
            <DraftingCompass />
            Prototype
          </button>
          <button className="btn small-btn" onClick={() => setSection("chat")}>
            <Bot />
            Chatbot
          </button>
          <button className="btn small-btn" onClick={onTeachModel}>
            <GraduationCap />
            Teach Model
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
                JSON.stringify({ application: "Ram Antenna", freqSource, report: r, extracted, plotTrace, prediction, forwardPred, prototype: spec, vision }, null, 2),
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

      {/* Independent File Parameters & Forward Resonant Frequency NN Calculator */}
      {!ts && (
        <section className="panel block-panel">
          <PanelHeading title="Independent File Inputs & Forward Resonant f0 Predictor" icon={Ruler}>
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
                onChange={(e) => {
                  const er = Number(e.target.value) || 2.2;
                  onUpdateDesign({ ...d, dielectric: er }, freqSource);
                }}
              />
            </label>
            <label>
              <span>h (mm)</span>
              <input
                type="number"
                step="any"
                value={d.thicknessMm}
                onChange={(e) => {
                  const h = Number(e.target.value) || 1.5;
                  onUpdateDesign({ ...d, thicknessMm: h }, freqSource);
                }}
              />
            </label>
            <label>
              <span>Feed</span>
              <select
                value={d.feedType}
                onChange={(e) => onUpdateDesign({ ...d, feedType: e.target.value }, freqSource)}
              >
                {FEEDS.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Polarization</span>
              <select
                value={d.polarization}
                onChange={(e) => onUpdateDesign({ ...d, polarization: e.target.value }, freqSource)}
              >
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
                  NN f0 = {forwardPred.resonantFreqGhz} GHz (cavity {forwardPred.cavityFreqGhz} GHz · εeff={forwardPred.eEff})
                </span>
              )}
            </div>
          ) : (
            <div className="forward-calc-row">
              <label>
                <span>Resonant Frequency f0 (GHz)</span>
                <input
                  type="number"
                  step="any"
                  min={0.1}
                  max={45}
                  value={freqInput}
                  onChange={(e) => setFreqInput(e.target.value)}
                />
              </label>
              <button type="button" className="btn accent" onClick={() => applyManualFreq(Number(freqInput))}>
                Apply f0 &amp; Predict
              </button>
            </div>
          )}
        </section>
      )}

      {/* Extracted local cues + plot digitizer + OCR + Cloud Vision */}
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

      {(section === "overview" || section === "graphs") && (
        <div className="panel report-stats field-metrics kpi-strip-6">
          {[
            ["Resonant f0", ghz(f0), "GHz"],
            ["Min S11", db(s11), "dB"],
            ["VSWR", vswr ? vswr.toFixed(2) : "—", ":1"],
            ["−10 dB BW", `${ts?.partialBand ? "≥ " : ""}${Number((bwGhz * 1000).toFixed(1))}`, "MHz"],
            ["Peak Gain", gain.toFixed(2), "dBi"],
            ["Efficiency", (eff * 100).toFixed(1), "%"],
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
            title={ts ? "Measured S-Parameters" : `Deep NN Response @ ${ghz(f0)} GHz`}
            filename={fileSlug(r.fileName)}
          />

          <div className="proto-grid">
            <section className="panel">
              <PanelHeading title="RF & Matching Parameters" icon={FileChartColumn} />
              <dl className="spec-list">
                {[
                  ["Resonant Frequency (f0)", `${ghz(f0)} GHz (${fMeta.label})`],
                  ["Minimum S11", `${db(s11)} dB (${refPowerPct}% reflected)`],
                  ["Return Loss", `${Math.abs(s11).toFixed(2)} dB`],
                  ["VSWR", `${vswr.toFixed(3)}:1`],
                  ["Mismatch Loss", `${mismatchLossDb.toFixed(2)} dB`],
                  ["Reflection |Γ|", `${gammaMag.toFixed(3)}`],
                  ["−10 dB Bandwidth", `${(bwGhz * 1000).toFixed(1)} MHz (${((100 * bwGhz) / Math.max(0.05, f0)).toFixed(2)}%)`],
                  ["Reference Z0", `${ts?.refZ ?? 50} Ω`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>

            <section className="panel">
              <PanelHeading title="Radiation & Geometry" icon={Radio} />
              <dl className="spec-list">
                {[
                  ["Antenna Topology", r.antennaType],
                  ["Substrate", `${d.substrate} · εr ${d.dielectric} · tanδ ${material.loss}`],
                  ["Directivity", `${m.directivity.toFixed(2)} dBi`],
                  ["Peak / Realized Gain", `${gain.toFixed(2)} / ${realizedGain.toFixed(2)} dBi`],
                  ["Radiation Efficiency", `${(eff * 100).toFixed(1)}%`],
                  ["HPBW / F/B Ratio", `${hpbw.toFixed(1)}° / ${m.profile.backRatio} dB`],
                  ["Wavelength (λ0 / λg)", `${spec.lambda0Mm} / ${spec.lambdaGMm} mm`],
                  ["Patch W × L · Wf(50Ω)", `${spec.patchW} × ${spec.patchL} · ${spec.feedWidth50Mm} mm`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className="mono">{v}</dd>
                  </div>
                ))}
              </dl>
            </section>
          </div>

          <div className="action-row">
            <button className="btn" onClick={() => setSection("graphs")}>
              <LineChartIcon />
              See All Graphs (6+)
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

      {section === "graphs" && <AllParameterGraphs model={m} measured={ts} fileName={r.fileName} />}

      {section === "pattern" && (
        <div className="report-stack">
          <FieldViewer result={m} id="reference-view" />
          <ReferenceFigures result={m} measured={ts} />
        </div>
      )}

      {section === "prototype" && <PrototypeBlueprint design={d} result={m} onDesign={onDesign} />}

      {section === "figures" && <ReferenceFigures result={m} measured={ts} />}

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
          onDesign={onDesign}
          onTeachModel={onTeachModel}
        />
      )}
    </>
  );
}
