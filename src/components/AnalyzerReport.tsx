"use client";

import { useMemo, useState } from "react";
import {
  Activity,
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
import type { VisionInsight } from "@/lib/models";
import type { SurrogatePrediction } from "@/lib/modelTrainer";
import { buildPrototypeSpec, generateCstMacro } from "@/lib/prototype";
import { db, downloadText, fileSlug, ghz, materialOf, type Design, type Results } from "@/lib/studio";
import type { TouchstoneResult } from "@/lib/touchstone";
import { AnalyzerChat } from "./AnalyzerChat";
import { FieldViewer } from "./FieldViewer";
import { NetworkPlots, ReferenceFigures } from "./NetworkPlots";
import { PrototypeBlueprint } from "./PrototypeBlueprint";
import { ResponseChart } from "./ResponseChart";
import { Insights } from "./Simulation";
import { PanelHeading, Segment } from "./ui";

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
  prediction?: SurrogatePrediction;
  report: Report;
  onDesign: (d: Design) => void;
  onTool: (t: Tool, script?: string, project?: File) => void;
  onModels: () => void;
  onTeachModel: () => void;
}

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
        title={measured ? "Measured S11 / VSWR Response" : "S11 / VSWR / Gain Sweep"}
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
  prediction,
  onAsk,
  onDesign,
  onTool,
  onModels,
  onTeachModel,
}: Props) {
  const [loading, setLoading] = useState(false);
  const [needsKey, setNeedsKey] = useState(false);
  const [vision, setVision] = useState<VisionInsight | null>(null);
  const [error, setError] = useState("");
  const [section, setSection] = useState<Section>("overview");
  const { design: d, touchstone: ts } = r;

  // Always have a full companion analytical model so EVERY file upload (including Touchstone/PDF/CST/images)
  // can display all graphs, radiation pattern, complete parameter matrix, prototype & chatbot.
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
  const gain = extracted?.detectedGainDbi ?? prediction?.gainDbi ?? m.gain;
  const eff = extracted?.detectedEfficiencyPct
    ? extracted.detectedEfficiencyPct / 100
    : prediction?.efficiency ?? m.efficiency;
  const hpbw = extracted?.detectedBeamwidthDeg ?? prediction?.beamwidthDeg ?? m.beamwidth;
  const gammaMag = Math.pow(10, Math.min(0, s11) / 20);
  const mismatchLossDb = -10 * Math.log10(Math.max(0.01, 1 - gammaMag * gammaMag));
  const realizedGain = Number((gain - mismatchLossDb).toFixed(2));
  const refPowerPct = Number((100 * gammaMag * gammaMag).toFixed(2));

  const plotScriptInMatlab = async () => {
    if (script && file.size > 1000000) {
      setError("Use a MATLAB script under 1 MB.");
      return;
    }
    const code = script ? await file.text() : ts ? buildMatlabFromTouchstone(ts, file.name) : plotScript(m, "matlab");
    onTool("matlab", code);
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
        if (file.size > 4_000_000) throw Error("PDF is over 4 MB for cloud vision. Use a smaller datasheet or excerpt.");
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
    } catch (e) {
      setError(e instanceof Error ? e.message : "Vision review unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const tabs: [Section, string][] = [
    ["overview", "All Parameters"],
    ["graphs", "All Graphs"],
    ["pattern", "Radiation Pattern"],
    ["prototype", "Prototype"],
    ["figures", "CST Figures"],
    ["chat", "AI Chatbot"],
  ];

  const valid = f0 >= 0.1 && f0 <= 40;
  const srcLabel = ts ? "Measured sweep" : prediction ? "Trained ML + TLM" : "Model preview";

  return (
    <>
      <section className="panel block-panel file-summary">
        <div className="input-row">
          <h2>{r.fileName}</h2>
          <div className="action-row" style={{ gap: 6 }}>
            {extracted && <span className="tag">{extracted.fileKindLabel}</span>}
            <span className={`tag ${ts ? "ok" : "warn"}`}>{sample ? "Sample" : srcLabel}</span>
            {prediction && (
              <span className="tag ok" title="Confidence based on nearest samples in the trained model">
                ML {Math.round(prediction.confidence * 100)}%
              </span>
            )}
          </div>
        </div>
        <p>
          {extracted?.summary || `${r.antennaType} at ${ghz(d.frequencyGhz)} GHz · ${d.substrate}.`}{" "}
          {ts
            ? `${ts.points.length.toLocaleString()} sweep samples (${ts.refZ} Ω) — S11/VSWR/Smith are measured; radiation & prototype are model-estimated.`
            : "Showing trained-model RF parameters, all graphs, radiation pattern & fabrication prototype. Measured S11 always requires a sweep (.csv/.s1p) or solver run."}
        </p>

        <div className="action-row">
          <button className="btn accent small-btn" onClick={() => setSection("prototype")}>
            <DraftingCompass />
            View Prototype
          </button>
          <button className="btn small-btn" onClick={() => setSection("chat")}>
            <Bot />
            Open Chatbot
          </button>
          <button className="btn small-btn" onClick={onTeachModel}>
            <GraduationCap />
            Teach Model
          </button>
          <button className="btn small-btn" onClick={() => onDesign(d)}>
            Open in Designer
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
              {script ? "Load in MATLAB" : "Plot in MATLAB"}
            </button>
          )}
          <button
            className="btn small-btn"
            onClick={() =>
              downloadText(
                `${fileSlug(file.name)}-report.json`,
                JSON.stringify({ application: "Ram Antenna", report: r, extracted, prediction, prototype: spec, vision }, null, 2),
                "application/json",
              )
            }
          >
            <Download />
            JSON
          </button>
        </div>

        {!valid && (
          <p className="form-note">
            The detected frequency is outside Studio’s 0.1–40 GHz design range. Designer will retain the current frequency.
          </p>
        )}
        {extracted?.warnings && extracted.warnings.length > 0 && (
          <div className="extract-warnings">
            {extracted.warnings.map((w, i) => (
              <p key={i} className="form-note">
                • {w}
              </p>
            ))}
          </div>
        )}
        {error && <p className="error-message">{error}</p>}
      </section>

      {/* Extracted local cues (PDF text, Image pixel analysis, CST parameters) */}
      {extracted && (extracted.fields.length > 0 || (extracted.cstParameters && extracted.cstParameters.length > 0)) && (
        <section className="panel block-panel">
          <PanelHeading title="Extracted from Uploaded File" icon={Sparkles}>
            {(preview || isPdf) && (
              <button className="link-btn" onClick={runCloudVision} disabled={loading}>
                {loading ? <Loader2 className="spinning" size={15} /> : <Wand2 size={15} />}
                {isPdf ? "Read PDF with Gemini AI" : "Run Cloud Vision OCR"}
              </button>
            )}
          </PanelHeading>
          <div className="cue-pills">
            {extracted.fields.map((f, i) => (
              <div className="cue-pill" key={`${f.key}-${i}`}>
                <small>
                  {f.label} · {provenanceBadge[f.provenance] || f.provenance}
                </small>
                <b>{f.value}</b>
              </div>
            ))}
            {extracted.cstParameters?.slice(0, 8).map((p) => (
              <div className="cue-pill" key={`cst-${p.name}`}>
                <small>Param · CST/Code</small>
                <b className="mono">
                  {p.name} = {p.value}
                </b>
              </div>
            ))}
          </div>
          {extracted.imageFeatures && extracted.imageFeatures.notes.length > 0 && (
            <p className="form-note" style={{ marginTop: 10 }}>
              {extracted.imageFeatures.notes.join(" · ")}
            </p>
          )}
          {needsKey && (
            <p className="form-note" style={{ marginTop: 10 }}>
              Deep multimodal OCR uses Gemini (Google AI Studio) or GLM.{" "}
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

      {/* Fallback Cloud Vision card if file is image/PDF with no local fields */}
      {(preview || isPdf) && !extracted?.fields.length && (
        <section className="panel vision-card">
          <PanelHeading title={isPdf ? "PDF AI Reader" : "Image Vision Review"} icon={Sparkles}>
            <button className="link-btn" onClick={runCloudVision} disabled={loading}>
              {loading ? <Loader2 className="spinning" size={16} /> : <Wand2 size={15} />}
              {isPdf ? "Read PDF with Gemini" : "Run Vision OCR"}
            </button>
          </PanelHeading>
          <div className="help-copy">
            {!vision && !needsKey && (
              <p>Run optional Gemini or GLM vision to read chart axes, tables, and geometry labels directly.</p>
            )}
            {needsKey && (
              <p>
                Connect Gemini (free AI Studio key) or GLM in{" "}
                <button onClick={onModels} className="link-btn">
                  AI Models <ChevronRight size={15} />
                </button>
              </p>
            )}
          </div>
        </section>
      )}

      {/* Main navigation tabs inside AnalyzerReport */}
      <div className="report-tabs">
        <Segment items={tabs} value={section} onChange={setSection} label="Analysis section" />
      </div>

      {/* Key KPI strip visible on Overview & Graphs */}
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
            title={ts ? "Measured S-Parameters" : "S11 / VSWR / Gain Response"}
            filename={fileSlug(r.fileName)}
          />

          {/* Full Complete RF Parameters Matrix (always visible!) */}
          <div className="proto-grid">
            <section className="panel">
              <PanelHeading title="RF & Matching Parameters" icon={FileChartColumn} />
              <dl className="spec-list">
                {[
                  ["Resonant Frequency", `${ghz(f0)} GHz`],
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
