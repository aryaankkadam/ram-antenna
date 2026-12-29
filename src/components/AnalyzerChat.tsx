"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  Bot,
  BrainCircuit,
  ChevronDown,
  CircleCheck,
  DraftingCompass,
  GraduationCap,
  MessageSquarePlus,
  Sparkles,
} from "lucide-react";
import type { AiAction } from "@/lib/aiCore";
import type { ExtractedInfo } from "@/lib/fileExtractor";
import type { SurrogatePrediction } from "@/lib/modelTrainer";
import { buildPrototypeSpec } from "@/lib/prototype";
import { db, ghz, type Design, type Results } from "@/lib/studio";
import type { TouchstoneResult } from "@/lib/touchstone";
import type { Engine } from "./AiDock";
import { DropMenu } from "./ui";

interface ChatMsg {
  role: "user" | "assistant";
  text: string;
  provider?: string;
  actions?: { label: string; run: () => void }[];
}

const ENGINE_LABELS: Record<Engine, string> = {
  core: "Ram Antenna Core (Trained)",
  gemini: "Gemini · AI Studio",
  club: "GLM + Kimi",
  glm: "GLM-5.3-Flash",
  kimi: "Kimi K3",
  astra: "GPT-6.3 Astra",
};

export interface AnalyzerChatProps {
  fileName: string;
  design: Design;
  result: Results;
  measured: TouchstoneResult | null;
  extracted?: ExtractedInfo;
  prediction?: SurrogatePrediction;
  onShowPrototype: () => void;
  onShowPattern: () => void;
  onDesign: (d: Design) => void;
  onTeachModel: () => void;
}

function buildLocalReportAnswer(
  q: string,
  props: AnalyzerChatProps,
): { text: string; actions?: ChatMsg["actions"] } {
  const m = q.toLowerCase();
  const { design: d, result: r, measured: ts, extracted: ex, prediction: pred } = props;
  const spec = buildPrototypeSpec(d, r);
  const f = ts?.minFreqGhz ?? r.resonantFreq;
  const s11 = ts?.minS11 ?? r.s11;
  const vswr = ts?.minVsWR ?? r.vswr;
  const bwGhz = ts?.bw10DbGhz ?? r.bandwidthGhz;
  const gain = pred?.gainDbi ?? r.gain;
  const eff = (pred?.efficiency ?? r.efficiency) * 100;
  const hpbw = pred?.beamwidthDeg ?? r.beamwidth;
  const refPct = (100 * Math.pow(10, s11 / 10)).toFixed(2);

  if (/all\s+param|summar|overview|spec|explain\s+this|what.*file/.test(m)) {
    const extNote = ex?.fields?.length
      ? `\n\nExtracted from ${ex.fileKindLabel}: ${ex.fields.slice(0, 6).map((x) => `${x.label}=${x.value}`).join(", ")}.`
      : "";
    return {
      text: `Complete parameter summary for "${props.fileName}" (${ts ? "Measured sweep" : "Trained Model + TLM"}):\n\n• Topology: ${d.antennaType} · Substrate: ${d.substrate} (εr=${d.dielectric}, h=${d.thicknessMm} mm)\n• Frequency: ${ghz(f)} GHz · λ0=${spec.lambda0Mm} mm · λg=${spec.lambdaGMm} mm\n• Min S11: ${db(s11)} dB (${refPct}% reflected) · VSWR: ${vswr.toFixed(2)}:1\n• −10 dB BW: ${(bwGhz * 1000).toFixed(1)} MHz (${((100 * bwGhz) / Math.max(0.05, f)).toFixed(1)}%)\n• Peak Gain: ${gain.toFixed(2)} dBi · Directivity: ${r.directivity.toFixed(2)} dBi · Efficiency: ${eff.toFixed(1)}%\n• HPBW (3-dB): ${hpbw.toFixed(1)}° · Patch W×L: ${spec.patchW} × ${spec.patchL} mm\n• 50 Ω Feed Width: ${spec.feedWidth50Mm} mm · Ground: ${spec.groundW} × ${spec.groundL} mm${extNote}`,
      actions: [
        { label: "View Prototype Blueprint", run: props.onShowPrototype },
        { label: "View Radiation Pattern", run: props.onShowPattern },
      ],
    };
  }

  if (/prototype|dimension|fabricat|build|pcb|feed\s*width|ground|inset|size|bom|connector/.test(m)) {
    return {
      text: `Fabrication prototype for ${d.antennaType} @ ${ghz(f)} GHz on ${d.substrate}:\n\n${spec.keyDims.slice(0, 6).map((k) => `• ${k.label}: ${k.value} (${k.note})`).join("\n")}\n• Connector: ${spec.connector}\n• Tolerance: ${spec.toleranceMm}\n\nOpen the Prototype tab for the scaled Top PCB + Side Stackup SVG blueprints and one-click CST macro (.bas) export.`,
      actions: [
        { label: "Open Prototype Tab", run: props.onShowPrototype },
        { label: "Open in Designer", run: () => props.onDesign(d) },
      ],
    };
  }

  if (/radiation|pattern|polar|beam|lobe|directiv|gain|polariz|hpbw/.test(m)) {
    return {
      text: `Radiation pattern for ${d.antennaType} @ ${ghz(f)} GHz:\n\n• Directivity: ${r.directivity.toFixed(2)} dBi\n• Peak Gain (ML-refined): ${gain.toFixed(2)} dBi\n• Realized Gain (incl. mismatch): ${(pred?.realizedGainDbi ?? gain - 0.1).toFixed(2)} dBi\n• Radiation Efficiency: ${eff.toFixed(1)}%\n• Half-Power Beamwidth (HPBW): ${hpbw.toFixed(1)}°\n• Front-to-Back ratio: ${r.profile.backRatio} dB · Polarization: ${d.polarization}\n\nRemember: S11 sweeps alone don't measure farfield gain — verify with a chamber or CST farfield monitor.`,
      actions: [{ label: "Open 3D Radiation Pattern", run: props.onShowPattern }],
    };
  }

  if (/improve|optim|bandwidth|better|s11|vswr|match|tune|fix|boost/.test(m)) {
    const tips = [
      s11 > -15
        ? `1. Deepen S11 (currently ${db(s11)} dB): adjust inset depth near ${spec.insetDepthMm} mm in ±0.5 mm steps or add a λ/4 transformer.`
        : `1. S11 (${db(s11)} dB) is already well-matched at center. Check both −10 dB band edges before moving the feed.`,
      d.substrate === "FR4"
        ? "2. Upgrade FR4 (εr=4.4, tanδ=0.02) to F4BME220 or Rogers RO4003C — cuts dielectric loss and typically raises efficiency +15% and widens BW."
        : `2. Your substrate (${d.substrate}) is low-loss. To widen BW past ${(bwGhz * 1000).toFixed(0)} MHz, increase thickness h or add a U-slot / stacked parasitic patch.`,
      `3. Retune resonance: f0 ∝ 1/(L·√εeff). Trimming L by 0.3 mm shifts ${ghz(f)} GHz upward by ~${(f * 0.3 / Math.max(1, spec.patchL)).toFixed(3)} GHz.`,
    ];
    return {
      text: `Optimization plan for "${props.fileName}":\n\n${tips.join("\n\n")}\n\nAfter re-simulating in CST/HFSS, upload the new .s1p/.csv and click Teach Model so Ram Antenna learns from your improved result.`,
      actions: [
        { label: "Open in Designer", run: () => props.onDesign(d) },
        { label: "Teach Model", run: props.onTeachModel },
      ],
    };
  }

  if (/train|model|accuracy|dataset|learn|teach|retrain/.test(m)) {
    return {
      text: `This report uses the trained Ram Antenna Surrogate (Residual Ridge + RBF kernel, ${pred?.totalSamplesUsed ?? 132} samples, ${pred?.userSamplesUsed ?? 0} custom user sample(s)).\n\nPrediction confidence for this design: ${Math.round((pred?.confidence ?? 0.85) * 100)}%.\nNearest training designs:\n${(pred?.nearestSamples || []).map((n) => `• ${n.label} (dist ${n.distance})`).join("\n")}\n\nClick "Teach Model" below to add this antenna's real parameters into your training dataset and retrain live in the browser!`,
      actions: [{ label: "Add to Training Set", run: props.onTeachModel }],
    };
  }

  if (/cst|macro|matlab|python|script|export/.test(m)) {
    return {
      text: `Ready-to-run exports are available in the Prototype tab:\n• CST Studio VBA Macro (.bas) with parametric W=${spec.patchW}, L=${spec.patchL}, Wg=${spec.groundW}, Lg=${spec.groundL}, Wf=${spec.feedWidth50Mm} mm\n• MATLAB script (.m) plotting S11, VSWR and polar farfield cuts\n• Python / Anaconda script (.py) with NumPy & Matplotlib\n• Scaled PCB Top View & Stackup PNG blueprints`,
      actions: [{ label: "Open Prototype & Exports", run: props.onShowPrototype }],
    };
  }

  return {
    text: `I have "${props.fileName}" loaded (${d.antennaType} @ ${ghz(f)} GHz, S11 ${db(s11)} dB, Gain ${gain.toFixed(2)} dBi, BW ${(bwGhz * 1000).toFixed(1)} MHz, Patch ${spec.patchW}×${spec.patchL} mm).\n\nTry asking:\n• "Summarize all parameters"\n• "Give me prototype dimensions and feed width"\n• "How do I improve S11 and bandwidth?"\n• "Explain the radiation pattern"\n• "How confident is the trained model?"\n• "Export CST macro"`,
    actions: [
      { label: "View Prototype", run: props.onShowPrototype },
      { label: "Open in Designer", run: () => props.onDesign(d) },
    ],
  };
}

export function AnalyzerChat(props: AnalyzerChatProps) {
  const [engine, setEngine] = useState<Engine>("core");
  const [query, setQuery] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [messages, setMessages] = useState<ChatMsg[]>(() => [
    {
      role: "assistant",
      provider: "Ram Antenna Core (Trained)",
      text: `Loaded "${props.fileName}" (${props.extracted?.fileKindLabel || (props.measured ? "Measured sweep" : "Reference file")}). I have all extracted/predicted parameters, graphs, radiation cuts, and the ${props.design.antennaType} prototype dimensions ready. Ask me anything about this antenna!`,
      actions: [
        { label: "Prototype Blueprint", run: props.onShowPrototype },
        { label: "3D Pattern", run: props.onShowPattern },
      ],
    },
  ]);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight;
  }, [messages, waiting]);

  const send = async (raw: string) => {
    const text = raw.trim();
    if (!text || waiting) return;
    setQuery("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    setWaiting(true);

    try {
      if (engine === "core") {
        const local = buildLocalReportAnswer(text, props);
        setMessages((prev) => [
          ...prev,
          { role: "assistant", provider: ENGINE_LABELS.core, text: local.text, actions: local.actions },
        ]);
        return;
      }

      const spec = buildPrototypeSpec(props.design, props.result);
      const contextPayload = {
        fileName: props.fileName,
        type: props.design.antennaType,
        freq: props.measured?.minFreqGhz ?? props.result.resonantFreq,
        substrate: props.design.substrate,
        er: props.design.dielectric,
        h: props.design.thicknessMm,
        gain: props.prediction?.gainDbi ?? props.result.gain,
        s11: props.measured?.minS11 ?? props.result.s11,
        vswr: props.measured?.minVsWR ?? props.result.vswr,
        bw: props.measured?.bw10DbGhz ?? props.result.bandwidthGhz,
        eff: props.prediction?.efficiency ?? props.result.efficiency,
        patchW: spec.patchW,
        patchL: spec.patchL,
        feedWidth50Mm: spec.feedWidth50Mm,
      };
      const url =
        engine === "gemini"
          ? "/api/models/gemini"
          : engine === "astra"
            ? "/api/models/astra"
            : "/api/models/chat";
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: engine,
          message: `Regarding uploaded antenna file "${props.fileName}": ${text}`,
          context: contextPayload,
        }),
      });
      const data = await res.json();
      if (res.ok && data.reply) {
        const provider = data.live ? ENGINE_LABELS[engine] : `${ENGINE_LABELS.core} (fallback)`;
        setMessages((prev) => [...prev, { role: "assistant", provider, text: data.reply }]);
      } else {
        const local = buildLocalReportAnswer(text, props);
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            provider: `${ENGINE_LABELS.core} (cloud unavailable)`,
            text: local.text,
            actions: local.actions,
          },
        ]);
      }
    } catch {
      const local = buildLocalReportAnswer(text, props);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", provider: `${ENGINE_LABELS.core} (fallback)`, text: local.text, actions: local.actions },
      ]);
    } finally {
      setWaiting(false);
    }
  };

  const quickPrompts = [
    "Summarize all parameters",
    "Prototype dimensions & feed width",
    "How to improve S11 and bandwidth?",
    "Explain the radiation pattern",
    "Model confidence & training",
    "Export CST macro",
  ];

  // Keep unused type reference safe
  const _noop: AiAction | null = null;
  void _noop;

  return (
    <section className="panel analyzer-chat">
      <div className="analyzer-chat-head">
        <div className="panel-title">
          <Bot size={20} className="title-icon" />
          <h2>Antenna AI Chatbot</h2>
          <span className="tag ok">Context loaded</span>
        </div>
        <div className="action-row">
          <button
            type="button"
            className="btn small-btn"
            onClick={props.onTeachModel}
            title="Add this antenna's parameters to the training dataset"
          >
            <GraduationCap size={15} />
            Teach Model
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Reset conversation"
            aria-label="Reset chat"
            onClick={() =>
              setMessages([
                {
                  role: "assistant",
                  provider: ENGINE_LABELS.core,
                  text: `Chat cleared. Still inspecting "${props.fileName}" (${props.design.antennaType} @ ${ghz(props.result.resonantFreq)} GHz).`,
                },
              ])
            }
          >
            <MessageSquarePlus size={16} />
          </button>
        </div>
      </div>

      <div className="analyzer-chat-chips">
        {quickPrompts.map((p) => (
          <button type="button" key={p} className="chip-btn" disabled={waiting} onClick={() => send(p)}>
            {p}
          </button>
        ))}
      </div>

      <div className="analyzer-chat-list" ref={listRef} aria-live="polite">
        {messages.map((m, i) => (
          <div className={`message ${m.role}`} key={i}>
            {m.provider && (
              <small>
                <Sparkles size={13} />
                {m.provider}
              </small>
            )}
            <p>{m.text}</p>
            {m.actions && m.actions.length > 0 && (
              <div className="msg-actions">
                {m.actions.map((a) => (
                  <button type="button" className="prompt" key={a.label} onClick={a.run}>
                    {a.label}
                    <ArrowUpRight size={14} />
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
        {waiting && <p className="waiting">Analyzing with {ENGINE_LABELS[engine]}…</p>}
      </div>

      <form
        className="analyzer-chat-form"
        onSubmit={(e) => {
          e.preventDefault();
          void send(query);
        }}
      >
        <div className="chat-box">
          <input
            aria-label="Ask about this antenna"
            placeholder={`Ask about ${props.fileName} (parameters, pattern, prototype, tuning)…`}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={3000}
          />
          <button type="submit" className="btn accent" disabled={!query.trim() || waiting} aria-label="Send">
            <ArrowUp size={17} />
          </button>
        </div>
        <div className="drawer-bottom">
          <DropMenu
            label="Chatbot model"
            kind="model-switch"
            align="left"
            trigger={
              <>
                <BrainCircuit size={14} />
                {ENGINE_LABELS[engine]}
                <ChevronDown size={13} />
              </>
            }
          >
            {(Object.keys(ENGINE_LABELS) as Engine[]).map((id) => (
              <button type="button" key={id} onClick={() => setEngine(id)}>
                {ENGINE_LABELS[id]}
                {engine === id && <CircleCheck className="trailing" />}
              </button>
            ))}
          </DropMenu>
          <span className="muted-label">
            <DraftingCompass size={12} style={{ display: "inline", verticalAlign: "-2px", marginRight: 4 }} />
            Knows extracted values, graphs & prototype
          </span>
        </div>
      </form>
    </section>
  );
}
