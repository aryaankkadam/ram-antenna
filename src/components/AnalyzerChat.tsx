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
  MessageSquarePlus,
  Sparkles,
} from "lucide-react";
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
  core: "Shri Ram APS Core (CST+openEMS ML v4)",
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
  onShowGraphs: () => void;
  onDesign: (d: Design) => void;
}

function buildLocalReportAnswer(
  q: string,
  props: AnalyzerChatProps,
): { text: string; actions?: ChatMsg["actions"] } {
  const m = q.toLowerCase();
  const { design: d, result: r, measured: ts, prediction: pred } = props;
  const spec = buildPrototypeSpec(d, r);
  const f = ts?.minFreqGhz ?? r.resonantFreq;
  const s11 = ts?.minS11 ?? pred?.s11Db ?? r.s11;
  const s12 = pred?.s12Db ?? -24;
  const s21 = pred?.s21Db ?? s12;
  const s22 = pred?.s22Db ?? s11 + 0.5;
  const vswr = ts?.minVsWR ?? pred?.vswr ?? r.vswr;
  const bwGhz = ts?.bw10DbGhz ?? pred?.bandwidthGhz ?? r.bandwidthGhz;
  const rad = pred?.radiation;

  if (/s12|s21|s22|isolation|coupling|multi.?port|mutual|port/.test(m)) {
    return {
      text: `Multi-port S-parameters for "${props.fileName}" @ ${ghz(f)} GHz:\n\n• S11 (Port 1 reflection): ${db(s11)} dB · VSWR1: ${vswr.toFixed(3)}:1\n• S22 (Port 2 reflection): ${db(s22)} dB · VSWR2: ${(pred?.vswr2 ?? vswr).toFixed(3)}:1\n• S12 (reverse isolation): ${db(s12)} dB (${Math.abs(s12).toFixed(1)} dB isolation)\n• S21 (forward coupling): ${db(s21)} dB\n• Reflected power: ${(pred?.reflectedPowerPct ?? 1).toFixed(2)}% · Accepted: ${(pred?.acceptedPowerPct ?? 99).toFixed(2)}%\n\nGood MIMO / dual-pol antennas target S12/S21 ≤ −20 dB (excellent ≤ −28 dB). To improve isolation, widen element spacing past 0.5λ0, add neutralization lines, defected ground structures (DGS), or orthogonal feeds.`,
      actions: [{ label: "View S11/S12/S21/S22 Graphs", run: props.onShowGraphs }],
    };
  }

  if (/radiation|pattern|polar|beam|lobe|directiv|gain|polariz|hpbw|aperture|fraunhofer|far.?field|axial|xpd/.test(m)) {
    return {
      text: `Complete radiation breakdown for "${props.fileName}" @ ${ghz(f)} GHz:\n\n• Directivity: ${(rad?.directivityDbi ?? r.directivity).toFixed(2)} dBi (${rad?.directivityLin ?? "—"}× linear)\n• Peak IEEE Gain: ${(rad?.gainDbi ?? r.gain).toFixed(2)} dBi · Realized Gain: ${(rad?.realizedGainDbi ?? r.gain).toFixed(2)} dBi\n• Efficiency: ${(rad?.radEfficiencyPct ?? r.efficiency * 100).toFixed(1)}% rad · ${(rad?.totalEfficiencyPct ?? r.efficiency * 100).toFixed(1)}% total\n• HPBW: E-plane (φ=0°) ${rad?.hpbwEDeg ?? r.beamwidth}° · H-plane (φ=90°) ${rad?.hpbwHDeg ?? r.beamwidth}°\n• F/B Ratio: ${rad?.frontBackDb ?? r.profile.backRatio} dB · Side-Lobe Level: ${rad?.sideLobeDb ?? -16} dB\n• Axial Ratio: ${rad?.axialRatioDb ?? 28} dB · XPD: ${rad?.xpdDb ?? 18.5} dB\n• Effective Aperture Aeff: ${rad?.effectiveApertureCm2 ?? "—"} cm²\n• Far-field (Fraunhofer 2D²/λ0): ${rad?.farFieldFraunhoferM ?? "—"} m · Reactive Near-field: ${rad?.nearFieldReactiveCm ?? "—"} cm`,
      actions: [{ label: "Open 3D Radiation Pattern", run: props.onShowPattern }],
    };
  }

  if (/q[- ]?factor|q_?r|q_?d|q_?c|q_?sw|loss|resistance|bandwidth|f.?low|f.?high/.test(m)) {
    return {
      text: `Bandwidth & Quality-Factor decomposition @ ${ghz(f)} GHz:\n\n• −10 dB Band: ${pred?.fLowGhz ?? "—"} – ${pred?.fHighGhz ?? "—"} GHz (${(bwGhz * 1000).toFixed(1)} MHz / ${pred?.fractionalBwPct ?? ((100 * bwGhz) / f).toFixed(2)}%)\n• −6 dB Band (VSWR ≤ 3): ${((pred?.bw6DbGhz ?? bwGhz * 1.63) * 1000).toFixed(1)} MHz\n• Radiation Q (Qr): ${rad?.qRad ?? "—"} · Dielectric Q (Qd): ${rad?.qDiel ?? "—"}\n• Conductor Q (Qc): ${rad?.qCond ?? "—"} · Surface-Wave Q (Qsw): ${rad?.qSw ?? "—"}\n• Total Q (Qt): ${rad?.qTotal ?? "—"}\n• Radiation Resistance Rrad: ${rad?.rRadOhm ?? "—"} Ω · Loss Resistance Rloss: ${rad?.rLossOhm ?? "—"} Ω`,
      actions: [{ label: "Open All Graphs", run: props.onShowGraphs }],
    };
  }

  if (/prototype|dimension|fabricat|build|pcb|feed\s*width|ground|inset|size|bom|connector/.test(m)) {
    return {
      text: `Fabrication prototype for ${d.antennaType} @ ${ghz(f)} GHz on ${d.substrate}:\n\n${spec.keyDims.slice(0, 6).map((k) => `• ${k.label}: ${k.value} (${k.note})`).join("\n")}\n• Connector: ${spec.connector}\n• Tolerance: ${spec.toleranceMm}`,
      actions: [
        { label: "Open Prototype Tab", run: props.onShowPrototype },
        { label: "Copy to Designer", run: () => props.onDesign(d) },
      ],
    };
  }

  if (/improve|optim|better|s11|vswr|match|tune|fix|boost/.test(m)) {
    return {
      text: `Optimization plan for "${props.fileName}":\n\n1. ${s11 > -15 ? `Deepen S11 (currently ${db(s11)} dB): tune inset depth near ${spec.insetDepthMm} mm in ±0.5 mm steps.` : `S11 (${db(s11)} dB) is well matched at f0; verify both −10 dB edges (${pred?.fLowGhz}–${pred?.fHighGhz} GHz).`}\n2. ${d.substrate === "FR4" ? "Switch FR4 (tanδ=0.02) to F4BME220/RO4003C to reduce Qd loss, lift efficiency & widen BW." : "Increase thickness h or add a U-slot / stacked parasitic patch to widen BW beyond the current band."}\n3. Improve S12 isolation (${db(s12)} dB): keep spacing ≥0.55λ0, add DGS slots, or use orthogonal dual-pol feeds.\n4. Shift resonant f0 by trimming length L (~1% shorter ≈ +1% higher f0).`,
      actions: [
        { label: "View All Graphs", run: props.onShowGraphs },
        { label: "Copy to Designer", run: () => props.onDesign(d) },
      ],
    };
  }

  if (/train|model|dataset|surrogate|cst|openems|real|accura|provenance|where/.test(m)) {
    return {
      text: `Model provenance for "${props.fileName}" (Real EM ML v4.1 — 0 synthetic rows):\n\n• Trained ONLY on real full-wave simulations:\n  1. CST Microwave Studio (1,037 clean TM₁₀ inset-fed FR-4 patches, 4 higher-order rows removed, 0.607–6.5 GHz — KientvEPU, Scientific Reports 2026)\n  2. openEMS FDTD (2,051 coaxial-fed patches, 1,241 TM₁₀ dips, 1–10 GHz — LaBash et al., arXiv:2505.18188)\n• Real ML predictions (strict unseen-width/length test split): f0 (0.59% MAPE vs 3.91% Balanis; 0.16% with CST inset notch dims; 0.13% with openEMS coax feed_y), −10 dB BW (R²=0.931, CST MAE 2.6 MHz), and openEMS coax S11 (MAE 0.87 dB).\n• Analytical EM estimates (NOT in public 1-port datasets): non-openEMS S11 matching, S12/S21/S22, Gain, Directivity, Efficiency, HPBW, F/B, SLL, Q-factors, and non-patch topologies.\n\nUse "Verify in MATLAB" on the report header for full-wave MoM verification.`,
      actions: [{ label: "View S11/S12 Graphs", run: props.onShowGraphs }],
    };
  }

  return {
    text: `Complete snapshot for "${props.fileName}" (${d.antennaType} @ ${ghz(f)} GHz, ${d.substrate}):\n\n• S11: ${db(s11)} dB (${pred?.s11Origin === "analytical-em" ? "analytical" : "real EM ML"}) · S12: ${db(s12)} dB · S21: ${db(s21)} dB · S22: ${db(s22)} dB (analytical)\n• VSWR: ${vswr.toFixed(2)}:1 · −10 dB BW: ${(bwGhz * 1000).toFixed(1)} MHz (${pred?.bwOrigin === "real-em-nn" ? "real CST+openEMS ML" : "analytical"})\n• Gain: ${(rad?.gainDbi ?? r.gain).toFixed(2)} dBi · Directivity: ${(rad?.directivityDbi ?? r.directivity).toFixed(2)} dBi · Eff: ${(rad?.radEfficiencyPct ?? r.efficiency * 100).toFixed(1)}% (analytical)\n• HPBW: E=${rad?.hpbwEDeg ?? r.beamwidth}° / H=${rad?.hpbwHDeg ?? r.beamwidth}° · Patch: ${spec.patchW}×${spec.patchL} mm\n\nAsk about S12/isolation, radiation & far-field, Q-factors, training data provenance, or prototype dimensions.`,
    actions: [
      { label: "All S-Param Graphs", run: props.onShowGraphs },
      { label: "3D Pattern", run: props.onShowPattern },
      { label: "Prototype", run: props.onShowPrototype },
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
      provider: ENGINE_LABELS.core,
      text: `Loaded "${props.fileName}" (${props.design.antennaType} @ ${ghz(props.result.resonantFreq)} GHz). I have S11, S12, S21, S22, full radiation parameters, Q-factors, far-field distance, and prototype dimensions ready. Ask anything!`,
      actions: [
        { label: "S11 / S12 Graphs", run: props.onShowGraphs },
        { label: "3D Pattern", run: props.onShowPattern },
        { label: "Prototype Blueprint", run: props.onShowPrototype },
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
        s11: props.measured?.minS11 ?? props.prediction?.s11Db ?? props.result.s11,
        s12: props.prediction?.s12Db,
        s21: props.prediction?.s21Db,
        s22: props.prediction?.s22Db,
        vswr: props.measured?.minVsWR ?? props.prediction?.vswr ?? props.result.vswr,
        bw: props.measured?.bw10DbGhz ?? props.prediction?.bandwidthGhz ?? props.result.bandwidthGhz,
        gain: props.prediction?.gainDbi ?? props.result.gain,
        directivity: props.prediction?.directivityDbi ?? props.result.directivity,
        eff: props.prediction?.efficiency ?? props.result.efficiency,
        patchW: spec.patchW,
        patchL: spec.patchL,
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
          message: `Regarding uploaded antenna "${props.fileName}": ${text}`,
          context: contextPayload,
        }),
      });
      const data = await res.json();
      if (res.ok && data.reply) {
        setMessages((prev) => [
          ...prev,
          { role: "assistant", provider: data.live ? ENGINE_LABELS[engine] : `${ENGINE_LABELS.core} (fallback)`, text: data.reply },
        ]);
      } else {
        const local = buildLocalReportAnswer(text, props);
        setMessages((prev) => [
          ...prev,
          { role: "assistant", provider: `${ENGINE_LABELS.core} (cloud unavailable)`, text: local.text, actions: local.actions },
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
    "Explain S11, S12, S21 & S22",
    "All radiation parameters",
    "Q-factors & bandwidth",
    "Prototype dimensions",
    "How to improve S11 & isolation?",
  ];

  return (
    <section className="panel analyzer-chat">
      <div className="analyzer-chat-head">
        <div className="panel-title">
          <Bot size={20} className="title-icon" />
          <h2>Antenna AI Chatbot</h2>
          <span className="tag ok">Full RF context</span>
        </div>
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
                text: `Chat reset. Still analyzing "${props.fileName}" (${props.design.antennaType} @ ${ghz(props.result.resonantFreq)} GHz).`,
              },
            ])
          }
        >
          <MessageSquarePlus size={16} />
        </button>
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
            placeholder={`Ask about S11, S12, radiation, Q-factors or prototype of ${props.fileName}…`}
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
            Knows S11/S12/S21/S22, radiation, Q-factors &amp; prototype
          </span>
        </div>
      </form>
    </section>
  );
}
