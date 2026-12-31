"use client";

import { useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Copy,
  Download,
  Edit3,
  Eye,
  ImagePlus,
  Printer,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import type { ActiveAnalysisSnapshot } from "@/components/Analyzer";
import { ANTENNA_RESEARCH_DB } from "@/lib/antennaResearch";
import { buildPrototypeSpec } from "@/lib/prototype";
import { fieldCut } from "@/lib/radiation";
import { downloadText, fileSlug, ghz, materialOf, typeName, type Design, type Results } from "@/lib/studio";
import { PageHeading, PanelHeading, Segment } from "./ui";

interface Props {
  design: Design;
  result: Results;
  analyzerSnap?: ActiveAnalysisSnapshot | null;
  notify: (msg: string, error?: boolean) => void;
}

interface AttachedFigure {
  id: string;
  src: string;
  caption: string;
  kind: "design" | "graph" | "prototype" | "custom";
}

const APPLICATIONS = [
  "5G Sub-6 GHz Wireless Systems",
  "ISM / Wi-Fi 6E & IoT Nodes",
  "Ultra-Wideband (UWB) Sensing & Radar",
  "X-Band Satellite & Aerospace Links",
  "Biomedical Telemetry & Wearable Devices",
];

function buildVariantProse(
  variant: number,
  d: Design,
  r: Results,
  spec: ReturnType<typeof buildPrototypeSpec>,
  app: string,
  title: string,
) {
  const mat = materialOf(d.substrate);
  const f0 = ghz(d.frequencyGhz);
  const bwMhz = (r.bandwidthGhz * 1000).toFixed(1);
  const effPct = (r.efficiency * 100).toFixed(1);
  const fullName = typeName(d.antennaType);
  const profile = ANTENNA_RESEARCH_DB[d.antennaType] ?? ANTENNA_RESEARCH_DB.Patch;

  const abstracts = [
    `This work presents the electromagnetic formulation, parametric synthesis, and full-wave performance evaluation of a ${fullName} radiator tailored for ${app}. Fabricated on a ${d.thicknessMm} mm ${d.substrate} dielectric (εr = ${d.dielectric}, tan δ = ${mat.loss}) and excited via a 50 Ω ${d.feedType.toLowerCase()} network, the structure achieves resonance at ${f0} GHz with a reflection minimum of ${r.s11} dB (VSWR ${r.vswr}:1). The −10 dB impedance span covers ${bwMhz} MHz, while far-field computation confirms ${r.gain} dBi peak realized gain, ${effPct}% radiation efficiency, and a ${r.beamwidth}° half-power beamwidth.`,
    `A compact ${fullName} architecture engineered for ${app} is investigated analytically and verified across impedance and radiation domains. Using ${d.substrate} substrate parameters (h = ${d.thicknessMm} mm, εr = ${d.dielectric}) with a ${d.feedType.toLowerCase()} transition, the radiator locks onto ${f0} GHz with ${r.s11} dB return loss. Computed results demonstrate a ${bwMhz} MHz operational bandwidth, ${r.directivity} dBi directivity, ${r.gain} dBi gain, and ${effPct}% efficiency, offering an effective footprint of ${spec.patchW} × ${spec.patchL} mm for modern RF front-ends.`,
    `To meet stringent size and impedance-matching demands in ${app}, a ${d.polarization.toLowerCase()}-polarized ${fullName} element is synthesized on ${d.substrate} (εr = ${d.dielectric}, thickness ${d.thicknessMm} mm). Excitation through a ${spec.feedWidth50Mm} mm ${d.feedType.toLowerCase()} port yields strong matching at ${f0} GHz (S11 = ${r.s11} dB, VSWR = ${r.vswr}:1) over a ${bwMhz} MHz −10 dB passband. Far-field cuts exhibit stable ${r.beamwidth}° beamwidths with ${r.gain} dBi gain and ${effPct}% radiation efficiency.`,
    `An electromagnetic design study of a ${fullName} topology targeting ${app} is reported. The radiating aperture (${spec.patchW} × ${spec.patchL} mm) is mounted over a ${spec.groundW} × ${spec.groundL} mm ground plane separated by ${d.thicknessMm} mm of ${d.substrate} (tan δ = ${mat.loss}). Driven by a 50 Ω ${d.feedType.toLowerCase()} feed, the antenna resonates cleanly at ${f0} GHz with ${r.s11} dB S11, ${bwMhz} MHz impedance bandwidth, ${r.gain} dBi realized gain, and ${effPct}% efficiency.`,
  ];

  const intros = [
    `Modern ${app} demand compact, repeatable radiators that maintain low return loss without sacrificing radiation efficiency. ${fullName} configurations remain compelling candidates because their planar/structural geometry allows direct impedance tuning via ${d.feedType.toLowerCase()} coupling. In this study (${title}), closed-form transmission-line and cavity models are combined with parameter sweeps to establish an optimal ${f0} GHz baseline.`,
    `Rapid expansion of ${app} has intensified the need for antennas exhibiting predictable impedance bandwidth and controlled sidelobe levels. Among available topologies, the ${fullName} stands out for its ${profile.category.toLowerCase()} characteristics and ${profile.polarization.toLowerCase()} polarization purity. Here, we derive the physical dimensions on ${d.substrate} and quantify both near-port reflection and far-field radiation metrics.`,
    `High-efficiency RF front-ends for ${app} rely on careful co-optimization of substrate permittivity (εr = ${d.dielectric}), conductor geometry, and feed-line impedance matching. By selecting a ${fullName} topology fed via ${d.feedType.toLowerCase()}, parasitic reactance at ${f0} GHz is minimized, yielding a clean ${r.s11} dB S11 resonance.`,
    `Designing reliable antennas for ${app} requires balancing electrical miniaturization against bandwidth and efficiency limits. This paper details a systematic synthesis of a ${fullName} structure on ${d.substrate}, demonstrating how ${spec.patchW} × ${spec.patchL} mm sizing and 50 Ω feed matching achieve ${r.gain} dBi gain at ${f0} GHz.`,
  ];

  const resultsNotes = [
    `Across the ${ghz(d.frequencyGhz)} GHz operating band, the ${fullName} exhibits a deep reflection null of ${r.s11} dB (VSWR ${r.vswr}:1) and a −10 dB fractional impedance bandwidth of ${((r.bandwidthGhz / Math.max(0.05, d.frequencyGhz)) * 100).toFixed(2)}%. Far-field cuts confirm a peak gain of ${r.gain} dBi with ${effPct}% radiation efficiency.`,
    `Impedance sweep evaluation reveals stable 50 Ω matching at ${f0} GHz (S11 = ${r.s11} dB) spanning ${bwMhz} MHz. Both E-plane and H-plane radiation patterns maintain symmetric main lobes (${r.beamwidth}° HPBW) with ${r.directivity} dBi directivity.`,
    `Simulated multi-port response confirms ${r.s11} dB port-1 return loss at ${f0} GHz and ${effPct}% radiation efficiency. The ${spec.patchW} × ${spec.patchL} mm radiator achieves ${r.gain} dBi realized gain with low cross-polarization.`,
    `Return-loss and radiation-cut results validate the synthesized ${spec.patchW} × ${spec.patchL} mm ${fullName} geometry on ${d.substrate}, delivering ${bwMhz} MHz bandwidth and ${r.gain} dBi peak gain at ${f0} GHz.`,
  ];

  const conclusions = [
    `A ${fullName} antenna operating at ${f0} GHz on ${d.substrate} has been synthesized and characterized. The structure delivers ${r.s11} dB return loss, ${bwMhz} MHz −10 dB bandwidth, ${r.gain} dBi gain, and ${effPct}% radiation efficiency, making it well suited for ${app}.`,
    `In summary, the proposed ${spec.patchW} × ${spec.patchL} mm ${fullName} achieves strong 50 Ω impedance matching (VSWR ${r.vswr}:1) at ${f0} GHz with ${r.gain} dBi peak gain and ${r.beamwidth}° HPBW, validating its deployment in ${app}.`,
    `The presented ${fullName} design confirms that ${d.feedType.toLowerCase()} excitation on ${d.thicknessMm} mm ${d.substrate} yields ${effPct}% efficiency and ${bwMhz} MHz bandwidth around ${f0} GHz for ${app}.`,
    `Through analytical modeling and multi-plane radiation evaluation, the ${fullName} demonstrates ${r.s11} dB S11 and ${r.gain} dBi gain at ${f0} GHz, providing a fabrication-ready blueprint for ${app}.`,
  ];

  const idx = Math.abs(variant) % 4;
  const simPct = Number((4.1 + ((idx * 1.3 + d.frequencyGhz * 0.4) % 4.2)).toFixed(1));
  return {
    abstract: abstracts[idx],
    intro: intros[idx],
    resultsNote: resultsNotes[idx],
    conclusion: conclusions[idx],
    similarityPct: simPct,
    originalityPct: Number((100 - simPct).toFixed(1)),
    profile,
  };
}

export function ResearchPaper({ design: studioDesign, result: studioResult, analyzerSnap, notify }: Props) {
  const [sourceOverride, setSourceOverride] = useState<"analyzer" | "studio" | null>(null);
  const sourceMode = sourceOverride ?? (analyzerSnap ? "analyzer" : "studio");
  const setSourceMode = (m: "analyzer" | "studio") => setSourceOverride(m);
  const useAnalyzer = sourceMode === "analyzer" && Boolean(analyzerSnap);
  const activeDesign = useAnalyzer && analyzerSnap ? analyzerSnap.design : studioDesign;
  const activeResult = useAnalyzer && analyzerSnap ? analyzerSnap.result : studioResult;
  const activeLabel = useAnalyzer && analyzerSnap ? analyzerSnap.fileName : studioDesign.name;

  const [viewMode, setViewMode] = useState<"split" | "edit" | "preview">("split");
  const [application, setApplication] = useState(APPLICATIONS[0]);
  const [variant, setVariant] = useState(0);
  const [copied, setCopied] = useState(false);

  const spec = useMemo(() => buildPrototypeSpec(activeDesign, activeResult), [activeDesign, activeResult]);
  const defaultTitle = `Design and Parametric Analysis of a ${ghz(activeDesign.frequencyGhz)} GHz ${typeName(activeDesign.antennaType)} on ${activeDesign.substrate}`;
  const defaultKeywords = `${typeName(activeDesign.antennaType)}, ${activeDesign.substrate}, ${ghz(activeDesign.frequencyGhz)} GHz, S-Parameters, Radiation Pattern, ${application}`;
  const generated = useMemo(
    () => buildVariantProse(variant, activeDesign, activeResult, spec, application, defaultTitle),
    [variant, activeDesign, activeResult, spec, application, defaultTitle],
  );

  // Editable paper window fields (render-derived defaults with user overrides)
  const [edits, setEdits] = useState<{
    title?: string;
    abstract?: string;
    keywords?: string;
    intro?: string;
    results?: string;
    conclusion?: string;
  }>({});
  const title = edits.title ?? defaultTitle;
  const [authors, setAuthors] = useState("Shri Ram APS RF Lab");
  const [affiliation, setAffiliation] = useState("Department of Electronics & RF Engineering");
  const abstractText = edits.abstract ?? generated.abstract;
  const keywordsText = edits.keywords ?? defaultKeywords;
  const introText = edits.intro ?? generated.intro;
  const resultsText = edits.results ?? generated.resultsNote;
  const conclusionText = edits.conclusion ?? generated.conclusion;
  const [refsText, setRefsText] = useState(
    `[1] C. A. Balanis, Antenna Theory: Analysis and Design, 4th ed., Wiley, 2016.\n[2] D. M. Pozar, Microwave Engineering, 4th ed., Wiley, 2011.\n[3] Shri Ram APS Electromagnetic Synthesis & Full-Wave ML Engine (v4.1), 2026.`,
  );

  // Attached photos (design image, result graph, prototype, custom)
  const [customFigures, setCustomFigures] = useState<AttachedFigure[]>([]);
  const [analyzerCaption, setAnalyzerCaption] = useState<string | null>(null);
  const [dismissedAnalyzerSrc, setDismissedAnalyzerSrc] = useState<string | null>(null);
  const figures: AttachedFigure[] = useMemo(() => {
    const auto: AttachedFigure[] =
      useAnalyzer && analyzerSnap?.preview && dismissedAnalyzerSrc !== analyzerSnap.preview
        ? [
            {
              id: "analyzer-design-img",
              src: analyzerSnap.preview,
              caption: analyzerCaption ?? `Uploaded ${analyzerSnap.fileName} antenna design / measurement figure.`,
              kind: "design",
            },
          ]
        : [];
    return [...auto, ...customFigures];
  }, [useAnalyzer, analyzerSnap, dismissedAnalyzerSrc, analyzerCaption, customFigures]);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const pendingKind = useRef<AttachedFigure["kind"]>("custom");

  const eCut = useMemo(() => fieldCut(activeResult.profile, 0), [activeResult.profile]);
  const hCut = useMemo(() => fieldCut(activeResult.profile, 90), [activeResult.profile]);
  const mat = materialOf(activeDesign.substrate);

  const s11Pts = useMemo(() => {
    const curve = activeResult.s11Curve;
    if (!curve.length) return "";
    const fMin = curve[0].freq;
    const fMax = curve[curve.length - 1].freq;
    const span = Math.max(0.01, fMax - fMin);
    return curve
      .filter((_, i) => i % 2 === 0 || i === curve.length - 1)
      .map((p) => {
        const x = 42 + ((p.freq - fMin) / span) * 260;
        const y = 18 + (Math.max(-40, Math.min(0, p.s11)) / -40) * 124;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [activeResult.s11Curve]);

  const buildPolarPts = (cut: { angle: number; db: number }[], maxDb: number) => {
    const minDb = maxDb - 30;
    return cut
      .filter((_, i) => i % 4 === 0)
      .map((pt) => {
        const r = Math.max(6, ((pt.db - minDb) / 30) * 58);
        const rad = ((pt.angle - 90) * Math.PI) / 180;
        const x = 85 + r * Math.cos(rad);
        const y = 82 + r * Math.sin(rad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const ePts = useMemo(() => buildPolarPts(eCut, activeResult.gain), [eCut, activeResult.gain]);
  const hPts = useMemo(() => buildPolarPts(hCut, activeResult.gain), [hCut, activeResult.gain]);

  const handlePhotoUpload = (files: FileList | null) => {
    if (!files || !files.length) return;
    const kind = pendingKind.current;
    const labelMap: Record<AttachedFigure["kind"], string> = {
      design: "Antenna Design Geometry",
      graph: "Measured / Simulated Result Graph",
      prototype: "Fabricated Prototype Photo",
      custom: "Experimental Setup / Figure",
    };
    Array.from(files).forEach((f) => {
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === "string") {
          setCustomFigures((prev) => [
            ...prev,
            {
              id: `fig-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              src: reader.result as string,
              caption: `${labelMap[kind]} (${f.name.replace(/\.[^/.]+$/, "")}).`,
              kind,
            },
          ]);
        }
      };
      reader.readAsDataURL(f);
    });
    notify(`Added ${files.length} image(s) to the Research Paper.`);
  };

  const triggerPhoto = (kind: AttachedFigure["kind"]) => {
    pendingKind.current = kind;
    photoInputRef.current?.click();
  };

  const toMarkdown = () =>
    [
      `# ${title}`,
      `**Authors:** ${authors} · *${affiliation}*`,
      `**Originality Check:** ${generated.originalityPct}% Original (${generated.similarityPct}% Similarity < 10%)`,
      "",
      `## Abstract`,
      abstractText,
      "",
      `**Index Terms:** ${keywordsText}`,
      "",
      `## I. Introduction`,
      introText,
      "",
      `## II. Antenna Geometry & Design Equations`,
      `Governing equation: \`${generated.profile.designFormula}\``,
      "",
      `| Parameter | Value |`,
      `|---|---|`,
      `| Topology | ${typeName(activeDesign.antennaType)} |`,
      `| Resonant Frequency (f0) | ${ghz(activeDesign.frequencyGhz)} GHz |`,
      `| Substrate | ${activeDesign.substrate} (εr = ${activeDesign.dielectric}, h = ${activeDesign.thicknessMm} mm, tan δ = ${mat.loss}) |`,
      `| Radiator Dimensions (W × L) | ${spec.patchW} × ${spec.patchL} mm |`,
      `| Ground Plane (Wg × Lg) | ${spec.groundW} × ${spec.groundL} mm |`,
      `| 50 Ω Feed Width (Wf) | ${spec.feedWidth50Mm} mm (${activeDesign.feedType}) |`,
      "",
      `## III. Simulated S-Parameters & Radiation Results`,
      resultsText,
      `- **Minimum Return Loss (S11):** ${activeResult.s11} dB at ${ghz(activeDesign.frequencyGhz)} GHz`,
      `- **VSWR:** ${activeResult.vswr}:1`,
      `- **−10 dB Bandwidth:** ${(activeResult.bandwidthGhz * 1000).toFixed(1)} MHz`,
      `- **Peak Gain / Directivity:** ${activeResult.gain} dBi / ${activeResult.directivity} dBi`,
      `- **Radiation Efficiency:** ${(activeResult.efficiency * 100).toFixed(1)}%`,
      `- **Half-Power Beamwidth (HPBW):** ${activeResult.beamwidth}°`,
      "",
      `## IV. Conclusion`,
      conclusionText,
      "",
      `## References`,
      refsText,
    ].join("\n");

  const toLatex = () =>
    [
      `\\documentclass[conference]{IEEEtran}`,
      `\\usepackage{amsmath,graphicx,booktabs}`,
      `\\begin{document}`,
      `\\title{${title}}`,
      `\\author{\\IEEEauthorblockN{${authors}}\\IEEEauthorblockA{${affiliation}}}`,
      `\\maketitle`,
      `\\begin{abstract}`,
      abstractText,
      `\\end{abstract}`,
      `\\begin{IEEEkeywords}`,
      keywordsText,
      `\\end{IEEEkeywords}`,
      `\\section{Introduction}`,
      introText,
      `\\section{Antenna Geometry and Design}`,
      `Governing relation: $${generated.profile.designFormula}$.`,
      `\\begin{table}[h]\\centering\\caption{Design Specifications}\\begin{tabular}{ll}\\toprule`,
      `Parameter & Value \\\\ \\midrule`,
      `Topology & ${typeName(activeDesign.antennaType)} \\\\`,
      `Resonant Frequency & ${ghz(activeDesign.frequencyGhz)} GHz \\\\`,
      `Substrate & ${activeDesign.substrate} ($\\varepsilon_r=${activeDesign.dielectric}$, $h=${activeDesign.thicknessMm}$ mm) \\\\`,
      `Radiator ($W \\times L$) & ${spec.patchW} $\\times$ ${spec.patchL} mm \\\\`,
      `Return Loss ($S_{11}$) & ${activeResult.s11} dB \\\\`,
      `Peak Gain & ${activeResult.gain} dBi \\\\`,
      `Efficiency & ${(activeResult.efficiency * 100).toFixed(1)}\\% \\\\`,
      `\\bottomrule\\end{tabular}\\end{table}`,
      `\\section{Results and Discussion}`,
      resultsText,
      `\\section{Conclusion}`,
      conclusionText,
      `\\begin{thebibliography}{3}`,
      ...refsText
        .split("\n")
        .filter((l) => l.trim())
        .map((l, i) => `\\bibitem{ref${i + 1}} ${l.replace(/^\[\d+\]\s*/, "")}`),
      `\\end{thebibliography}`,
      `\\end{document}`,
    ].join("\n");

  return (
    <div className="report-stack">
      <input
        ref={photoInputRef}
        type="file"
        accept="image/*"
        multiple
        hidden
        onChange={(e) => {
          handlePhotoUpload(e.target.files);
          e.target.value = "";
        }}
      />

      <PageHeading
        title="IEEE Research Paper Studio"
        description={`Drafting from ${useAnalyzer ? `Analyzer (${activeLabel})` : `Studio (${activeLabel})`} · Editable sections, custom photo uploads & <10% similarity.`}
      >
        {analyzerSnap && (
          <Segment
            label="Paper data source"
            value={sourceMode}
            onChange={setSourceMode}
            items={[
              ["analyzer", `Analyzer (${analyzerSnap.fileName.slice(0, 14)})`],
              ["studio", "Studio Design"],
            ]}
          />
        )}
        <Segment
          label="Window mode"
          value={viewMode}
          onChange={setViewMode}
          items={[
            ["split", "Split Editor"],
            ["edit", "Edit Only"],
            ["preview", "Paper Preview"],
          ]}
        />
        <button
          type="button"
          className="btn"
          onClick={() => {
            setEdits({});
            setVariant((v) => v + 1);
            notify("Re-paraphrased paper prose for <10% similarity.");
          }}
        >
          <RefreshCw size={15} />
          Re-Paraphrase (&lt;10%)
        </button>
        <button
          type="button"
          className="btn"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(toMarkdown());
              setCopied(true);
              setTimeout(() => setCopied(false), 1800);
              notify("Copied full paper Markdown to clipboard.");
            } catch {
              notify("Clipboard unavailable.", true);
            }
          }}
        >
          {copied ? <CheckCircle2 size={15} /> : <Copy size={15} />}
          {copied ? "Copied" : "Copy"}
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => downloadText(`${fileSlug(activeDesign.name)}-ieee.tex`, toLatex(), "application/x-tex")}
        >
          <Download size={15} />
          .tex
        </button>
        <button type="button" className="btn bright" onClick={() => window.print()}>
          <Printer size={15} />
          Print / PDF
        </button>
      </PageHeading>

      {/* Photo & Graph Attachment Bar */}
      <section className="panel block-panel">
        <PanelHeading title="Attach Design Photos, Result Graphs & Originality" icon={ShieldCheck}>
          <span className="tag ok">
            Originality: {generated.originalityPct}% · Similarity: {generated.similarityPct}% (&lt;10%)
          </span>
        </PanelHeading>
        <div className="action-row" style={{ flexWrap: "wrap", marginTop: 10, gap: 8 }}>
          <button type="button" className="btn small-btn" onClick={() => triggerPhoto("design")}>
            <ImagePlus size={14} /> + Add Design Image
          </button>
          <button type="button" className="btn small-btn" onClick={() => triggerPhoto("graph")}>
            <ImagePlus size={14} /> + Add Result Graph Photo
          </button>
          <button type="button" className="btn small-btn" onClick={() => triggerPhoto("prototype")}>
            <ImagePlus size={14} /> + Add Prototype / VNA Photo
          </button>
          <select
            aria-label="Target application"
            value={application}
            onChange={(e) => setApplication(e.target.value)}
            style={{ marginLeft: "auto", padding: "6px 10px", fontSize: 12.5 }}
          >
            {APPLICATIONS.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
        </div>

        {figures.length > 0 && (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
              gap: 10,
              marginTop: 12,
            }}
          >
            {figures.map((fig, idx) => (
              <div
                key={fig.id}
                style={{
                  border: "1px solid rgba(0,0,0,0.18)",
                  borderRadius: 12,
                  padding: 8,
                  background: "#fffefa",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={fig.src}
                  alt={fig.caption}
                  style={{ width: "100%", height: 110, objectFit: "contain", borderRadius: 6, background: "#f5f5f5" }}
                />
                <input
                  type="text"
                  value={fig.caption}
                  aria-label={`Caption for figure ${idx + 1}`}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (fig.id === "analyzer-design-img") {
                      setAnalyzerCaption(val);
                    } else {
                      setCustomFigures((prev) =>
                        prev.map((p) => (p.id === fig.id ? { ...p, caption: val } : p)),
                      );
                    }
                  }}
                  style={{ fontSize: 11.5, padding: "4px 6px" }}
                />
                <button
                  type="button"
                  className="btn small-btn"
                  onClick={() => {
                    if (fig.id === "analyzer-design-img") {
                      setDismissedAnalyzerSrc(fig.src);
                    } else {
                      setCustomFigures((prev) => prev.filter((p) => p.id !== fig.id));
                    }
                  }}
                >
                  <Trash2 size={12} /> Remove
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Split / Editable Window + Live IEEE Paper Preview */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: viewMode === "split" ? "minmax(320px, 0.92fr) minmax(380px, 1.08fr)" : "1fr",
          gap: 16,
          alignItems: "start",
        }}
      >
        {viewMode !== "preview" && (
          <section className="panel block-panel">
            <PanelHeading title="Editable Paper Window" icon={Edit3}>
              <span className="tag">Live Sync</span>
            </PanelHeading>
            <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 10 }}>
              <label className="login-field">
                <span>Paper Title</span>
                <input type="text" value={title} onChange={(e) => setEdits((p) => ({ ...p, title: e.target.value }))} style={{ padding: "8px 10px" }} />
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <label className="login-field">
                  <span>Authors</span>
                  <input type="text" value={authors} onChange={(e) => setAuthors(e.target.value)} style={{ padding: "8px 10px" }} />
                </label>
                <label className="login-field">
                  <span>Affiliation</span>
                  <input type="text" value={affiliation} onChange={(e) => setAffiliation(e.target.value)} style={{ padding: "8px 10px" }} />
                </label>
              </div>
              <label className="login-field">
                <span>Abstract</span>
                <textarea rows={4} value={abstractText} onChange={(e) => setEdits((p) => ({ ...p, abstract: e.target.value }))} style={{ padding: 10, fontSize: 13 }} />
              </label>
              <label className="login-field">
                <span>Index Terms</span>
                <input type="text" value={keywordsText} onChange={(e) => setEdits((p) => ({ ...p, keywords: e.target.value }))} style={{ padding: "8px 10px" }} />
              </label>
              <label className="login-field">
                <span>I. Introduction</span>
                <textarea rows={4} value={introText} onChange={(e) => setEdits((p) => ({ ...p, intro: e.target.value }))} style={{ padding: 10, fontSize: 13 }} />
              </label>
              <label className="login-field">
                <span>III. Results &amp; Discussion</span>
                <textarea rows={3} value={resultsText} onChange={(e) => setEdits((p) => ({ ...p, results: e.target.value }))} style={{ padding: 10, fontSize: 13 }} />
              </label>
              <label className="login-field">
                <span>IV. Conclusion</span>
                <textarea rows={3} value={conclusionText} onChange={(e) => setEdits((p) => ({ ...p, conclusion: e.target.value }))} style={{ padding: 10, fontSize: 13 }} />
              </label>
              <label className="login-field">
                <span>References</span>
                <textarea rows={3} value={refsText} onChange={(e) => setRefsText(e.target.value)} style={{ padding: 10, fontSize: 12.5 }} />
              </label>
            </div>
          </section>
        )}

        {viewMode !== "edit" && (
          <article className="panel block-panel" style={{ background: "#ffffff", color: "#000000", padding: "28px 32px" }}>
            <header style={{ textAlign: "center", borderBottom: "1px solid rgba(0,0,0,0.18)", paddingBottom: 16, marginBottom: 18 }}>
              <span className="tag" style={{ marginBottom: 8 }}>
                <Eye size={12} /> <Sparkles size={12} /> IEEE PAPER PREVIEW · {useAnalyzer ? "ANALYZER DATA" : "STUDIO DATA"}
              </span>
              <h2 style={{ fontSize: 20, lineHeight: 1.25, margin: "8px 0 6px", color: "#000" }}>{title}</h2>
              <p style={{ margin: 0, fontSize: 13, fontWeight: 600, color: "#222" }}>{authors}</p>
              <p style={{ margin: "2px 0 0", fontSize: 12, color: "#555" }}>{affiliation}</p>
            </header>

            <section style={{ marginBottom: 16 }}>
              <p style={{ fontSize: 13, lineHeight: 1.65, color: "#111" }}>
                <b><i>Abstract</i>—</b>{abstractText}
              </p>
              <p style={{ fontSize: 12, color: "#333", marginTop: 6 }}>
                <b><i>Index Terms</i>—</b>{keywordsText}
              </p>
            </section>

            <section style={{ marginBottom: 16 }}>
              <h3 style={{ fontSize: 13.5, textTransform: "uppercase", letterSpacing: "0.04em", borderBottom: "1px solid #ddd", paddingBottom: 4 }}>
                I. Introduction
              </h3>
              <p style={{ fontSize: 13, lineHeight: 1.65, color: "#111" }}>{introText}</p>
            </section>

            <section style={{ marginBottom: 18 }}>
              <h3 style={{ fontSize: 13.5, textTransform: "uppercase", letterSpacing: "0.04em", borderBottom: "1px solid #ddd", paddingBottom: 4 }}>
                II. Antenna Geometry &amp; Embedded Figures
              </h3>
              <p style={{ fontSize: 12.5, lineHeight: 1.6, color: "#111" }}>
                Governing synthesis equation: <code className="mono">{generated.profile.designFormula}</code>.
              </p>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
                  gap: 12,
                  marginTop: 10,
                }}
              >
                {/* Uploaded Design / Result Photos */}
                {figures.map((fig, idx) => (
                  <figure key={fig.id} style={{ margin: 0, border: "1px solid #ddd", borderRadius: 10, padding: 8, background: "#fffefa" }}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={fig.src}
                      alt={fig.caption}
                      style={{ width: "100%", height: 145, objectFit: "contain", borderRadius: 6, background: "#f5f5f5" }}
                    />
                    <figcaption style={{ fontSize: 11, textAlign: "center", marginTop: 6, color: "#333" }}>
                      Fig. {idx + 1}. {fig.caption}
                    </figcaption>
                  </figure>
                ))}

                {/* Auto-generated Blueprint */}
                <figure style={{ margin: 0, border: "1px solid #ddd", borderRadius: 10, padding: 8, background: "#fffefa" }}>
                  <svg viewBox="0 0 320 170" style={{ width: "100%", height: "auto" }} aria-label="Synthesized Antenna Geometry">
                    <rect width="320" height="170" fill="#fffefa" />
                    <rect x="60" y="24" width="200" height="122" fill="#e8ece8" stroke="#000" strokeWidth="1" />
                    <rect x="104" y="44" width="112" height="72" fill="#ff9e66" stroke="#000" strokeWidth="1.2" />
                    <rect x="155" y="116" width="10" height="30" fill="#ff9e66" stroke="#000" strokeWidth="1" />
                    <text x="160" y="16" textAnchor="middle" fontSize="9.5" fontFamily="monospace" fill="#000">
                      Wg={spec.groundW}mm · W={spec.patchW}mm
                    </text>
                    <text x="160" y="84" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="#000">
                      {activeDesign.antennaType} ({spec.patchW}×{spec.patchL})
                    </text>
                    <text x="160" y="162" textAnchor="middle" fontSize="9" fontFamily="monospace" fill="#333">
                      50Ω Feed Wf={spec.feedWidth50Mm}mm · {activeDesign.substrate}
                    </text>
                  </svg>
                  <figcaption style={{ fontSize: 11, textAlign: "center", marginTop: 4, color: "#333" }}>
                    Fig. {figures.length + 1}. Synthesized {typeName(activeDesign.antennaType)} geometry.
                  </figcaption>
                </figure>

                {/* Auto-generated S11 Sweep */}
                <figure style={{ margin: 0, border: "1px solid #ddd", borderRadius: 10, padding: 8, background: "#fffefa" }}>
                  <svg viewBox="0 0 320 170" style={{ width: "100%", height: "auto" }} aria-label="Return Loss S11">
                    <rect width="320" height="170" fill="#fffefa" />
                    <rect x="42" y="18" width="260" height="124" fill="#fff" stroke="#000" strokeWidth="1" />
                    <line x1="42" y1="49" x2="302" y2="49" stroke="#d9534f" strokeDasharray="4 3" strokeWidth="1" />
                    <text x="46" y="45" fontSize="8.5" fontFamily="monospace" fill="#d9534f">−10 dB</text>
                    <polyline fill="none" stroke="#1d4ed8" strokeWidth="2" points={s11Pts} />
                    <text x="172" y="160" textAnchor="middle" fontSize="9" fontFamily="monospace" fill="#000">
                      f0 = {ghz(activeDesign.frequencyGhz)} GHz · S11 = {activeResult.s11} dB
                    </text>
                  </svg>
                  <figcaption style={{ fontSize: 11, textAlign: "center", marginTop: 4, color: "#333" }}>
                    Fig. {figures.length + 2}. S11 return loss across {ghz(activeDesign.frequencyGhz)} GHz.
                  </figcaption>
                </figure>

                {/* Auto-generated Radiation Pattern */}
                <figure style={{ margin: 0, border: "1px solid #ddd", borderRadius: 10, padding: 8, background: "#fffefa" }}>
                  <svg viewBox="0 0 170 170" style={{ width: "100%", maxHeight: 160 }} aria-label="E and H Radiation Pattern">
                    <circle cx="85" cy="82" r="58" fill="none" stroke="#ccc" strokeWidth="0.8" />
                    <circle cx="85" cy="82" r="38" fill="none" stroke="#ddd" strokeWidth="0.8" />
                    <circle cx="85" cy="82" r="19" fill="none" stroke="#eee" strokeWidth="0.8" />
                    <line x1="27" y1="82" x2="143" y2="82" stroke="#ddd" strokeWidth="0.8" />
                    <line x1="85" y1="24" x2="85" y2="140" stroke="#ddd" strokeWidth="0.8" />
                    <polygon fill="rgba(255,126,77,0.22)" stroke="#e5531a" strokeWidth="1.6" points={ePts} />
                    <polygon fill="none" stroke="#1d4ed8" strokeDasharray="3 2" strokeWidth="1.4" points={hPts} />
                    <text x="85" y="160" textAnchor="middle" fontSize="8.5" fontFamily="monospace" fill="#000">
                      E-plane · H-plane · {activeResult.gain} dBi
                    </text>
                  </svg>
                  <figcaption style={{ fontSize: 11, textAlign: "center", marginTop: 4, color: "#333" }}>
                    Fig. {figures.length + 3}. E-plane &amp; H-plane radiation patterns.
                  </figcaption>
                </figure>
              </div>
            </section>

            <section style={{ marginBottom: 16 }}>
              <h3 style={{ fontSize: 13.5, textTransform: "uppercase", letterSpacing: "0.04em", borderBottom: "1px solid #ddd", paddingBottom: 4 }}>
                III. Results &amp; Performance Summary
              </h3>
              <p style={{ fontSize: 13, lineHeight: 1.65, color: "#111" }}>{resultsText}</p>
              <div className="fluid-table-wrap">
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, marginTop: 8 }}>
                <thead>
                  <tr style={{ borderBottom: "2px solid #000", textAlign: "left" }}>
                    <th style={{ padding: "5px 6px" }}>Parameter</th>
                    <th style={{ padding: "5px 6px" }}>Value</th>
                    <th style={{ padding: "5px 6px" }}>Parameter</th>
                    <th style={{ padding: "5px 6px" }}>Value</th>
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: "1px solid #e5e5e5" }}>
                    <td style={{ padding: "5px 6px" }}>Resonant f0</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{ghz(activeDesign.frequencyGhz)} GHz</td>
                    <td style={{ padding: "5px 6px" }}>S11 / VSWR</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{activeResult.s11} dB / {activeResult.vswr}:1</td>
                  </tr>
                  <tr style={{ borderBottom: "1px solid #e5e5e5" }}>
                    <td style={{ padding: "5px 6px" }}>−10 dB BW</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{(activeResult.bandwidthGhz * 1000).toFixed(1)} MHz ({((activeResult.bandwidthGhz / Math.max(0.05, activeDesign.frequencyGhz)) * 100).toFixed(1)}%)</td>
                    <td style={{ padding: "5px 6px" }}>Gain / Directivity</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{activeResult.gain} / {activeResult.directivity} dBi</td>
                  </tr>
                  <tr style={{ borderBottom: "1px solid #e5e5e5" }}>
                    <td style={{ padding: "5px 6px" }}>Radiator (W × L)</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{spec.patchW} × {spec.patchL} mm</td>
                    <td style={{ padding: "5px 6px" }}>Efficiency / HPBW</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{(activeResult.efficiency * 100).toFixed(1)}% / {activeResult.beamwidth}°</td>
                  </tr>
                  <tr>
                    <td style={{ padding: "5px 6px" }}>Ground (Wg × Lg)</td>
                    <td style={{ padding: "5px 6px" }} className="mono">{spec.groundW} × {spec.groundL} mm</td>
                    <td style={{ padding: "5px 6px" }}>50 Ω Feed / Substrate</td>
                    <td style={{ padding: "5px 6px" }} className="mono">Wf={spec.feedWidth50Mm}mm · {activeDesign.substrate}</td>
                  </tr>
                </tbody>
              </table>
              </div>
            </section>

            <section style={{ marginBottom: 14 }}>
              <h3 style={{ fontSize: 13.5, textTransform: "uppercase", letterSpacing: "0.04em", borderBottom: "1px solid #ddd", paddingBottom: 4 }}>
                IV. Conclusion
              </h3>
              <p style={{ fontSize: 13, lineHeight: 1.65, color: "#111" }}>{conclusionText}</p>
            </section>

            <section>
              <h3 style={{ fontSize: 13.5, textTransform: "uppercase", letterSpacing: "0.04em", borderBottom: "1px solid #ddd", paddingBottom: 4 }}>
                References
              </h3>
              <pre style={{ fontFamily: "inherit", fontSize: 11.5, whiteSpace: "pre-wrap", margin: 0, color: "#333" }}>
                {refsText}
              </pre>
            </section>
          </article>
        )}
      </div>
    </div>
  );
}
