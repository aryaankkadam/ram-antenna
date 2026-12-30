// Shri Ram APS Trained RF AI Chat & Guidance Engine
// Runs the trained TF-IDF + Logistic Regression intent classifier (chatModelWeights.json)
// combined with live Balanis/CST/openEMS EM calculations and 34-topology knowledge.

import { calculatePatch } from "./antenna";
import { ANTENNA_RESEARCH_DB } from "./antennaResearch";
import chatWeights from "./chatModelWeights.json";
import { predictRealCstPatchDims, predictWithTrainedModel } from "./modelTrainer";
import { microstripWidth50Ohm } from "./prototype";
import { materialOf } from "./studio";
import type { AiAction, WorkspaceSnapshot } from "./aiCore";

interface ChatModelPayload {
  version: number;
  cvAccuracy: number;
  classes: string[];
  vocab: Record<string, number>;
  idf: number[];
  coef: number[][];
  intercept: number[];
}

const MODEL = chatWeights as unknown as ChatModelPayload;

export type ChatIntentLabel =
  | "design_antenna"
  | "fix_s11_matching"
  | "tune_frequency"
  | "widen_bandwidth"
  | "improve_gain_pattern"
  | "reduce_coupling_mimo"
  | "substrate_guide"
  | "explain_metrics"
  | "analyzer_help"
  | "cst_workflow"
  | "matlab_workflow"
  | "research_paper"
  | "topology_compare"
  | "workspace_app"
  | "greeting";

export interface ClassifiedChatIntent {
  label: ChatIntentLabel;
  confidence: number;
  top3: { label: string; prob: number }[];
}

export function predictChatIntent(text: string): ClassifiedChatIntent {
  const clean = text.toLowerCase().replace(/[^a-z0-9.+/-]+/g, " ").trim();
  const tokens = clean.split(/\s+/).filter(Boolean);
  const tf = new Map<number, number>();

  const addTerm = (term: string) => {
    const idx = MODEL.vocab[term];
    if (idx !== undefined) tf.set(idx, (tf.get(idx) ?? 0) + 1);
  };

  for (let i = 0; i < tokens.length; i++) {
    addTerm(tokens[i]);
    if (i + 1 < tokens.length) addTerm(`${tokens[i]} ${tokens[i + 1]}`);
  }

  // Sublinear TF-IDF + L2 normalize (matches sklearn TfidfVectorizer(sublinear_tf=True))
  const vec = new Map<number, number>();
  let normSq = 0;
  for (const [idx, count] of tf.entries()) {
    const w = (1 + Math.log(count)) * (MODEL.idf[idx] ?? 1);
    vec.set(idx, w);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;

  const logits = MODEL.classes.map((_, c) => {
    let z = MODEL.intercept[c] ?? 0;
    const row = MODEL.coef[c];
    for (const [idx, w] of vec.entries()) {
      z += (w / norm) * (row[idx] ?? 0);
    }
    return z;
  });

  const maxL = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - maxL));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  const probs = exps.map((e, i) => ({ label: MODEL.classes[i], prob: e / sumExp }));
  probs.sort((a, b) => b.prob - a.prob);

  return {
    label: (probs[0]?.label as ChatIntentLabel) || "greeting",
    confidence: Number((probs[0]?.prob ?? 0.5).toFixed(3)),
    top3: probs.slice(0, 3),
  };
}

function extractEntities(
  text: string,
  sim?: WorkspaceSnapshot["simulation"],
  history?: WorkspaceSnapshot["history"],
) {
  const combinedHistory = (history ?? [])
    .slice(-4)
    .map((h) => h.text)
    .reverse()
    .join(" \n ");

  const findFreq = (s: string): number | undefined => {
    const low = s.toLowerCase();
    const g = low.match(/(\d+(?:\.\d+)?)\s*ghz/);
    if (g) return Math.max(0.05, Math.min(60, Number(g[1])));
    const mhz = low.match(/(\d+(?:\.\d+)?)\s*mhz/);
    if (mhz) return Math.max(0.01, Math.min(60, Number(mhz[1]) / 1000));
    return undefined;
  };

  const findSub = (s: string): string | undefined => {
    const low = s.toLowerCase();
    if (/ro4003|4003c/.test(low)) return "Rogers RO4003C";
    if (/ro4350|4350b/.test(low)) return "Rogers RO4350B";
    if (/5880|duroid/.test(low)) return "RT/duroid 5880";
    if (/f4b/.test(low)) return "F4BME220";
    if (/ceramic|alumina/.test(low)) return "Ceramic";
    if (/air|foam/.test(low)) return "Air / Foam";
    if (/fr[- ]?4/.test(low)) return "FR4";
    return undefined;
  };

  const findTopos = (s: string): string[] => {
    const low = s.toLowerCase();
    const found: string[] = [];
    for (const key of Object.keys(ANTENNA_RESEARCH_DB)) {
      if (key !== "Custom" && new RegExp(`\\b${key.toLowerCase()}\\b`).test(low)) {
        found.push(key);
      }
    }
    if (!found.length) {
      if (/uwb|wideband|taper/.test(low)) found.push("Vivaldi");
      else if (/5g|mmwave|28\s*ghz|beam/.test(low)) found.push("PhasedArray");
      else if (/gps|circular|rhcp|helix/.test(low)) found.push("Helical");
      else if (/mimo|diversity|2port/.test(low)) found.push("MIMO");
      else if (/satellite|dish/.test(low)) found.push("Parabolic");
      else if (/ble|iot|compact|watch/.test(low)) found.push("PIFA");
      else if (/lora|long range|directional/.test(low)) found.push("Yagi");
    }
    return found;
  };

  const freqGhz = findFreq(text) ?? findFreq(combinedHistory) ?? sim?.freq ?? 2.45;
  const substrate = findSub(text) ?? findSub(combinedHistory) ?? sim?.substrate ?? "FR4";
  const mat = materialOf(substrate);
  const currentTopos = findTopos(text);
  const historyTopos = currentTopos.length ? [] : findTopos(combinedHistory);
  const allTopos = currentTopos.length ? currentTopos : historyTopos;
  const topo = allTopos[0] ?? sim?.type ?? "Patch";

  return { freqGhz, substrate, er: mat.er, hMm: mat.h, tanD: mat.loss, topo, allTopos };
}

export function generateTrainedChatReply(
  message: string,
  ctx: WorkspaceSnapshot = {},
): {
  reply: string;
  actions: AiAction[];
  chips: string[];
  intent: ClassifiedChatIntent;
} {
  const intent = predictChatIntent(message);
  const sim = ctx.simulation;
  const { freqGhz, substrate, er, hMm, tanD, topo, allTopos } = extractEntities(message, sim, ctx.history);
  const profile = ANTENNA_RESEARCH_DB[topo] ?? ANTENNA_RESEARCH_DB.Patch;
  const p = calculatePatch(freqGhz, er, hMm);
  const wf = microstripWidth50Ohm(er, hMm, 50);
  const cstDims = Math.abs(er - 4.4) < 0.3 && Math.abs(hMm - 1.6) < 0.3 ? predictRealCstPatchDims(freqGhz) : null;
  const pred = predictWithTrainedModel({
    antennaType: topo in ANTENNA_RESEARCH_DB ? topo : "Patch",
    frequencyGhz: freqGhz,
    substrate,
    feedType: "Inset Feed",
    polarization: "Linear",
    targetGain: 7,
    thicknessMm: hMm,
    dielectric: er,
  });

  const activeLine = sim
    ? `Active Design: ${sim.type} @ ${sim.freq} GHz on ${sim.substrate} (S11 = ${sim.s11.toFixed(2)} dB, VSWR = ${sim.vswr.toFixed(2)}, Gain = ${sim.gain.toFixed(2)} dBi, BW = ${(sim.bw * 1000).toFixed(1)} MHz).`
    : null;

  switch (intent.label) {
    case "design_antenna": {
      const dims = cstDims
        ? `Real CST NN Sizing (FR-4): W = ${cstDims.W} mm, L = ${cstDims.L} mm, Lf = ${cstDims.Lf} mm, Inset Lg = ${cstDims.Lg} mm, Gap Wg = ${cstDims.Wg} mm`
        : `Calculated Geometry: W = ${p.W.toFixed(2)} mm, L = ${p.L.toFixed(2)} mm, 50 Ω Feed Wf = ${wf.toFixed(2)} mm, Inset y0 ≈ ${(p.L * 0.31).toFixed(2)} mm, εeff = ${p.eEff.toFixed(2)}, λg = ${p.lambdaG.toFixed(2)} mm`;
      return {
        intent,
        actions: [
          { type: "open-designer", label: "Open Designer", tab: "designer" },
          { type: "navigate", tab: "studio", label: "Open Studio" },
        ],
        chips: ["How to improve S11?", "Compare FR4 vs Rogers", "Create CST file"],
        reply: [
          `Recommended Design — ${profile.name} @ ${freqGhz} GHz on ${substrate} (εr = ${er}, h = ${hMm} mm, tan δ = ${tanD}):`,
          `• Governing Physics: ${profile.designFormula}`,
          `• ${dims}`,
          `• v5.0 ML Forecast: S11 ≈ ${pred.s11Db} dB (VSWR ${pred.vswr}:1), −10 dB BW ≈ ${(pred.bandwidthGhz * 1000).toFixed(1)} MHz (${pred.fractionalBwPct}%), Gain ≈ ${pred.gainDbi} dBi, Efficiency ≈ ${(pred.efficiency * 100).toFixed(1)}%, HPBW ≈ ${pred.beamwidthDeg}°.`,
          `Next Steps: (1) Open Designer or Studio and set f0 = ${freqGhz} GHz on ${substrate}, (2) verify the 50 Ω feed & ground margin (≥ ${(6 * hMm).toFixed(1)} mm), (3) export the CST .bas file or MATLAB script to run full-wave validation.`,
        ].join("\n\n"),
      };
    }

    case "fix_s11_matching": {
      const y0Start = (p.L * 0.31).toFixed(2);
      const s11Now = sim ? `${sim.s11.toFixed(2)} dB (VSWR ${sim.vswr.toFixed(2)})` : `${pred.s11Db} dB`;
      return {
        intent,
        actions: [
          { type: "navigate", tab: "studio", label: "Tune in Studio" },
          { type: "navigate", tab: "analyzer", label: "Inspect S11 Curve" },
        ],
        chips: ["Why did f0 shift?", "How to widen bandwidth?", "Create CST file"],
        reply: [
          `Impedance Matching Guidance (Current S11 = ${s11Now}):`,
          `1. **Inset Feed Depth (y0):** Edge input resistance of a patch is typically 150–300 Ω. Set inset depth y0 ≈ 0.31·L ≈ ${y0Start} mm using y0 = (L/π)·acos(√(50/Rin)). Sweeping y0 ±0.6 mm usually drops S11 from −8 dB to below −20 dB.`,
          `2. **50 Ω Line Width (Wf):** At h = ${hMm} mm and εr = ${er}, your 50 Ω microstrip width is Wf = ${wf.toFixed(2)} mm. If your trace is wider/narrower than this, reflection increases.`,
          `3. **Coaxial Probe / Quarter-Wave Match:** For probe feeds, offset the pin ≈ 0.29·(L/2) from center. For edge-fed patches, insert a λg/4 transformer (${(p.lambdaG / 4).toFixed(2)} mm long) of width √(50·Z_edge).`,
          `4. **Ground & Gap Check:** Ensure inset slot gap g ≈ ${(wf * 0.45).toFixed(2)} mm and ground plane extends ≥ ${(6 * hMm).toFixed(1)} mm beyond the patch edges.`,
        ].join("\n\n"),
      };
    }

    case "tune_frequency": {
      const dL_1pct = (p.L * 0.01).toFixed(2);
      const df_1pct = (freqGhz * 10).toFixed(1);
      return {
        intent,
        actions: [
          { type: "navigate", tab: "studio", label: "Retune in Studio" },
          { type: "navigate", tab: "analyzer", label: "Check Plot in Analyzer" },
        ],
        chips: ["Fix S11 matching", "Substrate guide", "Create CST file"],
        reply: [
          `Frequency Tuning Guide (@ ${freqGhz} GHz on ${substrate}, L ≈ ${p.L.toFixed(2)} mm):`,
          `• **Rule of Thumb:** f0 ∝ 1 / (L·√εeff). Changing patch length L by 1% (${dL_1pct} mm) shifts f0 by ≈ 1% (${df_1pct} MHz).`,
          `• **If measured f0 is TOO HIGH:** Increase L by ΔL ≈ L·(f_meas / f_target − 1) (e.g., lengthen L to lower f0).`,
          `• **If measured f0 is TOO LOW:** Trim L slightly, or check if FR-4 actual εr (~4.5–4.7) or SMA solder capacitance pulled f0 down by 1–3%.`,
          `• **Always tune f0 (length L) FIRST**, then tune S11 depth (inset y0 or probe offset).`,
        ].join("\n\n"),
      };
    }

    case "widen_bandwidth": {
      return {
        intent,
        actions: [
          { type: "open-designer", label: "Compare Topologies", tab: "designer" },
          { type: "navigate", tab: "studio", label: "Adjust Substrate h" },
        ],
        chips: ["Compare Patch vs Vivaldi", "Choose substrate", "Fix S11 matching"],
        reply: [
          `Bandwidth Expansion Guide (${activeLine ?? `${profile.name} @ ${freqGhz} GHz`}):`,
          `1. **Increase Substrate Thickness (h):** −10 dB bandwidth scales roughly linearly with h/λ0. Moving from h = 0.8 mm to 1.6 mm or 3.2 mm doubles fractional BW (watch out for surface waves if h > 0.08·λ0).`,
          `2. **Lower Permittivity (εr):** Switching from FR-4 (εr = 4.4) to RT/duroid 5880 (εr = 2.2) or Air/Foam lowers Q_rad and widens BW by ~40–60%.`,
          `3. **Broadband Geometry:** Add a **U-Slot / E-Slot** (` + "`SlotPatch`" + `, 6–18% BW), use **Bowtie / Fractal** (15–50% BW), or switch to **Vivaldi / Horn** (40–100%+ BW).`,
        ].join("\n\n"),
      };
    }

    case "improve_gain_pattern": {
      return {
        intent,
        actions: [
          { type: "navigate", tab: "studio", label: "Inspect 3D Pattern" },
          { type: "open-designer", label: "Try Array / Horn", tab: "designer" },
        ],
        chips: ["Compare FR4 vs Rogers", "Reduce MIMO coupling", "Explain Q-factors"],
        reply: [
          `Gain, Efficiency & Radiation Pattern Guidance (${activeLine ?? `${profile.name} @ ${freqGhz} GHz`}):`,
          `• **Directivity vs. Gain vs. Realized Gain:** Directivity depends only on beam concentration (HPBW). Gain = Directivity × Radiation Efficiency (conductor + dielectric loss). Realized Gain = Gain × (1 − |S11|²).`,
          `• **Why Gain Drops:** On FR-4 (tan δ ≈ 0.02), dielectric loss eats ~1.2–2.5 dB above 5 GHz. Switching to Rogers RO4003C (tan δ = 0.0027) or RT/duroid 5880 (tan δ = 0.0009) recovers 1–2+ dB immediately.`,
          `• **Scaling Gain Higher:** Single patch ≈ 6–7.5 dBi; 2×2 Array ≈ 12–13 dBi; 4×4 Array ≈ 17–19 dBi; Horn/Parabolic = 15–35+ dBi.`,
        ].join("\n\n"),
      };
    }

    case "reduce_coupling_mimo": {
      return {
        intent,
        actions: [
          { type: "navigate", tab: "analyzer", label: "Check S12 / S21" },
          { type: "open-designer", label: "Try MIMO Topology", tab: "designer" },
        ],
        chips: ["Fix S11 matching", "Explain S11/S12/S21/S22", "Create CST file"],
        reply: [
          `Mutual Coupling (S12 / S21) & MIMO Isolation Guide:`,
          `• **Target:** Keep |S12| = |S21| ≤ −20 dB (ECC < 0.05) for clean 2-port diversity.`,
          `1. **Element Spacing:** Maintain center-to-center spacing d ≥ 0.5·λ0 (${((299.79 / freqGhz) * 0.5).toFixed(1)} mm at ${freqGhz} GHz).`,
          `2. **Orthogonal Polarization:** Rotate Port 2 by 90° relative to Port 1 for an immediate 8–15 dB isolation boost.`,
          `3. **Decoupling Structures:** Cut a **Defected Ground Structure (DGS)** slot between ports, add a **neutralization line**, or place **EBG mushroom cells** to block surface currents.`,
        ].join("\n\n"),
      };
    }

    case "substrate_guide": {
      return {
        intent,
        actions: [{ type: "navigate", tab: "studio", label: "Compare in Studio" }],
        chips: ["Design 5.8 GHz Rogers patch", "Widen bandwidth", "Improve gain"],
        reply: [
          `RF Substrate Selection Guide (@ ${freqGhz} GHz):`,
          `• **FR-4 (εr = 4.4, tan δ = 0.02):** Lowest cost, great for ≤ 2.45 GHz prototypes (small size). Above 5 GHz, loss tangent degrades efficiency by 15–30%.`,
          `• **Rogers RO4003C / RO4350B (εr = 3.55–3.68, tan δ ≈ 0.0027):** Industry standard for 3.5–28 GHz 5G & radar — tight εr tolerance (±0.05) and high efficiency.`,
          `• **RT/duroid 5880 / F4BME220 (εr = 2.2, tan δ = 0.0009):** Best for mmWave (24–60 GHz), high-gain arrays, and wider bandwidth.`,
          `• **Ceramic / Alumina (εr = 9.8):** Maximum miniaturization for compact GPS/IoT/DRA at the cost of narrower bandwidth.`,
        ].join("\n\n"),
      };
    }

    case "explain_metrics": {
      return {
        intent,
        actions: [{ type: "navigate", tab: "analyzer", label: "Open Analyzer" }],
        chips: ["Fix S11 matching", "Reduce S12 coupling", "Improve gain"],
        reply: [
          `RF & Antenna Parameter Reference (${activeLine ?? `${freqGhz} GHz`}):`,
          `• **S11 / Return Loss:** Reflected power ratio at Port 1. S11 ≤ −10 dB means ≥ 90% accepted power (VSWR ≤ 1.92:1); ≤ −20 dB means ≥ 99% accepted.`,
          `• **S12 / S21 (Isolation):** Port-to-port coupling. Lower (more negative, e.g. −25 dB) = better isolation.`,
          `• **VSWR:** (1 + |Γ|) / (1 − |Γ|). Ideal is 1.0:1; acceptable passband is ≤ 2.0:1.`,
          `• **Q-Factors:** 1/Q_total = 1/Q_rad + 1/Q_diel + 1/Q_cond + 1/Q_sw. Lower Q_rad gives wider −10 dB bandwidth.`,
          `• **Far-Field (Fraunhofer):** R_ff = 2·D² / λ0. Measure gain/pattern beyond R_ff.`,
        ].join("\n\n"),
      };
    }

    case "analyzer_help": {
      return {
        intent,
        actions: [
          { type: "focus-upload", label: "Upload to Analyzer", tab: "analyzer" },
          { type: "navigate", tab: "paper", label: "Open Research Paper" },
        ],
        chips: ["How to create CST file?", "Generate Research Paper", "Verify in MATLAB"],
        reply: [
          `Analyzer Pipeline (v5.0 Full-Wave EM Suite):`,
          `• **Supported Inputs:** Antenna photos, CST/HFSS/VNA S11 plot screenshots, PDFs, Touchstone (.s1p–.s4p), CSV sweeps, and .cst/.bas/.mcs files.`,
          `• **How It Works:** Automatically digitizes uploaded S11 curves, runs OCR + visual topology recognition across 34 antenna types, and evaluates the v5.0 neural network suite (99.88% R² resonant f0, 99.61% R² 21-pt FDTD sweep shape, 99.76% R² multi-topology gain/BW).`,
          `• **Prototype & Paper:** The Prototype tab displays your uploaded geometry/image directly, and **Create Research Paper** sends your analyzed results straight into the IEEE Paper Editor.`,
        ].join("\n\n"),
      };
    }

    case "cst_workflow": {
      return {
        intent,
        actions: [
          { type: "navigate", tab: "integrations", label: "Open CST Connection" },
          { type: "connect-solvers", label: "Pair Desktop Bridge" },
        ],
        chips: ["Verify in MATLAB", "Download desktop kit", "Fix S11 matching"],
        reply: [
          `CST Studio Suite Workflow (Create & Open .cst Project):`,
          `1. Open **05 Tools → CST** (CST Connection).`,
          `2. Click **Create CST File (.bas)** (or **.mcs**) under *Create CST File for Current Project*.`,
          `3. In CST Studio Suite, choose **Macros → Run Macro** (or *File → Import → VBA Macro*) and select the downloaded file. It builds the 3D ground, substrate, patch/inset, 50 Ω discrete port, open boundaries, farfield monitors, and saves your **.cst** project automatically.`,
          `4. To run live jobs from the browser, pair the Option A Desktop Kit.`,
        ].join("\n\n"),
      };
    }

    case "matlab_workflow": {
      return {
        intent,
        actions: [
          { type: "navigate", tab: "integrations", label: "Open MATLAB Connection" },
          { type: "connect-solvers", label: "Pair Desktop Bridge" },
        ],
        chips: ["Create CST file", "Analyzer help", "Explain S11 & VSWR"],
        reply: [
          `MATLAB Verification Workflow:`,
          `• From **Analyzer** or **05 Tools → MATLAB**, click **Verify in MATLAB** or **Download .m Script**.`,
          `• The generated script reproduces your exact S11/S12/VSWR sweeps and radiation patterns in MATLAB, plus includes a separate MATLAB Antenna Toolbox solver section for independent full-wave MoM verification.`,
        ].join("\n\n"),
      };
    }

    case "research_paper": {
      return {
        intent,
        actions: [{ type: "navigate", tab: "paper", label: "Open 06 Paper Studio" }],
        chips: ["Analyze my file first", "Create CST file", "Explain Q-factors"],
        reply: [
          `IEEE Research Paper Studio (06 Paper):`,
          `• **Direct from Analyzer:** After analyzing a file/image, click **Create Research Paper** (or open **06 Paper** and select *Analyzer* as data source).`,
          `• **Editable Window & Photos:** Edit Title, Authors, Abstract, Introduction, Results, Conclusion, and References live in Split/Edit/Preview mode, and attach custom **Design Images**, **Result Graphs**, or **VNA/Prototype Photos**.`,
          `• **<10% Similarity:** Click **Re-Paraphrase (<10%)** to regenerate original technical prose, then export **.tex** (IEEEtran LaTeX), Markdown, or Print/PDF.`,
        ].join("\n\n"),
      };
    }

    case "topology_compare": {
      if (allTopos.length >= 2) {
        const cmpLines = allTopos.slice(0, 3).map((tKey) => {
          const prof = ANTENNA_RESEARCH_DB[tKey] ?? ANTENNA_RESEARCH_DB.Patch;
          const m = predictWithTrainedModel({
            antennaType: tKey,
            frequencyGhz: freqGhz,
            substrate,
            feedType: "Inset Feed",
            polarization: "Linear",
            targetGain: 7,
            thicknessMm: hMm,
            dielectric: er,
          });
          return `• **${prof.name} (${tKey}):** Gain **${m.gainDbi} dBi**, −10 dB BW **${(m.bandwidthGhz * 1000).toFixed(1)} MHz** (${m.fractionalBwPct}%), S11 **${m.s11Db} dB**, HPBW **${m.beamwidthDeg}°**, Eff **${(m.efficiency * 100).toFixed(1)}%**. Pol: ${prof.polarization}.`;
        });
        return {
          intent,
          actions: [{ type: "open-designer", label: "Compare in Designer", tab: "designer" }],
          chips: [`Design ${freqGhz} GHz ${allTopos[0]}`, `Design ${freqGhz} GHz ${allTopos[1]}`, "Substrate guide"],
          reply: [
            `**Side-by-Side Comparison @ ${freqGhz} GHz (${substrate}):**`,
            ...cmpLines,
            `**Recommendation:** Choose **${allTopos[0]}** or **${allTopos[1]}** depending on whether your priority is **higher directional gain** vs. **wider fractional bandwidth / compact PCB footprint**.`,
          ].join("\n\n"),
        };
      }
      return {
        intent,
        actions: [{ type: "open-designer", label: "Browse All 34 Topologies", tab: "designer" }],
        chips: ["Compare Patch vs Vivaldi", "Design 5.8 GHz Array", "Widen bandwidth"],
        reply: [
          `**Topology Selection Comparison (34 Supported Topologies @ ${freqGhz} GHz):**`,
          `• **Patch / InsetPatch / SlotPatch:** Low-profile PCB, 6–8 dBi gain, narrow-to-moderate BW (3–18%). Best for Wi-Fi, 5G, GPS.`,
          `• **PIFA / Meander / Fractal:** Compact internal IoT/handset antennas (2–5 dBi, multi-band).`,
          `• **Vivaldi / Bowtie / LogPeriodic / Spiral:** Ultra-wideband (40–150% BW) for UWB radar, EMC, and wideband sensing.`,
          `• **Array / PhasedArray / Horn / Parabolic:** High directional gain (12–38 dBi) for 5G mmWave, radar, and satellite links.`,
          `• **MIMO / MassiveMIMO:** Multi-port diversity & high isolation (\`|S12| < −20 dB\`).`,
        ].join("\n\n"),
      };
    }

    case "workspace_app": {
      return {
        intent,
        actions: [
          { type: "sort-now", label: "Sort Workspace" },
          { type: "open-organizer", label: "Open AI Organizer", tab: "organizer" },
        ],
        chips: ["Create CST file", "Generate Research Paper", "Analyze an image"],
        reply: [
          `Workspace, App & Theme Guide:`,
          `• **Install as App:** Click **Install App** in the top navigation bar (Chrome/Edge/Android: instant install; iPhone Safari: Share → Add to Home Screen).`,
          `• **2 Themes:** Use the **Studio | Junsan** toggle in the top bar (or Login screen) to switch between the vibrant Studio folder theme and the Junsan Archive theme.`,
          `• **AI Organizer:** Auto-sorts your uploaded Touchstone, CST, MATLAB, PDF, and image files into boards.`,
        ].join("\n\n"),
      };
    }

    case "greeting":
    default: {
      return {
        intent,
        actions: [
          { type: "open-designer", label: "Open Designer", tab: "designer" },
          { type: "focus-upload", label: "Analyze File / Image", tab: "analyzer" },
          { type: "navigate", tab: "paper", label: "Research Paper" },
        ],
        chips: [
          "Design 3.5 GHz 5G patch on Rogers",
          "My S11 is -7 dB, how to fix?",
          "Create CST file for project",
          "Generate IEEE research paper",
        ],
        reply: [
          `Hello! I'm the **Shri Ram APS Trained RF Assistant** (v5.0 EM Neural Engine + 15-Intent RF Classifier).${activeLine ? `\n${activeLine}` : ""}`,
          `Ask me anything in plain language — for example:\n• *"Design a 5.8 GHz patch on Rogers RO4003C"* (I'll compute exact W, L, Wf, y0, gain & BW)\n• *"My S11 is -7 dB, how do I fix it?"* (step-by-step impedance & feed tuning)\n• *"Why did my resonant frequency shift?"* or *"How to widen bandwidth?"*\n• *"Create CST file"*, *"Verify in MATLAB"*, or *"Generate IEEE research paper"*`,
        ].join("\n\n"),
      };
    }
  }
}
