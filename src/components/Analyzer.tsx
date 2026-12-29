"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import {
  Activity,
  ArrowRight,
  Box,
  CircleAlert,
  ClipboardPaste,
  CloudUpload,
  FileCode2,
  FileText,
  ImageIcon,
  Loader2,
  Plus,
  Upload,
  X,
} from "lucide-react";
import type { Tool, WorkspaceUpload } from "@/app/page";
import Image from "next/image";
import type { Design, Results } from "@/lib/studio";
import { responseCsv } from "@/lib/exports";
import { simulateDesign } from "@/lib/antenna";
import { extractFromFile, type ExtractedInfo } from "@/lib/fileExtractor";
import { digitizePlotImage, type PlotTraceReading } from "@/lib/imageReader";
import {
  buildSweepFromPrediction,
  predictResonantFreqFromGeometry,
  predictWithTrainedModel,
  type ForwardFreqPrediction,
  type MultiPortSample,
  type SurrogatePrediction,
} from "@/lib/modelTrainer";
import AnalyzerReport, { type FreqSource, type Report } from "./AnalyzerReport";
import { PageHeading } from "./ui";

// Independent neutral starter (NOT Studio/Designer's 4.8 GHz Array!)
const ANALYZER_NEUTRAL_BASE: Design = {
  name: "Uploaded antenna",
  antennaType: "Patch",
  frequencyGhz: 2.45,
  substrate: "FR4",
  thicknessMm: 1.6,
  dielectric: 4.4,
  feedType: "Inset Feed",
  polarization: "Linear",
  targetGain: 7,
};

interface UploadItem {
  key: string;
  file: File;
  preview?: string;
  error?: string;
  report?: Report;
  multiPort?: MultiPortSample[];
  extracted?: ExtractedInfo;
  plotTrace?: PlotTraceReading;
  prediction?: SurrogatePrediction;
  forwardPred?: ForwardFreqPrediction;
  freqSource: FreqSource;
  sample?: boolean;
}

interface Props {
  input: RefObject<HTMLInputElement | null>;
  activeTab: boolean;
  design: Design; // Only used for "Try sample sweep" button — NEVER copied onto uploaded files!
  onAsk: (d: Design, r: Results) => void;
  onWorkspace: (s: WorkspaceUpload) => void;
  onDesign: (d: Design) => void;
  onTool: (tool: Tool, script?: string, project?: File) => void;
  onMatlabScript?: (script: string) => void;
  onModels: () => void;
  notify: (message: string, error?: boolean) => void;
}

interface ExtractedOverrides {
  s11Db?: number;
  bandwidthGhz?: number;
  gainDbi?: number;
  directivityDbi?: number;
  efficiencyPct?: number;
  beamwidthDeg?: number;
}

function buildIndependentReport(
  baseReport: Report,
  nextDesign: Design,
  overrides?: ExtractedOverrides,
): { report: Report; prediction: SurrogatePrediction; multiPort: MultiPortSample[] } {
  const basePred = predictWithTrainedModel(nextDesign);
  const simBase = simulateDesign(nextDesign);

  const effectiveS11 = overrides?.s11Db ?? basePred.s11Db;
  const effectiveBw = overrides?.bandwidthGhz ?? basePred.bandwidthGhz;
  const effectiveGain = overrides?.gainDbi ?? basePred.gainDbi;
  const effectiveDir = overrides?.directivityDbi ?? basePred.directivityDbi;
  const effectiveEff =
    overrides?.efficiencyPct !== undefined
      ? Math.max(0.05, Math.min(0.99, overrides.efficiencyPct / 100))
      : basePred.efficiency;
  const effectiveBeam = overrides?.beamwidthDeg ?? basePred.beamwidthDeg;

  const effectiveGamma = Math.pow(10, Math.min(-0.1, effectiveS11) / 20);
  const effectiveVswr = Number(((1 + effectiveGamma) / Math.max(0.01, 1 - effectiveGamma)).toFixed(3));
  const mismatchLossDb = Number((-10 * Math.log10(Math.max(0.01, 1 - effectiveGamma * effectiveGamma))).toFixed(3));
  const realizedGainDbi = Number((effectiveGain - mismatchLossDb).toFixed(2));
  const refPct = Number((100 * effectiveGamma * effectiveGamma).toFixed(2));

  const prediction: SurrogatePrediction = {
    ...basePred,
    s11Db: effectiveS11,
    vswr: effectiveVswr,
    gammaMag: Number(effectiveGamma.toFixed(4)),
    reflectedPowerPct: refPct,
    acceptedPowerPct: Number((100 - refPct).toFixed(2)),
    returnLossDb: Number(Math.abs(effectiveS11).toFixed(2)),
    bandwidthGhz: effectiveBw,
    bw6DbGhz: Number((effectiveBw * 1.63).toFixed(4)),
    fLowGhz: Number(Math.max(0.05, nextDesign.frequencyGhz - effectiveBw / 2).toFixed(4)),
    fHighGhz: Number((nextDesign.frequencyGhz + effectiveBw / 2).toFixed(4)),
    fractionalBwPct: Number(((effectiveBw / Math.max(0.05, nextDesign.frequencyGhz)) * 100).toFixed(2)),
    gainDbi: effectiveGain,
    directivityDbi: effectiveDir,
    realizedGainDbi,
    efficiency: effectiveEff,
    beamwidthDeg: effectiveBeam,
    radiation: {
      ...basePred.radiation,
      gainDbi: effectiveGain,
      gainLin: Number(Math.pow(10, effectiveGain / 10).toFixed(2)),
      directivityDbi: effectiveDir,
      directivityLin: Number(Math.pow(10, effectiveDir / 10).toFixed(2)),
      realizedGainDbi,
      mismatchLossDb,
      radEfficiencyPct: Number((effectiveEff * 100).toFixed(1)),
      totalEfficiencyPct: Number((effectiveEff * (1 - effectiveGamma * effectiveGamma) * 100).toFixed(1)),
      hpbwEDeg: overrides?.beamwidthDeg ?? basePred.radiation.hpbwEDeg,
      hpbwHDeg: overrides?.beamwidthDeg ?? basePred.radiation.hpbwHDeg,
    },
  };

  const multiPort = buildSweepFromPrediction(nextDesign.frequencyGhz, {
    s11Db: effectiveS11,
    s12Db: prediction.s12Db,
    s21Db: prediction.s21Db,
    s22Db: prediction.s22Db,
    bandwidthGhz: effectiveBw,
    gainDbi: effectiveGain,
    efficiency: effectiveEff,
  });

  const model: Results = {
    ...simBase,
    gain: effectiveGain,
    directivity: effectiveDir,
    efficiency: effectiveEff,
    s11: effectiveS11,
    vswr: effectiveVswr,
    bandwidthGhz: effectiveBw,
    beamwidth: effectiveBeam,
    s11Curve: multiPort.map((p) => ({ freq: p.freq, s11: p.s11, vswr: p.vswr, gain: p.gain })),
    resonantFreq: nextDesign.frequencyGhz,
    profile: { ...simBase.profile, gain: effectiveGain, backRatio: prediction.frontBackDb },
    pattern: { ...simBase.pattern, beamwidth: effectiveBeam, directivity: effectiveDir },
  };

  const report: Report =
    baseReport.source === "sweep"
      ? { ...baseReport, design: nextDesign }
      : {
          ...baseReport,
          design: nextDesign,
          antennaType: nextDesign.antennaType,
          detectedFreq: nextDesign.frequencyGhz,
          s11: effectiveS11,
          vswr: effectiveVswr,
          bandwidthGhz: effectiveBw,
          model,
        };

  return { report, prediction, multiPort };
}

export function Analyzer({
  input,
  activeTab,
  design,
  onAsk,
  onWorkspace,
  onDesign,
  onTool,
  onMatlabScript,
  onModels,
  notify,
}: Props) {
  const [files, setFiles] = useState<UploadItem[]>([]);
  const [selected, setSelected] = useState("");
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState("");
  const seq = useRef(0);
  const active = files.find((f) => f.key === selected) || files[0];
  const images = useRef(new Set<string>());

  useEffect(() => {
    const refs = images.current;
    return () => refs.forEach((url) => URL.revokeObjectURL(url));
  }, []);

  useEffect(() => {
    onWorkspace({
      files: files.map(({ file }) => ({ name: file.name, size: file.size, type: file.type })),
      analyses: files.flatMap(({ report }) =>
        report
          ? [{ id: report.id, fileName: report.fileName, detectedFreqGhz: report.detectedFreq, s11Db: report.s11 }]
          : [],
      ),
    });
  }, [files, onWorkspace]);

  const importFiles = useCallback(
    async (list: FileList | File[], sample = false) => {
      if (!list.length) return;
      const next: UploadItem[] = Array.from(list)
        .slice(0, 12)
        .map((file) => {
          const img = /\.(png|jpe?g|gif|webp|bmp)$/i.test(file.name) || file.type.startsWith("image/");
          const preview = img ? URL.createObjectURL(file) : undefined;
          if (preview) images.current.add(preview);
          return { key: `upload-${++seq.current}`, file, preview, sample, freqSource: "unverified-default" };
        });
      setError(list.length > 12 ? "Only the first 12 files in this batch were imported." : "");
      setFiles((f) => [...next, ...f]);
      setSelected(next[0].key);

      for (const item of next) {
        const { file } = item;
        const apply = (patch: Partial<UploadItem>) =>
          setFiles((items) => items.map((f) => (f.key === item.key ? { ...f, ...patch } : f)));
        try {
          if (!file.size) throw Error("The file is empty.");
          const extracted = await extractFromFile(file);
          const isImg = extracted.fileKind === "image";
          const plotTrace = isImg ? await digitizePlotImage(file) : undefined;
          apply({ extracted, plotTrace });

          // Seed strictly from the FILE ITSELF — NEVER Studio/Designer defaults
          const fileDesign: Design = {
            ...ANALYZER_NEUTRAL_BASE,
            name: file.name.replace(/\.[^/.]+$/, "").slice(0, 115) || "Uploaded antenna",
          };
          if (extracted.detectedTopology) fileDesign.antennaType = extracted.detectedTopology;
          if (extracted.detectedSubstrate) fileDesign.substrate = extracted.detectedSubstrate;
          if (extracted.detectedEr && extracted.detectedEr >= 1 && extracted.detectedEr <= 30) {
            fileDesign.dielectric = extracted.detectedEr;
          }
          if (extracted.detectedThicknessMm && extracted.detectedThicknessMm >= 0.05 && extracted.detectedThicknessMm <= 10) {
            fileDesign.thicknessMm = extracted.detectedThicknessMm;
          }
          if (extracted.detectedFeed) fileDesign.feedType = extracted.detectedFeed;
          if (extracted.detectedPolarization) fileDesign.polarization = extracted.detectedPolarization;

          let freqSource: FreqSource = "unverified-default";
          let forwardPred: ForwardFreqPrediction | undefined;

          if (extracted.detectedFreqGhz && extracted.detectedFreqGhz >= 0.1 && extracted.detectedFreqGhz <= 45) {
            fileDesign.frequencyGhz = extracted.detectedFreqGhz;
            freqSource = extracted.fields.some(
              (f) => f.key === "frequencyGhz" && (f.provenance === "file-text" || f.provenance === "binary-scan"),
            )
              ? "extracted-text"
              : "filename-hint";
          } else if (extracted.detectedPatchW && extracted.detectedPatchL) {
            const cstNum = (key: string) => {
              const found = extracted.cstParameters?.find((p) => p.name.toLowerCase() === key.toLowerCase());
              const n = found ? Number(found.value) : NaN;
              return Number.isFinite(n) && n > 0 ? n : undefined;
            };
            forwardPred = predictResonantFreqFromGeometry({
              antennaType: fileDesign.antennaType,
              W: extracted.detectedPatchW,
              L: extracted.detectedPatchL,
              h: fileDesign.thicknessMm,
              er: fileDesign.dielectric,
              feedType: fileDesign.feedType,
              cstInset: {
                Lf: cstNum("Lf"),
                Lg: cstNum("Lg"),
                X_g: cstNum("X_g") ?? cstNum("Xg"),
                Wg: cstNum("Wg"),
                X: cstNum("X"),
                Y: cstNum("Y"),
              },
            });
            fileDesign.frequencyGhz = forwardPred.resonantFreqGhz;
            freqSource = "forward-nn-dims";
          }

          const sweep = /\.(s\d+p|csv|txt|dat|touchstone)$/i.test(file.name);
          if (sweep && file.size > 8000000) throw Error("This sweep is too large. Use a sweep under 8 MB.");
          const res = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              fileName: file.name,
              fileSize: file.size,
              fileType: file.type,
              design: fileDesign,
              preserveDesignFreq: freqSource !== "unverified-default",
              preserveDesignType: Boolean(extracted.detectedTopology),
              touchstoneText: sweep ? await file.text() : undefined,
            }),
          });
          const rawReport: Report & { error?: string; warning?: string } = await res.json();
          if (!res.ok || !rawReport.source) throw Error(rawReport.error || "Unable to analyze the file.");

          if (rawReport.source === "sweep") freqSource = "measured-sweep";
          const finalDesign: Design = rawReport.source === "sweep" ? rawReport.design : fileDesign;
          const overrides: ExtractedOverrides = {
            s11Db: extracted.detectedS11Db,
            bandwidthGhz: extracted.detectedBandwidthGhz,
            gainDbi: extracted.detectedGainDbi,
            directivityDbi: extracted.detectedDirectivityDbi,
            efficiencyPct: extracted.detectedEfficiencyPct,
            beamwidthDeg: extracted.detectedBeamwidthDeg,
          };
          const { report, prediction, multiPort } = buildIndependentReport(
            rawReport,
            finalDesign,
            overrides,
          );
          if (rawReport.warning) notify(rawReport.warning, true);
          apply({ report, multiPort, extracted, plotTrace, prediction, forwardPred, freqSource });
        } catch (e) {
          apply({ error: e instanceof Error ? e.message : "Can't analyze the file." });
        }
      }
    },
    [notify],
  );

  // Global Ctrl+V screenshot paste when Analyzer tab is active
  useEffect(() => {
    if (!activeTab) return;
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      const pasted: File[] = [];
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = item.type.split("/")[1]?.replace("jpeg", "jpg") || "png";
            pasted.push(new File([blob], `screenshot-${Date.now().toString().slice(-4)}.${ext}`, { type: item.type }));
          }
        }
      }
      if (pasted.length) {
        e.preventDefault();
        notify(`Pasted screenshot (${pasted[0].name}) — analyzing independently…`);
        void importFiles(pasted);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [activeTab, importFiles, notify]);

  const updateItemDesign = (
    key: string,
    nextDesign: Design,
    nextSource: FreqSource,
    forwardPred?: ForwardFreqPrediction,
    s11Override?: number,
  ) => {
    setFiles((prev) =>
      prev.map((item) => {
        if (item.key !== key || !item.report) return item;
        const { report, prediction, multiPort } = buildIndependentReport(
          item.report,
          nextDesign,
          s11Override !== undefined ? { s11Db: s11Override } : undefined,
        );
        return {
          ...item,
          report,
          multiPort,
          prediction,
          freqSource: nextSource,
          forwardPred: forwardPred ?? item.forwardPred,
        };
      }),
    );
  };

  function remove(item: UploadItem) {
    if (item.preview) {
      URL.revokeObjectURL(item.preview);
      images.current.delete(item.preview);
    }
    setFiles((items) => items.filter((f) => f.key !== item.key));
  }

  const browse = () => input.current?.click();

  const trySample = () =>
    importFiles(
      [
        new File(
          [responseCsv(simulateDesign(design))],
          `sample-${design.antennaType.toLowerCase()}-${design.frequencyGhz}ghz.csv`,
          { type: "text/csv" },
        ),
      ],
      true,
    );

  const tryCstSample = () => {
    const macro = `' Sample CST macro — 4.8 GHz Dual-Pol Cross Patch on F4BME220
StoreParameter "f0", "4.8"
StoreParameter "W", "68"
StoreParameter "L", "68"
StoreParameter "h", "1.5"
StoreParameter "er", "2.2"
Solver.FrequencyRange "3.5", "6.2"
' F4BME220 dual-polarized cross-shaped patch, gain 12.15 dBi, S11 -24.5 dB, bandwidth 420 MHz
`;
    return importFiles([new File([macro], "4.8GHz_cross_patch_F4BME220.bas", { type: "text/plain" })], true);
  };

  return (
    <>
      <input
        type="file"
        ref={input}
        hidden
        multiple
        accept=".s1p,.s2p,.s3p,.s4p,.csv,.txt,.dat,.touchstone,.jpg,.jpeg,.png,.webp,.bmp,.gif,.cst,.bas,.mcs,.mod,.pdf,.step,.stp,.stl,.dxf,.m,.mat,.fig,.py,.ipynb,.aedt,.hfss"
        onChange={(e) => {
          if (e.target.files) void importFiles(e.target.files);
          e.target.value = "";
        }}
      />
      <PageHeading
        title="File Analyzer"
        description="Deep multi-port RF analyzer (S11, S12, S21, S22, full radiation parameters, Q-factors, 3D pattern, prototype & chatbot). Independent of Studio/Designer."
      >
        <button className="btn" onClick={tryCstSample}>
          <FileCode2 />
          Sample CST
        </button>
        <button className="btn" onClick={trySample}>
          Try sweep
          <ArrowRight />
        </button>
        <button className="btn accent" onClick={browse}>
          <Upload />
          Import Files
        </button>
      </PageHeading>
      {error && <div className="error-message">{error}</div>}
      <div className={active ? "analyzer-layout" : ""}>
        <aside className="files-panel">
          <button
            className={`panel file-target ${active ? "short" : ""} ${drag ? "drag" : ""}`}
            onClick={browse}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              void importFiles(e.dataTransfer.files);
            }}
          >
            <span className="target-icon">{active ? <Plus size={22} /> : <CloudUpload size={32} />}</span>
            <b>{drag ? "Release to import" : active ? "Add more files" : "Drop antenna images, PDFs, screenshots or CST files"}</b>
            {!active && (
              <>
                <span>
                  or <strong>browse files</strong> · paste any screenshot with <strong>Ctrl+V</strong>
                </span>
                <small>JPG, PNG, WEBP, PDF, CST, BAS, S1P/S2P/S3P, CSV, MATLAB (.m), Python (.py), STEP</small>
              </>
            )}
          </button>
          {files.length > 0 && (
            <div className="panel file-list">
              <h2>
                Files <span>{files.length}</span>
              </h2>
              {files.map((f) => (
                <div key={f.key} className={active === f ? "file-row selected" : "file-row"}>
                  <button className="file-item" onClick={() => setSelected(f.key)} title={f.file.name}>
                    {f.preview ? (
                      <Image unoptimized width={35} height={35} alt="" src={f.preview} />
                    ) : f.error ? (
                      <CircleAlert className="error-message" />
                    ) : f.report ? (
                      <FileText />
                    ) : (
                      <Loader2 className="spinning" />
                    )}
                    <span>
                      <b>{f.file.name}</b>
                      <small>
                        {(f.file.size / 1024).toFixed(1)} KB ·{" "}
                        {f.error ? "Error" : f.report ? `${f.report.detectedFreq.toFixed(2)} GHz` : "Analyzing"}
                      </small>
                    </span>
                  </button>
                  <button
                    title="Remove file"
                    aria-label={`Remove ${f.file.name}`}
                    className="icon-btn"
                    onClick={() => remove(f)}
                  >
                    <X size={15} />
                  </button>
                </div>
              ))}
            </div>
          )}
          {active?.preview && (
            <div className="panel file-preview">
              <a href={active.preview} target="_blank" rel="noreferrer">
                <Image unoptimized width={600} height={400} src={active.preview} alt={active.file.name} />
              </a>
              {active.extracted?.imageFeatures && (
                <div className="img-meta-strip">
                  <span>{active.extracted.imageFeatures.imageKindLabel}</span>
                  <span>
                    {active.extracted.imageFeatures.width}×{active.extracted.imageFeatures.height}px
                  </span>
                </div>
              )}
              {active.plotTrace?.detected && (
                <div className="img-meta-strip" style={{ color: "#63d9a3" }}>
                  <span>{active.plotTrace.traceColor} curve dip</span>
                  <span>{((active.plotTrace.xDipNorm ?? 0) * 100).toFixed(1)}% X</span>
                </div>
              )}
            </div>
          )}
        </aside>
        {active ? (
          <div className="report-stack">
            {active.report ? (
              <AnalyzerReport
                key={active.key}
                file={active.file}
                preview={active.preview}
                sample={!!active.sample}
                extracted={active.extracted}
                plotTrace={active.plotTrace}
                prediction={active.prediction}
                multiPort={active.multiPort || []}
                forwardPred={active.forwardPred}
                freqSource={active.freqSource}
                onUpdateDesign={(nextDesign, nextSource, fPred, s11Override) =>
                  updateItemDesign(active.key, nextDesign, nextSource, fPred, s11Override)
                }
                onAsk={onAsk}
                report={active.report}
                onDesign={onDesign}
                onTool={onTool}
                onMatlabScript={onMatlabScript}
                onModels={onModels}
                notify={notify}
              />
            ) : active.error ? (
              <div className="panel empty-state">
                <CircleAlert />
                <h2>Couldn’t read {active.file.name}</h2>
                <p>{active.error}</p>
                <button className="btn" onClick={browse}>
                  Choose another file
                </button>
              </div>
            ) : (
              <div className="panel empty-state">
                <Loader2 className="spinning" />
                <h2>Analyzing {active.file.name}</h2>
                <p>Running real CST+openEMS ML v4 (f0/BW) + analytical EM parameters…</p>
              </div>
            )}
          </div>
        ) : (
          <div className="analyzer-examples">
            <article className="panel block-panel">
              <ImageIcon />
              <h2>Photos, screenshots &amp; OCR</h2>
              <p>
                Drop JPEG/PNG/WEBP or press <b>Ctrl+V</b>. Digitizes S11 curves, reads plot axes &amp; labels via
                in-browser OCR, and supports optional Gemini/GLM cloud vision.
              </p>
            </article>
            <article className="panel block-panel">
              <Activity />
              <h2>Full S11, S12, S21 &amp; S22</h2>
              <p>
                Multi-port reflection, isolation &amp; mutual coupling curves, VSWR (Ports 1 &amp; 2), |Γ|, phase,
                impedance R+jX, Smith Chart &amp; −10/−6 dB bandwidths.
              </p>
            </article>
            <article className="panel block-panel">
              <Box />
              <h2>In-depth radiation &amp; Q-factors</h2>
              <p>
                Directivity, IEEE/Realized Gain, E/H-plane HPBW, F/B, SLL, Axial Ratio, XPD, effective aperture,
                Fraunhofer far-field distance, and Qr/Qd/Qc/Qsw/Qt.
              </p>
            </article>
            <article className="panel block-panel">
              <FileText />
              <h2>PDF, CST &amp; Touchstone</h2>
              <p>
                Parses S1P/S2P/S3P/CSV sweeps, PDF text, CST macros (.bas/.mcs), and binary .cst metadata — completely
                independent of Studio/Designer.
              </p>
            </article>
            <article className="panel block-panel">
              <ClipboardPaste />
              <h2>Real EM Forward NN (W×L → f0)</h2>
              <p>
                Trained strictly on real full-wave simulations (1,037 clean CST MWS + 2,051 openEMS FDTD, 0 synthetic
                rows) with 0.59% unseen-width error vs 3.91% Balanis (0.16% with CST inset dims).
              </p>
            </article>
            <article className="panel block-panel">
              <FileCode2 />
              <h2>Prototype blueprint &amp; chatbot</h2>
              <p>
                Scaled Top PCB &amp; Stackup SVG, Hammerstad-Jensen 50 Ω feed width, BOM, CST `.bas` macro, and an
                embedded RF chatbot covering every parameter.
              </p>
            </article>
          </div>
        )}
      </div>
    </>
  );
}
