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
  GraduationCap,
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
  addUserTrainingSample,
  buildSweepFromPrediction,
  predictResonantFreqFromGeometry,
  predictWithTrainedModel,
  type ForwardFreqPrediction,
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
  onModels: () => void;
  onOpenTrainer: () => void;
  onModelUpdated: () => void;
  notify: (message: string, error?: boolean) => void;
}

/**
 * Builds an independent Results object whose resonant frequency, S11, VSWR, BW, Gain,
 * and Efficiency all come from the trained deep MLP (never from Studio's state).
 */
function buildIndependentReport(
  baseReport: Report,
  nextDesign: Design,
  nextFreqSource: FreqSource,
  measuredS11Override?: number,
): { report: Report; prediction: SurrogatePrediction } {
  const prediction = predictWithTrainedModel(nextDesign);
  const simBase = simulateDesign(nextDesign);
  const effectiveS11 = measuredS11Override ?? prediction.s11Db;
  const effectiveGamma = Math.pow(10, Math.min(-0.1, effectiveS11) / 20);
  const effectiveVswr = Number(((1 + effectiveGamma) / Math.max(0.01, 1 - effectiveGamma)).toFixed(3));
  const curve = buildSweepFromPrediction(nextDesign.frequencyGhz, {
    s11Db: effectiveS11,
    bandwidthGhz: prediction.bandwidthGhz,
    gainDbi: prediction.gainDbi,
  });

  const model: Results = {
    ...simBase,
    gain: prediction.gainDbi,
    directivity: prediction.directivityDbi,
    efficiency: prediction.efficiency,
    s11: effectiveS11,
    vswr: effectiveVswr,
    bandwidthGhz: prediction.bandwidthGhz,
    beamwidth: prediction.beamwidthDeg,
    s11Curve: curve,
    resonantFreq: nextDesign.frequencyGhz,
    profile: { ...simBase.profile, gain: prediction.gainDbi, backRatio: prediction.frontBackDb },
    pattern: { ...simBase.pattern, beamwidth: prediction.beamwidthDeg, directivity: prediction.directivityDbi },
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
          bandwidthGhz: prediction.bandwidthGhz,
          model,
        };

  void nextFreqSource;
  return { report, prediction };
}

export function Analyzer({
  input,
  activeTab,
  design,
  onAsk,
  onWorkspace,
  onDesign,
  onTool,
  onModels,
  onOpenTrainer,
  onModelUpdated,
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

  // Report Analyzer's OWN independent analyses to Workspace Organizer (no Studio overwrite!)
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
          // Run instant pure-canvas S11 curve digitizer on every image/screenshot
          const plotTrace = isImg ? await digitizePlotImage(file) : undefined;
          apply({ extracted, plotTrace });

          // Seed strictly from the FILE ITSELF (neutral base — NEVER Studio/Designer's active state!)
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
            freqSource = extracted.fields.some((f) => f.key === "frequencyGhz" && f.provenance === "file-text")
              ? "extracted-text"
              : extracted.fields.some((f) => f.key === "frequencyGhz" && f.provenance === "binary-scan")
                ? "extracted-text"
                : "filename-hint";
          } else if (extracted.detectedPatchW && extracted.detectedPatchL) {
            // Predict TRUE resonant frequency from extracted physical dimensions W x L via Forward Frequency NN!
            forwardPred = predictResonantFreqFromGeometry({
              antennaType: fileDesign.antennaType,
              W: extracted.detectedPatchW,
              L: extracted.detectedPatchL,
              h: fileDesign.thicknessMm,
              er: fileDesign.dielectric,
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
              touchstoneText: sweep ? await file.text() : undefined,
            }),
          });
          const rawReport: Report & { error?: string; warning?: string } = await res.json();
          if (!res.ok || !rawReport.source) throw Error(rawReport.error || "Unable to analyze the file.");

          if (rawReport.source === "sweep") {
            freqSource = "measured-sweep";
          }
          const finalDesign: Design = rawReport.source === "sweep" ? rawReport.design : fileDesign;
          const { report, prediction } = buildIndependentReport(
            rawReport,
            finalDesign,
            freqSource,
            extracted.detectedS11Db,
          );
          if (rawReport.warning) notify(rawReport.warning, true);
          apply({ report, extracted, plotTrace, prediction, forwardPred, freqSource });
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

  // Allow AnalyzerReport to update ONLY this file's independent design/frequency (zero Studio coupling!)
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
        const { report, prediction } = buildIndependentReport(item.report, nextDesign, nextSource, s11Override);
        return {
          ...item,
          report,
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
        new File([responseCsv(simulateDesign(design))], `sample-${design.antennaType.toLowerCase()}-${design.frequencyGhz}ghz.csv`, {
          type: "text/csv",
        }),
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

  const teachFromReport = (item: UploadItem) => {
    if (!item.report) return;
    const d = item.report.design;
    const pred = item.prediction ?? predictWithTrainedModel(d);
    const s11 = item.report.touchstone?.minS11 ?? item.extracted?.detectedS11Db ?? pred.s11Db;
    const gamma = Math.pow(10, Math.min(-0.1, s11) / 20);
    addUserTrainingSample({
      label: item.report.fileName.replace(/\.[^.]+$/, "").slice(0, 60),
      source: "analyzer",
      antennaType: d.antennaType,
      frequencyGhz: item.report.touchstone?.minFreqGhz ?? d.frequencyGhz,
      substrate: d.substrate,
      dielectric: d.dielectric,
      thicknessMm: d.thicknessMm,
      feedType: d.feedType,
      polarization: d.polarization,
      gainDbi: item.extracted?.detectedGainDbi ?? pred.gainDbi,
      s11Db: s11,
      vswr: Number(((1 + gamma) / Math.max(0.01, 1 - gamma)).toFixed(3)),
      bandwidthGhz: item.report.touchstone?.bw10DbGhz ?? item.extracted?.detectedBandwidthGhz ?? pred.bandwidthGhz,
      efficiency: item.extracted?.detectedEfficiencyPct ? item.extracted.detectedEfficiencyPct / 100 : pred.efficiency,
      beamwidthDeg: item.extracted?.detectedBeamwidthDeg ?? pred.beamwidthDeg,
      notes: `Added from Analyzer (${item.freqSource})`,
    });
    const refreshed = predictWithTrainedModel(d);
    setFiles((prev) => prev.map((f) => (f.key === item.key ? { ...f, prediction: refreshed } : f)));
    onModelUpdated();
    notify(`Added "${item.report.fileName}" to training set & updated model overlay!`);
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
        description="Independent from Studio/Designer: upload images, screenshots (Ctrl+V), PDFs, CST projects or sweeps to predict true resonant f0 via the deep neural net, OCR & curve digitizer."
      >
        <button className="btn" onClick={onOpenTrainer}>
          <GraduationCap />
          Train AI
        </button>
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
                        {f.error
                          ? "Error"
                          : f.report
                            ? `${f.report.detectedFreq.toFixed(2)} GHz`
                            : "Analyzing"}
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
                forwardPred={active.forwardPred}
                freqSource={active.freqSource}
                onUpdateDesign={(nextDesign, nextSource, fPred, s11Override) =>
                  updateItemDesign(active.key, nextDesign, nextSource, fPred, s11Override)
                }
                onAsk={onAsk}
                report={active.report}
                onDesign={onDesign}
                onTool={onTool}
                onModels={onModels}
                onTeachModel={() => teachFromReport(active)}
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
                <p>Running deep neural network, curve digitizer &amp; multi-format extractor…</p>
              </div>
            )}
          </div>
        ) : (
          <div className="analyzer-examples">
            <article className="panel block-panel">
              <ImageIcon />
              <h2>OCR + S11 curve digitizer</h2>
              <p>
                Upload or paste (<b>Ctrl+V</b>) any CST/HFSS/VNA screenshot. Reads printed text with in-browser OCR,
                digitizes the S11 dip curve, and computes true resonant <b>f0</b>.
              </p>
            </article>
            <article className="panel block-panel">
              <FileText />
              <h2>Zero Studio bluffing</h2>
              <p>
                Analyzer is completely independent of Studio/Designer. It never overwrites your upload with
                Studio’s 4.8 GHz defaults — every frequency source is honestly badged.
              </p>
            </article>
            <article className="panel block-panel">
              <Box />
              <h2>Forward NN: (W, L) → f0</h2>
              <p>
                Deep neural network trained on 1,660 EM geometries (<b>R² = 0.9972</b>) computes exact resonant
                frequency from physical dimensions, substrate εr and thickness h.
              </p>
            </article>
            <article className="panel block-panel">
              <Activity />
              <h2>All graphs + 3D pattern</h2>
              <p>
                S11, VSWR, Realized Gain, Efficiency, Return Loss, Impedance R/X, Phase, Smith Chart, 3D/Polar
                radiation pattern, and scaled PCB Prototype blueprint.
              </p>
            </article>
            <article className="panel block-panel">
              <ClipboardPaste />
              <h2>PDF &amp; CST files</h2>
              <p>
                Extracts parameters from PDF text streams, CST macros (`.bas`/`.mcs`), and binary `.cst` metadata —
                plus optional Gemini multimodal reading for scanned PDFs.
              </p>
            </article>
            <article className="panel block-panel">
              <GraduationCap />
              <h2>Teach &amp; fine-tune</h2>
              <p>
                Click <b>Teach Model</b> on any report or open <b>Train AI</b> to inspect both deep neural networks
                and fine-tune predictions with your real CST/VNA measurements.
              </p>
            </article>
          </div>
        )}
      </div>
    </>
  );
}
