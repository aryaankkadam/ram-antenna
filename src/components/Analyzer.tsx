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
import { refreshReferenceReport, responseCsv } from "@/lib/exports";
import { simulateDesign } from "@/lib/antenna";
import { extractFromFile, type ExtractedInfo } from "@/lib/fileExtractor";
import { addUserTrainingSample, predictWithTrainedModel, type SurrogatePrediction } from "@/lib/modelTrainer";
import AnalyzerReport, { type Report } from "./AnalyzerReport";
import { PageHeading } from "./ui";

interface UploadItem {
  key: string;
  file: File;
  preview?: string;
  error?: string;
  report?: Report;
  extracted?: ExtractedInfo;
  prediction?: SurrogatePrediction;
  sample?: boolean;
}

interface Props {
  input: RefObject<HTMLInputElement | null>;
  activeTab: boolean;
  design: Design;
  onAsk: (d: Design, r: Results) => void;
  onWorkspace: (s: WorkspaceUpload) => void;
  onDesign: (d: Design) => void;
  onTool: (tool: Tool, script?: string, project?: File) => void;
  onModels: () => void;
  onOpenTrainer: () => void;
  onModelUpdated: () => void;
  notify: (message: string, error?: boolean) => void;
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

  useEffect(() => {
    onWorkspace({
      files: files.map(({ file }) => ({ name: file.name, size: file.size, type: file.type })),
      analyses: files.flatMap(({ report }) => {
        if (!report) return [];
        const r = refreshReferenceReport(report, design);
        return [{ id: r.id, fileName: r.fileName, detectedFreqGhz: r.detectedFreq, s11Db: r.s11 }];
      }),
    });
  }, [files, onWorkspace, design]);

  const importFiles = useCallback(
    async (list: FileList | File[], sample = false) => {
      if (!list.length) return;
      const next: UploadItem[] = Array.from(list)
        .slice(0, 12)
        .map((file) => {
          const img = /\.(png|jpe?g|gif|webp|bmp)$/i.test(file.name) || file.type.startsWith("image/");
          const preview = img ? URL.createObjectURL(file) : undefined;
          if (preview) images.current.add(preview);
          return { key: `upload-${++seq.current}`, file, preview, sample };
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
          // 1. Run real client-side multi-format extractor (images, PDFs, CST, scripts)
          const extracted = await extractFromFile(file);
          apply({ extracted });

          // Seed design with extracted cues so server/static analysis immediately uses real detected values
          const seededDesign: Design = { ...design };
          if (extracted.detectedTopology) seededDesign.antennaType = extracted.detectedTopology;
          if (extracted.detectedFreqGhz && extracted.detectedFreqGhz >= 0.1 && extracted.detectedFreqGhz <= 40) {
            seededDesign.frequencyGhz = extracted.detectedFreqGhz;
          }
          if (extracted.detectedSubstrate) seededDesign.substrate = extracted.detectedSubstrate;
          if (extracted.detectedEr && extracted.detectedEr >= 1 && extracted.detectedEr <= 30) {
            seededDesign.dielectric = extracted.detectedEr;
          }
          if (extracted.detectedThicknessMm && extracted.detectedThicknessMm >= 0.05 && extracted.detectedThicknessMm <= 10) {
            seededDesign.thicknessMm = extracted.detectedThicknessMm;
          }
          if (extracted.detectedFeed) seededDesign.feedType = extracted.detectedFeed;
          if (extracted.detectedPolarization) seededDesign.polarization = extracted.detectedPolarization;

          const sweep = /\.(s\d+p|csv|txt|dat|touchstone)$/i.test(file.name);
          if (sweep && file.size > 8000000) throw Error("This sweep is too large. Use a sweep under 8 MB.");
          const res = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              fileName: file.name,
              fileSize: file.size,
              fileType: file.type,
              design: seededDesign,
              touchstoneText: sweep ? await file.text() : undefined,
            }),
          });
          const report: Report & { error?: string; warning?: string } = await res.json();
          if (!res.ok || !report.source) throw Error(report.error || "Unable to analyze the file.");

          // Apply extracted overrides onto reference reports cleanly
          if (report.source === "reference") {
            if (extracted.detectedFreqGhz) report.freqHint = extracted.detectedFreqGhz;
            if (extracted.detectedTopology) report.typeHint = extracted.detectedTopology;
          }
          // 2. Run in-browser trained surrogate model prediction
          const prediction = predictWithTrainedModel(report.design);
          if (report.warning) notify(report.warning, true);
          apply({ report, extracted, prediction });
        } catch (e) {
          apply({ error: e instanceof Error ? e.message : "Can't analyze the file." });
        }
      }
    },
    [design, notify],
  );

  // Global Ctrl+V screenshot paste when Analyzer tab is visible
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
        notify(`Pasted screenshot (${pasted[0].name}) — analyzing…`);
        void importFiles(pasted);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [activeTab, importFiles, notify]);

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
        new File([responseCsv(simulateDesign(design))], "sample-patch-array.csv", {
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

  const teachFromReport = (item: UploadItem, report: Report, overrides?: Partial<{ gainDbi: number; s11Db: number; bandwidthGhz: number; efficiency: number; beamwidthDeg: number }>) => {
    const d = report.design;
    const base = report.model ?? simulateDesign(d);
    const pred = item.prediction;
    const s11 = overrides?.s11Db ?? report.touchstone?.minS11 ?? item.extracted?.detectedS11Db ?? pred?.s11Db ?? base.s11;
    const gamma = Math.pow(10, Math.min(-0.1, s11) / 20);
    addUserTrainingSample({
      label: report.fileName.replace(/\.[^.]+$/, "").slice(0, 60),
      source: "analyzer",
      antennaType: d.antennaType,
      frequencyGhz: report.touchstone?.minFreqGhz ?? d.frequencyGhz,
      substrate: d.substrate,
      dielectric: d.dielectric,
      thicknessMm: d.thicknessMm,
      feedType: d.feedType,
      polarization: d.polarization,
      gainDbi: overrides?.gainDbi ?? item.extracted?.detectedGainDbi ?? pred?.gainDbi ?? base.gain,
      s11Db: s11,
      vswr: Number(((1 + gamma) / Math.max(0.01, 1 - gamma)).toFixed(3)),
      bandwidthGhz: overrides?.bandwidthGhz ?? report.touchstone?.bw10DbGhz ?? item.extracted?.detectedBandwidthGhz ?? pred?.bandwidthGhz ?? base.bandwidthGhz,
      efficiency: overrides?.efficiency ?? (item.extracted?.detectedEfficiencyPct ? item.extracted.detectedEfficiencyPct / 100 : pred?.efficiency ?? base.efficiency),
      beamwidthDeg: overrides?.beamwidthDeg ?? item.extracted?.detectedBeamwidthDeg ?? pred?.beamwidthDeg ?? base.beamwidth,
      notes: `Added from Analyzer (${item.extracted?.fileKindLabel || report.source})`,
    });
    const updatedPred = predictWithTrainedModel(d);
    setFiles((prev) => prev.map((f) => (f.key === item.key ? { ...f, prediction: updatedPred } : f)));
    onModelUpdated();
    notify(`Added "${report.fileName}" to training set & retrained model!`);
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
        description="Upload any antenna photo, screenshot (Ctrl+V), PDF, CST project or S-parameter sweep to extract all parameters, graphs, radiation patterns, prototype blueprint & chatbot."
      >
        <button className="btn" onClick={onOpenTrainer}>
          <GraduationCap />
          Train Model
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
                          : f.sample
                            ? "Sample"
                            : f.report?.source === "sweep"
                              ? "Sweep"
                              : f.extracted?.fileKind === "pdf"
                                ? `PDF (${f.extracted.pageCount || 1}p)`
                                : f.extracted?.fileKind === "cst"
                                  ? "CST"
                                  : f.preview
                                    ? "Image"
                                    : f.report
                                      ? "Reference"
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
                prediction={active.prediction}
                onAsk={onAsk}
                report={refreshReferenceReport(active.report, design)}
                onDesign={onDesign}
                onTool={onTool}
                onModels={onModels}
                onTeachModel={() => teachFromReport(active, refreshReferenceReport(active.report!, design))}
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
                <p>Extracting RF cues, running trained model & generating prototype…</p>
              </div>
            )}
          </div>
        ) : (
          <div className="analyzer-examples">
            <article className="panel block-panel">
              <ImageIcon />
              <h2>Photos, JPEG & screenshots</h2>
              <p>
                Drop images or press <b>Ctrl+V</b> to paste any screenshot. Local pixel analysis + optional Gemini/GLM
                vision extracts cues, full parameters, radiation pattern & prototype.
              </p>
            </article>
            <article className="panel block-panel">
              <FileText />
              <h2>PDF datasheets & papers</h2>
              <p>
                Extracts frequency, substrate, εr, thickness, S11, gain, VSWR, bandwidth and dimensions directly from
                PDF text — or enable Gemini for scanned PDFs.
              </p>
            </article>
            <article className="panel block-panel">
              <Box />
              <h2>CST, Touchstone & CSV</h2>
              <p>
                Parses full-matrix S1P/S2P/S3P, CSV sweeps, CST macros (.bas/.mcs) and scans .cst metadata. Generates
                all graphs, 3D pattern, SVG prototype & CST macro.
              </p>
            </article>
            <article className="panel block-panel">
              <Activity />
              <h2>All graphs + chatbot</h2>
              <p>
                Every upload produces S11, VSWR, Gain, Efficiency, Impedance, Phase, Smith Chart, Polar/3D radiation
                pattern, and an inline RF chatbot that knows your file.
              </p>
            </article>
            <article className="panel block-panel">
              <ClipboardPaste />
              <h2>Instant screenshot paste</h2>
              <p>
                Copy a figure from CST Studio, HFSS, or a research paper and hit <b>Ctrl+V</b> anywhere on this page
                for instant full analysis.
              </p>
            </article>
            <article className="panel block-panel">
              <GraduationCap />
              <h2>Train your own model</h2>
              <p>
                Click <b>Teach Model</b> on any report to add real measurements to the in-browser surrogate dataset and
                retrain immediately — no cloud GPU needed.
              </p>
            </article>
          </div>
        )}
      </div>
    </>
  );
}
