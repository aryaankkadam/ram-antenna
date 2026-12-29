"use client";

import { useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Database,
  Download,
  GraduationCap,
  Plus,
  RefreshCw,
  RotateCcw,
  Ruler,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { simulateDesign } from "@/lib/antenna";
import {
  addUserTrainingSample,
  clearUserTrainingSamples,
  describeFeatures,
  exportTrainingDatasetCsv,
  getOrTrainModel,
  loadUserTrainingSamples,
  parseTrainingDataset,
  predictResonantFreqFromGeometry,
  predictWithTrainedModel,
  removeUserTrainingSample,
  saveUserTrainingSamples,
} from "@/lib/modelTrainer";
import { ANTENNAS, downloadText, FEEDS, MATERIALS, materialOf, POLARIZATIONS, type Design } from "@/lib/studio";
import { PageHeading, PanelHeading } from "./ui";

interface Props {
  currentDesign: Design;
  version: number;
  onModelUpdated: () => void;
  onOpenAnalyzer: () => void;
  notify: (msg: string, error?: boolean) => void;
}

export function ModelTrainerPanel({ currentDesign, version, onModelUpdated, onOpenAnalyzer, notify }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [localVersion, setLocalVersion] = useState(0);
  const [search, setSearch] = useState("");
  const [sourceFilter, setSourceFilter] = useState<"all" | "user">("all");

  // New training sample form
  const [label, setLabel] = useState("");
  const [antennaType, setAntennaType] = useState(currentDesign.antennaType);
  const [frequencyGhz, setFrequencyGhz] = useState(String(currentDesign.frequencyGhz));
  const [substrate, setSubstrate] = useState(currentDesign.substrate);
  const [dielectric, setDielectric] = useState(String(currentDesign.dielectric));
  const [thicknessMm, setThicknessMm] = useState(String(currentDesign.thicknessMm));
  const [feedType, setFeedType] = useState(currentDesign.feedType);
  const [polarization, setPolarization] = useState(currentDesign.polarization);
  const [gainDbi, setGainDbi] = useState("7.2");
  const [s11Db, setS11Db] = useState("-22.5");
  const [bandwidthMhz, setBandwidthMhz] = useState("150");
  const [efficiencyPct, setEfficiencyPct] = useState("86");
  const [beamwidthDeg, setBeamwidthDeg] = useState("72");
  // Interactive Forward Frequency NN tester
  const [fwType, setFwType] = useState("Patch");
  const [fwW, setFwW] = useState("37.3");
  const [fwL, setFwL] = useState("28.8");
  const [fwH, setFwH] = useState("1.6");
  const [fwEr, setFwEr] = useState("4.4");
  const forwardCheck = useMemo(() => {
    const W = Number(fwW), L = Number(fwL), h = Number(fwH), er = Number(fwEr);
    if (W > 0.2 && L > 0.2 && h > 0.05 && er >= 1) {
      return predictResonantFreqFromGeometry({ antennaType: fwType, W, L, h, er });
    }
    return null;
  }, [fwType, fwW, fwL, fwH, fwEr]);

  const { model, samples } = useMemo(() => {
    void version;
    void localVersion;
    return getOrTrainModel(localVersion > 0);
  }, [version, localVersion]);

  const sandboxBase = useMemo(() => simulateDesign(currentDesign), [currentDesign]);
  void describeFeatures;
  const sandboxPred = useMemo(() => {
    void version;
    void localVersion;
    return predictWithTrainedModel(currentDesign);
  }, [currentDesign, version, localVersion]);

  const topoChartData = useMemo(
    () =>
      Object.entries(model.topologyCounts)
        .map(([name, count]) => ({ name, count }))
        .sort((a, b) => b.count - a.count),
    [model.topologyCounts],
  );

  const filteredSamples = useMemo(() => {
    const q = search.trim().toLowerCase();
    return samples.filter((s) => {
      if (sourceFilter === "user" && s.source === "base") return false;
      if (!q) return true;
      return `${s.label} ${s.antennaType} ${s.substrate} ${s.frequencyGhz}`.toLowerCase().includes(q);
    });
  }, [samples, search, sourceFilter]);

  const retrain = (msg: string) => {
    setLocalVersion((v) => v + 1);
    onModelUpdated();
    notify(msg);
  };

  const prefillFromStudio = () => {
    setLabel(`${currentDesign.name} (Measured)`);
    setAntennaType(currentDesign.antennaType);
    setFrequencyGhz(String(currentDesign.frequencyGhz));
    setSubstrate(currentDesign.substrate);
    setDielectric(String(currentDesign.dielectric));
    setThicknessMm(String(currentDesign.thicknessMm));
    setFeedType(currentDesign.feedType);
    setPolarization(currentDesign.polarization);
    setGainDbi(String(sandboxBase.gain));
    setS11Db(String(sandboxBase.s11));
    setBandwidthMhz(String(Number((sandboxBase.bandwidthGhz * 1000).toFixed(1))));
    setEfficiencyPct(String(Number((sandboxBase.efficiency * 100).toFixed(1))));
    setBeamwidthDeg(String(sandboxBase.beamwidth));
    notify("Pre-filled from active Studio design — enter your real CST/VNA values and click Add & Retrain.");
  };

  const submitSample = (e: React.FormEvent) => {
    e.preventDefault();
    const f = Number(frequencyGhz);
    const er = Number(dielectric);
    const h = Number(thicknessMm);
    const g = Number(gainDbi);
    const s11 = Number(s11Db);
    const bwMhz = Number(bandwidthMhz);
    const effPct = Number(efficiencyPct);
    const beam = Number(beamwidthDeg);
    if (!Number.isFinite(f) || f < 0.1 || f > 40) {
      notify("Frequency must be between 0.1 and 40 GHz.", true);
      return;
    }
    const s11Safe = s11 > 0 ? -s11 : s11;
    const gamma = Math.pow(10, Math.min(-0.1, s11Safe) / 20);
    addUserTrainingSample({
      label: label.trim() || `${antennaType} ${f}GHz (${substrate})`,
      source: "user",
      antennaType,
      frequencyGhz: f,
      substrate,
      dielectric: Number.isFinite(er) ? er : 4.4,
      thicknessMm: Number.isFinite(h) ? h : 1.6,
      feedType,
      polarization,
      gainDbi: Number.isFinite(g) ? g : sandboxBase.gain,
      s11Db: Number.isFinite(s11Safe) ? s11Safe : -18,
      vswr: Number(((1 + gamma) / Math.max(0.01, 1 - gamma)).toFixed(3)),
      bandwidthGhz: Number.isFinite(bwMhz) && bwMhz > 0 ? Number((bwMhz / 1000).toFixed(4)) : 0.1,
      efficiency: Number.isFinite(effPct) ? Math.min(0.99, Math.max(0.1, effPct / 100)) : 0.85,
      beamwidthDeg: Number.isFinite(beam) ? beam : 70,
    });
    setLabel("");
    retrain("Sample added & surrogate model retrained!");
  };

  const handleImport = async (file: File) => {
    try {
      const text = await file.text();
      const imported = parseTrainingDataset(text, file.name);
      if (!imported.length) throw new Error("No valid training rows found. Include a frequencyGhz column.");
      const existing = loadUserTrainingSamples();
      saveUserTrainingSamples([...imported, ...existing]);
      retrain(`Imported ${imported.length} training sample(s) & retrained model!`);
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not import dataset.", true);
    }
  };

  return (
    <>
      <input
        ref={fileRef}
        type="file"
        hidden
        accept=".csv,.json"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleImport(f);
          e.target.value = "";
        }}
      />

      <PageHeading
        title="Model Trainer · Deep RF Neural Nets"
        description="Two real offline-trained SiLU MLPs (4,132 independent EM samples + 18 reference benchmarks) running natively in your browser, plus live user fine-tuning for custom CST/VNA measurements."
      >
        <button className="btn" onClick={() => fileRef.current?.click()}>
          <Upload />
          Import CSV / JSON
        </button>
        <button
          className="btn"
          onClick={() => downloadText("ram-antenna-dataset.csv", exportTrainingDatasetCsv(samples), "text/csv")}
        >
          <Download />
          Export Dataset
        </button>
        <button className="btn accent" onClick={() => retrain("Re-synced model overlay!")}>
          <RefreshCw />
          Refresh Model
        </button>
      </PageHeading>

      {/* Model status KPIs */}
      <div className="panel report-stats field-metrics kpi-strip-6">
        {[
          ["Perf Dataset", String(model.perfDatasetSize), "rows"],
          ["Freq Dataset", String(model.freqDatasetSize), "rows"],
          ["Freq NN R²", model.freqNetR2.toFixed(4), "test"],
          ["Perf NN R²", model.overallR2.toFixed(3), "test"],
          ["Freq MAE", model.freqNetMaeGhz.toFixed(3), "GHz"],
          ["Your Samples", String(model.userSamples), "fine-tune"],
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

      {/* Live Test Bench for Forward Resonant Frequency NN */}
      <section className="panel block-panel">
        <PanelHeading title="Forward Resonant Frequency NN Tester · (W, L, h, εr) → f0" icon={Ruler}>
          <span className="tag ok">15 → 64 → 48 → 3 · Test R² = {model.freqNetR2.toFixed(4)}</span>
        </PanelHeading>
        <div className="independent-inputs">
          <label>
            <span>Topology</span>
            <select value={fwType} onChange={(e) => setFwType(e.target.value)}>
              {["Patch", "Array", "Custom", "Dipole", "Monopole", "Yagi", "Loop"].map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Width / Span W (mm)</span>
            <input type="number" step="any" value={fwW} onChange={(e) => setFwW(e.target.value)} />
          </label>
          <label>
            <span>Length L (mm)</span>
            <input type="number" step="any" value={fwL} onChange={(e) => setFwL(e.target.value)} />
          </label>
          <label>
            <span>Thickness h (mm)</span>
            <input type="number" step="any" value={fwH} onChange={(e) => setFwH(e.target.value)} />
          </label>
          <label>
            <span>Permittivity εr</span>
            <input type="number" step="any" value={fwEr} onChange={(e) => setFwEr(e.target.value)} />
          </label>
        </div>
        {forwardCheck && (
          <div className="cue-pills" style={{ marginTop: 12 }}>
            <div className="cue-pill">
              <small>NN Predicted f0</small>
              <b className="mono">{forwardCheck.resonantFreqGhz} GHz</b>
            </div>
            <div className="cue-pill">
              <small>Balanis Cavity f0</small>
              <b className="mono">{forwardCheck.cavityFreqGhz} GHz</b>
            </div>
            <div className="cue-pill">
              <small>Effective εeff</small>
              <b className="mono">{forwardCheck.eEff}</b>
            </div>
            <div className="cue-pill">
              <small>Fringing ΔL</small>
              <b className="mono">{forwardCheck.dLMm} mm</b>
            </div>
            <div className="cue-pill">
              <small>Est. −10 dB BW</small>
              <b className="mono">{(forwardCheck.bandwidthGhz * 1000).toFixed(1)} MHz</b>
            </div>
            <div className="cue-pill">
              <small>Est. Min S11</small>
              <b className="mono">{forwardCheck.s11Db} dB</b>
            </div>
          </div>
        )}
      </section>

      {/* Held-Out Test Metrics for BOTH neural networks */}
      <div className="proto-grid">
        <section className="panel block-panel">
          <PanelHeading title="Performance NN · Unseen Test Split (372)" icon={BrainCircuit}>
            <span className="tag ok">20 → 64 → 48 → 8</span>
          </PanelHeading>
          <div className="trainer-table-wrap">
            <table className="trainer-table">
              <thead>
                <tr>
                  <th>Target</th>
                  <th>Test R²</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                </tr>
              </thead>
              <tbody>
                {model.metrics.map((m) => (
                  <tr key={m.key}>
                    <td>
                      <b>{m.label}</b>
                    </td>
                    <td>
                      <span className={`tag ${m.r2 >= 0.9 ? "ok" : m.r2 >= 0.6 ? "warn" : ""}`}>
                        {m.r2.toFixed(4)}
                      </span>
                    </td>
                    <td className="mono">
                      {m.mae.toFixed(3)} {m.unit}
                    </td>
                    <td className="mono muted">{m.rmse.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Forward Freq NN · Unseen Test Split (249)" icon={BrainCircuit}>
            <span className="tag ok">15 → 64 → 48 → 3</span>
          </PanelHeading>
          <div className="trainer-table-wrap">
            <table className="trainer-table">
              <thead>
                <tr>
                  <th>Target</th>
                  <th>Test R²</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                </tr>
              </thead>
              <tbody>
                {model.freqMetrics.map((m) => (
                  <tr key={m.key}>
                    <td>
                      <b>{m.label}</b>
                    </td>
                    <td>
                      <span className={`tag ${m.r2 >= 0.9 ? "ok" : m.r2 >= 0.6 ? "warn" : ""}`}>
                        {m.r2.toFixed(4)}
                      </span>
                    </td>
                    <td className="mono">
                      {m.mae.toFixed(3)} {m.unit}
                    </td>
                    <td className="mono muted">{m.rmse.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="form-note" style={{ marginTop: 12 }}>
            Trained offline with <b>npm run train</b> (AdamW + Cosine Annealing + SiLU, best validation checkpoint).
            Weights stored in <code>src/lib/trainedWeights.json</code> (~72 KB).
          </p>
        </section>
      </div>

      {/* Real Epoch Loss Curves */}
      <div className="proto-grid">
        <section className="panel block-panel">
          <PanelHeading title="Performance NN · Epoch Loss Curve (MSE)" icon={Activity} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={model.lossCurve} margin={{ left: -16, right: 12, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} />
                <Legend />
                <Line dataKey="trainLoss" name="Train MSE" stroke="#66c9ff" strokeWidth={2} dot={false} />
                <Line dataKey="valLoss" name="Val MSE" stroke="#ff783c" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Forward Freq NN · Epoch Loss Curve (MSE)" icon={BarChart3} />
          <div className="mini-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={model.freqLossCurve} margin={{ left: -16, right: 12, top: 8, bottom: 0 }}>
                <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" stroke="#9899a1" fontSize={11} />
                <YAxis stroke="#9899a1" fontSize={11} />
                <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} />
                <Legend />
                <Line dataKey="trainLoss" name="Train MSE" stroke="#50d79b" strokeWidth={2} dot={false} />
                <Line dataKey="valLoss" name="Val MSE" stroke="#f2bd63" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Topology Coverage Bar Chart */}
      <section className="panel block-panel">
        <PanelHeading title="Reference Benchmarks by Topology" icon={BarChart3} />
        <div className="mini-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topoChartData} margin={{ left: -18, right: 12, top: 8, bottom: 0 }}>
              <CartesianGrid stroke="#2d3036" strokeDasharray="3 3" />
              <XAxis dataKey="name" stroke="#9899a1" fontSize={10} />
              <YAxis stroke="#9899a1" fontSize={11} />
              <Tooltip contentStyle={{ background: "#1b1d20", border: "1px solid #36383d", borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="count" name="Samples" fill="#ff783c" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Add Sample Form + Live Prediction Sandbox */}
      <div className="proto-grid">
        <section className="panel block-panel">
          <PanelHeading title="Add Real Measurement & Retrain" icon={GraduationCap}>
            <button type="button" className="link-btn" onClick={prefillFromStudio}>
              Use Studio Design
            </button>
          </PanelHeading>
          <form className="trainer-form" onSubmit={submitSample}>
            <label className="span-2">
              <span>Sample Label</span>
              <input
                value={label}
                onChange={(e) => setLabel(e.target.value)}
                placeholder="e.g. My CST 4.8 GHz Cross Patch"
              />
            </label>
            <label>
              <span>Antenna Type</span>
              <select value={antennaType} onChange={(e) => setAntennaType(e.target.value)}>
                {ANTENNAS.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Frequency (GHz)</span>
              <input type="number" step="any" min={0.1} max={40} value={frequencyGhz} onChange={(e) => setFrequencyGhz(e.target.value)} required />
            </label>
            <label>
              <span>Substrate</span>
              <select
                value={substrate}
                onChange={(e) => {
                  const m = materialOf(e.target.value);
                  setSubstrate(m.name);
                  setDielectric(String(m.er));
                  setThicknessMm(String(m.h));
                }}
              >
                {MATERIALS.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Dielectric (εr)</span>
              <input type="number" step="any" value={dielectric} onChange={(e) => setDielectric(e.target.value)} />
            </label>
            <label>
              <span>Thickness h (mm)</span>
              <input type="number" step="any" value={thicknessMm} onChange={(e) => setThicknessMm(e.target.value)} />
            </label>
            <label>
              <span>Feed Type</span>
              <select value={feedType} onChange={(e) => setFeedType(e.target.value)}>
                {FEEDS.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Polarization</span>
              <select value={polarization} onChange={(e) => setPolarization(e.target.value)}>
                {POLARIZATIONS.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Measured Gain (dBi)</span>
              <input type="number" step="any" value={gainDbi} onChange={(e) => setGainDbi(e.target.value)} />
            </label>
            <label>
              <span>Measured S11 (dB)</span>
              <input type="number" step="any" value={s11Db} onChange={(e) => setS11Db(e.target.value)} />
            </label>
            <label>
              <span>−10 dB BW (MHz)</span>
              <input type="number" step="any" value={bandwidthMhz} onChange={(e) => setBandwidthMhz(e.target.value)} />
            </label>
            <label>
              <span>Efficiency (%)</span>
              <input type="number" step="any" value={efficiencyPct} onChange={(e) => setEfficiencyPct(e.target.value)} />
            </label>
            <label>
              <span>HPBW (°)</span>
              <input type="number" step="any" value={beamwidthDeg} onChange={(e) => setBeamwidthDeg(e.target.value)} />
            </label>
            <div className="span-2 action-row" style={{ marginTop: 6 }}>
              <button type="submit" className="btn accent">
                <Plus />
                Add Sample &amp; Retrain Model
              </button>
              <button type="button" className="btn" onClick={onOpenAnalyzer}>
                Open File Analyzer
              </button>
            </div>
          </form>
        </section>

        <section className="panel block-panel">
          <PanelHeading title="Live Prediction Sandbox" icon={Sparkles}>
            <span className="tag ok">Conf {Math.round(sandboxPred.confidence * 100)}%</span>
          </PanelHeading>
          <p className="form-note" style={{ marginBottom: 14 }}>
            Comparing base analytical TLM vs your trained surrogate model on <b>{currentDesign.name}</b> (
            {currentDesign.antennaType} @ {currentDesign.frequencyGhz} GHz, {currentDesign.substrate}).
          </p>
          <table className="trainer-table">
            <thead>
              <tr>
                <th>Parameter</th>
                <th>Base TLM</th>
                <th>Trained Model</th>
                <th>Learned Δ</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Peak Gain (dBi)</td>
                <td className="mono">{sandboxBase.gain.toFixed(2)}</td>
                <td className="mono">
                  <b>{sandboxPred.gainDbi.toFixed(2)}</b>
                </td>
                <td className="mono">{sandboxPred.deltas.gainDbi >= 0 ? "+" : ""}{sandboxPred.deltas.gainDbi}</td>
              </tr>
              <tr>
                <td>Min S11 (dB)</td>
                <td className="mono">{sandboxBase.s11.toFixed(2)}</td>
                <td className="mono">
                  <b>{sandboxPred.s11Db.toFixed(2)}</b>
                </td>
                <td className="mono">{sandboxPred.deltas.s11Db >= 0 ? "+" : ""}{sandboxPred.deltas.s11Db}</td>
              </tr>
              <tr>
                <td>VSWR (:1)</td>
                <td className="mono">{sandboxBase.vswr.toFixed(3)}</td>
                <td className="mono">
                  <b>{sandboxPred.vswr.toFixed(3)}</b>
                </td>
                <td className="mono">{(sandboxPred.vswr - sandboxBase.vswr).toFixed(3)}</td>
              </tr>
              <tr>
                <td>−10 dB BW (MHz)</td>
                <td className="mono">{(sandboxBase.bandwidthGhz * 1000).toFixed(1)}</td>
                <td className="mono">
                  <b>{(sandboxPred.bandwidthGhz * 1000).toFixed(1)}</b>
                </td>
                <td className="mono">{sandboxPred.deltas.bandwidthGhz >= 0 ? "+" : ""}{(sandboxPred.deltas.bandwidthGhz * 1000).toFixed(1)}</td>
              </tr>
              <tr>
                <td>Efficiency (%)</td>
                <td className="mono">{(sandboxBase.efficiency * 100).toFixed(1)}</td>
                <td className="mono">
                  <b>{(sandboxPred.efficiency * 100).toFixed(1)}</b>
                </td>
                <td className="mono">{sandboxPred.deltas.efficiency >= 0 ? "+" : ""}{(sandboxPred.deltas.efficiency * 100).toFixed(1)}</td>
              </tr>
              <tr>
                <td>HPBW (°)</td>
                <td className="mono">{sandboxBase.beamwidth.toFixed(1)}</td>
                <td className="mono">
                  <b>{sandboxPred.beamwidthDeg.toFixed(1)}</b>
                </td>
                <td className="mono">{sandboxPred.deltas.beamwidthDeg >= 0 ? "+" : ""}{sandboxPred.deltas.beamwidthDeg}</td>
              </tr>
            </tbody>
          </table>
          <div style={{ marginTop: 14 }}>
            <small className="muted-label">Nearest training neighbors</small>
            <div className="cue-pills" style={{ marginTop: 6 }}>
              {sandboxPred.nearestSamples.map((n, i) => (
                <div className="cue-pill" key={i}>
                  <small>
                    {n.antennaType} · {n.frequencyGhz} GHz · d={n.distance}
                  </small>
                  <b>{n.label}</b>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Training Dataset Browser */}
      <section className="panel block-panel">
        <PanelHeading title={`Training Dataset (${filteredSamples.length} shown)`} icon={Database}>
          <div className="action-row" style={{ gap: 8 }}>
            <input
              placeholder="Filter dataset…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="dataset-search"
            />
            <select value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value as "all" | "user")} className="dataset-filter">
              <option value="all">All ({samples.length})</option>
              <option value="user">Custom only ({model.userSamples})</option>
            </select>
            {model.userSamples > 0 && (
              <button
                type="button"
                className="btn small-btn"
                onClick={() => {
                  clearUserTrainingSamples();
                  retrain("Cleared custom samples and restored base model.");
                }}
              >
                <RotateCcw size={14} />
                Reset
              </button>
            )}
          </div>
        </PanelHeading>
        <div className="trainer-table-wrap">
          <table className="trainer-table">
            <thead>
              <tr>
                <th>Label</th>
                <th>Source</th>
                <th>Type</th>
                <th>f0 (GHz)</th>
                <th>Substrate</th>
                <th>Gain</th>
                <th>S11</th>
                <th>BW (MHz)</th>
                <th>Eff</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {filteredSamples.slice(0, 60).map((s) => (
                <tr key={s.id}>
                  <td>{s.label}</td>
                  <td>
                    <span className={`tag ${s.source === "base" ? "" : "ok"}`}>{s.source}</span>
                  </td>
                  <td>{s.antennaType}</td>
                  <td className="mono">{s.frequencyGhz}</td>
                  <td>{s.substrate}</td>
                  <td className="mono">{s.gainDbi} dBi</td>
                  <td className="mono">{s.s11Db} dB</td>
                  <td className="mono">{(s.bandwidthGhz * 1000).toFixed(1)}</td>
                  <td className="mono">{(s.efficiency * 100).toFixed(0)}%</td>
                  <td>
                    {s.source !== "base" && (
                      <button
                        type="button"
                        className="icon-btn"
                        title="Delete sample"
                        onClick={() => {
                          removeUserTrainingSample(s.id);
                          retrain("Removed sample & retrained model.");
                        }}
                      >
                        <Trash2 size={14} />
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
