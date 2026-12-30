"use client";

import { useRef, useState } from "react";
import {
  CheckCircle2,
  ClipboardCheck,
  Code2,
  Download,
  DraftingCompass,
  FileCode2,
  Layers,
  Ruler,
  Wrench,
} from "lucide-react";
import type { ExtractedInfo } from "@/lib/fileExtractor";
import { buildPrototypeSpec, generateCstMacro } from "@/lib/prototype";
import { plotScript } from "@/lib/exports";
import { downloadText, fileSlug, ghz, type Design, type Results } from "@/lib/studio";
import { AntennaDiagram } from "./DesignLibrary";
import { PanelHeading, Segment, saveSvg } from "./ui";

type ViewMode = "matched" | "top" | "stackup" | "isometric";

function TopBlueprintSvg({
  svgRef,
  design,
  spec,
}: {
  svgRef: React.RefObject<SVGSVGElement | null>;
  design: Design;
  spec: ReturnType<typeof buildPrototypeSpec>;
}) {
  const isPatch = design.antennaType === "Patch";
  const isArray = design.antennaType === "Array";
  const isCross = design.antennaType === "Custom";

  // Scaled geometry within 560x340 blueprint viewport
  const bx = 135;
  const by = 46;
  const bw = 290;
  const bh = 232;
  const cx = bx + bw / 2;
  const cy = by + bh / 2;

  return (
    <svg
      ref={svgRef}
      viewBox="0 0 560 340"
      role="img"
      aria-label={`${design.name} fabrication top view blueprint`}
      className="blueprint-svg"
    >
      <defs>
        <pattern id="bp-grid" width="16" height="16" patternUnits="userSpaceOnUse">
          <path d="M16 0H0V16" fill="none" stroke="rgba(118,167,195,0.09)" strokeWidth="0.7" />
        </pattern>
        <linearGradient id="bp-cu" x1="0" y1="0" x2="1" y2="1">
          <stop stopColor="#ffca84" />
          <stop offset="0.5" stopColor="#ff8d44" />
          <stop offset="1" stopColor="#c75920" />
        </linearGradient>
        <marker id="arr" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 1 L7 4 L0 7 z" fill="#7ec3ff" />
        </marker>
      </defs>

      <rect width="560" height="340" rx="10" fill="#0f1216" />
      <rect width="560" height="340" rx="10" fill="url(#bp-grid)" />

      {/* Title block */}
      <text x="18" y="24" fill="#9fb0be" fontSize="10.5" fontFamily="monospace">
        TOP VIEW · {design.substrate.toUpperCase()} · εr={spec.er} · h={spec.thicknessMm} mm · Cu={spec.copperMm} mm
      </text>
      <text x="542" y="24" textAnchor="end" fill="#ff9a5b" fontSize="10.5" fontFamily="monospace">
        f0 = {ghz(spec.frequencyGhz)} GHz · λg = {spec.lambdaGMm} mm
      </text>

      {/* Dielectric board / ground plane */}
      <rect x={bx} y={by} width={bw} height={bh} rx="4" fill="#1e2d36" stroke="#6d8ea1" strokeWidth="1.5" />
      {/* Corner mounting holes */}
      {[
        [bx + 14, by + 14],
        [bx + bw - 14, by + 14],
        [bx + 14, by + bh - 14],
        [bx + bw - 14, by + bh - 14],
      ].map(([hx, hy], idx) => (
        <circle key={idx} cx={hx} cy={hy} r="4.5" fill="#0f1216" stroke="#8aa6b8" strokeWidth="1.2" />
      ))}

      {/* Copper radiator by topology */}
      {isPatch && (
        <g>
          {/* Main patch with inset notches */}
          <path
            d={`M${cx - 86} ${cy - 64} H${cx + 86} V${cy + 46} H${cx + 16} V${cy + 14} H${cx + 7} V${by + bh} H${cx - 7} V${cy + 14} H${cx - 16} V${cy + 46} H${cx - 86} Z`}
            fill="url(#bp-cu)"
            stroke="#ffd8a8"
            strokeWidth="1.2"
          />
          {/* SMA edge port */}
          <rect x={cx - 11} y={by + bh - 2} width="22" height="14" rx="2" fill="#c7b273" stroke="#f0e2a8" />
          {/* Dimension: Patch W */}
          <line x1={cx - 86} y1={cy - 78} x2={cx + 86} y2={cy - 78} stroke="#7ec3ff" markerStart="url(#arr)" markerEnd="url(#arr)" />
          <text x={cx} y={cy - 84} textAnchor="middle" fill="#7ec3ff" fontSize="11" fontFamily="monospace">
            W = {spec.patchW} mm
          </text>
          {/* Dimension: Patch L */}
          <line x1={cx + 100} y1={cy - 64} x2={cx + 100} y2={cy + 46} stroke="#7ec3ff" markerStart="url(#arr)" markerEnd="url(#arr)" />
          <text x={cx + 106} y={cy - 6} fill="#7ec3ff" fontSize="11" fontFamily="monospace">
            L = {spec.patchL}
          </text>
          {/* Dimension: Inset y0 */}
          <line x1={cx - 28} y1={cy + 14} x2={cx - 28} y2={cy + 46} stroke="#50d79b" strokeDasharray="2 2" />
          <text x={cx - 33} y={cy + 34} textAnchor="end" fill="#50d79b" fontSize="9.5" fontFamily="monospace">
            y0={spec.insetDepthMm}
          </text>
          {/* Feed line Wf */}
          <text x={cx + 14} y={by + bh - 12} fill="#ffcf9e" fontSize="9.5" fontFamily="monospace">
            Wf={spec.feedWidth50Mm}mm (50Ω)
          </text>
        </g>
      )}

      {isArray && (
        <g>
          {[
            [cx - 64, cy - 52],
            [cx + 64, cy - 52],
            [cx - 64, cy + 44],
            [cx + 64, cy + 44],
          ].map(([px, py], i) => (
            <g key={i}>
              <rect x={px - 40} y={py - 28} width="80" height="56" rx="1.5" fill="url(#bp-cu)" stroke="#ffd8a8" strokeWidth="1" />
              <circle cx={px} cy={py + 16} r="2.2" fill="#2c1d13" />
            </g>
          ))}
          {/* Corporate feed network */}
          <path
            d={`M${cx - 64} ${cy - 24} V${cy + 16} M${cx + 64} ${cy - 24} V${cy + 16} M${cx - 64} ${cy - 4} H${cx + 64} M${cx} ${cy - 4} V${by + bh}`}
            fill="none"
            stroke="#ff9e5c"
            strokeWidth="4"
          />
          <rect x={cx - 10} y={by + bh - 2} width="20" height="14" rx="2" fill="#c7b273" stroke="#f0e2a8" />
          <line x1={cx - 64} y1={cy - 92} x2={cx + 64} y2={cy - 92} stroke="#7ec3ff" markerStart="url(#arr)" markerEnd="url(#arr)" />
          <text x={cx} y={cy - 98} textAnchor="middle" fill="#7ec3ff" fontSize="10.5" fontFamily="monospace">
            d ≈ {(0.55 * spec.lambda0Mm).toFixed(1)} mm (0.55λ0)
          </text>
          <text x={cx + 12} y={by + bh - 12} fill="#ffcf9e" fontSize="9.5" fontFamily="monospace">
            50Ω Wf={spec.feedWidth50Mm}mm
          </text>
        </g>
      )}

      {isCross && (
        <g>
          <path
            d={`M${cx - 32} ${cy - 84} H${cx + 32} V${cy - 32} H${cx + 84} V${cy + 32} H${cx + 32} V${cy + 84} H${cx - 32} V${cy + 32} H${cx - 84} V${cy - 32} H${cx - 32} Z`}
            fill="url(#bp-cu)"
            stroke="#ffd8a8"
            strokeWidth="1.2"
          />
          {/* Dual orthogonal coax probe ports */}
          <circle cx={cx} cy={cy + 42} r="5" fill="#101419" stroke="#50d79b" strokeWidth="2" />
          <circle cx={cx + 42} cy={cy} r="5" fill="#101419" stroke="#61b1ff" strokeWidth="2" />
          <text x={cx + 10} y={cy + 56} fill="#50d79b" fontSize="9.5" fontFamily="monospace">P1 (50Ω)</text>
          <text x={cx + 46} y={cy - 10} fill="#61b1ff" fontSize="9.5" fontFamily="monospace">P2 (50Ω)</text>
          <line x1={cx - 84} y1={cy - 94} x2={cx + 84} y2={cy - 94} stroke="#7ec3ff" markerStart="url(#arr)" markerEnd="url(#arr)" />
          <text x={cx} y={cy - 99} textAnchor="middle" fill="#7ec3ff" fontSize="10.5" fontFamily="monospace">
            Span ≈ {(spec.lambdaGMm * 1.15).toFixed(1)} mm
          </text>
        </g>
      )}

      {!isPatch && !isArray && !isCross && (
        <g transform={`translate(${cx} ${cy})`}>
          {design.antennaType === "Dipole" && (
            <>
              <rect x="-118" y="-9" width="110" height="18" rx="3" fill="url(#bp-cu)" stroke="#ffd8a8" />
              <rect x="8" y="-9" width="110" height="18" rx="3" fill="url(#bp-cu)" stroke="#ffd8a8" />
              <circle cx="0" cy="0" r="4" fill="#50d79b" />
              <line x1="-118" y1="-26" x2="118" y2="-26" stroke="#7ec3ff" markerStart="url(#arr)" markerEnd="url(#arr)" />
              <text x="0" y="-32" textAnchor="middle" fill="#7ec3ff" fontSize="10.5" fontFamily="monospace">
                Total L = {(0.475 * spec.lambda0Mm).toFixed(1)} mm
              </text>
            </>
          )}
          {design.antennaType === "Monopole" && (
            <>
              <rect x="-110" y="34" width="220" height="58" rx="2" fill="#2a3f4b" stroke="#7b99ab" />
              <rect x="-8" y="-76" width="16" height="110" rx="3" fill="url(#bp-cu)" stroke="#ffd8a8" />
              <text x="16" y="-22" fill="#7ec3ff" fontSize="10.5" fontFamily="monospace">
                H = {(0.24 * spec.lambda0Mm).toFixed(1)} mm
              </text>
            </>
          )}
          {design.antennaType === "Yagi" && (
            <>
              <rect x="-126" y="-4" width="252" height="8" rx="2" fill="#8196a3" />
              {[-108, -60, -14, 28, 68, 108].map((x, i) => {
                const hh = 148 - i * 11;
                return (
                  <rect
                    key={i}
                    x={x - 3.5}
                    y={-hh / 2}
                    width="7"
                    height={hh}
                    rx="2"
                    fill={i === 1 ? "#50d79b" : "url(#bp-cu)"}
                    stroke="#ffd8a8"
                    strokeWidth="0.6"
                  />
                );
              })}
              <text x="0" y="96" textAnchor="middle" fill="#7ec3ff" fontSize="10" fontFamily="monospace">
                Boom ≈ {(1.4 * spec.lambda0Mm).toFixed(1)} mm · Green = Driven 50Ω
              </text>
            </>
          )}
          {design.antennaType === "Horn" && (
            <>
              <polygon points="-120,-26 -62,-26 105,-86 105,86 -62,26 -120,26" fill="url(#bp-cu)" stroke="#ffd8a8" />
              <text x="20" y="102" textAnchor="middle" fill="#7ec3ff" fontSize="10" fontFamily="monospace">
                Aperture {(1.9 * spec.lambda0Mm).toFixed(1)} × {(1.45 * spec.lambda0Mm).toFixed(1)} mm
              </text>
            </>
          )}
          {design.antennaType === "Vivaldi" && (
            <>
              <path d="M-110 -86 Q-10 -22 -10 56 L-10 88 H-110 Z M110 -86 Q10 -22 10 56 V88 H110 Z" fill="url(#bp-cu)" stroke="#ffd8a8" />
              <text x="0" y="104" textAnchor="middle" fill="#7ec3ff" fontSize="10" fontFamily="monospace">
                Mouth {(0.5 * spec.lambda0Mm).toFixed(1)} mm · Taper end-fire
              </text>
            </>
          )}
          {design.antennaType === "Spiral" && (
            <>
              <path
                d={`M0 0 ${Array.from({ length: 240 }, (_, i) => `L${(Math.cos(i / 8) * i) / 2.9} ${(Math.sin(i / 8) * i) / 2.9}`).join(" ")}`}
                fill="none"
                stroke="url(#bp-cu)"
                strokeWidth="6.5"
              />
              <text x="0" y="104" textAnchor="middle" fill="#7ec3ff" fontSize="10" fontFamily="monospace">
                Outer Ø ≈ {(0.42 * spec.lambda0Mm).toFixed(1)} mm
              </text>
            </>
          )}
          {design.antennaType === "Loop" && (
            <>
              <circle r="76" fill="none" stroke="url(#bp-cu)" strokeWidth="10" />
              <rect x="-8" y="69" width="16" height="14" fill="#1e2d36" />
              <text x="0" y="104" textAnchor="middle" fill="#7ec3ff" fontSize="10" fontFamily="monospace">
                Loop Ø = {(0.31 * spec.lambda0Mm).toFixed(1)} mm
              </text>
            </>
          )}
        </g>
      )}

      {/* Ground Plane outer dimensions */}
      <line x1={bx} y1={by + bh + 32} x2={bx + bw} y2={by + bh + 32} stroke="#9eb3c2" markerStart="url(#arr)" markerEnd="url(#arr)" />
      <text x={cx} y={by + bh + 47} textAnchor="middle" fill="#d0dce4" fontSize="11" fontFamily="monospace">
        Wg = {spec.groundW} mm (ground plane)
      </text>
      <line x1={bx - 22} y1={by} x2={bx - 22} y2={by + bh} stroke="#9eb3c2" markerStart="url(#arr)" markerEnd="url(#arr)" />
      <text
        x={bx - 30}
        y={cy}
        textAnchor="middle"
        fill="#d0dce4"
        fontSize="11"
        fontFamily="monospace"
        transform={`rotate(-90 ${bx - 30} ${cy})`}
      >
        Lg = {spec.groundL} mm
      </text>
      <text x="18" y="328" fill="#788996" fontSize="9.5" fontFamily="monospace">
        TOLERANCE: {spec.toleranceMm} · CONNECTOR: {spec.connector}
      </text>
    </svg>
  );
}

function StackupSvg({
  svgRef,
  spec,
}: {
  svgRef: React.RefObject<SVGSVGElement | null>;
  spec: ReturnType<typeof buildPrototypeSpec>;
}) {
  return (
    <svg
      ref={svgRef}
      viewBox="0 0 560 280"
      role="img"
      aria-label="PCB layer stackup cross section"
      className="blueprint-svg"
    >
      <rect width="560" height="280" rx="10" fill="#0f1216" />
      <text x="20" y="26" fill="#9fb0be" fontSize="11" fontFamily="monospace">
        SIDE STACKUP CROSS-SECTION · TOTAL BOARD ≈ {spec.totalBoardMm} mm
      </text>
      {/* Top copper patch */}
      <rect x="130" y="88" width="210" height="16" fill="#ff944d" stroke="#ffd8a8" strokeWidth="1" />
      <text x="360" y="100" fill="#ffbb88" fontSize="11" fontFamily="monospace">
        Top Copper Patch · {spec.copperMm} mm
      </text>
      {/* Dielectric substrate */}
      <rect x="70" y="104" width="330" height="68" fill="#23414d" stroke="#6c9ab0" strokeWidth="1.2" />
      <text x="235" y="138" textAnchor="middle" fill="#b7d7e6" fontSize="12" fontWeight="600">
        {spec.substrate}
      </text>
      <text x="235" y="156" textAnchor="middle" fill="#89afc2" fontSize="10.5" fontFamily="monospace">
        εr = {spec.er} · tanδ = {spec.tanDelta} · h = {spec.thicknessMm} mm
      </text>
      {/* Bottom ground copper */}
      <rect x="70" y="172" width="330" height="16" fill="#d97131" stroke="#ffc194" strokeWidth="1" />
      <text x="415" y="184" fill="#ffc499" fontSize="11" fontFamily="monospace">
        Ground · {spec.copperMm} mm
      </text>
      {/* Coax probe indicator */}
      <rect x="176" y="104" width="8" height="114" fill="#d6c07d" stroke="#fff0b8" strokeWidth="0.7" />
      <rect x="166" y="188" width="28" height="32" rx="2" fill="#8f8358" stroke="#cfc088" />
      <text x="205" y="212" fill="#d6c07d" fontSize="10.5" fontFamily="monospace">
        50 Ω {spec.connector}
      </text>
      {/* Height bracket */}
      <line x1="46" y1="88" x2="46" y2="188" stroke="#7ec3ff" strokeWidth="1.4" />
      <line x1="40" y1="88" x2="52" y2="88" stroke="#7ec3ff" strokeWidth="1.4" />
      <line x1="40" y1="188" x2="52" y2="188" stroke="#7ec3ff" strokeWidth="1.4" />
      <text
        x="34"
        y="138"
        textAnchor="middle"
        fill="#7ec3ff"
        fontSize="10.5"
        fontFamily="monospace"
        transform="rotate(-90 34 138)"
      >
        {spec.totalBoardMm} mm
      </text>
      <text x="20" y="260" fill="#788996" fontSize="10" fontFamily="monospace">
        Etch tolerance: {spec.toleranceMm} · Recommended feed line width Wf = {spec.feedWidth50Mm} mm
      </text>
    </svg>
  );
}

function UploadedGeometrySvg({
  svgRef,
  design,
  spec,
  preview,
  extracted,
  fileName,
}: {
  svgRef: React.RefObject<SVGSVGElement | null>;
  design: Design;
  spec: ReturnType<typeof buildPrototypeSpec>;
  preview?: string;
  extracted?: ExtractedInfo;
  fileName?: string;
}) {
  const wVal = extracted?.detectedPatchW ?? spec.patchW;
  const lVal = extracted?.detectedPatchL ?? spec.patchL;
  return (
    <svg
      ref={svgRef}
      viewBox="0 0 560 340"
      role="img"
      aria-label={`${fileName || design.name} matched prototype blueprint`}
      className="blueprint-svg"
    >
      <defs>
        <pattern id="bp-grid-matched" width="16" height="16" patternUnits="userSpaceOnUse">
          <path d="M16 0H0V16" fill="none" stroke="rgba(255,245,181,0.08)" strokeWidth="0.7" />
        </pattern>
        <marker id="arr-m" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 1 L7 4 L0 7 z" fill="#fff5b5" />
        </marker>
      </defs>
      <rect width="560" height="340" rx="10" fill="#0f1216" />
      <rect width="560" height="340" rx="10" fill="url(#bp-grid-matched)" />
      <text x="18" y="22" fill="#fff5b5" fontSize="10" fontFamily="monospace">
        MATCHED PROTOTYPE · {(fileName || design.name).slice(0, 26).toUpperCase()} · {design.antennaType.toUpperCase()}
      </text>
      <text x="542" y="22" textAnchor="end" fill="#ff7e4d" fontSize="10" fontFamily="monospace">
        f0 = {ghz(spec.frequencyGhz)} GHz · εr = {spec.er} · h = {spec.thicknessMm} mm
      </text>
      <rect x="64" y="34" width="432" height="264" rx="6" fill="#15191f" stroke="rgba(255,245,181,0.35)" strokeWidth="1" />
      {preview && (
        <image
          href={preview}
          x="74"
          y="42"
          width="412"
          height="248"
          preserveAspectRatio="xMidYMid meet"
        />
      )}
      {/* Precision dimension callouts overlaid on uploaded geometry */}
      <line x1="88" y1="316" x2="472" y2="316" stroke="#fff5b5" strokeWidth="1.2" markerStart="url(#arr-m)" markerEnd="url(#arr-m)" />
      <rect x="218" y="306" width="124" height="18" rx="4" fill="#0f1216" stroke="#fff5b5" strokeWidth="0.8" />
      <text x="280" y="319" textAnchor="middle" fill="#fff5b5" fontSize="10" fontFamily="monospace">
        W = {wVal} mm
      </text>
      <line x1="516" y1="44" x2="516" y2="288" stroke="#cae5f0" strokeWidth="1.2" markerStart="url(#arr-m)" markerEnd="url(#arr-m)" />
      <text x="526" y="170" fill="#cae5f0" fontSize="10" fontFamily="monospace" transform="rotate(90 526 170)" textAnchor="middle">
        L = {lVal} mm · Wf = {spec.feedWidth50Mm} mm
      </text>
    </svg>
  );
}

export function PrototypeBlueprint({
  design,
  result,
  onDesign,
  preview,
  extracted,
  fileName,
}: {
  design: Design;
  result: Results;
  onDesign: (d: Design) => void;
  preview?: string;
  extracted?: ExtractedInfo;
  fileName?: string;
}) {
  const [view, setView] = useState<ViewMode>(preview ? "matched" : "top");
  const [copiedMacro, setCopiedMacro] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const spec = buildPrototypeSpec(design, result);
  const slug = fileSlug(design.name);

  const downloadMacro = () => {
    downloadText(`${slug}-prototype.bas`, generateCstMacro(design, spec), "text/plain");
  };

  const copyMacro = async () => {
    try {
      await navigator.clipboard.writeText(generateCstMacro(design, spec));
      setCopiedMacro(true);
      setTimeout(() => setCopiedMacro(false), 1800);
    } catch {}
  };

  const viewItems: [ViewMode, string][] = preview
    ? [
        ["matched", "Uploaded Image"],
        ["top", "Top PCB"],
        ["stackup", "Stackup"],
        ["isometric", "3D View"],
      ]
    : [
        ["top", "Top PCB"],
        ["stackup", "Stackup"],
        ["isometric", "3D View"],
      ];

  return (
    <div className="report-stack">
      <section className="panel block-panel">
        <PanelHeading title="Fabrication Prototype Blueprint" icon={DraftingCompass}>
          <div className="panel-actions">
            <Segment
              label="Prototype view"
              value={view}
              onChange={setView}
              items={viewItems}
            />
          </div>
        </PanelHeading>
        <div className="blueprint-stage">
          {view === "matched" && preview && (
            <UploadedGeometrySvg
              svgRef={svgRef}
              design={design}
              spec={spec}
              preview={preview}
              extracted={extracted}
              fileName={fileName}
            />
          )}
          {(view === "top" || (view === "matched" && !preview)) && (
            <TopBlueprintSvg svgRef={svgRef} design={design} spec={spec} />
          )}
          {view === "stackup" && <StackupSvg svgRef={svgRef} spec={spec} />}
          {view === "isometric" && (
            <div className="board-display blueprint-iso">
              <AntennaDiagram type={design.antennaType} detailed />
              <span>
                {design.antennaType} prototype @ {ghz(spec.frequencyGhz)} GHz · {spec.substrate} (εr={spec.er}, h=
                {spec.thicknessMm} mm)
              </span>
            </div>
          )}
        </div>
        <div className="action-row blueprint-actions">
          <button type="button" className="btn accent small-btn" onClick={() => onDesign(design)}>
            <DraftingCompass />
            Open in Designer
          </button>
          <button type="button" className="btn small-btn" onClick={downloadMacro}>
            <FileCode2 />
            Export CST Macro (.bas)
          </button>
          <button type="button" className="btn small-btn" onClick={copyMacro}>
            <ClipboardCheck />
            {copiedMacro ? "Copied macro" : "Copy CST Macro"}
          </button>
          <button
            type="button"
            className="btn small-btn"
            onClick={() => downloadText(`${slug}-matlab.m`, plotScript(result, "matlab"), "text/plain")}
          >
            <Code2 />
            MATLAB (.m)
          </button>
          <button
            type="button"
            className="btn small-btn"
            onClick={() => downloadText(`${slug}-python.py`, plotScript(result, "python"), "text/plain")}
          >
            <Code2 />
            Python (.py)
          </button>
          {view !== "isometric" && (
            <button
              type="button"
              className="btn small-btn"
              onClick={() => svgRef.current && saveSvg(svgRef.current, `${slug}-${view}-blueprint.png`)}
            >
              <Download />
              Save Blueprint PNG
            </button>
          )}
        </div>
      </section>

      <div className="proto-grid">
        <section className="panel">
          <PanelHeading title="Fabrication Dimensions" icon={Ruler} />
          <dl className="spec-list">
            {spec.keyDims.map((row) => (
              <div key={row.label}>
                <dt>
                  {row.label}
                  <small className="dim-note">{row.note}</small>
                </dt>
                <dd className="mono">{row.value}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="panel">
          <PanelHeading title="Bill of Materials (BOM)" icon={Layers} />
          <dl className="spec-list">
            {spec.bom.map((row) => (
              <div key={row.item}>
                <dt>{row.item}</dt>
                <dd>
                  {row.spec} <span className="tag">{row.qty}</span>
                </dd>
              </div>
            ))}
          </dl>
        </section>
      </div>

      <section className="panel block-panel">
        <PanelHeading title="Build & VNA Tuning Checklist" icon={Wrench} />
        <ol className="build-steps">
          {spec.buildSteps.map((step, i) => (
            <li key={i}>
              <CheckCircle2 size={16} />
              <span>{step}</span>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
