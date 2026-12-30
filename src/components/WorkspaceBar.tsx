"use client";

import Image from "next/image";
import { useEffect, useState, useSyncExternalStore } from "react";
import {
  LayoutGrid,
  Activity,
  Blocks,
  DraftingCompass,
  FolderOpen,
  CircleHelp,
  Sparkles,
  Menu,
  X,
  ChevronDown,
  SlidersHorizontal,
  BrainCircuit,
  PlugZap,
  Eraser,
  FolderKanban,
  Download,
  ArrowUpRight,
  LogOut,
  FileText,
  Smartphone,
  type LucideIcon,
} from "lucide-react";
import { kitUrl, type Tab } from "@/lib/studio";
import { usePwaInstall } from "./PwaInstall";
import { ThemeSwitcher } from "./ThemeToggle";
import { DropMenu, Modal } from "./ui";

export const FOLDER_TABS: { id: Tab; num: string; icon: LucideIcon; label: string; color: string }[] = [
  { id: "studio", num: "01", icon: LayoutGrid, label: "Studio", color: "#ff7e4d" },
  { id: "analyzer", num: "02", icon: Activity, label: "Analyzer", color: "#fff5b5" },
  { id: "designer", num: "03", icon: DraftingCompass, label: "Designer", color: "#cae5f0" },
  { id: "projects", num: "04", icon: FolderOpen, label: "Projects", color: "#ffd6ec" },
  { id: "integrations", num: "05", icon: Blocks, label: "Tools", color: "#d8f3dc" },
  { id: "paper", num: "06", icon: FileText, label: "Paper", color: "#fde68a" },
];
function watchProfile(update: () => void) {
  window.addEventListener("storage", update);
  window.addEventListener("profile:edited", update);
  return () => {
    window.removeEventListener("storage", update);
    window.removeEventListener("profile:edited", update);
  };
}
function readProfile() {
  try {
    return window.localStorage.getItem("novaa-name") || "";
  } catch {
    return "";
  }
}
export function WorkspaceBar({
  tab,
  go,
  openAI,
  link,
  clear,
  onSignOut,
  indexOpen,
  onToggleIndex,
}: {
  tab: Tab;
  go: (t: Tab) => void;
  openAI: () => void;
  link: () => void;
  clear: () => void;
  onSignOut?: () => void;
  indexOpen?: boolean;
  onToggleIndex?: () => void;
}) {
  const [help, setHelp] = useState(false);
  const [settings, setSettings] = useState(false);
  const [installHelp, setInstallHelp] = useState(false);
  const [menu, setMenu] = useState(false);
  const { install } = usePwaInstall();
  const name = useSyncExternalStore(watchProfile, readProfile, () => "");
  const [editName, setEditName] = useState("");
  useEffect(() => {
    if (!menu) return;
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenu(false);
    };
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [menu]);
  const active =
    tab === "models" || tab === "anaconda" ? "integrations" : tab === "organizer" ? "projects" : tab;
  const activeFolder = FOLDER_TABS.find((t) => t.id === active) ?? FOLDER_TABS[0];
  const navigate = (t: Tab) => {
    go(t);
    setMenu(false);
  };
  const links = FOLDER_TABS.map(({ id, num, label, color, icon: Icon }) => {
    const isActive = !indexOpen && active === id;
    return (
      <button
        type="button"
        key={id}
        className={`anish-tab${isActive ? " is-active" : ""}`}
        style={{ background: isActive ? "#fffefa" : color }}
        onClick={() => navigate(id)}
        aria-current={isActive ? "page" : undefined}
      >
        <Icon size={14} />
        <span className="anish-tab-num">{num}</span>
        <span>{label}</span>
      </button>
    );
  });
  return (
    <>
      <header className="topbar anish-topnav">
        <div className="shell topbar-inner">
          <button
            type="button"
            onClick={() => setMenu(!menu)}
            aria-expanded={menu}
            aria-label="Navigation menu"
            className="mobile-trigger icon-btn"
          >
            {menu ? <X /> : <Menu />}
          </button>
          <button
            type="button"
            className="wordmark anish-brand-pill"
            style={{ background: activeFolder.color }}
            onClick={() => (onToggleIndex ? onToggleIndex() : navigate("studio"))}
            title={indexOpen ? "Back to active sheet" : "Open folder index"}
            aria-label="Shri Ram APS folder index"
          >
            <Image priority unoptimized alt="" src="ram.svg" width={22} height={22} />
            <span className="wordmark-name">SHRI RAM APS</span>
            <span className="anish-index-chip">{indexOpen ? "CLOSE" : "INDEX"}</span>
          </button>
          <nav className="nav-links anish-tabs" aria-label="Main navigation">
            {links}
          </nav>
          <div className="utilities">
            <button
              type="button"
              className="assistant-trigger"
              onClick={() => {
                setMenu(false);
                openAI();
              }}
              aria-label="AI Assistant"
            >
              <Sparkles size={17.5} />
              <span>AI Assistant</span>
            </button>
            <button
              type="button"
              className="btn small-btn"
              title="Install Shri Ram APS as an App"
              onClick={async () => {
                const outcome = await install();
                if (outcome === "manual") setInstallHelp(true);
              }}
              style={{ padding: "5px 10px", fontSize: 12 }}
            >
              <Smartphone size={14} />
              <span>Install App</span>
            </button>
            <ThemeSwitcher compact />
            <div className="utilities-divider" />
            <button
              className="icon-btn open-help"
              title="Studio guide"
              aria-label="Studio guide"
              onClick={() => setHelp(true)}
            >
              <CircleHelp size={20} />
            </button>
            <DropMenu
              label="Workspace menu"
              kind="avatar-btn"
              trigger={
                <>
                  {name ? (
                    <span className="avatar">
                      {name
                        .split(/\s+/)
                        .slice(0, 2)
                        .map((s) => s.charAt(0).toUpperCase())
                        .join("")}
                    </span>
                  ) : (
                    <span className="avatar" aria-hidden="true">
                      R
                    </span>
                  )}
                  <ChevronDown size={15} />
                </>
              }
            >
              <div className="profile-label">
                <b>{name || "My workspace"}</b>
                <div>Shri Ram APS Studio</div>
              </div>
              <hr />
              <button
                onClick={() => {
                  setEditName(name);
                  setSettings(true);
                }}
              >
                <SlidersHorizontal />
                Workspace profile
              </button>
              <button onClick={() => navigate("organizer")}>
                <FolderKanban />
                AI Organizer
              </button>
              <button onClick={() => navigate("models")}>
                <BrainCircuit />
                AI models
              </button>
              <hr />
              <button onClick={link}>
                <PlugZap />
                Connect solvers
              </button>
              <button onClick={clear}>
                <Eraser />
                Clear caches
              </button>
              <a href={kitUrl} download>
                <Download />
                Download desktop kit
              </a>
              <button onClick={() => setHelp(true)}>
                <CircleHelp />
                Studio guide
              </button>
              {onSignOut && (
                <>
                  <hr />
                  <button onClick={onSignOut}>
                    <LogOut />
                    Sign out / Switch account
                  </button>
                </>
              )}
            </DropMenu>
          </div>
        </div>
        {menu && (
          <>
            <div className="nav-scrim" onClick={() => setMenu(false)} />
            <nav className="mobile-nav">
              {links}
              <button
                onClick={() => {
                  setMenu(false);
                  link();
                }}
              >
                <PlugZap size={18} />
                Connect solvers
              </button>
              <button
                onClick={() => {
                  setMenu(false);
                  clear();
                }}
              >
                <Eraser size={18} />
                Clear caches
              </button>
              <button onClick={() => navigate("organizer")}>
                <FolderKanban size={18} />
                AI Organizer
              </button>
              <button
                onClick={() => {
                  setMenu(false);
                  setHelp(true);
                }}
              >
                <CircleHelp size={18} />
                Studio guide
              </button>
            </nav>
          </>
        )}
      </header>
      {help && (
        <Modal title="Studio guide" close={() => setHelp(false)}>
          <div className="help-copy">
            <h3>1. Set up a design</h3>
            <p>
              Choose an antenna, enter a frequency from 0.1 to 40 GHz, and adjust the feed and material. Run
              Simulation updates the plots. Use Designer to preview dimensions.
            </p>
            <h3>2. Inspect the response</h3>
            <p>
              Drag the 3D mesh to rotate, or use arrow keys. Zoom with + and −. Select Polar or Heatmap to
              compare views. Hover over the frequency plot to read a sample.
            </p>
            <h3>3. Import or verify</h3>
            <p>
              Import a Touchstone or CSV sweep to inspect recorded S-parameters. Studio results are estimates.
              Use Connect solvers in Studio to pair the desktop kit with your installed CST Studio and MATLAB
              applications.
            </p>
            <h3>4. Save and export</h3>
            <p>
              Save Project stores a snapshot under Projects. Export downloads the current data or chart. The
              desktop kit includes the bridge, starter scripts, and setup instructions.
            </p>
          </div>
          <div className="modal-actions">
            <a className="btn" href={kitUrl} download>
              <Download />
              Desktop kit
            </a>
            <button
              className="btn accent"
              onClick={() => {
                setHelp(false);
                navigate("integrations");
              }}
            >
              Integrations <ArrowUpRight />
            </button>
          </div>
        </Modal>
      )}
      {settings && (
        <Modal title="Workspace profile" close={() => setSettings(false)}>
          <form
            className="modal-form"
            onSubmit={(e) => {
              e.preventDefault();
              localStorage.setItem("novaa-name", editName.trim());
              window.dispatchEvent(new Event("profile:edited"));
              setSettings(false);
            }}
          >
            <label>
              <span>Display name</span>
              <input
                autoFocus
                value={editName}
                placeholder="My workspace"
                maxLength={42}
                onChange={(e) => setEditName(e.target.value)}
              />
            </label>
            <p className="form-note">
              Your name and initials will appear in this browser. Clear the name to restore the default
              avatar.
            </p>
            <div className="modal-actions">
              <button type="button" className="btn" onClick={() => setSettings(false)}>
                Cancel
              </button>
              <button className="btn accent">Save changes</button>
            </div>
          </form>
        </Modal>
      )}
      {installHelp && (
        <Modal title="Install Shri Ram APS App" close={() => setInstallHelp(false)}>
          <div className="help-body">
            <p>
              <b>Android / Chrome / Edge (Desktop &amp; Mobile):</b> Open the browser menu (⋮) and tap{" "}
              <b>Install app</b> or <b>Add to Home screen</b> (or click the install icon in the address bar).
            </p>
            <p>
              <b>iPhone / iPad (Safari):</b> Tap the <b>Share</b> button and choose <b>Add to Home Screen</b>.
            </p>
            <p className="muted">
              Once installed, Shri Ram APS launches in standalone app mode with offline caching and full S-parameter,
              CST, MATLAB, and Research Paper tools.
            </p>
          </div>
        </Modal>
      )}
    </>
  );
}
