"use client";

import { useState, type FormEvent } from "react";
import { ArrowRight, ArrowUpRight, ExternalLink, Lock, Mail, ShieldCheck, User } from "lucide-react";
import { signInWithGoogle } from "@/lib/firebase";
import { ThemeSwitcher } from "./ThemeToggle";

export interface AuthSession {
  name: string;
  email: string;
  role: string;
  isGuest: boolean;
  provider?: "google" | "local" | "guest";
  photoURL?: string;
  uid?: string;
  signedInAt: string;
}

const AUTH_KEY = "ram_antenna_auth";

export function readAuthSession(): AuthSession | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(AUTH_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as AuthSession;
    return parsed && typeof parsed.name === "string" ? parsed : null;
  } catch {
    return null;
  }
}

export function saveAuthSession(session: AuthSession | null): void {
  if (typeof window === "undefined") return;
  try {
    if (!session) {
      window.localStorage.removeItem(AUTH_KEY);
    } else {
      window.localStorage.setItem(AUTH_KEY, JSON.stringify(session));
      window.localStorage.setItem("novaa-name", session.name);
      window.dispatchEvent(new Event("profile:edited"));
    }
  } catch {}
}

function GoogleMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
      />
      <path
        fill="#34A853"
        d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
      />
      <path
        fill="#FBBC05"
        d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
      />
      <path
        fill="#EA4335"
        d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
      />
    </svg>
  );
}

interface Props {
  onSuccess: (session: AuthSession) => void;
}

export function LoginPage({ onSuccess }: Props) {
  const [mode, setMode] = useState<"signin" | "register">("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("RF Engineer");
  const [error, setError] = useState("");
  const [googleBusy, setGoogleBusy] = useState(false);
  const [popupFallbackUrl, setPopupFallbackUrl] = useState("");

  const handleGoogleSignIn = async () => {
    setError("");
    setPopupFallbackUrl("");
    setGoogleBusy(true);
    try {
      const user = await signInWithGoogle();
      const session: AuthSession = {
        name: user.displayName || user.email?.split("@")[0] || "RF Engineer",
        email: user.email || "",
        role: "Google Verified",
        isGuest: false,
        provider: "google",
        photoURL: user.photoURL || undefined,
        uid: user.uid,
        signedInAt: new Date().toISOString(),
      };
      saveAuthSession(session);
      onSuccess(session);
    } catch (err: unknown) {
      const code = (err as { code?: string })?.code || "";
      const msg = err instanceof Error ? err.message : "Google Sign-In failed.";
      if (
        code === "auth/popup-blocked" ||
        code === "auth/popup-closed-by-user" ||
        code === "auth/cancelled-popup-request" ||
        code === "auth/unauthorized-domain"
      ) {
        setPopupFallbackUrl(typeof window !== "undefined" ? window.location.href : "");
        setError(
          code === "auth/unauthorized-domain"
            ? "Domain authorization is propagating (takes ~60s). Try again or open in a standalone browser tab."
            : "Popup was blocked or closed. Allow popups or open in a browser tab to complete Google Sign-In.",
        );
      } else {
        setError(msg);
      }
    } finally {
      setGoogleBusy(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleanEmail = email.trim();
    const cleanName = name.trim() || cleanEmail.split("@")[0] || "RF Engineer";
    if (!cleanEmail || !cleanEmail.includes("@")) {
      setError("Enter a valid email address.");
      return;
    }
    if (password.length < 4) {
      setError("Enter a password (at least 4 characters).");
      return;
    }
    setError("");
    const session: AuthSession = {
      name: cleanName,
      email: cleanEmail,
      role,
      isGuest: false,
      provider: "local",
      signedInAt: new Date().toISOString(),
    };
    saveAuthSession(session);
    onSuccess(session);
  };

  const enterAsGuest = () => {
    const session: AuthSession = {
      name: "Guest Engineer",
      email: "guest@ram-antenna.lab",
      role: "Guest Access",
      isGuest: true,
      provider: "guest",
      signedInAt: new Date().toISOString(),
    };
    saveAuthSession(session);
    onSuccess(session);
  };

  return (
    <div className="login-shell">
      {/* Left Column: Musign.net/en/project Dark Cosmic Editorial Showcase */}
      <aside className="login-editorial">
        <div className="login-ed-top">
          <div className="login-brand">
            <span className="login-brand-mark">r</span>
            <div>
              <span className="login-brand-name">SHRI RAM APS®</span>
              <span className="login-brand-tag">AP-S · ELECTROMAGNETIC LAB</span>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <ThemeSwitcher compact />
            <span className="login-index mono">PROJECTS / 2026</span>
          </div>
        </div>

        <div className="login-orbital" aria-hidden="true">
          <svg viewBox="0 0 220 220" className="login-orbital-ring">
            <circle cx="110" cy="110" r="102" fill="none" stroke="rgba(240,240,240,0.22)" strokeWidth="1" />
            <circle
              cx="110"
              cy="110"
              r="74"
              fill="none"
              stroke="rgba(240,240,240,0.10)"
              strokeDasharray="3 6"
              strokeWidth="1"
            />
          </svg>
          <span className="login-orbital-glyph">RA</span>
        </div>

        <div className="login-ed-hero">
          <p className="login-kicker mono">(01) SELECTED WORK — FULL-WAVE EM STUDIO</p>
          <h1>
            A short list of
            <br />
            precision RF work,
            <br />
            <span>told in S-parameters.</span>
          </h1>
          <p className="login-lead">
            Upload antenna plots, CST files, PDFs, or Touchstone sweeps for instant resonant frequency detection,
            radiation patterns, and direct MATLAB verification.
          </p>
        </div>

        <div className="login-ed-metrics">
          <div>
            <span className="mono">01 / DATASET</span>
            <strong>3,092+</strong>
            <small>Real CST &amp; openEMS simulations</small>
          </div>
          <div>
            <span className="mono">02 / ACCURACY</span>
            <strong>0.16%</strong>
            <small>Unseen-width inset f0 MAPE</small>
          </div>
          <div>
            <span className="mono">03 / SOLVER</span>
            <strong>MATLAB</strong>
            <small>1-click full-wave MoM sync</small>
          </div>
        </div>
      </aside>

      {/* Right Column: Musign High-Contrast Auth Pane */}
      <main className="login-form-pane">
        <div className="login-card">
          <div className="login-card-head">
            <span className="mono login-step">(02) ACCESS / WORKSPACE</span>
            <h2>{mode === "signin" ? "Enter RF Studio" : "Create Engineer Profile"}</h2>
            <p>
              {mode === "signin"
                ? "Sign in with Google via Firebase Auth or continue directly."
                : "Set up your RF engineering profile to save projects and sweeps."}
            </p>
          </div>

          <button
            type="button"
            className="login-google-btn"
            onClick={handleGoogleSignIn}
            disabled={googleBusy}
          >
            <GoogleMark />
            <span>{googleBusy ? "Connecting to Google..." : "Continue with Google"}</span>
            <ArrowUpRight size={16} />
          </button>

          {popupFallbackUrl && (
            <a
              href={popupFallbackUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="login-browser-fallback"
            >
              <ExternalLink size={14} />
              <span>Open in Browser to Sign In</span>
            </a>
          )}

          <div className="login-divider">
            <span>OR USE EMAIL</span>
          </div>

          <div className="login-mode-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "signin"}
              onClick={() => {
                setMode("signin");
                setError("");
              }}
            >
              Sign In
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "register"}
              onClick={() => {
                setMode("register");
                setError("");
              }}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="login-form">
            {mode === "register" && (
              <label className="login-field">
                <span>Full Name</span>
                <div className="login-input-wrap">
                  <User size={16} />
                  <input
                    type="text"
                    placeholder="Shri Ram APS Engineer"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    autoComplete="name"
                  />
                </div>
              </label>
            )}

            <label className="login-field">
              <span>Work Email</span>
              <div className="login-input-wrap">
                <Mail size={16} />
                <input
                  type="email"
                  placeholder="engineer@rf-lab.io"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  autoComplete="email"
                  required
                />
              </div>
            </label>

            <label className="login-field">
              <span>Password</span>
              <div className="login-input-wrap">
                <Lock size={16} />
                <input
                  type="password"
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete={mode === "signin" ? "current-password" : "new-password"}
                  required
                />
              </div>
            </label>

            {mode === "register" && (
              <label className="login-field">
                <span>Role / Lab Focus</span>
                <select value={role} onChange={(e) => setRole(e.target.value)}>
                  <option value="RF Engineer">RF / Antenna Engineer</option>
                  <option value="Graduate Researcher">Graduate Researcher</option>
                  <option value="PCB Hardware Designer">PCB Hardware Designer</option>
                  <option value="Student / Hobbyist">Student / Hobbyist</option>
                </select>
              </label>
            )}

            {error && (
              <p role="alert" className="login-error">
                {error}
              </p>
            )}

            <button type="submit" className="login-submit">
              <span>{mode === "signin" ? "Sign In with Email" : "Create & Enter Studio"}</span>
              <ArrowRight size={17} />
            </button>
          </form>

          <button type="button" className="login-guest" onClick={enterAsGuest}>
            <span>Continue as Guest</span>
            <ArrowUpRight size={16} />
          </button>

          <p className="login-foot-note">
            <ShieldCheck size={14} />
            <span>Powered by Firebase Authentication · carbon-loader-r3zd3</span>
          </p>
        </div>
      </main>
    </div>
  );
}
