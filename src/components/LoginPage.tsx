"use client";

import { useState, type FormEvent } from "react";
import { ArrowRight, ArrowUpRight, Lock, Mail, Radio, ShieldCheck, User } from "lucide-react";

export interface AuthSession {
  name: string;
  email: string;
  role: string;
  isGuest: boolean;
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
      signedInAt: new Date().toISOString(),
    };
    saveAuthSession(session);
    onSuccess(session);
  };

  return (
    <div className="login-shell">
      {/* Left Column: Musign-style Obsidian Editorial Showcase */}
      <aside className="login-editorial">
        <div className="login-ed-top">
          <div className="login-brand">
            <span className="login-brand-mark">
              <Radio size={18} />
            </span>
            <span className="login-brand-name">RAM ANTENNA</span>
            <span className="login-brand-tag">AP-S · LAB 01</span>
          </div>
          <span className="login-index mono">SELECTED WORK / 2026</span>
        </div>

        <div className="login-ed-hero">
          <p className="login-kicker mono">01 — ELECTROMAGNETIC INTELLIGENCE</p>
          <h1>
            Precision RF
            <br />
            Design &amp; Full-Wave
            <br />
            <span>EM Analyzer.</span>
          </h1>
          <p className="login-lead">
            Upload antenna plots, CST files, PDFs, or Touchstone sweeps for instant resonant frequency detection,
            multi-port S-parameters, 3D radiation patterns, and direct MATLAB verification.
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

      {/* Right Column: Crisp Pure-White Architectural Sign-In */}
      <main className="login-form-pane">
        <div className="login-card">
          <div className="login-card-head">
            <span className="mono login-step">ACCESS / WORKSPACE</span>
            <h2>{mode === "signin" ? "Sign in to Studio" : "Create Engineer Profile"}</h2>
            <p>
              {mode === "signin"
                ? "Enter your workspace credentials or continue directly as a guest."
                : "Set up your local RF engineering profile to save projects and sweeps."}
            </p>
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
                    placeholder="Aryan Kadam"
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
              <span>{mode === "signin" ? "Sign In to Workspace" : "Create & Enter Studio"}</span>
              <ArrowRight size={17} />
            </button>
          </form>

          <div className="login-divider">
            <span>OR</span>
          </div>

          <button type="button" className="login-guest" onClick={enterAsGuest}>
            <span>Continue as Guest</span>
            <ArrowUpRight size={16} />
          </button>

          <p className="login-foot-note">
            <ShieldCheck size={14} />
            <span>Session stays local in your browser — zero external tracking.</span>
          </p>
        </div>
      </main>
    </div>
  );
}
