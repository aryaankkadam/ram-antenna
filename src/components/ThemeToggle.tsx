"use client";

import { useEffect, useSyncExternalStore } from "react";
import { Palette } from "lucide-react";

export type AppTheme = "studio" | "junsan";

const STORAGE_KEY = "shriram-theme";

function readStoredTheme(): AppTheme {
  if (typeof window === "undefined") return "studio";
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "junsan" ? "junsan" : "studio";
  } catch {
    return "studio";
  }
}

function subscribeTheme(cb: () => void) {
  window.addEventListener("storage", cb);
  window.addEventListener("shriram:theme", cb);
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener("shriram:theme", cb);
  };
}

export function applyTheme(theme: AppTheme) {
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = theme;
  }
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // ignore storage quota errors
    }
    window.dispatchEvent(new CustomEvent("shriram:theme", { detail: theme }));
  }
}

export function ThemeSync() {
  const theme = useSyncExternalStore(subscribeTheme, readStoredTheme, () => "studio" as AppTheme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  return null;
}

export function ThemeSwitcher({ compact = false }: { compact?: boolean }) {
  const theme = useSyncExternalStore(subscribeTheme, readStoredTheme, () => "studio" as AppTheme);

  const pick = (next: AppTheme) => {
    applyTheme(next);
  };

  return (
    <div
      className="theme-switcher"
      role="group"
      aria-label="Website theme"
      style={{
        display: "inline-flex",
        alignItems: "center",
        border: "1px solid currentColor",
        borderRadius: theme === "junsan" ? 2 : 999,
        padding: 2,
        gap: 2,
        fontSize: compact ? 11 : 11.5,
      }}
    >
      <Palette size={13} style={{ marginLeft: 5, marginRight: 2, opacity: 0.75 }} />
      <button
        type="button"
        aria-pressed={theme === "studio"}
        onClick={() => pick("studio")}
        style={{
          border: "none",
          borderRadius: theme === "junsan" ? 1 : 999,
          padding: compact ? "3px 7px" : "3px 9px",
          fontWeight: theme === "studio" ? 700 : 500,
          background: theme === "studio" ? "#090a0d" : "transparent",
          color: theme === "studio" ? "#ffe14d" : "inherit",
          cursor: "pointer",
        }}
      >
        Studio
      </button>
      <button
        type="button"
        aria-pressed={theme === "junsan"}
        onClick={() => pick("junsan")}
        style={{
          border: "none",
          borderRadius: theme === "junsan" ? 1 : 999,
          padding: compact ? "3px 7px" : "3px 9px",
          fontWeight: theme === "junsan" ? 700 : 500,
          background: theme === "junsan" ? "#261F1A" : "transparent",
          color: theme === "junsan" ? "#F8F7F2" : "inherit",
          cursor: "pointer",
        }}
      >
        Junsan
      </button>
    </div>
  );
}
