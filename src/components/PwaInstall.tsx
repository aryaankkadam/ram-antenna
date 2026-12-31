"use client";

import { useEffect, useState } from "react";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

let deferredPrompt: BeforeInstallPromptEvent | null = null;
const listeners = new Set<() => void>();

export function usePwaInstall() {
  const [, setTick] = useState(0);

  useEffect(() => {
    const update = () => setTick((t) => t + 1);
    listeners.add(update);
    return () => {
      listeners.delete(update);
    };
  }, []);

  const canPrompt = Boolean(deferredPrompt);

  const install = async (): Promise<"installed" | "dismissed" | "manual"> => {
    if (!deferredPrompt) return "manual";
    const ev = deferredPrompt;
    deferredPrompt = null;
    listeners.forEach((fn) => fn());
    await ev.prompt();
    const res = await ev.userChoice;
    return res.outcome === "accepted" ? "installed" : "dismissed";
  };

  return { canPrompt, install };
}

export default function PwaInstall() {
  useEffect(() => {
    if (typeof window === "undefined") return;
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => undefined);
    }
    const onPrompt = (e: Event) => {
      e.preventDefault();
      deferredPrompt = e as BeforeInstallPromptEvent;
      listeners.forEach((fn) => fn());
    };
    const onInstalled = () => {
      deferredPrompt = null;
      listeners.forEach((fn) => fn());
    };
    window.addEventListener("beforeinstallprompt", onPrompt);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onPrompt);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, []);

  return null;
}
