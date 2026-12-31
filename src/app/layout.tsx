import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "@fontsource-variable/space-grotesk";
import "./globals.css";
import StaticApiShim from "@/components/StaticApiShim";
import PwaInstall from "@/components/PwaInstall";
import { ThemeSync } from "@/components/ThemeToggle";

export const metadata: Metadata = {
  title: "SHRI RAM APS — RF Design Studio",
  description:
    "Design antennas, explore radiation patterns, analyze measured S-parameters and connect your MATLAB and CST workspace. Presented by AP-S.",
  applicationName: "Shri Ram APS",
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    title: "Shri Ram APS",
    statusBarStyle: "black-translucent",
  },
  icons: {
    icon: "/icon-192.png",
    apple: "/icon-192.png",
  },
};

export const viewport: Viewport = {
  themeColor: "#ffe14d",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <StaticApiShim />
        <PwaInstall />
        <ThemeSync />
        {children}
      </body>
    </html>
  );
}
