import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "@fontsource-variable/space-grotesk";
import "./globals.css";
import StaticApiShim from "@/components/StaticApiShim";

export const metadata: Metadata = {
  title: "SHRI RAM APS — RF Design Studio",
  description:
    "Design antennas, explore radiation patterns, analyze measured S-parameters and connect your MATLAB and CST workspace. Presented by AP-S.",
  applicationName: "Shri Ram APS",
};

export const viewport: Viewport = {
  themeColor: "#f5f5f5",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <StaticApiShim />
        {children}
      </body>
    </html>
  );
}
