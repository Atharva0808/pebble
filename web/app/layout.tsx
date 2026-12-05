/* eslint-disable @next/next/no-page-custom-font */
import type { Metadata } from "next";
import "./globals.css";
import Oneko from "./components/Oneko";

export const metadata: Metadata = {
  title: "Pebble",
  description:
    "A 24M-parameter Mamba-2 language model built from scratch in PyTorch and trained on TinyStories.",
  keywords: ["Pebble", "Mamba-2", "State Space Model", "SLM", "TinyStories", "PyTorch"],
  authors: [{ name: "Atharva" }],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;450;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap"
          rel="stylesheet"
        />
      </head>
      <body suppressHydrationWarning>
        <Oneko />
        {children}
      </body>
    </html>
  );
}
