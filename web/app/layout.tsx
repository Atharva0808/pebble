/* eslint-disable @next/next/no-page-custom-font */
import type { Metadata } from "next";
import "./globals.css";
import Oneko from "./components/Oneko";

export const metadata: Metadata = {
  title: "Pebble — 24M Mamba-2 Language Model",
  description:
    "Pebble is a 24M-parameter Mamba-2 language model built from scratch in PyTorch and trained on TinyStories. Open source.",
  keywords: ["Pebble", "Mamba-2", "State Space Model", "Small Language Model", "TinyStories", "PyTorch"],
  authors: [{ name: "Atharva" }],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap"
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
