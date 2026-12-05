import { NextRequest, NextResponse } from "next/server";

const SERVER_URL = process.env.PEBBLE_SERVER_URL ?? "http://localhost:8000";

const clamp = (n: unknown, lo: number, hi: number, fallback: number) => {
  const v = typeof n === "number" && Number.isFinite(n) ? n : fallback;
  return Math.min(hi, Math.max(lo, v));
};

export async function POST(req: NextRequest) {
  let body: { prompt?: unknown; max_tokens?: unknown; temperature?: unknown };
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const prompt = typeof body.prompt === "string" ? body.prompt.trim().slice(0, 500) : "";
  if (!prompt) {
    return NextResponse.json({ error: "Prompt is required." }, { status: 400 });
  }

  const maxTokens = Math.round(clamp(body.max_tokens, 20, 300, 120));
  const temperature = clamp(body.temperature, 0.1, 1.5, 0.8);

  try {
    const res = await fetch(`${SERVER_URL}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, max_tokens: maxTokens, temperature }),
      cache: "no-store",
      signal: AbortSignal.timeout(90_000),
    });

    const data = await res.json();
    if (!res.ok) {
      return NextResponse.json(
        { error: data.error ?? "PyTorch inference server returned an error." },
        { status: res.status },
      );
    }

    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      {
        error:
          "PyTorch server offline — download best.pt + tokenizer.json into ml/checkpoints/ and run: python ml/server.py",
      },
      { status: 503 },
    );
  }
}
