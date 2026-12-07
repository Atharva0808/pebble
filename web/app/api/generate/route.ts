import { NextRequest, NextResponse } from "next/server";
import { getWebEngine } from "../../lib/engine";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const clamp = (n: unknown, lo: number, hi: number, fallback: number) => {
  const v = typeof n === "number" && Number.isFinite(n) ? n : fallback;
  return Math.min(hi, Math.max(lo, v));
};

export async function POST(req: NextRequest) {
  let body: {
    prompt?: unknown;
    max_tokens?: unknown;
    temperature?: unknown;
    top_k?: unknown;
    top_p?: unknown;
    stream?: unknown;
  };

  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const prompt = typeof body.prompt === "string" ? body.prompt.trim().slice(0, 2400) : "";
  if (!prompt) {
    return NextResponse.json({ error: "Prompt is required." }, { status: 400 });
  }

  const maxNewTokens = Math.round(clamp(body.max_tokens, 16, 300, 120));
  const temperature = clamp(body.temperature, 0.0, 1.5, 0.8);
  const topK = Math.round(clamp(body.top_k, 1, 200, 40));
  const topP = clamp(body.top_p, 0.1, 1.0, 0.95);
  const wantStream = body.stream === true;

  try {
    const { engine, tokenizer } = getWebEngine();

    if (wantStream) {
      const encoder = new TextEncoder();
      const gen = engine.generateTokens(tokenizer, {
        prompt,
        maxNewTokens,
        temperature,
        topK,
        topP,
      });

      const stream = new ReadableStream<Uint8Array>({
        async pull(controller) {
          if (req.signal.aborted) {
            gen.return({ text: "", tokens: 0 });
            controller.close();
            return;
          }
          // Yield once to event loop so each token flushes immediately over HTTP
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
          const step = gen.next();
          if (step.done) {
            controller.close();
            return;
          }
          const line = JSON.stringify({ t: step.value.piece, n: step.value.count }) + "\n";
          controller.enqueue(encoder.encode(line));
        },
        cancel() {
          gen.return({ text: "", tokens: 0 });
        },
      });

      return new Response(stream, {
        headers: {
          "Content-Type": "application/x-ndjson; charset=utf-8",
          "Cache-Control": "no-cache, no-transform",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }

    const res = engine.generate(tokenizer, {
      prompt,
      maxNewTokens,
      temperature,
      topK,
      topP,
    });

    return NextResponse.json({
      prompt,
      output: res.text,
      tokens: res.tokens,
      model: `Pebble 24M Mamba-2 (step ${engine.stepCount})`,
    });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Inference failed." },
      { status: 500 },
    );
  }
}
