import { NextResponse } from "next/server";

const SERVER_URL = process.env.PEBBLE_SERVER_URL ?? "http://localhost:8000";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const res = await fetch(`${SERVER_URL}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(2_500),
    });
    if (!res.ok) throw new Error();
    const data = await res.json();
    return NextResponse.json({ online: true, model: data.model, device: data.device });
  } catch {
    return NextResponse.json({ online: false });
  }
}
