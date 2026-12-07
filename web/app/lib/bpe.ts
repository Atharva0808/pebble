/**
 * Exact HuggingFace Byte-Level BPE Tokenizer in pure TypeScript.
 *
 * Loads `web/model/tokenizer.json` directly with zero native dependencies,
 * matching Python `PebbleTokenizer` (`encode_prompt` / `decode`) bit-for-bit.
 */

import fs from "node:fs";
import path from "node:path";

export const PAD_ID = 0;
export const BOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

const SPECIAL_IDS = new Set([PAD_ID, BOS_ID, EOS_ID, UNK_ID]);

// Exact GPT-2 / HuggingFace ByteLevel pre-tokenization pattern
const BYTE_LEVEL_REGEX =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function buildByteMaps(): { byteToChar: string[]; charToByte: Map<string, number> } {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);

  const cs = [...bs];
  const present = new Set(bs);
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!present.has(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }

  const byteToChar = new Array<string>(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < 256; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar, charToByte } = buildByteMaps();
const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: false });

interface TokenizerJSON {
  model: {
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
  };
}

export class PebbleWebTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly mergeRanks: Map<string, number>;
  private readonly bpeCache = new Map<string, string[]>();

  constructor(json: TokenizerJSON) {
    this.vocab = new Map<string, number>();
    let maxId = 0;
    for (const [tok, id] of Object.entries(json.model.vocab)) {
      this.vocab.set(tok, id);
      if (id > maxId) maxId = id;
    }
    this.idToToken = new Array<string>(maxId + 1).fill("");
    for (const [tok, id] of this.vocab.entries()) {
      this.idToToken[id] = tok;
    }

    this.mergeRanks = new Map<string, number>();
    const merges = json.model.merges;
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.mergeRanks.set(key, i);
    }
  }

  get vocabSize(): number {
    return this.idToToken.length;
  }

  private bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached !== undefined) return cached;

    let word = Array.from(token);
    if (word.length <= 1) {
      this.bpeCache.set(token, word);
      return word;
    }

    while (word.length > 1) {
      let minRank = Infinity;
      let bestA = "";
      let bestB = "";

      for (let i = 0; i < word.length - 1; i++) {
        const a = word[i];
        const b = word[i + 1];
        const r = this.mergeRanks.get(`${a} ${b}`);
        if (r !== undefined && r < minRank) {
          minRank = r;
          bestA = a;
          bestB = b;
        }
      }

      if (minRank === Infinity) break;

      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
          next.push(bestA + bestB);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size > 16384) this.bpeCache.clear();
    this.bpeCache.set(token, word);
    return word;
  }

  encode(text: string): number[] {
    if (!text) return [];
    const matches = text.match(BYTE_LEVEL_REGEX);
    if (!matches) return [];

    const ids: number[] = [];
    for (const piece of matches) {
      const bytes = utf8Encoder.encode(piece);
      let mapped = "";
      for (let i = 0; i < bytes.length; i++) {
        mapped += byteToChar[bytes[i]];
      }
      const subwords = this.bpe(mapped);
      for (const sw of subwords) {
        ids.push(this.vocab.get(sw) ?? UNK_ID);
      }
    }
    return ids;
  }

  /** `<bos> text` — matches training document prefix (never appends `<eos>`). */
  encodePrompt(text: string): number[] {
    return [BOS_ID, ...this.encode(text)];
  }

  /**
   * True if decoding this single token starts with an ASCII letter (i.e. a subword
   * suffix like `"et"` that would glue directly onto a prompt ending in a letter,
   * turning `"park"` into `"parket"`).
   */
  isAlphaContinuationToken(id: number): boolean {
    if (SPECIAL_IDS.has(id)) return false;
    const tok = this.idToToken[id];
    if (!tok) return false;
    const firstByte = charToByte.get(tok[0]);
    if (firstByte === undefined) return false;
    return (firstByte >= 65 && firstByte <= 90) || (firstByte >= 97 && firstByte <= 122);
  }

  decode(ids: number[], skipSpecialTokens = true): string {
    const byteList: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (skipSpecialTokens && SPECIAL_IDS.has(id)) continue;
      const tok = this.idToToken[id];
      if (!tok) continue;
      for (let c = 0; c < tok.length; c++) {
        const b = charToByte.get(tok[c]);
        if (b !== undefined) byteList.push(b);
      }
    }
    return utf8Decoder.decode(new Uint8Array(byteList));
  }
}

let _cachedTokenizer: PebbleWebTokenizer | null = null;

export function getWebTokenizer(): PebbleWebTokenizer {
  if (_cachedTokenizer) return _cachedTokenizer;
  const tokPath = path.join(process.cwd(), "model", "tokenizer.json");
  const raw = JSON.parse(fs.readFileSync(tokPath, "utf-8")) as TokenizerJSON;
  _cachedTokenizer = new PebbleWebTokenizer(raw);
  return _cachedTokenizer;
}
