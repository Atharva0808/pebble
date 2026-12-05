import Image from "next/image";
import { GITHUB_URL } from "../lib/pebble";

export default function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div className="brand">
          <Image src="/pebble_logo_v3.png" alt="" width={22} height={22} />
          Pebble
        </div>
        <span>Built from scratch in PyTorch · MIT licensed</span>
        <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">
          GitHub ↗
        </a>
      </div>
    </footer>
  );
}
