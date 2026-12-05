import Image from "next/image";
import Link from "next/link";
import { GITHUB_URL } from "../lib/pebble";

export default function Footer() {
  return (
    <footer className="footer container">
      <div className="footer-row">
        <div className="nav-logo">
          <Image src="/pebble_logo_v3.png" alt="Pebble" width={20} height={20} />
          Pebble
        </div>
        <div className="footer-links">
          <Link href="/playground">Playground</Link>
          <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
