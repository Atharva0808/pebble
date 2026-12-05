"use client";

import Image from "next/image";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { GITHUB_URL } from "../lib/pebble";

export default function Nav() {
  const pathname = usePathname();
  const onHome = pathname === "/";

  return (
    <nav className="nav">
      <Link href="/" className="nav-logo">
        <Image src="/pebble_logo_v3.png" alt="Pebble" width={22} height={22} priority />
        Pebble
      </Link>
      <ul className="nav-links">
        <li className="hide-sm">
          <Link href={onHome ? "#specimen" : "/#specimen"}>Output</Link>
        </li>
        <li className="hide-sm">
          <Link href={onHome ? "#how" : "/#how"}>Architecture</Link>
        </li>
        <li className="hide-sm">
          <Link href={onHome ? "#specs" : "/#specs"}>Specs</Link>
        </li>
        <li>
          <Link href="/playground" className={pathname === "/playground" ? "active" : ""}>
            Playground
          </Link>
        </li>
        <li className="hide-sm">
          <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">
            GitHub
          </a>
        </li>
      </ul>
    </nav>
  );
}
