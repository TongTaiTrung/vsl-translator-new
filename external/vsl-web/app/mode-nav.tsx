/** Top bar switch between sign-to-text (camera) and text-to-sign pages. */

"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const MODES = [
  { href: "/", label: "Ký hiệu → Chữ" },
  { href: "/van-ban", label: "Chữ → Ký hiệu" },
];

export function ModeNav() {
  const path = usePathname();
  return (
    <nav className="mode-nav" aria-label="Chế độ">
      {MODES.map((m) => (
        <Link key={m.href} href={m.href} className={path === m.href ? "is-active" : undefined} aria-current={path === m.href ? "page" : undefined}>
          {m.label}
        </Link>
      ))}
    </nav>
  );
}
