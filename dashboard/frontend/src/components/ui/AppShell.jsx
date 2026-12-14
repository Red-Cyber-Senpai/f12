import React, { useState } from "react";
import { motion } from "framer-motion";
import { Menu, X } from "lucide-react";

export default function AppShell({
  navItems = [],
  activeId,
  onSelectNav,
  headerRight,
  title = "Demand Intelligence",
  children,
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="min-h-screen max-w-full overflow-x-hidden bg-transparent text-zinc-100 lg:flex">
      {/* Left Nav Rail */}
      <aside
        className={`border-b border-zinc-800/80 bg-[#0c0c0e]/95 backdrop-blur-xl lg:w-60 lg:shrink-0 lg:border-b-0 lg:border-r ${
          mobileOpen ? "block" : "hidden lg:block"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-zinc-800/80 px-4">
          <div className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-amber-400/30 bg-amber-500/15 font-mono text-xs font-semibold tracking-tight text-amber-300 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.12)]">
              F12
            </span>
            <div className="flex flex-col">
              <span className="text-xs font-semibold tracking-tight text-zinc-100">{title}</span>
              <span className="flex items-center gap-1.5 text-[10px] font-medium text-zinc-400">
                <span className="relative flex h-1.5 w-1.5" aria-hidden="true">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
                  <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-emerald-400" />
                </span>
                Live telemetry
              </span>
            </div>
          </div>
        </div>
        <nav className="space-y-1 p-2.5" aria-label="Primary navigation">
          {navItems.map((item) => {
            const active = item.id === activeId;
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectNav?.(item.id);
                  setMobileOpen(false);
                }}
                aria-current={active ? "page" : undefined}
                className={`relative flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-xs font-medium transition-colors ${
                  active
                    ? "font-semibold text-zinc-950"
                    : "text-zinc-300 hover:bg-zinc-800/60 hover:text-zinc-100"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="active-nav-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-md bg-white shadow-sm"
                  />
                )}
                {Icon && <Icon className="relative z-10 h-4 w-4 shrink-0" aria-hidden="true" />}
                <span className="relative z-10 truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 max-w-full flex-1 flex-col">
        <header className="sticky top-0 z-30 flex min-h-14 flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-[#09090B]/80 px-4 py-2 backdrop-blur-md">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileOpen(!mobileOpen)}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700/80 bg-zinc-900/90 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-800 lg:hidden"
              aria-label="Toggle navigation"
              aria-expanded={mobileOpen}
            >
              {mobileOpen ? <X className="h-3.5 w-3.5" aria-hidden="true" /> : <Menu className="h-3.5 w-3.5" aria-hidden="true" />}
              <span>Menu</span>
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-3">{headerRight}</div>
        </header>
        <main className="flex-1 p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
}
