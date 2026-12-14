import React, { useState } from "react";

export default function AppShell({
  navItems = [],
  activeId,
  onSelectNav,
  headerRight,
  title = "F12 Demand Forecasting",
  children,
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="min-h-screen max-w-full overflow-x-hidden bg-slate-950 text-slate-100 lg:flex">
      {/* Left Nav Rail */}
      <aside
        className={`border-b border-slate-800 bg-slate-900/90 lg:w-56 lg:shrink-0 lg:border-b-0 lg:border-r ${
          mobileOpen ? "block" : "hidden lg:block"
        }`}
      >
        <div className="flex h-12 items-center border-b border-slate-800 px-4 text-sm font-semibold tracking-tight text-slate-100">
          {title}
        </div>
        <nav className="space-y-1 p-2" aria-label="Primary navigation">
          {navItems.map((item) => {
            const active = item.id === activeId;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectNav?.(item.id);
                  setMobileOpen(false);
                }}
                className={`flex w-full items-center rounded px-3 py-2 text-left text-xs font-medium transition-colors ${
                  active
                    ? "bg-sky-600/20 text-sky-300"
                    : "text-slate-300 hover:bg-slate-800 hover:text-slate-100"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 max-w-full flex-1 flex-col">
        <header className="flex min-h-12 flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/70 px-4 py-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileOpen(!mobileOpen)}
              className="rounded border border-slate-700 px-2 py-1 text-xs text-slate-300 lg:hidden"
              aria-label="Toggle navigation"
            >
              Menu
            </button>
          </div>
          <div className="flex items-center gap-3">{headerRight}</div>
        </header>
        <main className="flex-1 p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
}
