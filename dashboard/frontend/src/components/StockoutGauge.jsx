import React from "react";
import { motion } from "framer-motion";

export default function StockoutGauge({ serviceLevel = 0.95 }) {
  const riskPct = Math.max(0, Math.min(100, (1 - serviceLevel) * 100));
  const fillPct = Math.min(100, Math.max(0, serviceLevel * 100));
  return (
    <div className="f12-surface rounded-xl p-4">
      <div className="flex items-center justify-between text-xs text-zinc-400">
        <span>Target Stockout Budget</span>
        <span className="font-mono tabular-nums text-amber-300">{riskPct.toFixed(1)}%</span>
      </div>
      <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-zinc-800/90">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${fillPct}%` }}
          transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
          className="h-full rounded-full bg-gradient-to-r from-amber-500 to-amber-300"
        />
      </div>
      <p className="mt-1.5 text-[11px] tabular-nums text-zinc-400">
        Service level {(serviceLevel * 100).toFixed(1)}%
      </p>
    </div>
  );
}
