import React from "react";
import { motion } from "framer-motion";
import StatusBadge from "./StatusBadge";

function formatMetricValue(value, unit) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  const num = Number(value);
  if (unit === "%") return `${(num * 100).toFixed(1)}%`;
  if (unit === "ratio") return num.toFixed(4);
  return num.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

const cardVariants = {
  hidden: { opacity: 0, y: 8 },
  visible: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.24, ease: [0.22, 1, 0.36, 1] },
  },
};

export default function MetricCard({
  label,
  entry,
  scope,
  formula,
}) {
  const status = entry?.status || "unavailable";
  const isOk = status === "ok";
  const unit = entry?.unit || "";

  return (
    <motion.div
      variants={cardVariants}
      whileHover={{ y: -2 }}
      transition={{ duration: 0.16 }}
      title={formula || undefined}
      className={`f12-surface rounded-xl p-4 transition-colors hover:border-amber-400/35 ${
        isOk ? "opacity-100" : "opacity-80"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-zinc-300">{label}</span>
        {scope && (
          <span className="rounded-md border border-zinc-700/70 bg-zinc-800/80 px-1.5 py-0.5 text-[10px] font-medium text-zinc-200">
            {scope}
          </span>
        )}
      </div>

      <div className="mt-2.5 flex items-baseline justify-between gap-2">
        {isOk ? (
          <div className="tabular-nums text-xl font-semibold tracking-tight text-zinc-100">
            {formatMetricValue(entry.value, unit)}
            {unit && unit !== "%" && unit !== "ratio" && (
              <span className="ml-1 text-xs font-normal text-zinc-400">{unit}</span>
            )}
          </div>
        ) : (
          <div className="text-xs text-zinc-300">
            {entry?.reason || (status === "not_applicable" ? "Not applicable" : "Unavailable")}
          </div>
        )}
        <StatusBadge status={status} />
      </div>
    </motion.div>
  );
}
