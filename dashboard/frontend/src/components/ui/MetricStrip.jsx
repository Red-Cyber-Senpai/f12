import React from "react";
import { motion } from "framer-motion";
import MetricCard from "./MetricCard";

const METRIC_META = {
  mae: { label: "MAE", formula: "mean(|y - q50|)" },
  wape: { label: "WAPE", formula: "sum(|y - q50|) / sum(|y|)" },
  smape: { label: "sMAPE", formula: "mean(2|y - q50| / (|y| + |q50|))" },
  wql: { label: "WQL", formula: "sum(pinball_mean) / sum(|y|)" },
  coverage_80: { label: "80% Coverage", formula: "share of rows with q10 <= y <= q90" },
  bias: { label: "Bias", formula: "sum(q50 - y) / sum(|y|)" },
  mase: { label: "MASE", formula: "MAE / in-sample seasonal-naive MAE" },
  wmae: { label: "WMAE", formula: "sum(w * |y - q50|) / sum(w) (Walmart)" },
  interval_width: { label: "Mean Width", formula: "mean(q90 - q10)" },
};

const containerVariants = {
  hidden: {},
  visible: {
    transition: {
      staggerChildren: 0.04,
    },
  },
};

export default function MetricStrip({ metricPayload }) {
  if (!metricPayload || !metricPayload.metrics) return null;
  const { scope, metrics } = metricPayload;

  return (
    <motion.div
      variants={containerVariants}
      initial="hidden"
      animate="visible"
      className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5"
    >
      {Object.entries(metrics).map(([key, entry]) => {
        const meta = METRIC_META[key] || { label: key.toUpperCase() };
        return (
          <MetricCard
            key={key}
            label={meta.label}
            formula={meta.formula}
            scope={scope}
            entry={entry}
          />
        );
      })}
    </motion.div>
  );
}
