import React from "react";

export default function StatusBadge({ tone = "neutral", children }) {
  const styles = {
    success: "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30",
    warning: "bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30",
    danger: "bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30",
    info: "bg-sky-500/15 text-sky-300 ring-1 ring-sky-500/30",
    neutral: "bg-slate-800 text-slate-300 ring-1 ring-slate-700",
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
        styles[tone] || styles.neutral
      }`}
    >
      {children}
    </span>
  );
}
