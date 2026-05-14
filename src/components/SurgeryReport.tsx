import { useMemo } from "react";
import type { MigrationPlan } from "../surgery/types";
import { generateMigrationScript } from "../surgery/scriptGen";

interface SurgeryReportProps {
  plan: MigrationPlan;
  onCopyScript?: (text: string) => void;
}

/**
 * Renders a weight-aware migration plan: survival summary chips, per-node
 * table, LoRA suggestions, warnings, and a copy button that exports a Python
 * migration script via the provided callback.
 */
export function SurgeryReport({ plan, onCopyScript }: SurgeryReportProps) {
  const counts = useMemo(() => {
    const full = plan.survivals.filter((s) => s.survives === "full").length;
    const partial = plan.survivals.filter((s) => s.survives === "partial").length;
    const retrain = plan.mustRetrain.length;
    return { full, partial, retrain };
  }, [plan]);

  const handleCopy = () => {
    const text = generateMigrationScript(plan, "old_checkpoint.pt", "new_checkpoint.pt");
    onCopyScript?.(text);
  };

  return (
    <div className="flex flex-col gap-4 p-4 rounded-lg bg-slate-50 border border-slate-200 text-slate-900">
      <header className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">Migration Plan</h2>
          <p className="text-sm text-slate-600 mt-1">{plan.summary}</p>
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="shrink-0 px-3 py-1.5 text-sm font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 transition-colors"
        >
          Copy migration script
        </button>
      </header>

      <div className="flex flex-wrap gap-2">
        <Chip label="Full reuse" value={counts.full} tone="green" />
        <Chip label="Partial" value={counts.partial} tone="amber" />
        <Chip label="Re-train" value={counts.retrain} tone="rose" />
        <Chip label="LoRA stitches" value={plan.lora.length} tone="indigo" />
        <Chip
          label="Trainable params"
          value={plan.estimatedTrainableParams.toLocaleString()}
          tone="slate"
        />
      </div>

      <section>
        <h3 className="text-sm font-semibold mb-2">Per-layer survival</h3>
        <div className="overflow-x-auto border border-slate-200 rounded-md">
          <table className="min-w-full text-xs">
            <thead className="bg-slate-100 text-slate-700">
              <tr>
                <th className="text-left px-3 py-2">Node</th>
                <th className="text-left px-3 py-2">Type</th>
                <th className="text-left px-3 py-2">Status</th>
                <th className="text-left px-3 py-2">Shape</th>
                <th className="text-left px-3 py-2">Reason</th>
              </tr>
            </thead>
            <tbody>
              {plan.survivals.map((s) => (
                <tr key={s.nodeId} className="border-t border-slate-100">
                  <td className="px-3 py-2 font-mono text-[11px]">{s.nodeId}</td>
                  <td className="px-3 py-2">{s.layerType}</td>
                  <td className="px-3 py-2">
                    <StatusBadge status={s.survives} />
                  </td>
                  <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
                    {shapeText(s.shapeBefore)} → {shapeText(s.shapeAfter)}
                  </td>
                  <td className="px-3 py-2 text-slate-700">{s.reason}</td>
                </tr>
              ))}
              {plan.survivals.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-3 py-4 text-center text-slate-500">
                    No surviving layers — every layer needs re-training.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {plan.lora.length > 0 && (
        <section>
          <h3 className="text-sm font-semibold mb-2">LoRA stitch suggestions</h3>
          <ul className="space-y-1.5 text-sm">
            {plan.lora.map((l, i) => (
              <li
                key={`${l.betweenNodes[0]}-${l.betweenNodes[1]}-${i}`}
                className="px-3 py-2 rounded-md bg-indigo-50 border border-indigo-200"
              >
                <span className="font-mono text-xs text-indigo-900">
                  {l.betweenNodes[0]} → {l.betweenNodes[1]}
                </span>
                <span className="ml-2 text-xs font-semibold text-indigo-700">
                  rank={l.rank}
                </span>
                <p className="text-xs text-indigo-900/80 mt-1">{l.reason}</p>
              </li>
            ))}
          </ul>
        </section>
      )}

      {plan.warnings.length > 0 && (
        <section>
          <h3 className="text-sm font-semibold mb-2 text-amber-800">Warnings</h3>
          <ul className="list-disc list-inside space-y-1 text-xs text-amber-900">
            {plan.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

const TONE_CLASS: Record<string, string> = {
  green: "bg-emerald-100 text-emerald-800 border-emerald-200",
  amber: "bg-amber-100 text-amber-800 border-amber-200",
  rose: "bg-rose-100 text-rose-800 border-rose-200",
  indigo: "bg-indigo-100 text-indigo-800 border-indigo-200",
  slate: "bg-slate-200 text-slate-800 border-slate-300",
};

function Chip({
  label,
  value,
  tone,
}: {
  label: string;
  value: number | string;
  tone: keyof typeof TONE_CLASS;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-medium ${TONE_CLASS[tone]}`}
    >
      <span>{label}</span>
      <span className="font-mono font-semibold">{value}</span>
    </span>
  );
}

function StatusBadge({ status }: { status: "full" | "partial" | "none" }) {
  const tone =
    status === "full" ? "green" : status === "partial" ? "amber" : "rose";
  const label =
    status === "full" ? "full" : status === "partial" ? "partial" : "re-train";
  return (
    <span
      className={`inline-block px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase tracking-wide border ${TONE_CLASS[tone]}`}
    >
      {label}
    </span>
  );
}

function shapeText(shape: number[] | undefined): string {
  if (!shape || shape.length === 0) return "—";
  return `[${shape.join(",")}]`;
}
