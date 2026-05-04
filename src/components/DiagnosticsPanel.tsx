import { useState } from "react";
import { diagnoseNetwork, sortDiagnostics } from "../utils/networkDiagnostics";
import type { Diagnostic } from "../utils/networkDiagnostics";
import type { NetworkGraph } from "../types";
import { DIAGNOSTIC_TEXT } from "../utils/uiText";

interface DiagnosticsPanelProps {
  graph: NetworkGraph;
}

const severityColors: Record<string, string> = {
  error: "text-red-400 bg-red-500/10 border-red-500/30",
  warning: "text-yellow-400 bg-yellow-500/10 border-yellow-500/30",
  info: "text-cyan-400 bg-cyan-500/10 border-cyan-500/30",
};

const severityIcons: Record<string, string> = {
  error: "✕",
  warning: "⚠",
  info: "ℹ",
};

export default function DiagnosticsPanel({ graph }: DiagnosticsPanelProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [diags, setDiags] = useState<Diagnostic[]>([]);

  const runDiagnostics = () => {
    const results = sortDiagnostics(diagnoseNetwork(graph));
    setDiags(results);
    setIsOpen(true);
  };

  const errorCount = diags.filter((d) => d.severity === "error").length;
  const warningCount = diags.filter((d) => d.severity === "warning").length;

  if (!isOpen) {
    return (
      <button
        onClick={runDiagnostics}
        className="fixed bottom-4 right-4 z-50 tech-button px-4 py-2 text-xs font-semibold
                   text-white rounded-lg flex items-center gap-2"
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
            d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        {DIAGNOSTIC_TEXT.runDiag}
      </button>
    );
  }

  return (
    <div className="fixed bottom-4 right-4 z-50 w-96 max-h-[60vh] glass border border-purple-500/30
                    rounded-xl shadow-[0_0_30px_rgba(191,0,255,0.15)] flex flex-col overflow-hidden">
      <div className="px-4 py-3 border-b border-purple-500/20 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-purple-400 pulse-glow" />
          <h3 className="text-sm font-bold text-purple-300 tracking-wider uppercase">
            {DIAGNOSTIC_TEXT.title}
          </h3>
          {errorCount > 0 && (
            <span className="px-1.5 py-0.5 text-[10px] font-bold bg-red-500/20 text-red-400 rounded-full">
              {errorCount}
            </span>
          )}
          {warningCount > 0 && (
            <span className="px-1.5 py-0.5 text-[10px] font-bold bg-yellow-500/20 text-yellow-400 rounded-full">
              {warningCount}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={runDiagnostics}
            className="w-6 h-6 rounded flex items-center justify-center text-gray-400
                       hover:text-cyan-300 hover:bg-cyan-500/10 transition-colors"
            title="刷新"
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
            </svg>
          </button>
          <button
            onClick={() => setIsOpen(false)}
            className="w-6 h-6 rounded flex items-center justify-center text-gray-400
                       hover:text-red-300 hover:bg-red-500/10 transition-colors"
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-2">
        {diags.length === 0 ? (
          <div className="text-center py-8 text-gray-500 text-sm">{DIAGNOSTIC_TEXT.noIssues}</div>
        ) : (
          diags.map((d) => (
            <div
              key={d.id}
              className={`border rounded-lg p-3 ${severityColors[d.severity]}`}
            >
              <div className="flex items-start gap-2">
                <span className="text-sm mt-0.5 shrink-0">{severityIcons[d.severity]}</span>
                <div className="min-w-0">
                  <div className="text-xs font-bold uppercase tracking-wider opacity-60 mb-0.5">
                    {d.category}
                  </div>
                  <div className="text-sm font-medium">{d.title}</div>
                  <div className="text-xs opacity-70 mt-1">{d.detail}</div>
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
