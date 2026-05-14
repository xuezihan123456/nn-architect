import { useEffect, useMemo, useState } from "react";
import type { NetworkGraph } from "../types";
import {
  analyzeWebGPUSupport,
  detectWebGPUCapability,
  type OpSupportStatus,
  type WebGPUCapability,
} from "../runners/onnx-web/opSupport";
import {
  compareBackendBenchmarks,
  type BackendBenchmarkRunner,
  type BackendComparisonResult,
} from "../runners/onnx-web/benchmarkComparator";

interface BackendComparatorProps {
  graph: NetworkGraph;
  benchmark?: BackendBenchmarkRunner;
  iterations?: number;
  onResult?: (result: BackendComparisonResult) => void;
}

const SUPPORT_CLASS: Record<OpSupportStatus, string> = {
  full: "text-emerald-300 bg-emerald-500/10 border-emerald-500/30",
  partial: "text-yellow-300 bg-yellow-500/10 border-yellow-500/30",
  missing: "text-red-300 bg-red-500/10 border-red-500/30",
  unknown: "text-gray-300 bg-gray-500/10 border-gray-500/30",
};

function formatLatency(value?: number): string {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(1)} ms` : "-";
}

export default function BackendComparator({
  graph,
  benchmark,
  iterations = 100,
  onResult,
}: BackendComparatorProps) {
  const [capability, setCapability] = useState<WebGPUCapability | null>(null);
  const [result, setResult] = useState<BackendComparisonResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const support = useMemo(() => analyzeWebGPUSupport(graph), [graph]);

  useEffect(() => {
    let active = true;
    detectWebGPUCapability().then((detected) => {
      if (active) setCapability(detected);
    });
    return () => {
      active = false;
    };
  }, []);

  const runComparison = async () => {
    if (!benchmark) return;
    setRunning(true);
    setError(null);
    try {
      const comparison = await compareBackendBenchmarks(graph, benchmark, {
        iterations,
        timeoutMs: 15_000,
      });
      setResult(comparison);
      onResult?.(comparison);
    } catch (comparisonError) {
      setError(comparisonError instanceof Error ? comparisonError.message : String(comparisonError));
    } finally {
      setRunning(false);
    }
  };

  const speedup = result?.speedup ? `${result.speedup.toFixed(2)}x` : "-";

  return (
    <section className="glass-dark rounded-xl border border-cyan-500/20 p-4 space-y-4">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-cyan-200">Backend comparator</h3>
          <p className="text-xs text-gray-400">
            Compare WASM and WebGPU latency once an onnxruntime-web runner is wired in.
          </p>
        </div>
        <button
          type="button"
          onClick={runComparison}
          disabled={!benchmark || running}
          className="px-3 py-2 text-xs font-medium rounded-lg border border-cyan-500/30 text-cyan-200 disabled:opacity-50 disabled:cursor-not-allowed hover:bg-cyan-500/10 transition-colors"
        >
          {running ? "Running..." : "Run comparison"}
        </button>
      </div>

      <div className="grid grid-cols-3 gap-3 text-xs">
        <div className="rounded-lg border border-white/10 p-3">
          <div className="text-gray-500">WASM P50</div>
          <div className="mt-1 text-white font-semibold">{formatLatency(result?.wasm?.latencyMs.p50)}</div>
        </div>
        <div className="rounded-lg border border-white/10 p-3">
          <div className="text-gray-500">WebGPU P50</div>
          <div className="mt-1 text-white font-semibold">{formatLatency(result?.webgpu?.latencyMs.p50)}</div>
        </div>
        <div className="rounded-lg border border-white/10 p-3">
          <div className="text-gray-500">Speedup</div>
          <div className="mt-1 text-white font-semibold">{speedup}</div>
        </div>
      </div>

      <div className="rounded-lg border border-white/10 p-3 text-xs">
        <div className="flex items-center justify-between gap-3">
          <span className="text-gray-400">Browser WebGPU</span>
          <span className={capability?.available ? "text-emerald-300" : "text-yellow-300"}>
            {capability ? (capability.available ? "available" : "unavailable") : "checking"}
          </span>
        </div>
        {capability?.adapter && <div className="mt-1 text-gray-500">{capability.adapter}</div>}
        {capability?.reason && <div className="mt-1 text-gray-500">{capability.reason}</div>}
      </div>

      <div>
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="font-medium text-gray-300">Operator compatibility</span>
          <span className={support.canUseWebGPU ? "text-emerald-300" : "text-yellow-300"}>
            recommended: {support.recommendedBackend}
          </span>
        </div>
        <div className="overflow-hidden rounded-lg border border-white/10">
          <table className="w-full text-left text-xs">
            <thead className="bg-white/5 text-gray-500">
              <tr>
                <th className="px-3 py-2 font-medium">Layer</th>
                <th className="px-3 py-2 font-medium">ONNX op</th>
                <th className="px-3 py-2 font-medium">Support</th>
                <th className="px-3 py-2 font-medium">Nodes</th>
              </tr>
            </thead>
            <tbody>
              {support.rows.map((row) => (
                <tr key={row.onnxOp} className="border-t border-white/5">
                  <td className="px-3 py-2 text-gray-300">{row.layerType}</td>
                  <td className="px-3 py-2 text-gray-300">{row.onnxOp}</td>
                  <td className="px-3 py-2">
                    <span className={`inline-flex rounded-full border px-2 py-0.5 ${SUPPORT_CLASS[row.support]}`}>
                      {row.support}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-gray-500">{row.nodeIds.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {!benchmark && (
        <p className="text-xs text-yellow-300">
          Runner integration is not connected in this component yet. Pass a benchmark function from the future
          onnxruntime-web session manager to enable live latency comparison.
        </p>
      )}
      {error && <p className="text-xs text-red-300">{error}</p>}
      {result?.warnings.length ? (
        <div className="space-y-1 text-xs text-yellow-300">
          {result.warnings.map((warning, index) => (
            <p key={`${warning}-${index}`}>{warning}</p>
          ))}
        </div>
      ) : null}
    </section>
  );
}
