import { useEffect, useMemo, useState } from "react";
import type { NetworkGraph } from "../types";
import {
  createHeuristicEstimator,
  gradientToColor,
  rgbToCss,
  type GradientFlowSnapshot,
} from "../training/gradientFlow";

interface GradientFlowOverlayProps {
  graph: NetworkGraph;
  enabled: boolean;
  onSnapshot?: (snapshot: GradientFlowSnapshot) => void;
}

const STRIP_STOPS = 24;

/**
 * Live gradient-flow legend + debug pane. Computes a snapshot via the
 * pluggable estimator and renders a viridis strip with min/mean/max ticks.
 * Wiring colors into the 3D scene is intentionally deferred (see report).
 */
export function GradientFlowOverlay({ graph, enabled, onSnapshot }: GradientFlowOverlayProps) {
  const [snapshot, setSnapshot] = useState<GradientFlowSnapshot | null>(null);

  useEffect(() => {
    if (!enabled) {
      setSnapshot(null);
      return;
    }
    let cancelled = false;
    const estimator = createHeuristicEstimator();
    estimator.estimate(graph).then((snap) => {
      if (cancelled) return;
      setSnapshot(snap);
      onSnapshot?.(snap);
    });
    return () => {
      cancelled = true;
    };
  }, [graph, enabled, onSnapshot]);

  const stripStops = useMemo(() => {
    if (!snapshot) return [];
    const { min, max } = snapshot;
    return Array.from({ length: STRIP_STOPS }, (_, i) => {
      const t = i / (STRIP_STOPS - 1);
      const value = min + (max - min) * t;
      return { t, color: rgbToCss(gradientToColor(value, min, max)) };
    });
  }, [snapshot]);

  if (!enabled) {
    return (
      <div className="rounded-md border border-slate-700/40 bg-slate-900/40 p-3 text-xs text-slate-400">
        Gradient flow overlay disabled.
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="rounded-md border border-slate-700/40 bg-slate-900/40 p-3 text-xs text-slate-300">
        Estimating gradient flow…
      </div>
    );
  }

  const { min, mean, max, perNode } = snapshot;
  const meanT = max - min < 1e-9 ? 0.5 : (mean - min) / (max - min);

  return (
    <div className="rounded-md border border-slate-700/40 bg-slate-900/60 p-3 text-xs text-slate-200 space-y-2">
      <div className="flex items-center justify-between">
        <span className="font-medium text-slate-100">Gradient Flow (heuristic)</span>
        <span className="text-slate-400">{Object.keys(perNode).length} nodes</span>
      </div>

      <div className="relative h-3 w-full overflow-hidden rounded-sm">
        <div
          className="absolute inset-0"
          style={{
            background: `linear-gradient(to right, ${stripStops
              .map((s) => `${s.color} ${(s.t * 100).toFixed(1)}%`)
              .join(", ")})`,
          }}
        />
        <div
          className="absolute top-0 h-3 w-px bg-white/80"
          style={{ left: `${(meanT * 100).toFixed(1)}%` }}
          title="mean"
        />
      </div>

      <div className="flex justify-between font-mono text-[10px] text-slate-400">
        <span>min {min.toExponential(2)}</span>
        <span>mean {mean.toExponential(2)}</span>
        <span>max {max.toExponential(2)}</span>
      </div>

      <details className="text-[10px] text-slate-400">
        <summary className="cursor-pointer hover:text-slate-200">Debug snapshot JSON</summary>
        <pre className="mt-1 max-h-48 overflow-auto rounded bg-slate-950/70 p-2">
{JSON.stringify(snapshot, null, 2)}
        </pre>
      </details>
    </div>
  );
}

export default GradientFlowOverlay;
