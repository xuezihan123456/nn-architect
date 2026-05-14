import type { DataPoint } from "../../analysis/pareto";

interface HighlightCurrentProps {
  point: DataPoint | null;
}

export function HighlightCurrent({ point }: HighlightCurrentProps) {
  if (!point) {
    return <p style={{ color: "#9fb6d0", fontSize: 12 }}>No current network point.</p>;
  }

  return (
    <p style={{ color: "#d6f6ff", fontSize: 12, margin: 0 }}>
      Current: {point.metrics.latency.toFixed(2)} ms / {(point.metrics.accuracy * 100).toFixed(1)}% acc / {point.metrics.params.toLocaleString()} params
    </p>
  );
}
