import type { DataPoint, MetricDimension } from "../../analysis/pareto";

interface ScatterPlotProps {
  points: DataPoint[];
  frontier: DataPoint[];
  xDimension: MetricDimension;
  yDimension: MetricDimension;
  currentId?: string;
}

function domain(points: DataPoint[], dimension: MetricDimension): [number, number] {
  const values = points.map((point) => point.metrics[dimension]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  return min === max ? [min - 1, max + 1] : [min, max];
}

function scale(value: number, input: [number, number], output: [number, number]): number {
  const t = (value - input[0]) / (input[1] - input[0]);
  return output[0] + t * (output[1] - output[0]);
}

export function ScatterPlot({
  points,
  frontier,
  xDimension,
  yDimension,
  currentId,
}: ScatterPlotProps) {
  if (points.length === 0) {
    return <div style={{ color: "#9fb6d0", fontSize: 12 }}>No Pareto points yet.</div>;
  }

  const xDomain = domain(points, xDimension);
  const yDomain = domain(points, yDimension);
  const frontierIds = new Set(frontier.map((point) => point.id));

  return (
    <svg viewBox="0 0 560 320" width="100%" height="320" role="img" aria-label="Pareto scatter plot">
      <rect x="0" y="0" width="560" height="320" fill="rgba(5,10,20,0.88)" />
      <line x1="54" y1="270" x2="520" y2="270" stroke="rgba(214,246,255,0.24)" />
      <line x1="54" y1="30" x2="54" y2="270" stroke="rgba(214,246,255,0.24)" />
      <text x="286" y="304" fill="#9fb6d0" fontSize="12" textAnchor="middle">{xDimension}</text>
      <text x="16" y="150" fill="#9fb6d0" fontSize="12" textAnchor="middle" transform="rotate(-90 16 150)">{yDimension}</text>
      {points.map((point) => {
        const x = scale(point.metrics[xDimension], xDomain, [70, 510]);
        const y = scale(point.metrics[yDimension], yDomain, [260, 42]);
        const isCurrent = point.id === currentId;
        const isFrontier = frontierIds.has(point.id);
        return (
          <g key={point.id}>
            <circle
              cx={x}
              cy={y}
              r={isCurrent ? 7 : 5}
              fill={isCurrent ? "#5af6ff" : point.kind === "neighbor" ? "#ffbf5d" : "#d26bff"}
              fillOpacity={isFrontier ? 0.95 : 0.48}
              stroke={isFrontier ? "#ffffff" : "transparent"}
              strokeWidth={1}
            />
            {isCurrent && <text x={x + 10} y={y - 8} fill="#5af6ff" fontSize="11">current</text>}
          </g>
        );
      })}
    </svg>
  );
}
