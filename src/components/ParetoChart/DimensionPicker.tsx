import type { MetricDimension } from "../../analysis/pareto";

const DIMENSIONS: MetricDimension[] = ["latency", "accuracy", "params", "flops", "memory"];

interface DimensionPickerProps {
  label: string;
  value: MetricDimension;
  onChange: (dimension: MetricDimension) => void;
}

export function DimensionPicker({ label, value, onChange }: DimensionPickerProps) {
  return (
    <label style={{ display: "grid", gap: 4, color: "#9fb6d0", fontSize: 12 }}>
      {label}
      <select
        value={value}
        onChange={(event) => onChange(event.target.value as MetricDimension)}
        style={{
          background: "rgba(8,14,26,0.95)",
          border: "1px solid rgba(90,246,255,0.25)",
          borderRadius: 6,
          color: "#d6f6ff",
          padding: "6px 8px",
        }}
      >
        {DIMENSIONS.map((dimension) => (
          <option key={dimension} value={dimension}>{dimension}</option>
        ))}
      </select>
    </label>
  );
}
