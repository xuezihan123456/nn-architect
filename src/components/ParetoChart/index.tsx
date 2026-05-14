import { useMemo, useState } from "react";
import { DEVICE_PROFILES } from "../../analysis/device-predictor";
import { findFrontier, type DataPoint, type MetricDimension } from "../../analysis/pareto";
import { DeviceSelector } from "./DeviceSelector";
import { DimensionPicker } from "./DimensionPicker";
import { HighlightCurrent } from "./HighlightCurrent";
import { ParetoLegend } from "./ParetoLegend";
import { ScatterPlot } from "./ScatterPlot";

interface ParetoChartProps {
  points: DataPoint[];
  currentId?: string;
}

export function ParetoChart({ points, currentId }: ParetoChartProps) {
  const [deviceId, setDeviceId] = useState("browser-wasm");
  const [xDimension, setXDimension] = useState<MetricDimension>("latency");
  const [yDimension, setYDimension] = useState<MetricDimension>("accuracy");
  const devices = Object.values(DEVICE_PROFILES);
  const frontier = useMemo(() => findFrontier(points), [points]);
  const current = points.find((point) => point.id === currentId) ?? null;

  return (
    <section
      style={{
        background: "rgba(5,10,20,0.92)",
        border: "1px solid rgba(210,107,255,0.2)",
        borderRadius: 8,
        color: "#d6f6ff",
        padding: 16,
      }}
    >
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, marginBottom: 12 }}>
        <DeviceSelector devices={devices} value={deviceId} onChange={setDeviceId} />
        <DimensionPicker label="X axis" value={xDimension} onChange={setXDimension} />
        <DimensionPicker label="Y axis" value={yDimension} onChange={setYDimension} />
      </div>
      <ScatterPlot
        points={points}
        frontier={frontier}
        xDimension={xDimension}
        yDimension={yDimension}
        currentId={currentId}
      />
      <div style={{ display: "grid", gap: 8, marginTop: 12 }}>
        <HighlightCurrent point={current} />
        <ParetoLegend />
      </div>
    </section>
  );
}

export default ParetoChart;
