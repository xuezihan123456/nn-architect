export function ParetoLegend() {
  return (
    <div style={{ display: "flex", gap: 14, color: "#9fb6d0", fontSize: 12 }}>
      <span><span style={{ color: "#5af6ff" }}>●</span> Current</span>
      <span><span style={{ color: "#ffbf5d" }}>●</span> Neighbor</span>
      <span><span style={{ color: "#d26bff" }}>●</span> Baseline</span>
      <span><span style={{ color: "#ffffff" }}>○</span> Frontier</span>
    </div>
  );
}
