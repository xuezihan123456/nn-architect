import type { NetworkNode } from "../../types";

interface HoverInfoProps {
  node: NetworkNode | null;
  latencyMs?: number;
}

function formatShape(shape: number[] | null): string {
  return shape ? `[${shape.join(" x ")}]` : "?";
}

export function HoverInfo({ node, latencyMs }: HoverInfoProps) {
  if (!node) return null;

  const params = Object.entries(node.params as Record<string, unknown>)
    .slice(0, 3)
    .map(([key, value]) => `${key}: ${Array.isArray(value) ? value.join("x") : String(value)}`)
    .join(" / ");

  return (
    <aside
      style={{
        border: "1px solid rgba(90, 246, 255, 0.25)",
        borderRadius: 8,
        background: "rgba(5, 10, 20, 0.88)",
        color: "#d6f6ff",
        fontSize: 12,
        padding: 12,
      }}
    >
      <div style={{ color: "#5af6ff", fontWeight: 700 }}>{node.type}</div>
      <div>Shape: {formatShape(node.outputShape)}</div>
      <div>Params: {params || "none"}</div>
      <div>Latency: {latencyMs === undefined ? "not measured" : `${latencyMs.toFixed(1)} ms`}</div>
    </aside>
  );
}
