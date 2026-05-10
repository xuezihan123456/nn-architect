import { useMemo, useState } from "react";
import type { NetworkGraph } from "../../types";
import { buildTensorSceneModel } from "./LayoutEngine";
import { DataFlowParticles } from "./DataFlowParticles";
import { HoverInfo } from "./HoverInfo";
import { TensorBlock } from "./TensorBlock";

interface TensorCubeSceneProps {
  graph: NetworkGraph;
  selectedNodeId: string | null;
  onSelectNode: (id: string) => void;
}

export function TensorCubeScene({
  graph,
  selectedNodeId,
  onSelectNode,
}: TensorCubeSceneProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const scene = useMemo(
    () => buildTensorSceneModel(graph, selectedNodeId, 25),
    [graph, selectedNodeId]
  );
  const hoveredNode = graph.nodes.find((node) => node.id === hoveredId) ?? null;

  return (
    <div style={{ position: "relative", width: "100%", height: "100%", minHeight: 360 }}>
      <svg
        role="img"
        aria-label="Tensor cube fallback scene"
        viewBox="0 0 1200 420"
        width="100%"
        height="100%"
        style={{
          display: "block",
          background: "radial-gradient(circle at 50% 20%, rgba(90,246,255,0.12), rgba(5,8,15,0.98) 58%)",
        }}
      >
        <DataFlowParticles flows={scene.flows} />
        {scene.blocks.map((block) => (
          <TensorBlock
            key={block.id}
            block={block}
            onSelect={onSelectNode}
            onHover={setHoveredId}
          />
        ))}
      </svg>
      <div style={{ position: "absolute", right: 16, top: 16, width: 260 }}>
        <HoverInfo node={hoveredNode} />
      </div>
    </div>
  );
}
