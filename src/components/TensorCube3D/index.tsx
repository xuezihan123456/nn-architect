import type { NetworkGraph } from "../../types";
import { TensorCubeScene } from "./Scene";

interface TensorCube3DProps {
  graph: NetworkGraph;
  selectedNodeId?: string | null;
  onSelectNode?: (id: string) => void;
}

export function TensorCube3D({
  graph,
  selectedNodeId = null,
  onSelectNode = () => {},
}: TensorCube3DProps) {
  return (
    <TensorCubeScene
      graph={graph}
      selectedNodeId={selectedNodeId}
      onSelectNode={onSelectNode}
    />
  );
}

export default TensorCube3D;
