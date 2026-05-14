import { useCallback, useEffect, useState } from "react";
import {
  appendBlockTemplate,
  appendLayer,
  applyInputShape,
  batchAddLayers,
  DEFAULT_INPUT_SHAPE,
  deleteLayerNode,
  parseInputShapeText,
  reorderLayerNodes,
  updateLayerParams,
} from "../utils/networkBuilder";
import { generateAndFormat } from "../utils/codeGenerator";
import {
  downloadJSON,
  loadFromLocalStorage,
  saveToLocalStorage,
  uploadJSON,
} from "../utils/serializer";
import { useHistory } from "./useHistory";
import type { LayerParamsMap, LayerType, NetworkNode, NetworkEdge, Shape } from "../types";
import { wouldCreateCycle, edgeExists, generateEdgeId } from "../utils/dagEditor";

type ViewMode = "list" | "visual" | "3d";

interface GeneratedCodeState {
  code: string;
  valid: boolean;
  errors: string[];
}

let idCounter = 0;

function generateNodeId(): string {
  return `node_${++idCounter}_${Date.now()}`;
}

function generateBlockPrefix(templateIndex: number): string {
  return `block_${templateIndex}_${++idCounter}`;
}

export function useNetworkDesigner() {
  const [initialState] = useState(() => {
    const savedNetwork = loadFromLocalStorage();

    return {
      initialNodes: savedNetwork?.nodes ?? [],
      initialInputShape: savedNetwork?.inputShape ?? DEFAULT_INPUT_SHAPE,
      initialEdges: savedNetwork?.edges ?? [],
    };
  });

  const history = useHistory<NetworkNode[]>(
    applyInputShape(initialState.initialNodes, initialState.initialInputShape)
  );
  const nodes = history.state;

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [inputShape, setInputShape] = useState<Shape>(initialState.initialInputShape);
  const [inputShapeText, setInputShapeText] = useState(
    initialState.initialInputShape.join(", ")
  );
  const [editingInputShape, setEditingInputShape] = useState(false);
  const [showCode, setShowCode] = useState(false);
  const [generatedCode, setGeneratedCode] = useState<GeneratedCodeState | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("list");
  const [edges, setEdges] = useState<NetworkEdge[]>(initialState.initialEdges);

  useEffect(() => {
    saveToLocalStorage({ nodes, edges, inputShape });
  }, [nodes, edges, inputShape]);

  const handleGenerateCode = useCallback(() => {
    setGeneratedCode(generateAndFormat({ nodes, edges, inputShape }));
    setShowCode(true);
  }, [nodes, edges, inputShape]);

  const handleAddEdge = useCallback(
    (sourceId: string, targetId: string) => {
      if (sourceId === targetId) return;
      if (edgeExists(edges, sourceId, targetId)) return;
      if (wouldCreateCycle(nodes, edges, sourceId, targetId)) return;
      setEdges((prev) => [
        ...prev,
        { id: generateEdgeId(), sourceId, targetId },
      ]);
    },
    [edges, nodes]
  );

  const handleDeleteEdge = useCallback((edgeId: string) => {
    setEdges((prev) => prev.filter((e) => e.id !== edgeId));
  }, []);

  const handleClearEdges = useCallback(() => {
    setEdges([]);
  }, []);

  const handleDropLayer = useCallback(
    (layerType: LayerType) => {
      history.push(appendLayer(nodes, inputShape, layerType, generateNodeId));
    },
    [history, inputShape, nodes]
  );

  const handleBatchAdd = useCallback(
    (layerType: LayerType, count: number) => {
      history.push(batchAddLayers(nodes, inputShape, layerType, count, generateNodeId));
    },
    [history, inputShape, nodes]
  );

  const handleDropBlock = useCallback(
    (templateIndex: number) => {
      history.push(
        appendBlockTemplate(
          nodes,
          inputShape,
          templateIndex,
          generateBlockPrefix(templateIndex)
        )
      );
    },
    [history, inputShape, nodes]
  );

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      history.push(deleteLayerNode(nodes, inputShape, nodeId));
      setSelectedNodeId((currentId) => (currentId === nodeId ? null : currentId));
      // Also remove edges connected to this node
      setEdges((prev) =>
        prev.filter((e) => e.sourceId !== nodeId && e.targetId !== nodeId)
      );
    },
    [history, inputShape, nodes]
  );

  const handleParamChange = useCallback(
    (nodeId: string, params: LayerParamsMap[LayerType]) => {
      history.push(updateLayerParams(nodes, inputShape, nodeId, params));
    },
    [history, inputShape, nodes]
  );

  const handleReorderNode = useCallback(
    (fromIndex: number, toIndex: number) => {
      history.push(reorderLayerNodes(nodes, inputShape, fromIndex, toIndex));
    },
    [history, inputShape, nodes]
  );

  const handleInputShapeSubmit = useCallback(() => {
    try {
      const parsedInputShape = parseInputShapeText(inputShapeText);
      setInputShape(parsedInputShape);
      history.push(applyInputShape(nodes, parsedInputShape));
    } catch {
      setInputShapeText(inputShape.join(", "));
    }

    setEditingInputShape(false);
  }, [history, inputShape, inputShapeText, nodes]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Delete" || !selectedNodeId) {
        return;
      }

      const target = event.target as HTMLElement;
      if (target.tagName === "INPUT" || target.tagName === "TEXTAREA") {
        return;
      }

      handleDeleteNode(selectedNodeId);
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleDeleteNode, selectedNodeId]);

  const handleImport = useCallback(async () => {
    const graph = await uploadJSON();
    if (!graph) {
      return;
    }

    setInputShape(graph.inputShape);
    setInputShapeText(graph.inputShape.join(", "));
    setEdges(graph.edges ?? []);
    history.push(applyInputShape(graph.nodes, graph.inputShape));
  }, [history]);

  const handleExport = useCallback(() => {
    downloadJSON({ nodes, edges, inputShape });
  }, [inputShape, nodes, edges]);

  const handleLoadFromJson = useCallback(
    (data: { nodes: NetworkNode[]; edges?: NetworkEdge[]; inputShape: Shape }) => {
      setInputShape(data.inputShape);
      setInputShapeText(data.inputShape.join(", "));
      setEdges(data.edges ?? []);
      history.push(applyInputShape(data.nodes, data.inputShape));
    },
    [history]
  );

  const selectedNode = nodes.find((node) => node.id === selectedNodeId) ?? null;

  return {
    nodes,
    edges,
    selectedNodeId,
    selectedNode,
    inputShape,
    inputShapeText,
    editingInputShape,
    showCode,
    generatedCode,
    viewMode,
    history,
    setInputShapeText,
    setEditingInputShape,
    setSelectedNodeId,
    setShowCode,
    setViewMode,
    handleAddEdge,
    handleDeleteEdge,
    handleClearEdges,
    handleBatchAdd,
    handleDeleteNode,
    handleDropBlock,
    handleDropLayer,
    handleExport,
    handleGenerateCode,
    handleImport,
    handleInputShapeSubmit,
    handleLoadFromJson,
    handleParamChange,
    handleReorderNode,
  };
}
