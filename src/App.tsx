import { DndProvider } from "react-dnd";
import { HTML5Backend } from "react-dnd-html5-backend";
import { lazy, Suspense, useMemo, useState } from "react";
import BackendComparator from "./components/BackendComparator";
import ChatArchitect from "./components/ChatArchitect";
import CodePreview from "./components/CodePreview";
import DiagnosticsPanel from "./components/DiagnosticsPanel";
import ExportDialog from "./components/ExportDialog";
import FeatureMapPanel from "./components/FeatureMapPanel";
import HubSearch from "./components/HubSearch";
import LayerPalette from "./components/LayerPalette";
import NetworkCanvas from "./components/NetworkCanvas";
import NetworkVisualizer from "./components/NetworkVisualizer";
import ParamsEditor from "./components/ParamsEditor";
import ParetoChart from "./components/ParetoChart";
import PasteCodeDialog from "./components/PasteCodeDialog";
import PixelTracePanel from "./components/PixelTracePanel";
// Heavy three.js-based 3D viewer is code-split into the "three" chunk so it
// does not bloat the main entry. Loaded only when the user switches to 3D view.
const TensorCube3D = lazy(() => import("./components/TensorCube3D"));
import TemplateMarketplace from "./components/TemplateMarketplace";
import TutorialOverlay from "./components/TutorialOverlay";
import { useNetworkDesigner } from "./hooks/useNetworkDesigner";
import { useCollaboration } from "./hooks/useCollaboration";
import { buildParetoPoint, generateNeighbors } from "./analysis/pareto";
import { DEVICE_PROFILES, predictLatency } from "./analysis/device-predictor";
import { generateJaxCode } from "./exporters/jax";
import { onnxWebRunner } from "./runners/onnx-web";
import { generateInferenceScript } from "./utils/inferenceGenerator";
import { generateAndFormat as generateTensorFlowAndFormat } from "./utils/codeGeneratorTf";
import { APP_TEXT, INFERENCE_TEXT } from "./utils/uiText";
import type { NetworkGraph, NetworkNode } from "./types";

function estimateArchitectureAccuracy(graph: NetworkGraph, neighborIndex = 0): number {
  const convCount = graph.nodes.filter((node) => node.type === "Conv2d").length;
  const attentionCount = graph.nodes.filter((node) => node.type === "MultiHeadAttention").length;
  const depthSignal = Math.min(graph.nodes.length, 80) * 0.0018;
  const structureSignal = convCount * 0.006 + attentionCount * 0.01;
  const neighborPenalty = neighborIndex * 0.004;
  return Number(Math.min(0.92, 0.58 + depthSignal + structureSignal - neighborPenalty).toFixed(4));
}

function App() {
  const {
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
  } = useNetworkDesigner();

  const [showTutorial, setShowTutorial] = useState(false);
  const [showTemplates, setShowTemplates] = useState(false);
  const [showPasteCode, setShowPasteCode] = useState(false);
  const [showArchitect, setShowArchitect] = useState(false);
  const [showHubSearch, setShowHubSearch] = useState(false);
  const [showFeatureMap, setShowFeatureMap] = useState(false);
  const [showPixelTrace, setShowPixelTrace] = useState(false);
  const [showPareto, setShowPareto] = useState(false);
  const [showBackend, setShowBackend] = useState(false);
  const [showEdgeExport, setShowEdgeExport] = useState(false);

  const graph = useMemo<NetworkGraph>(
    () => ({ nodes, edges, inputShape }),
    [edges, inputShape, nodes]
  );
  const tensorflowPreview = useMemo(() => generateTensorFlowAndFormat(graph), [graph]);
  const jaxPreview = useMemo(() => generateJaxCode(graph), [graph]);
  const paretoPoints = useMemo(() => {
    if (nodes.length === 0) return [];
    const device = DEVICE_PROFILES["browser-wasm"] ?? Object.values(DEVICE_PROFILES)[0];
    const currentLatency = predictLatency(graph, device).p50;
    const points = [
      buildParetoPoint({
        id: "current",
        graph,
        latency: currentLatency,
        accuracy: estimateArchitectureAccuracy(graph),
        kind: "current",
        label: "当前网络",
      }),
    ];

    generateNeighbors(graph, 8).forEach((neighbor, index) => {
      points.push(
        buildParetoPoint({
          id: `neighbor-${index + 1}`,
          graph: neighbor,
          latency: predictLatency(neighbor, device).p50,
          accuracy: estimateArchitectureAccuracy(neighbor, index + 1),
          kind: "neighbor",
          label: `候选 ${index + 1}`,
        })
      );
    });

    return points;
  }, [graph, nodes.length]);

  const { remoteUsers, isConnected } = useCollaboration(
    nodes, edges, inputShape, selectedNodeId,
    () => {
      // 远程更新回调（暂不自动合并，避免冲突）
    }
  );

  const handleExportInference = () => {
    const script = generateInferenceScript(graph);
    const blob = new Blob([script], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "inference.py";
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const handleLoadGraph = (incomingGraph: NetworkGraph) => {
    handleLoadFromJson({
      nodes: incomingGraph.nodes,
      edges: incomingGraph.edges,
      inputShape: incomingGraph.inputShape,
    });
  };

  const benchmarkBackend = async (
    candidateGraph: NetworkGraph,
    backend: "wasm" | "webgpu",
    options: { iterations?: number; timeoutMs?: number }
  ) => {
    const result = await onnxWebRunner.benchmark(candidateGraph, {
      backend,
      iterations: options.iterations,
      timeoutMs: options.timeoutMs,
    });
    return {
      backend,
      latencyMs: result.latencyMs,
      memoryMB: result.memoryMB,
      warnings: result.warnings,
      errors: result.errors,
    };
  };

  const invalidLayerCount = nodes.filter(
    (node) => node.outputShape === null && node.inputShape !== null
  ).length;

  return (
    <DndProvider backend={HTML5Backend}>
      <div className="h-screen bg-[#0a0a0f] text-gray-100 flex flex-col overflow-hidden">
        <header className="h-16 glass border-b border-cyan-500/20 flex items-center px-6 shrink-0 relative overflow-hidden">
          <div className="absolute inset-0 bg-gradient-to-r from-cyan-500/5 via-transparent to-purple-500/5" />

          <div className="relative flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-purple-500 flex items-center justify-center shadow-[0_0_20px_rgba(0,245,255,0.18)]">
              <span className="text-white font-bold text-sm">NN</span>
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-[0.18em] text-white">
                {APP_TEXT.title}
              </h1>
              <p className="text-xs text-gray-500">{APP_TEXT.subtitle}</p>
            </div>
          </div>

          <div className="relative ml-6">
            {editingInputShape ? (
              <div className="flex items-center gap-1">
                <span className="text-xs text-cyan-400 font-mono">{APP_TEXT.inputShape}: [</span>
                <input
                  autoFocus
                  className="bg-transparent border-b border-cyan-500 text-xs font-mono text-cyan-300 w-36 outline-none"
                  value={inputShapeText}
                  onChange={(event) => setInputShapeText(event.target.value)}
                  onBlur={handleInputShapeSubmit}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      handleInputShapeSubmit();
                    }

                    if (event.key === "Escape") {
                      setInputShapeText(inputShape.join(", "));
                      setEditingInputShape(false);
                    }
                  }}
                />
                <span className="text-xs text-cyan-400 font-mono">]</span>
              </div>
            ) : (
              <button
                onClick={() => {
                  setInputShapeText(inputShape.join(", "));
                  setEditingInputShape(true);
                }}
                className="tech-badge px-3 py-1 rounded-full hover:border-cyan-400/50 transition-colors"
                title="编辑输入形状"
              >
                <span className="text-xs font-mono text-cyan-300">
                  {APP_TEXT.inputShape}: [{inputShape.join(", ")}]
                </span>
              </button>
            )}
          </div>

          <div className="relative ml-4 flex items-center gap-4 text-xs text-gray-400">
            <span>
              <span className="text-cyan-400 font-semibold">{nodes.length}</span> {APP_TEXT.layerCount}
            </span>
            <span>
              <span className="text-purple-400 font-semibold">{invalidLayerCount}</span> {APP_TEXT.errorCount}
            </span>
          </div>

          <div className="relative ml-4 flex items-center gap-1">
            <button
              onClick={history.undo}
              disabled={!history.canUndo}
              className="w-7 h-7 rounded flex items-center justify-center text-gray-400
                         hover:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-30
                         disabled:cursor-not-allowed transition-colors"
              title={`${APP_TEXT.undo} (Ctrl+Z)`}
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 10h10a5 5 0 015 5v2M3 10l4-4M3 10l4 4" />
              </svg>
            </button>
            <button
              onClick={history.redo}
              disabled={!history.canRedo}
              className="w-7 h-7 rounded flex items-center justify-center text-gray-400
                         hover:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-30
                         disabled:cursor-not-allowed transition-colors"
              title={`${APP_TEXT.redo} (Ctrl+Shift+Z)`}
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 10H11a5 5 0 00-5 5v2M21 10l-4-4M21 10l-4 4" />
              </svg>
            </button>
          </div>

          <div className="relative ml-4 flex items-center glass-dark rounded-lg p-0.5">
            <button
              onClick={() => setViewMode("list")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
                viewMode === "list"
                  ? "bg-gradient-to-r from-cyan-500/30 to-blue-500/30 text-cyan-300 shadow-[0_0_10px_rgba(0,245,255,0.2)]"
                  : "text-gray-500 hover:text-gray-300"
              }`}
            >
              <span className="flex items-center gap-1.5">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
                </svg>
                {APP_TEXT.listView}
              </span>
            </button>
            <button
              onClick={() => setViewMode("visual")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
                viewMode === "visual"
                  ? "bg-gradient-to-r from-purple-500/30 to-pink-500/30 text-purple-300 shadow-[0_0_10px_rgba(191,0,255,0.2)]"
                  : "text-gray-500 hover:text-gray-300"
              }`}
            >
              <span className="flex items-center gap-1.5">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
                {APP_TEXT.visualView}
              </span>
            </button>
            <button
              onClick={() => setViewMode("3d")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
                viewMode === "3d"
                  ? "bg-gradient-to-r from-emerald-500/30 to-cyan-500/30 text-emerald-300 shadow-[0_0_10px_rgba(16,185,129,0.2)]"
                  : "text-gray-500 hover:text-gray-300"
              }`}
            >
              <span className="flex items-center gap-1.5">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" />
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
                </svg>
                3D
              </span>
            </button>
          </div>

          <div className="relative ml-4 flex items-center gap-1">
            <button
              onClick={handleImport}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-cyan-300
                         hover:bg-cyan-500/10 rounded transition-colors"
              title={APP_TEXT.importJson}
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
              </svg>
            </button>
            <button
              onClick={handleExport}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-cyan-300
                         hover:bg-cyan-500/10 rounded transition-colors
                         disabled:opacity-30 disabled:cursor-not-allowed"
              title={APP_TEXT.exportJson}
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
              </svg>
            </button>
          </div>

          <div className="relative ml-3 flex items-center gap-1">
            <button
              onClick={() => setShowPasteCode(true)}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-cyan-300 hover:bg-cyan-500/10 rounded transition-colors"
              title="粘贴 PyTorch 代码"
            >
              代码
            </button>
            <button
              onClick={() => setShowArchitect(true)}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-purple-300 hover:bg-purple-500/10 rounded transition-colors"
              title="AI 架构师"
            >
              AI
            </button>
            <button
              onClick={() => setShowHubSearch(true)}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-orange-300 hover:bg-orange-500/10 rounded transition-colors"
              title="HuggingFace Hub"
            >
              HF
            </button>
            <button
              onClick={() => setShowFeatureMap(true)}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-green-300 hover:bg-green-500/10 rounded transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              title="Feature Map 预览"
            >
              特征
            </button>
            <button
              onClick={() => setShowPixelTrace(true)}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-cyan-300 hover:bg-cyan-500/10 rounded transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              title="像素溯源"
            >
              溯源
            </button>
            <button
              onClick={() => setShowPareto(true)}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-pink-300 hover:bg-pink-500/10 rounded transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              title="Pareto 前沿"
            >
              Pareto
            </button>
            <button
              onClick={() => setShowBackend(true)}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-blue-300 hover:bg-blue-500/10 rounded transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              title="WASM / WebGPU 对比"
            >
              GPU
            </button>
            <button
              onClick={() => setShowEdgeExport(true)}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-emerald-300 hover:bg-emerald-500/10 rounded transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
              title="端侧导出"
            >
              端侧
            </button>
          </div>

          <div className="relative ml-auto flex items-center gap-2">
            {isConnected && remoteUsers.length > 0 && (
              <div className="flex items-center gap-1 px-2 py-1 rounded-full bg-green-500/10 border border-green-500/30">
                <div className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
                <span className="text-[10px] text-green-400">{remoteUsers.length + 1} 人在线</span>
              </div>
            )}
            <button
              onClick={() => setShowTutorial(true)}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-purple-300
                         hover:bg-purple-500/10 rounded transition-colors"
              title="交互教程"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253" />
              </svg>
            </button>
            <button
              onClick={() => setShowTemplates(true)}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-purple-300
                         hover:bg-purple-500/10 rounded transition-colors"
              title="模板市场"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
              </svg>
            </button>
            <button
              onClick={handleExportInference}
              disabled={nodes.length === 0}
              className="px-2.5 py-1.5 text-xs text-gray-400 hover:text-green-300
                         hover:bg-green-500/10 rounded transition-colors
                         disabled:opacity-30 disabled:cursor-not-allowed"
              title={INFERENCE_TEXT.exportScript}
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
              </svg>
            </button>
            <button
              onClick={handleGenerateCode}
              disabled={nodes.length === 0}
              className="tech-button px-5 py-2 text-xs font-semibold text-white rounded-lg
                         disabled:opacity-30 disabled:cursor-not-allowed disabled:hover:shadow-none disabled:hover:transform-none"
            >
              <span className="relative z-10 flex items-center gap-2">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4" />
                </svg>
                {APP_TEXT.exportPyTorch}
              </span>
            </button>
          </div>

          <div className="absolute bottom-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-cyan-500/50 to-transparent" />
        </header>

        <div className="flex flex-1 overflow-hidden">
          <LayerPalette onBatchAdd={handleBatchAdd} onDropBlock={handleDropBlock} />
          {viewMode === "list" ? (
            <NetworkCanvas
              nodes={nodes}
              selectedNodeId={selectedNodeId}
              onDropLayer={handleDropLayer}
              onDropBlock={handleDropBlock}
              onSelectNode={setSelectedNodeId}
              onDeleteNode={handleDeleteNode}
              onReorderNode={handleReorderNode}
            />
          ) : viewMode === "visual" ? (
            <NetworkVisualizer
              nodes={nodes}
              edges={edges}
              inputShape={inputShape}
              selectedNodeId={selectedNodeId}
              onSelectNode={setSelectedNodeId}
              onAddEdge={handleAddEdge}
              onDeleteEdge={handleDeleteEdge}
              onClearEdges={handleClearEdges}
            />
          ) : (
            <main className="flex-1 min-w-0 bg-[#050814] tech-grid">
              <Suspense fallback={<div>Loading 3D…</div>}>
                <TensorCube3D
                  graph={graph}
                  selectedNodeId={selectedNodeId}
                  onSelectNode={setSelectedNodeId}
                />
              </Suspense>
            </main>
          )}
          <ParamsEditor selectedNode={selectedNode} onParamChange={handleParamChange} allNodes={nodes} />
        </div>

        {showCode && generatedCode && (
          <CodePreview
            code={generatedCode.code}
            valid={generatedCode.valid}
            errors={generatedCode.errors}
            tfCode={tensorflowPreview.code}
            tfValid={tensorflowPreview.valid}
            tfErrors={tensorflowPreview.errors}
            jaxCode={jaxPreview.code}
            jaxValid={jaxPreview.valid}
            jaxErrors={jaxPreview.errors}
            onClose={() => setShowCode(false)}
          />
        )}

        <DiagnosticsPanel graph={{ nodes, edges, inputShape }} />
        <PasteCodeDialog
          isOpen={showPasteCode}
          onClose={() => setShowPasteCode(false)}
          onGraph={(parsedGraph) => {
            handleLoadGraph(parsedGraph);
            setShowPasteCode(false);
          }}
        />
        <ChatArchitect
          isOpen={showArchitect}
          onClose={() => setShowArchitect(false)}
          onGraph={(generatedGraph) => {
            handleLoadGraph(generatedGraph);
            setShowArchitect(false);
          }}
        />
        <HubSearch
          isOpen={showHubSearch}
          onClose={() => setShowHubSearch(false)}
          onGraph={(importedGraph) => {
            handleLoadGraph(importedGraph);
            setShowHubSearch(false);
          }}
        />
        {showFeatureMap && (
          <div className="fixed inset-0 z-[90] flex items-center justify-center bg-black/70 backdrop-blur-sm">
            <section className="w-[900px] max-w-[94vw] max-h-[88vh] overflow-auto">
              <div className="mb-3 flex justify-end">
                <button
                  onClick={() => setShowFeatureMap(false)}
                  className="rounded-lg border border-white/10 bg-black/50 px-3 py-2 text-xs text-gray-300 hover:bg-white/10"
                >
                  关闭
                </button>
              </div>
              <FeatureMapPanel graph={graph} />
            </section>
          </div>
        )}
        {showPixelTrace && (
          <div className="fixed inset-0 z-[90] flex items-center justify-center bg-black/70 backdrop-blur-sm">
            <section className="w-[920px] max-w-[94vw] max-h-[88vh] overflow-auto">
              <div className="mb-3 flex justify-end">
                <button
                  onClick={() => setShowPixelTrace(false)}
                  className="rounded-lg border border-white/10 bg-black/50 px-3 py-2 text-xs text-gray-300 hover:bg-white/10"
                >
                  关闭
                </button>
              </div>
              <PixelTracePanel graph={graph} initialLayerId={selectedNodeId} />
            </section>
          </div>
        )}
        {showPareto && (
          <div className="fixed inset-0 z-[90] flex items-center justify-center bg-black/70 backdrop-blur-sm">
            <section className="w-[860px] max-w-[94vw] max-h-[88vh] overflow-auto">
              <div className="mb-3 flex justify-end">
                <button
                  onClick={() => setShowPareto(false)}
                  className="rounded-lg border border-white/10 bg-black/50 px-3 py-2 text-xs text-gray-300 hover:bg-white/10"
                >
                  关闭
                </button>
              </div>
              <ParetoChart points={paretoPoints} currentId="current" />
            </section>
          </div>
        )}
        {showBackend && (
          <div className="fixed inset-0 z-[90] flex items-center justify-center bg-black/70 backdrop-blur-sm">
            <section className="w-[860px] max-w-[94vw] max-h-[88vh] overflow-auto rounded-xl">
              <div className="mb-3 flex justify-end">
                <button
                  onClick={() => setShowBackend(false)}
                  className="rounded-lg border border-white/10 bg-black/50 px-3 py-2 text-xs text-gray-300 hover:bg-white/10"
                >
                  关闭
                </button>
              </div>
              <BackendComparator graph={graph} benchmark={benchmarkBackend} />
            </section>
          </div>
        )}
        <ExportDialog
          graph={graph}
          isOpen={showEdgeExport}
          onClose={() => setShowEdgeExport(false)}
        />
        <TutorialOverlay isOpen={showTutorial} onClose={() => setShowTutorial(false)} />
        <TemplateMarketplace
          isOpen={showTemplates}
          onClose={() => setShowTemplates(false)}
          onApply={(tmplNodes, tmplEdges, tmplInputShape) => {
            const nodesWithId = tmplNodes.map((n, i) => ({
              ...n,
              id: `tmpl-${i}-${Date.now()}`,
              position: { x: 100, y: 60 + i * 120 },
            })) as NetworkNode[];
            handleLoadFromJson({ nodes: nodesWithId, edges: tmplEdges, inputShape: tmplInputShape });
          }}
        />
      </div>
    </DndProvider>
  );
}

export default App;
