import { DndProvider } from "react-dnd";
import { HTML5Backend } from "react-dnd-html5-backend";
import { useState } from "react";
import CodePreview from "./components/CodePreview";
import DiagnosticsPanel from "./components/DiagnosticsPanel";
import LayerPalette from "./components/LayerPalette";
import NetworkCanvas from "./components/NetworkCanvas";
import NetworkVisualizer from "./components/NetworkVisualizer";
import ParamsEditor from "./components/ParamsEditor";
import TemplateMarketplace from "./components/TemplateMarketplace";
import TutorialOverlay from "./components/TutorialOverlay";
import { useNetworkDesigner } from "./hooks/useNetworkDesigner";
import { useCollaboration } from "./hooks/useCollaboration";
import { generateInferenceScript } from "./utils/inferenceGenerator";
import { APP_TEXT, INFERENCE_TEXT } from "./utils/uiText";
import type { NetworkNode } from "./types";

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

  const { remoteUsers, isConnected } = useCollaboration(
    nodes, edges, inputShape, selectedNodeId,
    () => {
      // 远程更新回调（暂不自动合并，避免冲突）
    }
  );

  const handleExportInference = () => {
    const graph = { nodes, edges, inputShape };
    const script = generateInferenceScript(graph);
    const blob = new Blob([script], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "inference.py";
    anchor.click();
    URL.revokeObjectURL(url);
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
          ) : (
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
          )}
          <ParamsEditor selectedNode={selectedNode} onParamChange={handleParamChange} allNodes={nodes} />
        </div>

        {showCode && generatedCode && (
          <CodePreview
            code={generatedCode.code}
            valid={generatedCode.valid}
            errors={generatedCode.errors}
            onClose={() => setShowCode(false)}
          />
        )}

        <DiagnosticsPanel graph={{ nodes, edges, inputShape }} />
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
