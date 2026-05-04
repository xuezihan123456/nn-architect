import { useCallback, useMemo, useRef, useState } from "react";
import { useDrop } from "react-dnd";
import { usePanZoom } from "../hooks/usePanZoom";
import { getInsertIndex, getListItemShift } from "../utils/listDrag";
import type { LayerType, NetworkNode } from "../types";
import { BLOCK_DRAG_TYPE, DRAG_TYPE } from "./LayerPalette";
import LayerNode from "./LayerNode";

interface NetworkCanvasProps {
  nodes: NetworkNode[];
  selectedNodeId: string | null;
  onDropLayer: (layerType: LayerType) => void;
  onDropBlock?: (templateIndex: number) => void;
  onSelectNode: (id: string | null) => void;
  onDeleteNode: (id: string) => void;
  onReorderNode?: (fromIndex: number, toIndex: number) => void;
}

function InsertSlot({ active }: { active: boolean }) {
  return (
    <div className={`layer-slot ${active ? "active" : ""}`}>
      <div className="layer-slot-line" />
      <div className="layer-slot-dot left" />
      <div className="layer-slot-dot right" />
    </div>
  );
}

export default function NetworkCanvas({
  nodes,
  selectedNodeId,
  onDropLayer,
  onDropBlock,
  onSelectNode,
  onDeleteNode,
  onReorderNode,
}: NetworkCanvasProps) {
  const {
    transform,
    isPanning,
    setContainerRef,
    handlers,
    resetTransform,
    zoomTo,
  } = usePanZoom({ initialTransform: { scale: 1, tx: 0, ty: 0 } });

  const [dragState, setDragState] = useState<{
    draggedIndex: number | null;
    insertIndex: number | null;
  }>({
    draggedIndex: null,
    insertIndex: null,
  });

  const [{ isOver }, dropRef] = useDrop(
    () => ({
      accept: [DRAG_TYPE, BLOCK_DRAG_TYPE],
      drop: (item: { layerType?: LayerType; templateIndex?: number }) => {
        if (item.layerType) {
          onDropLayer(item.layerType);
        } else if (item.templateIndex !== undefined && onDropBlock) {
          onDropBlock(item.templateIndex);
        }
      },
      collect: (monitor) => ({
        isOver: monitor.isOver(),
      }),
    }),
    [onDropLayer, onDropBlock]
  );

  const combinedRef = useCallback(
    (element: HTMLDivElement | null) => {
      setContainerRef(element);
      (dropRef as (element: HTMLDivElement | null) => void)(element);
    },
    [setContainerRef, dropRef]
  );

  const draggedIndexRef = useRef<number | null>(null);

  const resetDragState = useCallback(() => {
    draggedIndexRef.current = null;
    setDragState({ draggedIndex: null, insertIndex: null });
  }, []);

  const handleNodeDragStart = useCallback((index: number) => {
    draggedIndexRef.current = index;
    setDragState({ draggedIndex: index, insertIndex: index });
  }, []);

  const commitReorder = useCallback(
    (nextInsertIndex: number) => {
      const fromIndex = draggedIndexRef.current;
      if (fromIndex === null || onReorderNode === undefined) {
        resetDragState();
        return;
      }

      const targetIndex =
        nextInsertIndex > fromIndex ? nextInsertIndex - 1 : nextInsertIndex;

      if (targetIndex !== fromIndex) {
        onReorderNode(fromIndex, targetIndex);
      }

      resetDragState();
    },
    [onReorderNode, resetDragState]
  );

  const nodeShiftMap = useMemo(
    () =>
      nodes.map((_, index) =>
        getListItemShift({
          index,
          draggedIndex: dragState.draggedIndex,
          insertIndex: dragState.insertIndex,
        })
      ),
    [dragState.draggedIndex, dragState.insertIndex, nodes]
  );

  return (
    <div
      ref={combinedRef}
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onSelectNode(null);
        }
      }}
      onWheel={handlers.onWheel}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          handlers.onMouseDown(event);
        }
      }}
      onMouseMove={handlers.onMouseMove}
      onMouseUp={handlers.onMouseUp}
      onDragOver={(event) => {
        if (draggedIndexRef.current === null) return;
        event.preventDefault();
        if (nodes.length > 0) {
          setDragState((prev) =>
            prev.insertIndex === nodes.length
              ? prev
              : { ...prev, insertIndex: nodes.length }
          );
        }
      }}
      onDrop={(event) => {
        event.preventDefault();
        commitReorder(nodes.length);
      }}
      className={`
        flex-1 overflow-hidden relative tech-grid
        transition-all duration-300
        ${isOver ? "bg-cyan-500/5" : "bg-[#0a0a12]"}
      `}
      style={{
        cursor:
          dragState.draggedIndex !== null || isPanning ? "grabbing" : "default",
      }}
    >
      {isOver && (
        <div className="absolute inset-4 border-2 border-dashed border-cyan-500/50 rounded-xl pointer-events-none flex items-center justify-center z-20">
          <div className="text-cyan-300/80 text-lg font-medium animate-pulse">
            松开以添加层或模板块
          </div>
        </div>
      )}

      <div
        style={{
          transform: `translate(${transform.tx}px, ${transform.ty}px) scale(${transform.scale})`,
          transformOrigin: "0 0",
        }}
      >
        {nodes.length === 0 ? (
          <div
            className="flex items-center justify-center"
            style={{ minHeight: "60vh", minWidth: "100%" }}
          >
            <div className="text-center">
              <div className="relative w-24 h-24 mx-auto mb-6">
                <div className="absolute inset-0 border-2 border-cyan-500/30 rounded-full animate-ping" />
                <div className="absolute inset-2 border border-purple-500/30 rounded-full" />
                <div className="absolute inset-4 border border-cyan-500/20 rounded-full" />
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="text-3xl text-cyan-500/50">NN</span>
                </div>
              </div>
              <div className="text-gray-300 text-lg mb-2 font-light">
                将组件拖到这里开始搭建网络
              </div>
              <div className="text-gray-600 text-sm">
                从左侧组件库拖入层或模板块
              </div>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center py-10 px-4 min-h-full">
            <div className="relative mb-4">
              <div className="tech-badge px-4 py-1.5 rounded-full text-xs font-mono text-cyan-300 uppercase tracking-wider">
                输入张量
              </div>
              <div className="absolute -bottom-1 left-1/2 -translate-x-1/2 w-4 h-4 border-l-2 border-b-2 border-cyan-500/50 rotate-[-45deg]" />
            </div>

            <div className="connection-line w-0.5 h-6" />

            {nodes.map((node, index) => (
              <div
                key={node.id}
                className="flex flex-col items-center"
                onDragOver={(event) => {
                  if (draggedIndexRef.current === null) {
                    return;
                  }

                  event.preventDefault();
                  const rect = event.currentTarget.getBoundingClientRect();
                  const nextInsertIndex = getInsertIndex({
                    itemTop: rect.top,
                    itemHeight: rect.height,
                    pointerY: event.clientY,
                    index,
                  });

                  setDragState((previous) =>
                    previous.insertIndex === nextInsertIndex
                      ? previous
                      : { ...previous, insertIndex: nextInsertIndex }
                  );
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  const rect = event.currentTarget.getBoundingClientRect();
                  const nextInsertIndex = getInsertIndex({
                    itemTop: rect.top,
                    itemHeight: rect.height,
                    pointerY: event.clientY,
                    index,
                  });
                  commitReorder(nextInsertIndex);
                }}
              >
                <InsertSlot
                  active={
                    dragState.draggedIndex !== null &&
                    dragState.insertIndex === index
                  }
                />
                <LayerNode
                  node={node}
                  index={index}
                  isSelected={node.id === selectedNodeId}
                  hasError={node.outputShape === null && node.inputShape !== null}
                  isDragging={dragState.draggedIndex === index}
                  shiftDirection={nodeShiftMap[index] as -1 | 0 | 1}
                  onSelect={onSelectNode}
                  onDelete={onDeleteNode}
                  onDragStart={(event) => {
                    event.dataTransfer.effectAllowed = "move";
                    event.dataTransfer.setData("text/plain", String(index));
                    handleNodeDragStart(index);
                  }}
                  onDragEnd={resetDragState}
                />
              </div>
            ))}

            <div
              className="flex flex-col items-center"
              onDragOver={(event) => {
                if (dragState.draggedIndex === null) {
                  return;
                }
                event.preventDefault();
                setDragState((previous) =>
                  previous.insertIndex === nodes.length
                    ? previous
                    : { ...previous, insertIndex: nodes.length }
                );
              }}
              onDrop={(event) => {
                event.preventDefault();
                commitReorder(nodes.length);
              }}
            >
              <InsertSlot
                active={
                  dragState.draggedIndex !== null &&
                  dragState.insertIndex === nodes.length
                }
              />
            </div>

            <div className="connection-line w-0.5 h-6" />
            <div className="relative mt-4">
              <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-4 h-4 border-r-2 border-t-2 border-purple-500/50 rotate-[-45deg]" />
              <div className="tech-badge px-4 py-1.5 rounded-full text-xs font-mono text-purple-300 uppercase tracking-wider">
                输出张量
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="absolute bottom-4 right-4 flex items-center gap-2 z-10">
        <button
          onClick={() => zoomTo(transform.scale * 1.2)}
          className="w-8 h-8 rounded-lg glass flex items-center justify-center text-cyan-400 hover:text-cyan-300 text-lg transition-colors"
          title="放大"
        >
          +
        </button>
        <span className="text-xs text-gray-500 font-mono w-12 text-center">
          {Math.round(transform.scale * 100)}%
        </span>
        <button
          onClick={() => zoomTo(transform.scale / 1.2)}
          className="w-8 h-8 rounded-lg glass flex items-center justify-center text-cyan-400 hover:text-cyan-300 text-lg transition-colors"
          title="缩小"
        >
          -
        </button>
        <button
          onClick={resetTransform}
          className="w-8 h-8 rounded-lg glass flex items-center justify-center text-cyan-400 hover:text-cyan-300 text-xs transition-colors"
          title="重置视图"
        >
          R
        </button>
      </div>

      <div className="absolute top-4 left-4 w-8 h-8 border-l-2 border-t-2 border-cyan-500/20 pointer-events-none" />
      <div className="absolute top-4 right-4 w-8 h-8 border-r-2 border-t-2 border-cyan-500/20 pointer-events-none" />
      <div className="absolute bottom-4 left-4 w-8 h-8 border-l-2 border-b-2 border-purple-500/20 pointer-events-none" />
      <div className="absolute bottom-4 right-4 w-8 h-8 border-r-2 border-b-2 border-purple-500/20 pointer-events-none" />
    </div>
  );
}
