import type { Ref } from "react";
import { useDrag } from "react-dnd";
import { blockTemplates } from "../data/blockTemplates";
import { layerCategories, layerConfigs } from "../data/layerConfigs";
import type { LayerType } from "../types";

const DRAG_TYPE = "LAYER";
const BLOCK_DRAG_TYPE = "BLOCK";

const layerIcons: Record<string, string> = {
  Conv2d: "卷",
  Linear: "连",
  MaxPool2d: "池",
  AdaptiveAvgPool2d: "均",
  BatchNorm2d: "归",
  Flatten: "展",
  Reshape: "形",
  MultiHeadAttention: "注",
  ReLU: "激",
  Dropout: "失",
  Split: "分",
  Merge: "合",
};

function DraggableLayer({
  layerType,
  onBatchAdd,
}: {
  layerType: LayerType;
  onBatchAdd?: (layerType: LayerType, count: number) => void;
}) {
  const config = layerConfigs[layerType];

  const [{ isDragging }, dragRef] = useDrag(
    () => ({
      type: DRAG_TYPE,
      item: { layerType },
      collect: (monitor) => ({
        isDragging: monitor.isDragging(),
      }),
    }),
    [layerType]
  );

  return (
    <div
      ref={dragRef as unknown as Ref<HTMLDivElement>}
      className={`
        relative px-3 py-2.5 rounded-lg cursor-grab active:cursor-grabbing
        glass-dark group transition-all duration-300 select-none
        hover:border-cyan-400/50 hover:shadow-[0_0_20px_rgba(0,245,255,0.15)]
        ${isDragging ? "opacity-40 scale-95" : "opacity-100"}
      `}
    >
      <div className="flex items-center gap-2">
        <span className="text-cyan-400 text-xs font-mono font-bold">
          {layerIcons[layerType] || "层"}
        </span>
        <div className="flex-1 text-sm font-medium text-gray-100 group-hover:text-cyan-300 transition-colors">
          {config.displayName}
        </div>
        {onBatchAdd && (
          <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
            {[2, 3, 6].map((count) => (
              <button
                key={count}
                onClick={(event) => {
                  event.stopPropagation();
                  onBatchAdd(layerType, count);
                }}
                className="px-1.5 py-0.5 text-[10px] rounded bg-cyan-500/20 text-cyan-300
                           hover:bg-cyan-500/40 border border-cyan-500/30 transition-colors"
                title={`批量添加 ${count} 个`}
              >
                x{count}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="text-xs text-gray-500 mt-1 pl-6">{config.description}</div>

      {isDragging && (
        <div className="absolute inset-0 rounded-lg bg-cyan-500/10 animate-pulse" />
      )}
    </div>
  );
}

function DraggableBlock({
  templateIndex,
  onDropBlock,
}: {
  templateIndex: number;
  onDropBlock?: (templateIndex: number) => void;
}) {
  const template = blockTemplates[templateIndex];

  const [{ isDragging }, dragRef] = useDrag(
    () => ({
      type: BLOCK_DRAG_TYPE,
      item: { templateIndex },
      collect: (monitor) => ({
        isDragging: monitor.isDragging(),
      }),
    }),
    [templateIndex]
  );

  return (
    <div
      ref={dragRef as unknown as Ref<HTMLDivElement>}
      onClick={() => onDropBlock?.(templateIndex)}
      className={`
        relative px-3 py-2.5 rounded-lg cursor-grab active:cursor-grabbing
        glass-dark group transition-all duration-300 select-none
        hover:border-purple-400/50 hover:shadow-[0_0_20px_rgba(191,0,255,0.15)]
        border border-purple-500/20
        ${isDragging ? "opacity-40 scale-95" : "opacity-100"}
      `}
    >
      <div className="flex items-center gap-2">
        <span className="text-purple-400 text-xs font-mono font-bold">模</span>
        <div className="text-sm font-medium text-gray-100 group-hover:text-purple-300 transition-colors">
          {template.name}
        </div>
      </div>
      <div className="text-xs text-gray-500 mt-1 pl-6">{template.description}</div>

      {isDragging && (
        <div className="absolute inset-0 rounded-lg bg-purple-500/10 animate-pulse" />
      )}
    </div>
  );
}

interface LayerPaletteProps {
  onBatchAdd?: (layerType: LayerType, count: number) => void;
  onDropBlock?: (templateIndex: number) => void;
}

export default function LayerPalette({ onBatchAdd, onDropBlock }: LayerPaletteProps) {
  return (
    <div className="w-60 glass border-r border-cyan-500/20 flex flex-col h-full overflow-hidden">
      <div className="px-4 py-4 border-b border-cyan-500/20">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-cyan-400 pulse-glow" />
          <h2 className="text-sm font-bold text-cyan-300 tracking-widest uppercase">
            组件库
          </h2>
        </div>
        <p className="text-xs text-gray-500 mt-1">
          将层和模板拖入画布进行搭建
        </p>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-5">
        {layerCategories.map((category) => (
          <div key={category.name}>
            <h3 className="text-xs font-bold text-purple-400/80 uppercase tracking-wider mb-2 flex items-center gap-2">
              <span className="w-8 h-px bg-gradient-to-r from-purple-500/50 to-transparent" />
              {category.name}
            </h3>
            <div className="space-y-2">
              {category.layers.map((layerType) => (
                <DraggableLayer key={layerType} layerType={layerType} onBatchAdd={onBatchAdd} />
              ))}
            </div>
          </div>
        ))}

        <div>
          <h3 className="text-xs font-bold text-purple-400/80 uppercase tracking-wider mb-2 flex items-center gap-2">
            <span className="w-8 h-px bg-gradient-to-r from-purple-500/50 to-transparent" />
            模板块
          </h3>
          <div className="space-y-2">
            {blockTemplates.map((_, index) => (
              <DraggableBlock key={index} templateIndex={index} onDropBlock={onDropBlock} />
            ))}
          </div>
        </div>
      </div>

      <div className="h-1 bg-gradient-to-r from-cyan-500/50 via-purple-500/50 to-cyan-500/50" />
    </div>
  );
}

export { DRAG_TYPE, BLOCK_DRAG_TYPE };
