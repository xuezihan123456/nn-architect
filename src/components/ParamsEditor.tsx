import { layerConfigs } from "../data/layerConfigs";
import type { LayerParamsMap, LayerType, NetworkNode } from "../types";
import { countParams, countFLOPs, estimateMemory, formatBigNumber, formatBytes } from "../utils/complexityCalculator";
import { suggestHyperparams } from "../utils/autoSuggest";
import { COMPLEXITY_TEXT, SUGGEST_TEXT } from "../utils/uiText";

type ParamField = { key: string; label: string; type: "number" | "array" | "select" };

function getParamFields(layerType: LayerType): ParamField[] {
  const fields: Record<LayerType, ParamField[]> = {
    Conv2d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "out_channels", label: "输出通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
    ],
    ConvTranspose2d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "out_channels", label: "输出通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
      { key: "output_padding", label: "输出填充", type: "number" },
    ],
    Conv1d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "out_channels", label: "输出通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
    ],
    ConvTranspose1d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "out_channels", label: "输出通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
      { key: "output_padding", label: "输出填充", type: "number" },
    ],
    DepthwiseConv2d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
      { key: "depth_multiplier", label: "深度倍增", type: "number" },
    ],
    SeparableConv2d: [
      { key: "in_channels", label: "输入通道数", type: "number" },
      { key: "out_channels", label: "输出通道数", type: "number" },
      { key: "kernel_size", label: "卷积核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
      { key: "depth_multiplier", label: "深度倍增", type: "number" },
    ],
    Linear: [
      { key: "in_features", label: "输入特征数", type: "number" },
      { key: "out_features", label: "输出特征数", type: "number" },
    ],
    MaxPool2d: [
      { key: "kernel_size", label: "池化核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
    ],
    AvgPool2d: [
      { key: "kernel_size", label: "池化核大小", type: "number" },
      { key: "stride", label: "步幅", type: "number" },
      { key: "padding", label: "填充", type: "number" },
    ],
    GlobalAvgPool2d: [],
    AdaptiveAvgPool2d: [
      { key: "output_size", label: "输出尺寸 [H, W]", type: "array" },
    ],
    BatchNorm2d: [
      { key: "num_features", label: "特征数量", type: "number" },
    ],
    GroupNorm: [
      { key: "num_groups", label: "分组数量", type: "number" },
      { key: "num_channels", label: "通道数量", type: "number" },
      { key: "eps", label: "数值稳定项", type: "number" },
    ],
    LayerNorm: [
      { key: "normalized_shape", label: "归一化形状", type: "array" },
      { key: "eps", label: "数值稳定项", type: "number" },
    ],
    Flatten: [
      { key: "start_dim", label: "起始维度", type: "number" },
      { key: "end_dim", label: "结束维度", type: "number" },
    ],
    Reshape: [
      { key: "target_shape", label: "目标形状", type: "array" },
    ],
    MultiHeadAttention: [
      { key: "embed_dim", label: "嵌入维度", type: "number" },
      { key: "num_heads", label: "头数量", type: "number" },
      { key: "dropout", label: "失活比例", type: "number" },
    ],
    ReLU: [],
    GELU: [],
    SiLU: [],
    Sigmoid: [],
    Tanh: [],
    Dropout: [
      { key: "p", label: "失活概率", type: "number" },
    ],
    Embedding: [
      { key: "vocab_size", label: "词表大小", type: "number" },
      { key: "embed_dim", label: "嵌入维度", type: "number" },
    ],
    PositionalEncoding: [
      { key: "embed_dim", label: "嵌入维度", type: "number" },
      { key: "max_len", label: "最大长度", type: "number" },
    ],
    LSTM: [
      { key: "input_size", label: "输入维度", type: "number" },
      { key: "hidden_size", label: "隐藏维度", type: "number" },
      { key: "num_layers", label: "层数", type: "number" },
      { key: "bidirectional", label: "双向", type: "select" },
      { key: "batch_first", label: "Batch 优先", type: "select" },
    ],
    GRU: [
      { key: "input_size", label: "输入维度", type: "number" },
      { key: "hidden_size", label: "隐藏维度", type: "number" },
      { key: "num_layers", label: "层数", type: "number" },
      { key: "bidirectional", label: "双向", type: "select" },
      { key: "batch_first", label: "Batch 优先", type: "select" },
    ],
    RNN: [
      { key: "input_size", label: "输入维度", type: "number" },
      { key: "hidden_size", label: "隐藏维度", type: "number" },
      { key: "num_layers", label: "层数", type: "number" },
      { key: "bidirectional", label: "双向", type: "select" },
      { key: "batch_first", label: "Batch 优先", type: "select" },
    ],
    Split: [
      { key: "num_branches", label: "分支数量", type: "number" },
    ],
    Merge: [
      { key: "mode", label: "合并方式", type: "select" },
      { key: "dim", label: "拼接维度", type: "number" },
    ],
    ResidualAdd: [],
  };

  return fields[layerType];
}

interface ParamsEditorProps {
  selectedNode: NetworkNode | null;
  onParamChange: (nodeId: string, params: LayerParamsMap[LayerType]) => void;
  allNodes?: NetworkNode[];
}

export default function ParamsEditor({ selectedNode, onParamChange, allNodes = [] }: ParamsEditorProps) {
  if (!selectedNode) {
    return (
      <div className="w-72 glass border-l border-purple-500/20 flex flex-col h-full">
        <div className="px-4 py-4 border-b border-purple-500/20">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-purple-400 opacity-50" />
            <h2 className="text-sm font-bold text-purple-300 tracking-widest uppercase">
              参数面板
            </h2>
          </div>
        </div>
        <div className="flex-1 flex items-center justify-center px-6">
          <div className="text-center">
            <div className="w-16 h-16 mx-auto mb-4 rounded-full border border-purple-500/20 flex items-center justify-center">
              <span className="text-2xl text-purple-500/30">参</span>
            </div>
            <p className="text-gray-500 text-sm">
              选择一个层节点以编辑参数
            </p>
          </div>
        </div>
      </div>
    );
  }

  const fields = getParamFields(selectedNode.type);
  const config = layerConfigs[selectedNode.type];

  const handleChange = (
    key: string,
    rawValue: string,
    fieldType: "number" | "array" | "select"
  ) => {
    let parsedValue: number | number[] | string | boolean;

    if (fieldType === "array") {
      try {
        parsedValue = JSON.parse(rawValue);
        if (!Array.isArray(parsedValue)) {
          return;
        }
      } catch {
        return;
      }
    } else if (fieldType === "select") {
      parsedValue =
        rawValue === "true" ? true : rawValue === "false" ? false : rawValue;
    } else {
      parsedValue = Number(rawValue);
      if (Number.isNaN(parsedValue)) {
        return;
      }
    }

    const newParams = {
      ...selectedNode.params,
      [key]: parsedValue,
    } as LayerParamsMap[LayerType];

    onParamChange(selectedNode.id, newParams);
  };

  return (
    <div className="w-72 glass border-l border-purple-500/20 flex flex-col h-full">
      <div className="px-4 py-4 border-b border-purple-500/20">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-purple-400 pulse-glow" />
          <h2 className="text-sm font-bold text-purple-300 tracking-widest uppercase">
            参数面板
          </h2>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-5">
        <div className="glass-dark rounded-lg p-3">
          <div className="text-base font-semibold text-white/90">
            {config.displayName}
          </div>
          <div className="text-xs text-gray-400 mt-1">
            {config.description}
          </div>
        </div>

        {(() => {
          const prevNodes = allNodes.filter((n) => n.id !== selectedNode.id);
          const suggestion = suggestHyperparams(selectedNode.type, selectedNode.inputShape, prevNodes);
          if (!suggestion) return null;
          return (
            <button
              onClick={() => onParamChange(selectedNode.id, suggestion.params as LayerParamsMap[LayerType])}
              className="w-full px-3 py-2 text-xs font-medium rounded-lg border border-cyan-500/30
                         bg-cyan-500/10 text-cyan-300 hover:bg-cyan-500/20 hover:border-cyan-500/50
                         transition-all flex items-center justify-between"
            >
              <span className="flex items-center gap-1.5">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                </svg>
                {SUGGEST_TEXT.title}
              </span>
              <span className="text-[10px] text-cyan-400/60 max-w-[140px] truncate">{suggestion.reason}</span>
            </button>
          );
        })()}

        {fields.length === 0 ? (
          <div className="text-sm text-gray-500 text-center py-4">
            当前层没有可编辑参数
          </div>
        ) : (
          <div className="space-y-3">
            {fields.map((field) => {
              const currentValue = (selectedNode.params as Record<string, unknown>)[field.key];

              if (field.type === "select" && field.key === "mode") {
                return (
                  <div key={field.key}>
                    <label className="block text-xs font-medium text-purple-300/70 mb-1.5 uppercase tracking-wider">
                      {field.label}
                    </label>
                    <select
                      value={String(currentValue)}
                      onChange={(event) => handleChange(field.key, event.target.value, field.type)}
                      className="tech-input w-full rounded-lg px-3 py-2
                                 text-sm text-cyan-100 font-mono bg-[#0a0a1a]"
                    >
                      <option value="add">相加（残差）</option>
                      <option value="concat">拼接</option>
                    </select>
                  </div>
                );
              }

              if (field.type === "select") {
                return (
                  <div key={field.key}>
                    <label className="block text-xs font-medium text-purple-300/70 mb-1.5 uppercase tracking-wider">
                      {field.label}
                    </label>
                    <select
                      value={String(currentValue)}
                      onChange={(event) => handleChange(field.key, event.target.value, field.type)}
                      className="tech-input w-full rounded-lg px-3 py-2
                                 text-sm text-cyan-100 font-mono bg-[#0a0a1a]"
                    >
                      <option value="false">否</option>
                      <option value="true">是</option>
                    </select>
                  </div>
                );
              }

              const displayValue =
                field.type === "array"
                  ? JSON.stringify(currentValue)
                  : String(currentValue ?? "");

              return (
                <div key={field.key}>
                  <label className="block text-xs font-medium text-purple-300/70 mb-1.5 uppercase tracking-wider">
                    {field.label}
                  </label>
                  <input
                    type="text"
                    value={displayValue}
                    onChange={(event) => handleChange(field.key, event.target.value, field.type)}
                    className="tech-input w-full rounded-lg px-3 py-2
                               text-sm text-cyan-100 font-mono"
                  />
                </div>
              );
            })}
          </div>
        )}

        <div className="border-t border-white/5 pt-4 mt-4">
          <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-3">
            张量形状
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <div className="glass-dark rounded-lg p-3">
              <div className="text-xs text-gray-500 mb-1">输入</div>
              <div className="text-sm font-mono text-cyan-400">
                {selectedNode.inputShape ? `[${selectedNode.inputShape.join(", ")}]` : "?"}
              </div>
            </div>
            <div className="glass-dark rounded-lg p-3">
              <div className="text-xs text-gray-500 mb-1">输出</div>
              <div className="text-sm font-mono text-purple-400">
                {selectedNode.outputShape ? `[${selectedNode.outputShape.join(", ")}]` : "?"}
              </div>
            </div>
          </div>
        </div>

        <div className="border-t border-white/5 pt-4 mt-4">
          <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider mb-3">
            {COMPLEXITY_TEXT.sectionTitle}
          </h3>
          <div className="space-y-2">
            <div className="glass-dark rounded-lg p-2.5 flex justify-between items-center">
              <span className="text-xs text-gray-500">{COMPLEXITY_TEXT.params}</span>
              <span className="text-sm font-mono text-cyan-300">
                {formatBigNumber(countParams(selectedNode))}
              </span>
            </div>
            <div className="glass-dark rounded-lg p-2.5 flex justify-between items-center">
              <span className="text-xs text-gray-500">{COMPLEXITY_TEXT.flops}</span>
              <span className="text-sm font-mono text-green-300">
                {formatBigNumber(countFLOPs(selectedNode))}
              </span>
            </div>
            <div className="glass-dark rounded-lg p-2.5 flex justify-between items-center">
              <span className="text-xs text-gray-500">{COMPLEXITY_TEXT.memory}</span>
              <span className="text-sm font-mono text-purple-300">
                {formatBytes(estimateMemory(selectedNode))}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="h-1 bg-gradient-to-r from-purple-500/50 via-pink-500/50 to-purple-500/50" />
    </div>
  );
}
