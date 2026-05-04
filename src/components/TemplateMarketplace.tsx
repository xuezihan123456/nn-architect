import { useState } from "react";
import { TEMPLATE_TEXT } from "../utils/uiText";
import type { NetworkNode, NetworkEdge, Shape } from "../types";

interface Template {
  id: string;
  name: string;
  description: string;
  category: string;
  difficulty: string;
  inputShape: Shape;
  nodes: Omit<NetworkNode, "id" | "position">[];
  edges: NetworkEdge[];
  tags: string[];
}

const TEMPLATES: Template[] = [
  {
    id: "simple-cnn",
    name: "简单 CNN 分类器",
    description: "适合 MNIST/CIFAR-10 的基础卷积网络",
    category: "分类",
    difficulty: "入门",
    inputShape: [1, 3, 32, 32],
    nodes: [
      { type: "Conv2d", params: { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      { type: "MaxPool2d", params: { kernel_size: 2, stride: 2, padding: 0 }, inputShape: null, outputShape: null },
      { type: "Conv2d", params: { in_channels: 32, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      { type: "MaxPool2d", params: { kernel_size: 2, stride: 2, padding: 0 }, inputShape: null, outputShape: null },
      { type: "Flatten", params: { start_dim: 1, end_dim: -1 }, inputShape: null, outputShape: null },
      { type: "Linear", params: { in_features: 1024, out_features: 10 }, inputShape: null, outputShape: null },
    ],
    edges: [],
    tags: ["CNN", "分类", "入门"],
  },
  {
    id: "residual-block",
    name: "残差块",
    description: "ResNet 基础残差块",
    category: "构建块",
    difficulty: "进阶",
    inputShape: [1, 64, 56, 56],
    nodes: [
      { type: "Conv2d", params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null },
      { type: "BatchNorm2d", params: { num_features: 64 }, inputShape: null, outputShape: null },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      { type: "Conv2d", params: { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, inputShape: null, outputShape: null },
      { type: "BatchNorm2d", params: { num_features: 64 }, inputShape: null, outputShape: null },
      { type: "Split", params: { num_branches: 2 }, inputShape: null, outputShape: null },
      { type: "Merge", params: { mode: "add", dim: 1 }, inputShape: null, outputShape: null },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
    ],
    edges: [],
    tags: ["ResNet", "残差", "DAG"],
  },
  {
    id: "transformer-block",
    name: "Transformer 编码器块",
    description: "标准 Transformer 自注意力 + FFN 块",
    category: "构建块",
    difficulty: "高级",
    inputShape: [1, 10, 512],
    nodes: [
      { type: "MultiHeadAttention", params: { embed_dim: 512, num_heads: 8, dropout: 0.1 }, inputShape: null, outputShape: null },
      { type: "Dropout", params: { p: 0.1 }, inputShape: null, outputShape: null },
      { type: "Linear", params: { in_features: 512, out_features: 2048 }, inputShape: null, outputShape: null },
      { type: "ReLU", params: {}, inputShape: null, outputShape: null },
      { type: "Dropout", params: { p: 0.1 }, inputShape: null, outputShape: null },
      { type: "Linear", params: { in_features: 2048, out_features: 512 }, inputShape: null, outputShape: null },
    ],
    edges: [],
    tags: ["Transformer", "注意力", "NLP"],
  },
];

interface TemplateMarketplaceProps {
  isOpen: boolean;
  onClose: () => void;
  onApply: (nodes: Omit<NetworkNode, "id" | "position">[], edges: NetworkEdge[], inputShape: Shape) => void;
}

export default function TemplateMarketplace({ isOpen, onClose, onApply }: TemplateMarketplaceProps) {
  const [filter, setFilter] = useState("全部");
  const categories = ["全部", ...new Set(TEMPLATES.map((t) => t.category))];
  const filtered = filter === "全部" ? TEMPLATES : TEMPLATES.filter((t) => t.category === filter);

  if (!isOpen) return null;

  const difficultyColors: Record<string, string> = {
    "入门": "bg-green-500/20 text-green-400",
    "进阶": "bg-yellow-500/20 text-yellow-400",
    "高级": "bg-red-500/20 text-red-400",
  };

  return (
    <div className="fixed inset-0 z-[100] bg-black/60 backdrop-blur-sm flex items-center justify-center">
      <div className="glass border border-purple-500/30 rounded-2xl shadow-[0_0_40px_rgba(191,0,255,0.15)] w-[700px] max-w-[90vw] max-h-[80vh] overflow-hidden flex flex-col">
        <div className="px-6 py-4 border-b border-purple-500/20 flex items-center justify-between">
          <h3 className="text-base font-bold text-purple-300 tracking-wider">{TEMPLATE_TEXT.title}</h3>
          <button onClick={onClose} className="w-7 h-7 rounded flex items-center justify-center text-gray-400 hover:text-red-300 hover:bg-red-500/10 transition-colors">
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
        <div className="px-6 py-3 flex gap-2 border-b border-white/5">
          {categories.map((cat) => (
            <button key={cat} onClick={() => setFilter(cat)} className={`px-3 py-1 text-xs rounded-full transition-colors ${filter === cat ? "bg-purple-500/30 text-purple-300 border border-purple-500/50" : "text-gray-500 hover:text-gray-300 border border-transparent"}`}>{cat}</button>
          ))}
        </div>
        <div className="flex-1 overflow-y-auto p-4 grid grid-cols-2 gap-3">
          {filtered.map((tmpl) => (
            <div key={tmpl.id} className="glass-dark rounded-xl p-4 border border-white/5 hover:border-purple-500/30 transition-colors group">
              <div className="flex items-start justify-between mb-2">
                <h4 className="text-sm font-semibold text-white group-hover:text-purple-300 transition-colors">{tmpl.name}</h4>
                <span className={`text-[10px] px-2 py-0.5 rounded-full ${difficultyColors[tmpl.difficulty]}`}>{tmpl.difficulty}</span>
              </div>
              <p className="text-xs text-gray-400 mb-3">{tmpl.description}</p>
              <div className="flex items-center justify-between">
                <div className="flex gap-1">{tmpl.tags.map((tag) => (<span key={tag} className="text-[10px] px-1.5 py-0.5 rounded bg-gray-800 text-gray-500">{tag}</span>))}</div>
                <button onClick={() => { onApply(tmpl.nodes, tmpl.edges, tmpl.inputShape); onClose(); }} className="px-3 py-1.5 text-xs font-medium rounded-lg bg-gradient-to-r from-purple-500/30 to-pink-500/30 text-purple-300 hover:from-purple-500/50 hover:to-pink-500/50 transition-all">{TEMPLATE_TEXT.apply}</button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
