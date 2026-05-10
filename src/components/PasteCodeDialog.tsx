import { useState } from "react";
import { pytorchParser } from "../parsers/pytorch";
import type { NetworkGraph } from "../types";
import type { ParseWarning, UnsupportedNode } from "../parsers/types";

interface PasteCodeDialogProps {
  isOpen: boolean;
  onClose: () => void;
  onGraph: (graph: NetworkGraph) => void;
}

const SAMPLE_CODE = `import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 112 * 112, 10)

    def forward(self, x):
        out = self.conv1(x)
        out = F.relu(self.bn1(out))
        out = self.pool(out)
        out = self.flatten(out)
        out = self.fc(out)
        return out
`;

export default function PasteCodeDialog({
  isOpen,
  onClose,
  onGraph,
}: PasteCodeDialogProps) {
  const [code, setCode] = useState(SAMPLE_CODE);
  const [warnings, setWarnings] = useState<ParseWarning[]>([]);
  const [unsupported, setUnsupported] = useState<UnsupportedNode[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [parsing, setParsing] = useState(false);

  if (!isOpen) return null;

  const parseCode = async () => {
    setParsing(true);
    setError(null);
    setWarnings([]);
    setUnsupported([]);

    try {
      const result = await pytorchParser.parse(code);
      setWarnings(result.warnings);
      setUnsupported(result.unsupported);
      onGraph(result.graph);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setParsing(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm">
      <section className="glass border border-cyan-500/30 rounded-xl shadow-2xl w-[900px] max-w-[94vw] max-h-[88vh] overflow-hidden flex flex-col">
        <header className="px-5 py-4 border-b border-cyan-500/20 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">粘贴 PyTorch 代码</h2>
            <p className="text-xs text-gray-400">
              静态解析 nn.Module，不执行用户代码；不支持的层会保留为警告。
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-9 h-9 rounded-lg border border-white/10 text-gray-400 hover:text-white hover:bg-white/10"
            aria-label="关闭粘贴代码弹窗"
          >
            x
          </button>
        </header>

        <div className="grid min-h-0 flex-1 gap-4 p-5 lg:grid-cols-[1fr_260px]">
          <textarea
            className="min-h-[420px] resize-none rounded-lg border border-cyan-500/20 bg-black/50 p-4 font-mono text-xs leading-relaxed text-gray-200 outline-none focus:border-cyan-400/60"
            spellCheck={false}
            value={code}
            onChange={(event) => setCode(event.target.value)}
          />

          <aside className="space-y-3 overflow-auto text-xs">
            <div className="rounded-lg border border-white/10 bg-white/5 p-3 text-gray-300">
              <div className="font-medium text-cyan-200">解析策略</div>
              <p className="mt-1 text-gray-400">
                当前实现是浏览器端静态 fallback：覆盖常见 PyTorch 层、forward 调用、函数式 ReLU 和基础残差。
              </p>
            </div>

            {error && (
              <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-red-200">
                {error}
              </div>
            )}

            {warnings.length > 0 && (
              <div className="rounded-lg border border-yellow-500/30 bg-yellow-500/10 p-3 text-yellow-100">
                <div className="mb-2 font-medium">Warnings</div>
                {warnings.map((warning, index) => (
                  <p key={`${warning.line}-${index}`}>
                    L{warning.line}: {warning.message}
                  </p>
                ))}
              </div>
            )}

            {unsupported.length > 0 && (
              <div className="rounded-lg border border-purple-500/30 bg-purple-500/10 p-3 text-purple-100">
                <div className="mb-2 font-medium">Unsupported</div>
                {unsupported.map((item, index) => (
                  <p key={`${item.line}-${index}`}>
                    L{item.line}: {item.layerType ?? item.expression} - {item.reason}
                  </p>
                ))}
              </div>
            )}
          </aside>
        </div>

        <footer className="px-5 py-4 border-t border-cyan-500/20 flex justify-end gap-3">
          <button
            type="button"
            onClick={() => setCode(SAMPLE_CODE)}
            className="px-4 py-2 text-xs font-medium rounded-lg border border-white/10 text-gray-200 hover:bg-white/10"
          >
            载入示例
          </button>
          <button
            type="button"
            onClick={parseCode}
            disabled={parsing || code.trim().length === 0}
            className="tech-button px-5 py-2 text-xs font-semibold text-white rounded-lg disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {parsing ? "解析中..." : "解析到画布"}
          </button>
        </footer>
      </section>
    </div>
  );
}
