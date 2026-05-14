import { useMemo, useState } from "react";
import type { NetworkGraph } from "../types";
import {
  EDGE_TARGETS,
  buildCompileCommand,
  downloadModelJson,
  type EdgeCompileTarget,
  type QuantizationMode,
} from "../exporters/jsonExporter";

interface ExportDialogProps {
  graph: NetworkGraph;
  isOpen: boolean;
  onClose: () => void;
  initialTarget?: EdgeCompileTarget;
}

export default function ExportDialog({
  graph,
  isOpen,
  onClose,
  initialTarget = "coreml",
}: ExportDialogProps) {
  const [target, setTarget] = useState<EdgeCompileTarget>(initialTarget);
  const [quantize, setQuantize] = useState<QuantizationMode>("none");
  const [copied, setCopied] = useState(false);

  const selected = EDGE_TARGETS.find((candidate) => candidate.id === target) ?? EDGE_TARGETS[0];
  const command = useMemo(
    () => buildCompileCommand({ target, quantize }),
    [quantize, target]
  );

  if (!isOpen) return null;

  const handleDownload = () => {
    downloadModelJson(graph, "model.json", { name: "nn-architect-edge-export" });
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(command);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 backdrop-blur-sm">
      <section className="glass border border-cyan-500/30 rounded-xl shadow-2xl w-[720px] max-w-[92vw] max-h-[86vh] overflow-hidden flex flex-col">
        <header className="px-5 py-4 border-b border-cyan-500/20 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">Edge export</h2>
            <p className="text-xs text-gray-400">Generate a CLI command and model JSON for local compilation.</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-9 h-9 rounded-lg border border-white/10 text-gray-400 hover:text-white hover:bg-white/10"
            aria-label="Close export dialog"
          >
            x
          </button>
        </header>

        <div className="flex-1 overflow-auto p-5 space-y-5">
          <div className="grid gap-3 md:grid-cols-2">
            <label className="space-y-2 text-xs text-gray-400">
              Target
              <select
                value={target}
                onChange={(event) => setTarget(event.target.value as EdgeCompileTarget)}
                className="w-full rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white"
              >
                {EDGE_TARGETS.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-2 text-xs text-gray-400">
              Quantization
              <select
                value={quantize}
                onChange={(event) => setQuantize(event.target.value as QuantizationMode)}
                className="w-full rounded-lg bg-black/40 border border-white/10 px-3 py-2 text-sm text-white"
              >
                <option value="none">FP32</option>
                <option value="fp16">FP16</option>
                <option value="int8">INT8</option>
              </select>
            </label>
          </div>

          <div className="rounded-lg border border-white/10 p-4">
            <div className="text-sm font-medium text-cyan-200">{selected.label}</div>
            <p className="mt-1 text-xs text-gray-400">{selected.description}</p>
            <p className="mt-3 text-xs text-gray-500">
              Install: <code className="text-gray-300">pip install nn-architect-cli[{selected.installExtra}]</code>
            </p>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-medium text-gray-300">Command</div>
            <pre className="rounded-lg border border-white/10 bg-black/40 p-3 text-xs text-gray-200 overflow-x-auto">
              <code>{command}</code>
            </pre>
          </div>

          <div className="rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-3 text-xs text-yellow-200">
            Local compilers require platform SDKs. CoreML needs macOS and coremltools, TFLite needs TensorFlow,
            TensorRT needs NVIDIA tooling, and OpenVINO needs the OpenVINO runtime.
          </div>
        </div>

        <footer className="px-5 py-4 border-t border-cyan-500/20 flex justify-end gap-3">
          <button
            type="button"
            onClick={handleDownload}
            className="px-4 py-2 text-xs font-medium rounded-lg border border-white/10 text-gray-200 hover:bg-white/10"
          >
            Download model.json
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="px-4 py-2 text-xs font-medium rounded-lg border border-cyan-500/30 text-cyan-200 hover:bg-cyan-500/10"
          >
            {copied ? "Copied" : "Copy command"}
          </button>
        </footer>
      </section>
    </div>
  );
}
