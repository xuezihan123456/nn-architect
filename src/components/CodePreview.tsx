import { useCallback, useState } from "react";
import { FRAMEWORK_TEXT } from "../utils/uiText";

interface CodePreviewProps {
  code: string;
  valid: boolean;
  errors: string[];
  onClose: () => void;
  framework?: "pytorch" | "tensorflow" | "jax";
  tfCode?: string;
  tfValid?: boolean;
  tfErrors?: string[];
  jaxCode?: string;
  jaxValid?: boolean;
  jaxErrors?: string[];
}

export default function CodePreview({
  code,
  valid,
  errors,
  onClose,
  framework: initialFramework = "pytorch",
  tfCode = "",
  tfValid = true,
  tfErrors = [],
  jaxCode = "",
  jaxValid = true,
  jaxErrors = [],
}: CodePreviewProps) {
  const [framework, setFramework] = useState<"pytorch" | "tensorflow" | "jax">(initialFramework);

  const displayCode = framework === "pytorch" ? code : framework === "tensorflow" ? tfCode : jaxCode;
  const displayValid = framework === "pytorch" ? valid : framework === "tensorflow" ? tfValid : jaxValid;
  const displayErrors = framework === "pytorch" ? errors : framework === "tensorflow" ? tfErrors : jaxErrors;
  const fileName =
    framework === "pytorch"
      ? "generated_network.py"
      : framework === "tensorflow"
        ? "generated_network_tf.py"
        : "generated_network_flax.py";
  const frameworkLabel =
    framework === "pytorch"
      ? FRAMEWORK_TEXT.pytorch
      : framework === "tensorflow"
        ? FRAMEWORK_TEXT.tensorflow
        : "JAX / Flax";

  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(displayCode);
  }, [displayCode]);

  const handleDownload = useCallback(() => {
    const blob = new Blob([displayCode], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = fileName;
    anchor.click();
    URL.revokeObjectURL(url);
  }, [displayCode, fileName]);

  return (
    <div className="fixed inset-0 bg-black/80 backdrop-blur-sm flex items-center justify-center z-50">
      <div className="glass rounded-2xl shadow-2xl w-[85vw] max-w-5xl max-h-[90vh] flex flex-col border border-cyan-500/20 overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-cyan-500/20 bg-gradient-to-r from-cyan-500/5 to-purple-500/5">
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 to-purple-500 flex items-center justify-center">
              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4" />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-3">
                <h2 className="text-base font-bold text-white">
                  {frameworkLabel} 代码
                </h2>
                <div className="flex glass-dark rounded-lg p-0.5">
                  <button
                    onClick={() => setFramework("pytorch")}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-all ${
                      framework === "pytorch"
                        ? "bg-gradient-to-r from-cyan-500/30 to-blue-500/30 text-cyan-300"
                        : "text-gray-500 hover:text-gray-300"
                    }`}
                  >
                    {FRAMEWORK_TEXT.pytorch}
                  </button>
                  <button
                    onClick={() => setFramework("tensorflow")}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-all ${
                      framework === "tensorflow"
                        ? "bg-gradient-to-r from-orange-500/30 to-yellow-500/30 text-orange-300"
                        : "text-gray-500 hover:text-gray-300"
                    }`}
                  >
                    {FRAMEWORK_TEXT.tensorflow}
                  </button>
                  <button
                    onClick={() => setFramework("jax")}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-all ${
                      framework === "jax"
                        ? "bg-gradient-to-r from-emerald-500/30 to-cyan-500/30 text-emerald-300"
                        : "text-gray-500 hover:text-gray-300"
                    }`}
                  >
                    JAX
                  </button>
                </div>
              </div>
              <p className="text-xs text-gray-400">根据当前网络结构自动生成，并附带形状注释</p>
            </div>
            {!displayValid && (
              <span className="ml-4 px-3 py-1 text-xs bg-yellow-500/20 text-yellow-400 rounded-full border border-yellow-500/30">
                形状校验有异常
              </span>
            )}
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={handleCopy}
              className="px-4 py-2 text-xs font-medium glass-dark hover:bg-white/10 rounded-lg transition-all flex items-center gap-2"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
              </svg>
              复制代码
            </button>
            <button
              onClick={handleDownload}
              className="tech-button px-4 py-2 text-xs font-medium rounded-lg flex items-center gap-2"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
              </svg>
              .py
            </button>
            <button
              onClick={onClose}
              className="ml-2 w-10 h-10 rounded-xl glass-dark hover:bg-white/10 flex items-center justify-center transition-all"
              title="关闭预览"
            >
              <svg className="w-5 h-5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>

        {displayErrors.length > 0 && (
          <div className="px-6 py-3 bg-red-500/10 border-b border-red-500/20">
            <div className="flex items-start gap-3">
              <svg className="w-5 h-5 text-red-400 shrink-0 mt-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
              </svg>
              <div className="text-sm text-red-400">
                {displayErrors.map((error, index) => (
                  <p key={index}>{error}</p>
                ))}
              </div>
            </div>
          </div>
        )}

        <div className="flex-1 overflow-auto p-6 bg-[#0a0a12]">
          <pre className="text-sm font-mono text-gray-300 whitespace-pre leading-relaxed">
            <code>
              {displayCode.split("\n").map((line, index) => (
                <div key={index} className="flex hover:bg-white/5 -mx-2 px-2">
                  <span className="w-12 shrink-0 text-gray-600 select-none text-right pr-4">
                    {index + 1}
                  </span>
                  <span
                    className={
                      line.includes("#")
                        ? "text-gray-500"
                        : line.includes("def ") || line.includes("class ")
                          ? "text-purple-400"
                          : line.includes("self.")
                            ? "text-cyan-300"
                            : ""
                    }
                  >
                    {line || " "}
                  </span>
                </div>
              ))}
            </code>
          </pre>
        </div>

        <div className="h-1 bg-gradient-to-r from-cyan-500/50 via-purple-500/50 to-cyan-500/50" />
      </div>
    </div>
  );
}
