import { useState, useCallback } from "react";
import { TUTORIAL_TEXT } from "../utils/uiText";

interface TutorialStep {
  title: string;
  content: string;
  target: string; // CSS selector or description
  position: "top" | "bottom" | "left" | "right";
}

const TUTORIAL_STEPS: TutorialStep[] = [
  {
    title: "欢迎使用 NN-Architect",
    content: "这是一个可视化神经网络架构设计工具。你可以通过拖拽层来搭建网络，实时查看 shape 变化和代码生成。",
    target: "header",
    position: "bottom",
  },
  {
    title: "层调色板",
    content: "左侧面板包含所有可用的层类型：卷积、池化、全连接等。将它们拖拽到画布上即可添加。",
    target: "palette",
    position: "right",
  },
  {
    title: "画布编辑",
    content: "中间是网络画布。你可以拖放层、调整顺序、删除节点。在全息视图模式下还可以连线构建 DAG 拓扑。",
    target: "canvas",
    position: "left",
  },
  {
    title: "参数面板",
    content: "选中一个层节点后，右侧面板会显示其参数。你可以修改参数，查看 shape 变化和复杂度分析。",
    target: "params",
    position: "left",
  },
  {
    title: "代码生成",
    content: "点击右上角的「导出」按钮，即可生成 PyTorch 或 TensorFlow 代码。代码中包含完整的 shape 注释。",
    target: "export",
    position: "bottom",
  },
  {
    title: "智能推荐",
    content: "在参数面板中，点击「智能推荐」按钮可以根据网络上下文自动推荐最佳超参数。网络诊断功能可以帮你发现架构问题。",
    target: "params",
    position: "left",
  },
  {
    title: "开始设计",
    content: "现在你已经了解了基本操作。尝试从左侧面板拖拽一个 Conv2d 层到画布上开始设计你的网络吧！",
    target: "canvas",
    position: "left",
  },
];

interface TutorialOverlayProps {
  isOpen: boolean;
  onClose: () => void;
}

export default function TutorialOverlay({ isOpen, onClose }: TutorialOverlayProps) {
  const [step, setStep] = useState(0);
  const current = TUTORIAL_STEPS[step];

  const handleNext = useCallback(() => {
    if (step < TUTORIAL_STEPS.length - 1) {
      setStep(step + 1);
    } else {
      onClose();
      setStep(0);
    }
  }, [step, onClose]);

  const handlePrev = useCallback(() => {
    if (step > 0) setStep(step - 1);
  }, [step]);

  const handleSkip = useCallback(() => {
    onClose();
    setStep(0);
  }, [onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-[100] bg-black/60 backdrop-blur-sm flex items-center justify-center">
      <div className="glass border border-cyan-500/30 rounded-2xl shadow-[0_0_40px_rgba(0,245,255,0.15)]
                      w-[480px] max-w-[90vw] overflow-hidden">
        {/* Header */}
        <div className="px-6 py-4 border-b border-cyan-500/20 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-purple-500
                            flex items-center justify-center text-white text-xs font-bold">
              {step + 1}
            </div>
            <h3 className="text-base font-bold text-white">{current.title}</h3>
          </div>
          <span className="text-xs text-gray-500 font-mono">
            {step + 1} / {TUTORIAL_STEPS.length}
          </span>
        </div>

        {/* Content */}
        <div className="px-6 py-6">
          <p className="text-sm text-gray-300 leading-relaxed">{current.content}</p>
          <div className="mt-3 px-3 py-2 rounded-lg bg-purple-500/10 border border-purple-500/20">
            <span className="text-xs text-purple-400 font-mono">📍 {current.target}</span>
          </div>
        </div>

        {/* Progress bar */}
        <div className="px-6">
          <div className="h-1 bg-gray-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 to-purple-500 transition-all duration-300"
              style={{ width: `${((step + 1) / TUTORIAL_STEPS.length) * 100}%` }}
            />
          </div>
        </div>

        {/* Footer */}
        <div className="px-6 py-4 flex items-center justify-between">
          <button
            onClick={handleSkip}
            className="text-xs text-gray-500 hover:text-gray-300 transition-colors"
          >
            {TUTORIAL_TEXT.skip}
          </button>
          <div className="flex items-center gap-2">
            <button
              onClick={handlePrev}
              disabled={step === 0}
              className="px-4 py-2 text-xs font-medium rounded-lg border border-gray-700 text-gray-400
                         hover:text-white hover:border-gray-500 disabled:opacity-30 disabled:cursor-not-allowed
                         transition-colors"
            >
              {TUTORIAL_TEXT.prev}
            </button>
            <button
              onClick={handleNext}
              className="px-4 py-2 text-xs font-medium rounded-lg bg-gradient-to-r from-cyan-500/30
                         to-purple-500/30 text-cyan-300 hover:from-cyan-500/50 hover:to-purple-500/50
                         transition-all"
            >
              {step === TUTORIAL_STEPS.length - 1 ? TUTORIAL_TEXT.finish : TUTORIAL_TEXT.next}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
