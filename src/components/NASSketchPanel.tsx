import { useState } from "react";
import { runSketch } from "../nas";
import type { NASCandidate, SketchPrimitive, SketchSpec } from "../nas/types";
import { formatBigNumber } from "../utils/complexityCalculator";

interface NASSketchPanelProps {
  inputShape?: number[];
  numClasses?: number;
  onLoadCandidate?: (candidate: NASCandidate) => void;
}

const PRIMITIVES: { value: SketchPrimitive; label: string }[] = [
  { value: "bottleneck", label: "Bottleneck (ResNet)" },
  { value: "pyramid", label: "Pyramid (VGG)" },
  { value: "unet", label: "U-Net" },
  { value: "transformer", label: "Transformer (ViT)" },
  { value: "mlp", label: "MLP" },
];

export function NASSketchPanel({
  inputShape = [1, 3, 32, 32],
  numClasses = 10,
  onLoadCandidate,
}: NASSketchPanelProps) {
  const [primitive, setPrimitive] = useState<SketchPrimitive>("bottleneck");
  const [depth, setDepth] = useState(2);
  const [width, setWidth] = useState(64);
  const [k, setK] = useState(5);
  const [candidates, setCandidates] = useState<NASCandidate[]>([]);

  const onGenerate = () => {
    const spec: SketchSpec = {
      primitive,
      depth,
      widthHint: width,
      inputShape,
      numClasses,
    };
    setCandidates(runSketch(spec, k));
  };

  return (
    <div className="flex flex-col gap-3 p-4 bg-slate-50 rounded-lg border border-slate-200 text-sm">
      <h3 className="text-base font-semibold text-slate-800">NAS Sketch</h3>

      <label className="flex flex-col gap-1">
        <span className="text-slate-600">Primitive</span>
        <select
          className="px-2 py-1 rounded border border-slate-300 bg-white"
          value={primitive}
          onChange={(e) => setPrimitive(e.target.value as SketchPrimitive)}
        >
          {PRIMITIVES.map((p) => (
            <option key={p.value} value={p.value}>
              {p.label}
            </option>
          ))}
        </select>
      </label>

      <label className="flex flex-col gap-1">
        <span className="text-slate-600">Depth: {depth}</span>
        <input
          type="range"
          min={1}
          max={8}
          value={depth}
          onChange={(e) => setDepth(Number(e.target.value))}
        />
      </label>

      <label className="flex flex-col gap-1">
        <span className="text-slate-600">Width: {width}</span>
        <input
          type="range"
          min={8}
          max={512}
          step={8}
          value={width}
          onChange={(e) => setWidth(Number(e.target.value))}
        />
      </label>

      <label className="flex flex-col gap-1">
        <span className="text-slate-600">Candidates (K): {k}</span>
        <input
          type="range"
          min={1}
          max={10}
          value={k}
          onChange={(e) => setK(Number(e.target.value))}
        />
      </label>

      <button
        type="button"
        className="px-3 py-1.5 rounded bg-indigo-600 text-white font-medium hover:bg-indigo-700"
        onClick={onGenerate}
      >
        Generate
      </button>

      {candidates.length > 0 && (
        <ul className="flex flex-col gap-2 mt-2">
          {candidates.map((c, idx) => (
            <li
              key={c.id}
              className="flex items-center justify-between bg-white border border-slate-200 rounded px-3 py-2"
            >
              <div className="flex flex-col">
                <span className="font-medium text-slate-800">
                  #{idx + 1} · score {c.score.toFixed(3)}
                </span>
                <span className="text-xs text-slate-500">
                  params {formatBigNumber(c.estParams)} · flops{" "}
                  {formatBigNumber(c.estFlops)} · {c.estLatencyMs.toFixed(2)} ms
                </span>
              </div>
              {onLoadCandidate && (
                <button
                  type="button"
                  className="px-2 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs"
                  onClick={() => onLoadCandidate(c)}
                >
                  Load
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default NASSketchPanel;
