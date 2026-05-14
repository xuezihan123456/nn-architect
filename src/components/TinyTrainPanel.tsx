import { useCallback, useMemo, useRef, useState } from "react";
import type { NetworkGraph } from "../types";
import { loadMnistMock } from "../training/tinyTrain/datasets/mnistMock";
import { toyTrainer } from "../training/tinyTrain/toyTrainer";
import type { TrainingConfig, TrainingStep } from "../training/tinyTrain/types";

type BackendKind = "toy" | "ortweb";

interface TinyTrainPanelProps {
  graph: NetworkGraph;
}

const DEFAULT_CONFIG: TrainingConfig = {
  epochs: 3,
  batchSize: 10,
  learningRate: 0.05,
  optimizer: "sgd",
  seed: 42,
};

export function TinyTrainPanel({ graph }: TinyTrainPanelProps) {
  const [config, setConfig] = useState<TrainingConfig>(DEFAULT_CONFIG);
  const [backend, setBackend] = useState<BackendKind>("toy");
  const [isRunning, setIsRunning] = useState(false);
  const [steps, setSteps] = useState<TrainingStep[]>([]);
  const [finalAccuracy, setFinalAccuracy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef(false);

  const start = useCallback(async () => {
    setIsRunning(true);
    setSteps([]);
    setFinalAccuracy(null);
    setError(null);
    cancelRef.current = false;

    try {
      const dataset = loadMnistMock();
      const collected: TrainingStep[] = [];
      const result = await toyTrainer.train(graph, dataset, config, (step) => {
        if (cancelRef.current) return;
        collected.push(step);
        setSteps([...collected]);
      });
      setFinalAccuracy(result.finalAccuracy);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(message);
    } finally {
      setIsRunning(false);
    }
  }, [graph, config]);

  const stop = useCallback(() => {
    cancelRef.current = true;
    setIsRunning(false);
  }, []);

  const latest = steps[steps.length - 1];
  const sparkline = useMemo(() => buildSparkline(steps), [steps]);

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
      <header className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
          Tiny Training (MNIST mock)
        </h2>
        <div className="flex items-center gap-2 text-xs">
          <label className="text-slate-600 dark:text-slate-300">Backend</label>
          <select
            value={backend}
            onChange={(e) => setBackend(e.target.value as BackendKind)}
            disabled={isRunning}
            className="rounded border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-600 dark:bg-slate-800"
          >
            <option value="toy">Toy (pure TS)</option>
            <option value="ortweb" disabled title="coming soon">
              ORT-Web (coming soon)
            </option>
          </select>
        </div>
      </header>

      <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
        <NumberField
          label="Epochs"
          value={config.epochs}
          min={1}
          onChange={(v) => setConfig({ ...config, epochs: v })}
          disabled={isRunning}
        />
        <NumberField
          label="Batch"
          value={config.batchSize}
          min={1}
          onChange={(v) => setConfig({ ...config, batchSize: v })}
          disabled={isRunning}
        />
        <NumberField
          label="LR"
          value={config.learningRate}
          step={0.001}
          onChange={(v) => setConfig({ ...config, learningRate: v })}
          disabled={isRunning}
        />
        <div className="flex flex-col gap-1">
          <label className="text-slate-600 dark:text-slate-300">Optimizer</label>
          <select
            value={config.optimizer}
            onChange={(e) => setConfig({ ...config, optimizer: e.target.value as "sgd" | "adam" })}
            disabled={isRunning}
            className="rounded border border-slate-300 bg-white px-2 py-1 dark:border-slate-600 dark:bg-slate-800"
          >
            <option value="sgd">SGD</option>
            <option value="adam">Adam</option>
          </select>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <button
          onClick={start}
          disabled={isRunning}
          className="rounded bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          {isRunning ? "Training…" : "Start"}
        </button>
        <button
          onClick={stop}
          disabled={!isRunning}
          className="rounded bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700 disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          Stop
        </button>
        {latest && (
          <span className="ml-auto text-xs text-slate-600 dark:text-slate-300">
            epoch {latest.epoch + 1} · step {latest.step} · loss {latest.loss.toFixed(4)}
          </span>
        )}
      </div>

      <div className="rounded border border-slate-200 bg-slate-50 p-2 dark:border-slate-700 dark:bg-slate-800">
        {steps.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No data yet — press Start to begin training.
          </p>
        ) : (
          <svg viewBox="0 0 200 60" className="h-20 w-full" preserveAspectRatio="none">
            <polyline
              points={sparkline.points}
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              className="text-emerald-500"
            />
            <text x="2" y="10" className="fill-slate-500" fontSize="6">
              max {sparkline.max.toFixed(3)}
            </text>
            <text x="2" y="58" className="fill-slate-500" fontSize="6">
              min {sparkline.min.toFixed(3)}
            </text>
          </svg>
        )}
      </div>

      {finalAccuracy !== null && (
        <p className="text-xs text-emerald-700 dark:text-emerald-300">
          Final accuracy on last batch: {(finalAccuracy * 100).toFixed(1)}%
        </p>
      )}
      {error && (
        <p className="rounded border border-rose-200 bg-rose-50 p-2 text-xs text-rose-700 dark:border-rose-800 dark:bg-rose-950 dark:text-rose-300">
          {error}
        </p>
      )}
    </div>
  );
}

interface NumberFieldProps {
  label: string;
  value: number;
  min?: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}

function NumberField({ label, value, min, step, disabled, onChange }: NumberFieldProps) {
  return (
    <div className="flex flex-col gap-1">
      <label className="text-slate-600 dark:text-slate-300">{label}</label>
      <input
        type="number"
        value={value}
        min={min}
        step={step ?? 1}
        disabled={disabled}
        onChange={(e) => {
          const next = Number(e.target.value);
          if (Number.isFinite(next)) onChange(next);
        }}
        className="rounded border border-slate-300 bg-white px-2 py-1 dark:border-slate-600 dark:bg-slate-800"
      />
    </div>
  );
}

interface Sparkline {
  points: string;
  min: number;
  max: number;
}

function buildSparkline(steps: TrainingStep[]): Sparkline {
  if (steps.length === 0) return { points: "", min: 0, max: 0 };
  const losses = steps.map((s) => s.loss);
  const min = Math.min(...losses);
  const max = Math.max(...losses);
  const range = Math.max(max - min, 1e-6);
  const lastIndex = Math.max(steps.length - 1, 1);
  const points = steps
    .map((step, idx) => {
      const x = (idx / lastIndex) * 198 + 1;
      const y = 58 - ((step.loss - min) / range) * 50;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
  return { points, min, max };
}
