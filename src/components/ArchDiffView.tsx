import { useMemo } from "react";
import type { NetworkGraph, NetworkNode } from "../types";
import { alignByTypeSequence } from "../diff/align";
import type { NodeDiff, NodeDiffKind } from "../diff/types";

interface ArchDiffViewProps {
  graphA: NetworkGraph;
  graphB: NetworkGraph;
  labelA?: string;
  labelB?: string;
}

const KIND_STYLES: Record<NodeDiffKind, string> = {
  added: "bg-green-500/20 border-green-500 text-green-200",
  removed: "bg-red-500/20 border-red-500 text-red-200",
  modified: "bg-amber-500/20 border-amber-500 text-amber-100",
  unchanged: "bg-gray-500/10 border-gray-600/50 text-gray-300",
};

const KIND_GLYPH: Record<NodeDiffKind, string> = {
  added: "+",
  removed: "-",
  modified: "~",
  unchanged: "=",
};

function NodeCard({
  node,
  kind,
  paramChanges,
  placeholder,
}: {
  node?: NetworkNode;
  kind: NodeDiffKind;
  paramChanges?: string[];
  placeholder?: boolean;
}) {
  if (!node || placeholder) {
    return (
      <div className="h-20 rounded-lg border border-dashed border-gray-700/50 bg-transparent" />
    );
  }

  const changedSet = new Set(paramChanges ?? []);
  const paramEntries = Object.entries(
    (node.params as Record<string, unknown>) ?? {}
  );

  return (
    <div
      className={`rounded-lg border px-3 py-2 font-mono text-xs ${KIND_STYLES[kind]}`}
    >
      <div className="flex items-center justify-between mb-1">
        <span className="font-semibold uppercase tracking-wider">
          {node.type}
        </span>
        <span className="text-[10px] opacity-60">{node.id.slice(0, 6)}</span>
      </div>
      {paramEntries.length > 0 && (
        <div className="space-y-0.5">
          {paramEntries.map(([key, value]) => (
            <div
              key={key}
              className={`flex justify-between ${
                changedSet.has(key) ? "font-bold underline" : "opacity-80"
              }`}
            >
              <span>{key}</span>
              <span>{Array.isArray(value) ? `[${value.join(",")}]` : String(value)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function SummaryChips({
  summary,
}: {
  summary: { added: number; removed: number; modified: number; unchanged: number };
}) {
  return (
    <div className="flex items-center gap-2 text-xs font-mono">
      <span className="px-2 py-1 rounded bg-green-500/20 border border-green-500 text-green-200">
        +{summary.added}
      </span>
      <span className="px-2 py-1 rounded bg-red-500/20 border border-red-500 text-red-200">
        -{summary.removed}
      </span>
      <span className="px-2 py-1 rounded bg-amber-500/20 border border-amber-500 text-amber-100">
        ~{summary.modified}
      </span>
      <span className="px-2 py-1 rounded bg-gray-500/10 border border-gray-600/50 text-gray-300">
        ={summary.unchanged}
      </span>
    </div>
  );
}

export default function ArchDiffView({
  graphA,
  graphB,
  labelA = "A",
  labelB = "B",
}: ArchDiffViewProps) {
  const diff = useMemo(
    () => alignByTypeSequence(graphA, graphB),
    [graphA, graphB]
  );

  return (
    <div className="flex flex-col gap-3 p-4 bg-[#0a0a12] text-gray-200 min-h-full">
      <div className="flex items-center justify-between">
        <div className="text-sm font-mono uppercase tracking-wider text-cyan-300">
          Architecture Diff
        </div>
        <SummaryChips summary={diff.summary} />
      </div>

      <div className="grid grid-cols-[1fr_1fr] gap-3">
        <div className="text-center text-xs font-mono uppercase tracking-wider text-gray-400 border-b border-gray-700 pb-1">
          {labelA}
        </div>
        <div className="text-center text-xs font-mono uppercase tracking-wider text-gray-400 border-b border-gray-700 pb-1">
          {labelB}
        </div>

        {diff.nodes.map((slot: NodeDiff, idx: number) => (
          <DiffRow key={idx} slot={slot} />
        ))}
      </div>
    </div>
  );
}

function DiffRow({ slot }: { slot: NodeDiff }) {
  const glyph = KIND_GLYPH[slot.kind];
  return (
    <>
      <div className="flex items-center gap-2">
        <span className="w-4 text-center text-xs font-bold opacity-60">
          {slot.kind === "added" ? "" : glyph}
        </span>
        <div className="flex-1">
          <NodeCard
            node={slot.nodeA}
            kind={slot.kind === "added" ? "unchanged" : slot.kind}
            paramChanges={slot.paramChanges}
            placeholder={slot.kind === "added"}
          />
        </div>
      </div>
      <div className="flex items-center gap-2">
        <span className="w-4 text-center text-xs font-bold opacity-60">
          {slot.kind === "removed" ? "" : glyph}
        </span>
        <div className="flex-1">
          <NodeCard
            node={slot.nodeB}
            kind={slot.kind === "removed" ? "unchanged" : slot.kind}
            paramChanges={slot.paramChanges}
            placeholder={slot.kind === "removed"}
          />
        </div>
      </div>
    </>
  );
}
