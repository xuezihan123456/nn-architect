import { useMemo, useState } from "react";
import type { NetworkGraph } from "../../types";
import { FeatureMapGrid } from "./FeatureMapGrid";
import { ImageUploader } from "./ImageUploader";
import {
  buildFeatureMapTiles,
  supportsActivationPreview,
  type FeatureMapTileModel,
} from "./tensorToCanvas";

export interface ActivationRecord {
  layerId: string;
  layerType: string;
  shape: number[];
  values: Float32Array;
}

interface FeatureMapPanelProps {
  graph: NetworkGraph;
  activations?: ActivationRecord[];
}

export function FeatureMapPanel({ graph, activations = [] }: FeatureMapPanelProps) {
  const [inputFileName, setInputFileName] = useState<string | null>(null);
  const [selectedTile, setSelectedTile] = useState<FeatureMapTileModel | null>(null);
  const previewRecords = useMemo(
    () => activations.filter((record) => supportsActivationPreview(record.layerType)),
    [activations]
  );

  return (
    <aside
      style={{
        background: "rgba(5, 10, 20, 0.92)",
        border: "1px solid rgba(90, 246, 255, 0.2)",
        borderRadius: 8,
        color: "#d6f6ff",
        padding: 16,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", gap: 12, marginBottom: 12 }}>
        <strong>Feature Map Preview</strong>
        <ImageUploader
          inputShape={graph.inputShape}
          onTensorReady={(_, fileName) => setInputFileName(fileName)}
        />
      </div>

      {inputFileName && <p style={{ color: "#9fb6d0", fontSize: 12 }}>Input: {inputFileName}</p>}
      {previewRecords.length === 0 && (
        <p style={{ color: "#9fb6d0", fontSize: 12 }}>
          No captured activations yet. Connect a runner with inferenceWithCapture to populate this panel.
        </p>
      )}

      {previewRecords.map((record) => {
        const tiles = buildFeatureMapTiles({
          activation: record.values,
          shape: record.shape,
          layerId: record.layerId,
        });
        const node = graph.nodes.find((candidate) => candidate.id === record.layerId);
        return (
          <section key={record.layerId} style={{ marginTop: 14 }}>
            <div style={{ color: "#5af6ff", fontSize: 12, marginBottom: 8 }}>
              {node?.type ?? record.layerType} {record.shape.join(" x ")}
            </div>
            <FeatureMapGrid tiles={tiles} onSelectTile={setSelectedTile} />
          </section>
        );
      })}

      {selectedTile && (
        <div style={{ marginTop: 12, color: "#9fb6d0", fontSize: 12 }}>
          Selected {selectedTile.layerId} channel {selectedTile.channel}
        </div>
      )}
    </aside>
  );
}

export default FeatureMapPanel;
