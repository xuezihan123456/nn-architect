import type { FeatureMapTileModel } from "./tensorToCanvas";
import { FeatureMapTile } from "./FeatureMapTile";

interface FeatureMapGridProps {
  tiles: FeatureMapTileModel[];
  onSelectTile?: (tile: FeatureMapTileModel) => void;
}

export function FeatureMapGrid({ tiles, onSelectTile }: FeatureMapGridProps) {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fill, minmax(58px, 1fr))",
        gap: 8,
      }}
    >
      {tiles.map((tile) => (
        <FeatureMapTile
          key={`${tile.layerId}-${tile.channel}`}
          title={`ch ${tile.channel}`}
          image={tile.imageData}
          onClick={() => onSelectTile?.(tile)}
        />
      ))}
    </div>
  );
}
