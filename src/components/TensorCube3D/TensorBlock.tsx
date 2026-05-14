import type { TensorSceneBlock } from "./LayoutEngine";

interface TensorBlockProps {
  block: TensorSceneBlock;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
}

function formatShape(shape: number[] | null): string {
  return shape ? shape.join(" x ") : "?";
}

export function TensorBlock({ block, onSelect, onHover }: TensorBlockProps) {
  const width = Math.max(34, block.size[0] * 9);
  const height = Math.max(24, block.size[1] * 7);
  const x = block.position[0] * 18 + 80;
  const y = block.position[1] * 20 + 150;
  const opacity = block.lod === "billboard" ? 0.5 : block.selected ? 0.95 : 0.76;

  return (
    <g
      data-tensor-block={block.id}
      onClick={() => onSelect(block.id)}
      onMouseEnter={() => onHover(block.id)}
      onMouseLeave={() => onHover(null)}
      style={{ cursor: "pointer" }}
    >
      <rect
        x={x}
        y={y}
        width={width}
        height={height}
        rx={8}
        fill={block.color}
        fillOpacity={opacity * 0.18}
        stroke={block.color}
        strokeOpacity={opacity}
        strokeWidth={block.selected ? 2.4 : 1.4}
      />
      <path
        d={`M${x + 8},${y - 8} L${x + width + 8},${y - 8} L${x + width},${y} L${x},${y} Z`}
        fill={block.color}
        fillOpacity={opacity * 0.1}
        stroke={block.color}
        strokeOpacity={opacity * 0.6}
      />
      {block.lod === "full" && (
        <>
          <text x={x + width / 2} y={y - 16} textAnchor="middle" fill={block.color} fontSize={11}>
            {block.type}
          </text>
          <text x={x + width / 2} y={y + height + 18} textAnchor="middle" fill="#9fb6d0" fontSize={10}>
            {formatShape(block.shape)}
          </text>
        </>
      )}
    </g>
  );
}
