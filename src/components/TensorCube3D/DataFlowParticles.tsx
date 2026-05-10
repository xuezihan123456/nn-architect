import type { TensorSceneFlow } from "./LayoutEngine";

interface DataFlowParticlesProps {
  flows: TensorSceneFlow[];
}

export function DataFlowParticles({ flows }: DataFlowParticlesProps) {
  return (
    <g>
      {flows.map((flow) => {
        const startX = flow.from[0] * 18 + 80;
        const startY = flow.from[1] * 20 + 150;
        const endX = flow.to[0] * 18 + 80;
        const endY = flow.to[1] * 20 + 150;
        return (
          <g key={flow.id}>
            <line
              x1={startX}
              y1={startY}
              x2={endX}
              y2={endY}
              stroke="#5af6ff"
              strokeOpacity={0.36}
              strokeWidth={1.8}
            />
            <circle r={3.5} fill="#5af6ff">
              <animateMotion dur="2.4s" repeatCount="indefinite" path={`M${startX},${startY} L${endX},${endY}`} />
            </circle>
          </g>
        );
      })}
    </g>
  );
}
