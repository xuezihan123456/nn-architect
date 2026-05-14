export type ColorMapName = "viridis" | "jet" | "gray" | "hot";
export type RGB = [number, number, number];

const VIRIDIS_STOPS: RGB[] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function interpolateColor(stops: RGB[], value: number): RGB {
  const scaled = clamp01(value) * (stops.length - 1);
  const left = Math.floor(scaled);
  const right = Math.min(stops.length - 1, left + 1);
  const t = scaled - left;
  const a = stops[left];
  const b = stops[right];
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

function jet(value: number): RGB {
  const v = clamp01(value);
  const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3))));
  const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2))));
  const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1))));
  return v === 1 ? [128, 0, 0] : [r, g, b];
}

export function applyColormap(value: number, name: ColorMapName = "viridis"): RGB {
  const v = clamp01(value);

  if (name === "gray") {
    const level = Math.round(v * 255);
    return [level, level, level];
  }

  if (name === "hot") {
    return [
      Math.round(Math.min(1, v * 3) * 255),
      Math.round(Math.max(0, Math.min(1, v * 3 - 1)) * 255),
      Math.round(Math.max(0, Math.min(1, v * 3 - 2)) * 255),
    ];
  }

  if (name === "jet") {
    return jet(v);
  }

  return interpolateColor(VIRIDIS_STOPS, v);
}
