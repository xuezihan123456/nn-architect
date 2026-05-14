import { applyColormap } from "../../components/FeatureMapPanel/ColorMaps";

export type RGB = [number, number, number];

const LOG_EPS = 1e-6;

/**
 * Normalize a gradient norm to [0, 1] using log-scale, which spreads out
 * the small-gradient region where vanishing matters most.
 *
 * Edge cases:
 *  - min === max (or near-equal): returns 0.5 (mid-band), avoiding NaN/divide-by-zero
 *  - non-finite inputs: treated as 0
 */
export function normalizeLog(norm: number, min: number, max: number): number {
  if (!Number.isFinite(norm) || !Number.isFinite(min) || !Number.isFinite(max)) {
    return 0;
  }
  if (max - min < LOG_EPS) return 0.5;

  const ln = Math.log(Math.max(norm, LOG_EPS));
  const lo = Math.log(Math.max(min, LOG_EPS));
  const hi = Math.log(Math.max(max, LOG_EPS));
  if (hi - lo < LOG_EPS) return 0.5;

  const t = (ln - lo) / (hi - lo);
  if (t < 0) return 0;
  if (t > 1) return 1;
  return t;
}

/**
 * Map a gradient norm to a viridis RGB triple using log normalization.
 * Reuses the project-wide viridis LUT from FeatureMapPanel/ColorMaps.
 */
export function gradientToColor(norm: number, min: number, max: number): RGB {
  const t = normalizeLog(norm, min, max);
  return applyColormap(t, "viridis");
}

/** Convenience helper: turn an RGB tuple into a CSS rgb() string. */
export function rgbToCss([r, g, b]: RGB): string {
  return `rgb(${r}, ${g}, ${b})`;
}
