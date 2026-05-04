import { useState, useCallback, useRef, useEffect } from "react";

export interface Transform {
  scale: number;
  tx: number;
  ty: number;
}

interface UsePanZoomOptions {
  minScale?: number;
  maxScale?: number;
  initialTransform?: Transform;
}

/**
 * 通用缩放/平移 hook，可接入任何容器（列表视图、SVG 画布等）。
 * 提供滚轮缩放、鼠标拖拽平移、快捷重置。
 */
export function usePanZoom(options: UsePanZoomOptions = {}) {
  const {
    minScale = 0.2,
    maxScale = 3,
    initialTransform = { scale: 1, tx: 0, ty: 0 },
  } = options;

  const [transform, setTransform] = useState<Transform>(initialTransform);
  const [isPanning, setIsPanning] = useState(false);
  const panStart = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
  const containerRef = useRef<HTMLDivElement>(null);

  const setContainerRef = useCallback((node: HTMLDivElement | null) => {
    containerRef.current = node;
  }, []);

  /** 滚轮缩放：以鼠标位置为中心 */
  const handleWheel = useCallback(
    (e: React.WheelEvent) => {
      e.preventDefault();
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return;

      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;
      const direction = e.deltaY < 0 ? 1 : -1;
      const factor = 1 + direction * 0.1;

      setTransform((prev) => {
        const newScale = Math.max(minScale, Math.min(maxScale, prev.scale * factor));
        const ratio = newScale / prev.scale;
        return {
          scale: newScale,
          tx: mouseX - ratio * (mouseX - prev.tx),
          ty: mouseY - ratio * (mouseY - prev.ty),
        };
      });
    },
    [minScale, maxScale]
  );

  /** 按下开始平移 */
  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0) return;
      setIsPanning(true);
      panStart.current = {
        x: e.clientX,
        y: e.clientY,
        tx: transform.tx,
        ty: transform.ty,
      };
    },
    [transform.tx, transform.ty]
  );

  /** 拖拽中 */
  const handleMouseMove = useCallback(
    (e: React.MouseEvent) => {
      if (!isPanning) return;
      const dx = e.clientX - panStart.current.x;
      const dy = e.clientY - panStart.current.y;
      setTransform((prev) => ({
        ...prev,
        tx: panStart.current.tx + dx,
        ty: panStart.current.ty + dy,
      }));
    },
    [isPanning]
  );

  /** 松开结束平移 */
  const handleMouseUp = useCallback(() => {
    setIsPanning(false);
  }, []);

  /** 全局 mouseup 保证拖出容器时也能结束 */
  useEffect(() => {
    const handleGlobalUp = () => setIsPanning(false);
    window.addEventListener("mouseup", handleGlobalUp);
    return () => window.removeEventListener("mouseup", handleGlobalUp);
  }, []);

  /** 重置视图 */
  const resetTransform = useCallback(() => {
    setTransform(initialTransform);
  }, [initialTransform]);

  /** 缩放到指定倍率 */
  const zoomTo = useCallback(
    (newScale: number) => {
      setTransform((prev) => ({
        ...prev,
        scale: Math.max(minScale, Math.min(maxScale, newScale)),
      }));
    },
    [minScale, maxScale]
  );

  return {
    transform,
    setTransform,
    isPanning,
    containerRef,
    setContainerRef,
    handlers: {
      onWheel: handleWheel,
      onMouseDown: handleMouseDown,
      onMouseMove: handleMouseMove,
      onMouseUp: handleMouseUp,
    },
    resetTransform,
    zoomTo,
  };
}
