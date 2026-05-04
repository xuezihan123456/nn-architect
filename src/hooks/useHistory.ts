import { useState, useCallback, useEffect } from "react";

interface UseHistoryOptions {
  /** 历史栈最大长度，默认 50 */
  maxLength?: number;
}

/**
 * 通用撤销/重做 hook。
 * 以不可变快照方式管理状态历史。
 */
export function useHistory<T>(initial: T, options: UseHistoryOptions = {}) {
  const { maxLength = 50 } = options;

  // past: 历史快照（不含当前），present: 当前状态，future: redo 栈
  const [past, setPast] = useState<T[]>([]);
  const [present, setPresent] = useState<T>(initial);
  const [future, setFuture] = useState<T[]>([]);

  /** 推入新状态（清除 redo 栈） */
  const push = useCallback(
    (newState: T) => {
      setPast((prev) => {
        const next = [...prev, present];
        // 超过最大长度时移除最早的快照
        if (next.length > maxLength) next.shift();
        return next;
      });
      setPresent(newState);
      setFuture([]);
    },
    [present, maxLength]
  );

  /** 撤销 */
  const undo = useCallback(() => {
    if (past.length === 0) return;
    const previous = past[past.length - 1];
    setPast((prev) => prev.slice(0, -1));
    setFuture((prev) => [present, ...prev]);
    setPresent(previous);
  }, [past, present]);

  /** 重做 */
  const redo = useCallback(() => {
    if (future.length === 0) return;
    const next = future[0];
    setFuture((prev) => prev.slice(1));
    setPast((prev) => [...prev, present]);
    setPresent(next);
  }, [future, present]);

  const canUndo = past.length > 0;
  const canRedo = future.length > 0;

  /** 键盘快捷键 Ctrl+Z / Ctrl+Shift+Z */
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // 在 input/textarea 中不触发
      const target = e.target as HTMLElement;
      if (target.tagName === "INPUT" || target.tagName === "TEXTAREA") return;

      if ((e.ctrlKey || e.metaKey) && e.key === "z" && !e.shiftKey) {
        e.preventDefault();
        undo();
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "z" && e.shiftKey) {
        e.preventDefault();
        redo();
      }
      // Ctrl+Y 也支持 redo
      if ((e.ctrlKey || e.metaKey) && e.key === "y") {
        e.preventDefault();
        redo();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [undo, redo]);

  /** 直接设置当前状态（不记入历史，用于内部同步如 shape 重算） */
  const setCurrent = useCallback((state: T) => {
    setPresent(state);
  }, []);

  /** 清空历史 */
  const clearHistory = useCallback(() => {
    setPast([]);
    setFuture([]);
  }, []);

  return {
    state: present,
    push,
    undo,
    redo,
    canUndo,
    canRedo,
    setCurrent,
    clearHistory,
  };
}
