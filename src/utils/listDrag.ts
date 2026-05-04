export function getInsertIndex(input: {
  itemTop: number;
  itemHeight: number;
  pointerY: number;
  index: number;
}) {
  const midpoint = input.itemTop + input.itemHeight / 2;
  return input.pointerY < midpoint ? input.index : input.index + 1;
}

export function getListItemShift(input: {
  index: number;
  draggedIndex: number | null;
  insertIndex: number | null;
}) {
  const { index, draggedIndex, insertIndex } = input;

  if (draggedIndex === null || insertIndex === null) {
    return 0;
  }

  if (draggedIndex < insertIndex && index > draggedIndex && index < insertIndex) {
    return -1;
  }

  if (draggedIndex > insertIndex && index >= insertIndex && index < draggedIndex) {
    return 1;
  }

  return 0;
}
