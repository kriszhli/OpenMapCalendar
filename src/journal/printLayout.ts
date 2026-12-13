type Point = { x: number; y: number };

type Stack = { cover: string; ids: string[] };

// A photo keeps its angle when a different stack splits earlier in the list.
export function printTilt(id: string) {
  let hash = 0;
  for (let i = 0; i < id.length; i++) hash = (hash * 31 + id.charCodeAt(i)) >>> 0;
  return [-5, 3, 4, -4, -3, 5, 2][hash % 7];
}

// Splitting and rejoining have slightly different thresholds. A small
// reversal near the boundary shouldn't repeatedly reveal the same photo.
export function stackThreshold(sameStack?: boolean) {
  return sameStack === undefined ? 1 : sameStack ? 1.08 : 0.92;
}

// A group can split and absorb a neighbor in the same zoom step. Follow
// each visible photo by ID, independent of its stop, stack order or size.
export function printMoves<T extends Stack>(before: T[], after: T[]) {
  const owners = (stacks: T[]) => {
    const byPhoto = new Map<string, T>();
    for (const stack of stacks) {
      for (const id of stack.ids) byPhoto.set(id, stack);
    }
    return byPhoto;
  };
  const previous = owners(before);
  const next = owners(after);
  const moves: { from: T; to: T; kind: 'split' | 'merge' | 'move' }[] = [];
  for (const to of after) {
    const from = previous.get(to.cover);
    if (from) moves.push({ from, to, kind: from.cover === to.cover ? 'move' : 'split' });
  }
  for (const from of before) {
    const to = next.get(from.cover);
    if (to && to.cover !== from.cover) moves.push({ from, to, kind: 'merge' });
  }
  return moves;
}

// Work in pixels relative to the usable map area. Offsets from the geographic
// anchors stay constant during a pan, including prints beyond the viewport.
export function spreadPrints(
  anchors: Point[],
  width: number,
  height: number,
  preferredWidth: number,
  labels: Point[] = [],
  pinWidth = 140,
) {
  if (!anchors.length) return { width: preferredWidth, centers: [] };

  // Allow for the rotated corners of each 1.12:1 print. Alternate the inset
  // on each row and column without letting adjacent prints touch.
  const cellWidth = 1.32;
  const cellHeight = 1.46;
  const coversLabel = (x: number, y: number, size: number) =>
    labels.some((p) => Math.abs(p.x - x) < size * 0.62 + 45 && Math.abs(p.y - y) < size * 0.68 + 18);
  const minimum = Math.min(92, Math.max(64, Math.floor(height / (2 * cellHeight))));
  const makeSlots = (size: number) => {
    const cols = Math.max(1, Math.floor(width / (size * cellWidth)));
    const rows = Math.max(1, Math.floor(height / (size * cellHeight)));
    const dx = Math.max(width / cols, size * cellWidth);
    const dy = Math.max(height / rows, size * cellHeight);
    // At minimum size, overflow pans beyond the viewport in whole rows.
    const extra = size <= minimum ? Math.ceil(anchors.length / cols) : 0;

    return Array.from({ length: cols * (rows + extra) }, (_, i) => {
      const col = i % cols;
      const row = Math.floor(i / cols) - Math.floor(extra / 2);
      const x = dx * (col + 0.5) + (row % 2 ? 1 : -1) * size * 0.06;
      const y = dy * (row + 0.5) + (col % 2 ? 1 : -1) * size * 0.08;
      // Keep time labels clear. If the viewport is very tight,
      // prefer covering the edge of a label over hiding the dot itself.
      let priority = row < 0 || row >= rows ? 3 : 0;
      for (const p of anchors) {
        if (priority >= 2) break;
        if (Math.abs(p.y - y) >= size * 0.63 + 20) continue;
        const gap = Math.abs(p.x - x) - size * 0.57;
        if (gap < pinWidth / 2 + 2) priority = Math.max(priority, gap < 20 ? 2 : 1);
      }
      if (!priority && coversLabel(x, y, size)) priority = 1;
      return { x, y, priority };
    });
  };

  // Oversized albums keep readable prints and extend into pannable rows.
  const fit = Math.sqrt((width * height) / (cellWidth * cellHeight * anchors.length));
  const maximum = Math.min(preferredWidth, width / cellWidth, height / cellHeight);
  let size = Math.max(1, Math.floor(Math.min(maximum, Math.max(minimum, fit))));
  let slots = makeSlots(size);
  while (size > minimum && slots.filter((slot) => !slot.priority).length < anchors.length) {
    size = Math.max(minimum, Math.floor(size * 0.91));
    slots = makeSlots(size);
  }
  // Leave the actual dot exposed whenever any print can fit beside it.
  if (slots.some((slot) => slot.priority < 2)) slots = slots.filter((slot) => slot.priority !== 2);

  const centers = anchors.map((anchor) => {
    let best = 0;
    let cost = Infinity;
    for (const [i, slot] of slots.entries()) {
      // Favor the outside of the route when two slots are similarly close.
      const distance = Math.hypot(slot.x - anchor.x, slot.y - anchor.y);
      const outside = Math.hypot(slot.x - width / 2, slot.y - height / 2);
      const score = distance - outside * 0.24 + slot.priority * (width + height);
      if (score < cost) {
        best = i;
        cost = score;
      }
    }
    const [{ x, y }] = slots.splice(best, 1);
    return { x, y };
  });

  // The nearest slot for an early stop can force a later thread to cross
  // it. Swap their slots when this shortens the pair of threads.
  const length = (i: number, j: number) =>
    Math.hypot(anchors[i].x - centers[j].x, anchors[i].y - centers[j].y);
  for (let i = 0; i < centers.length; i++) {
    for (let j = 0; j < i; j++) {
      if (length(i, j) + length(j, i) < length(i, i) + length(j, j))
        [centers[i], centers[j]] = [centers[j], centers[i]];
    }
  }

  // Pull sparse groups in from their grid slots. Stop as soon as a tilted
  // print would touch another print or obscure a time label.
  for (const [i, center] of centers.entries()) {
    const dx = anchors[i].x - center.x;
    const dy = anchors[i].y - center.y;
    const steps = Math.floor(Math.hypot(dx, dy) / 12);
    for (let step = 0; step < steps; step++) {
      const x = center.x + dx / steps;
      const y = center.y + dy / steps;
      if (x < size * 0.62 || x > width - size * 0.62 || y < size * 0.65 || y > height - size * 0.65) break;
      if (coversLabel(x, y, size)) break;
      if (
        anchors.some(
          (a) => Math.abs(a.x - x) < size * 0.62 + pinWidth / 2 + 16 && Math.abs(a.y - y) < size * 0.68 + 44,
        )
      )
        break;
      if (
        centers.some((c, j) => j !== i && Math.abs(c.x - x) < size * 1.25 && Math.abs(c.y - y) < size * 1.37)
      )
        break;
      center.x = x;
      center.y = y;
    }
  }

  return { width: size, centers };
}

// The initial layout optimizes the whole board. On subsequent zooms, keep
// the pin-to-print vector for as many surviving photos as possible. Only
// evict a photo when it would obscure a pin or overlap another print.
export function retainPositions(
  anchors: Point[],
  previous: (Point | undefined)[],
  layout: { width: number; centers: Point[] },
) {
  const { width, centers } = layout;
  const fixed = new Set<number>();
  const overlap = (a: Point, b: Point) =>
    Math.abs(a.x - b.x) < width * 1.08 && Math.abs(a.y - b.y) < width * 1.2;
  for (const [i, offset] of previous.entries()) {
    if (!offset) continue;
    const point = { x: anchors[i].x + offset.x, y: anchors[i].y + offset.y };
    if (anchors.some((pin) =>
      Math.abs(point.x - pin.x) < width * 0.55 + 30 && Math.abs(point.y - pin.y) < width * 0.61 + 16
    )) continue;
    const conflicts = centers.flatMap((p, j) => j !== i && overlap(p, point) ? [j] : []);
    if (conflicts.length) {
      const j = conflicts[0];
      if (conflicts.length > 1 || fixed.has(j) || overlap(centers[i], point)) continue;
      centers[j] = centers[i];
    }
    centers[i] = point;
    fixed.add(i);
  }
  return centers;
}
