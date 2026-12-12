import { printMoves } from './printLayout';

export interface Print {
  cover: string;
  ids: string[];
  face: HTMLElement;
  image: HTMLImageElement;
  tilt: number;
  thread?: HTMLElement;
  offset?: { x: number; y: number };
}

export type PrintFrame = Print & { x: number; y: number; width: number };

function measure(prints: Print[]): PrintFrame[] {
  return prints.map((print) => {
    const { left, top, width, height } = print.face.getBoundingClientRect();
    return { ...print, x: left + width / 2, y: top + height / 2, width };
  });
}

// Leaflet has already moved the old anchors to the new zoom. Only animate
// the difference between those screen positions and the new paper layout.
export function movePrints(before: PrintFrame[], prints: Print[]) {
  const returning = new Set<Print>();
  const moves = before.length ? printMoves(before, measure(prints)) : [];
  const stagger = new Map<string, number>();
  for (const { from, to, kind } of moves) {
    const dx = from.x - to.x;
    const dy = from.y - to.y;
    const distance = Math.hypot(dx, dy);
    if (!from.width || !to.width || distance > Math.max(window.innerWidth, window.innerHeight)) continue;
    const margin = Math.max(from.width, to.width);
    if (
      Math.max(from.x, to.x) < -margin ||
      Math.min(from.x, to.x) > window.innerWidth + margin ||
      Math.max(from.y, to.y) < -margin ||
      Math.min(from.y, to.y) > window.innerHeight + margin
    )
      continue;
    if (kind === 'move' && distance < 1 && from.width === to.width && from.tilt === to.tilt) continue;

    const merge = kind === 'merge';
    const face = merge ? from.face : to.face;
    const order = stagger.get(from.cover) ?? 0;
    if (kind === 'split') stagger.set(from.cover, order + 1);
    const timing: KeyframeAnimationOptions = {
      duration: (merge ? 290 : 340) + Math.min(140, distance * 0.45),
      delay: kind === 'split' ? Math.min(order, 4) * 24 : 0,
      easing: 'cubic-bezier(.22,.76,.22,1)',
      fill: 'backwards',
    };
    // Reuse the outgoing paper behind its destination. Only the new
    // marker is interactive, even if a new gesture interrupts the tuck.
    if (merge) {
      face.inert = true;
      to.face.before(face);
    }
    const travel = face.animate(
      [
        { transform: `translate(${dx}px,${dy}px) scale(${from.width / to.width})` },
        { transform: merge ? 'scale(.88)' : 'none' },
      ],
      timing,
    );
    const turn = from.tilt - to.tilt;
    const rotation = face.firstElementChild!.animate(
      { rotate: merge ? ['0deg', -turn + 'deg'] : [turn + 'deg', '0deg'] },
      timing,
    );
    if (merge) {
      const tucked = { ...from, ids: [from.cover] };
      returning.add(tucked);
      travel.onfinish = () => {
        if (returning.delete(tucked)) face.remove();
      };
      continue;
    }
    const animations = [travel, rotation];
    if (to.thread && to.offset) {
      // Follow the straight path of the paper, even when it crosses
      // the anchor and the thread must shrink before turning around.
      const { x, y } = to.offset;
      const end = Math.atan2(y, x);
      const length = Math.max(1, Math.hypot(x, y));
      const transform = Array.from({ length: 13 }, (_, i) => {
        const t = 1 - i / 12;
        const a = x + dx * t,
          b = y + dy * t;
        const delta = Math.atan2(b, a) - end;
        const angle = end + Math.atan2(Math.sin(delta), Math.cos(delta));
        return `rotate(${angle}rad) scaleX(${Math.hypot(a, b) / length})`;
      });
      animations.push(to.thread.animate({ transform }, timing));
    }
    if (kind === 'split') {
      // The cover stays on top while its children slide out underneath.
      animations.push(face.parentElement!.animate({ zIndex: [-1, -1] }, timing));
    }
    if (!to.image.complete && (kind === 'split' || from.face.style.visibility === 'hidden')) {
      // A cold thumbnail should wait in the stack, never fly out blank.
      to.image.loading = 'eager';
      face.style.visibility = 'hidden';
      if (to.thread) to.thread.style.visibility = 'hidden';
      for (const animation of animations) animation.pause();
      const reveal = () => {
        if (!face.isConnected || travel.playState === 'idle') return;
        face.style.visibility = '';
        if (to.thread) to.thread.style.visibility = '';
        for (const animation of animations) animation.play();
      };
      void to.image.decode().then(reveal, reveal);
    }
  }

  // Measure before removing the layer. A reversed gesture can pick up
  // even a half-merged photo where it is currently visible.
  return () => {
    const frame = measure([...prints, ...returning]);
    returning.clear();
    for (const { face } of frame) {
      for (const animation of face.getAnimations({ subtree: true })) animation.cancel();
    }
    return frame;
  };
}
