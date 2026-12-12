import L from 'leaflet';
import { pixelZoom, ZoomMotion } from './zoomMotion';

// Use the same continuous camera lifecycle as Leaflet 1.9's TouchZoom.
// Public setView/flyTo would start a new zoom for every animation frame.
type GestureMap = L.Map & {
  _animatingZoom?: boolean;
  _stop(): void;
  _moveStart(zoom: boolean, noMoveStart: boolean): void;
  _move(center: L.LatLng, zoom: number, data?: { pinch: boolean }): void;
  _moveEnd(zoom: boolean): void;
};

export function enableWheelZoom(map: L.Map, onGesture?: (event: MouseEvent) => void) {
  const camera = map as GestureMap;
  const container = map.getContainer();
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  let motion: ZoomMotion | undefined;
  let pointer: L.Point;
  let anchor: L.LatLng;
  let lastTime = 0;
  let frame = 0;
  let scale = 0;

  const reset = () => {
    cancelAnimationFrame(frame);
    frame = 0;
    motion = undefined;
  };
  const finish = () => {
    if (!motion) return;
    reset();
    camera._moveEnd(true);
  };
  // Stop on press, but wait for the click before zoomend rebuilds the
  // markers. A drag or a new flight takes ownership via movestart instead.
  const press = () => {
    if (!motion) return;
    cancelAnimationFrame(frame);
    frame = 0;
    motion = new ZoomMotion();
  };
  const tick = (now: number) => {
    frame = 0;
    if (!motion?.remaining) return finish();
    const current = map.getZoom();
    const target = current + motion.advance(reduced.matches ? Infinity : Math.max(1, now - lastTime));
    lastTime = now;
    const zoom = Math.max(map.getMinZoom(), Math.min(map.getMaxZoom(), target));
    const done = !motion.remaining || zoom !== target;
    const offset = pointer.subtract(map.getSize().divideBy(2));
    const center = map.unproject(map.project(anchor, zoom).subtract(offset), zoom);
    // Refresh the street tiles as we cross levels, then once more on landing.
    const refresh = done || Math.round(zoom) !== Math.round(current);
    camera._move(center, zoom, refresh ? undefined : { pinch: true });
    if (done) finish();
    else frame = requestAnimationFrame(tick);
  };
  const release = () => {
    if (motion && !frame) frame = requestAnimationFrame(tick);
  };
  const input = (event: MouseEvent, delta: number, continuous: boolean) => {
    if (!delta || !Number.isFinite(delta)) return;
    event.preventDefault();
    if (camera._animatingZoom) return;
    if (delta > 0 ? map.getZoom() >= map.getMaxZoom() : map.getZoom() <= map.getMinZoom()) return;

    if (!motion) {
      camera._stop();
      camera._moveStart(true, false);
      onGesture?.(event);
      motion = new ZoomMotion();
      lastTime = performance.now();
    }
    const next = map.mouseEventToContainerPoint(event);
    if (!motion.remaining || !next.equals(pointer)) anchor = map.containerPointToLatLng(next);
    pointer = next;
    motion.push(delta, continuous);
    if (!frame) frame = requestAnimationFrame(tick);
  };
  const wheel = (event: WheelEvent) => {
    if (scale && event.ctrlKey) return event.preventDefault();
    const pixels = event.deltaMode === WheelEvent.DOM_DELTA_PIXEL;
    const delta = pixels ? pixelZoom(event.deltaY, event.ctrlKey) : L.DomEvent.getWheelDelta(event) / 155;
    input(event, delta, pixels);
  };
  // Desktop Safari reports pinch scale relative to the start of the gesture.
  // Leave touchscreen pinch handling to Leaflet.
  const gesture = (event: Event) => {
    const e = event as MouseEvent & { scale: number };
    if (e.type === 'gesturestart' && window.matchMedia('(any-hover: hover)').matches) scale = 1;
    if (!scale) return;
    e.preventDefault();
    if (e.type === 'gesturechange' && e.scale > 0) {
      input(e, pixelZoom(-100 * Math.log(e.scale / scale), true), true);
      scale = e.scale;
    }
    if (e.type === 'gestureend') scale = 0;
  };

  const listeners = new AbortController();
  const { signal } = listeners;
  container.addEventListener('wheel', wheel, { signal, passive: false });
  container.addEventListener('pointerdown', press, { signal });
  for (const type of ['gesturestart', 'gesturechange', 'gestureend']) {
    container.addEventListener(type, gesture, { signal, passive: false });
  }
  window.addEventListener('pointerup', release, { signal });
  window.addEventListener('pointercancel', release, { signal });
  window.addEventListener('blur', () => {
    scale = 0;
    finish();
  }, { signal });
  const cleanup = () => {
    reset();
    listeners.abort();
    map.off('movestart zoomstart', reset);
    map.off('unload', cleanup);
  };
  map.on('movestart zoomstart', reset);
  map.once('unload', cleanup);
  return cleanup;
}
