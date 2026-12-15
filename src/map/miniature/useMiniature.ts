import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { addCalendarBasemap } from '../basemap';
import type { AtlasViewport } from '../smoothProjection';
import { entryZoom, streetZoom } from './tiles';
import type { createMiniature } from './model';

type Mode = 'flat' | 'loading' | 'model' | 'failed';

export function useMiniature(
  ref: RefObject<AtlasViewport | null>,
  zoom: number,
  streets: boolean,
  voyager: boolean,
  disabled: boolean,
) {
  const [mode, setMode] = useState<Mode>('flat');
  const model = useRef<ReturnType<typeof createMiniature> | null>(null);
  const active = mode === 'model';
  const enabled = active || mode === 'loading';
  const available = !disabled && zoom >= streetZoom;

  if ((disabled && mode !== 'flat') || (mode === 'failed' && !available)) setMode('flat');

  // A flight records projected coordinates at takeoff. Restore the flat
  // projection synchronously before framing a different part of the world.
  const leave = useCallback(() => {
    model.current?.dispose();
    model.current = null;
    setMode('flat');
  }, []);

  useEffect(() => {
    const map = ref.current;
    if (!map || !enabled) return;
    let cancelled = false;
    const checkZoom = (event: L.LeafletEvent) => {
      if (!('flyTo' in event) && map.getZoom() < streetZoom) setMode('flat');
    };
    map.on('zoom zoomend', checkZoom);
    const fail = () => {
      if (!cancelled) setMode('failed');
    };
    // Keep the regular map in place until the model covers the viewport.
    import('./model')
      .then(({ createMiniature }) => {
        if (cancelled) return;
        model.current = createMiniature(
          map,
          () => {
            if (!cancelled) setMode('model');
          },
          fail,
        );
      })
      .catch(fail);
    return () => {
      cancelled = true;
      map.off('zoom zoomend', checkZoom);
      model.current?.dispose();
      model.current = null;
    };
  }, [enabled, ref]);

  useEffect(() => {
    if (active) model.current?.show();
    else if (streets && ref.current) return addCalendarBasemap(ref.current, { voyager });
  }, [active, streets, voyager, ref]);

  useEffect(() => {
    if (mode !== 'failed') return;
    const timer = window.setTimeout(() => setMode('flat'), 5000);
    return () => window.clearTimeout(timer);
  }, [mode]);

  const toggle = () => {
    const map = ref.current;
    if (!map) return;
    if (active) model.current?.flatten(() => setMode('flat'));
    else if (enabled) setMode('flat');
    else {
      if (map.getZoom() < entryZoom) {
        map.flyTo(map.getCenter(), entryZoom, {
          animate: !matchMedia('(prefers-reduced-motion: reduce)').matches,
          duration: 0.55,
        });
      }
      setMode('loading');
    }
  };

  return { available, mode, active, toggle, leave };
}
