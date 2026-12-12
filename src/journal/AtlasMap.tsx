import { useCallback, useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  ChevronLeft,
  ChevronRight,
  Image,
  Layers,
  Maximize,
  Minus,
  Moon,
  Pause,
  Play,
  Plus,
  Route,
  Sun,
  X,
} from 'lucide-react';
import { addCalendarBasemap } from '../map/basemap';
import { useCalendarTheme } from '../useCalendarTheme';
import { countries } from './world';
import { stopPreview } from './stopPreview';
import { addAtlasLabels, addPrint, addRoutes, groupStops, printWidth } from './atlasLayers';
import { dayLabel, type Stop } from './model';
import type { LocationData } from '../types';
import './atlas.css';

interface Props {
  points: Stop[];
  tripId: string | null;
  focus: { key: string; place: Pick<LocationData, 'lat' | 'lng'> } | null;
  onSelect: (stop: Stop) => void;
  onPhoto: (stop: Stop, origin: HTMLElement, stack?: Stop[]) => void;
  dialogOpen: boolean;
  onWorld: () => void;
  onPick?: (place: Pick<LocationData, 'lat' | 'lng'>) => void;
  picked?: Pick<LocationData, 'lat' | 'lng'> | null;
}

const motion = () => !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function fit(map: L.Map, points: Stop[], detail: boolean, animate: boolean) {
  const { x, y } = map.getSize();
  const pad = x * (x < 650 ? 0.14 : 0.164);
  const bounds = L.latLngBounds(points.map((stop) => stop.place));
  if (!bounds.isValid()) {
    map.setView([20, 8], Math.max(0, Math.log2(x / 256)), { animate: false });
    return;
  }
  // In the split phone layout, leave a clear row below both pins and captions.
  const compact = y < 470;
  const vertical = Math.min(y * 0.32, printWidth(map) * 1.12 + (compact ? 29 : 38));
  const bottom = compact ? (bounds.getSouth() < 0 ? vertical : 22) + 70 : vertical + Math.min(y * 0.1, 80);
  map.flyToBounds(bounds, {
    paddingTopLeft: [pad, vertical],
    paddingBottomRight: [pad, bottom],
    maxZoom: detail ? 15 : 3.25,
    animate: animate && motion(),
    duration: 1.1,
  });
}

export default function AtlasMap({
  points,
  tripId,
  focus,
  onSelect,
  onPhoto,
  onWorld,
  onPick,
  picked,
  dialogOpen,
}: Props) {
  const { theme, toggleTheme } = useCalendarTheme();
  const host = useRef<HTMLDivElement>(null);
  const ref = useRef<L.Map | null>(null);
  const callbacks = useRef({ onSelect, onWorld, onPhoto, onPick });
  const [zoom, setZoom] = useState(2);
  const [streets, setStreets] = useState(false);
  const [photos, setPhotos] = useState(true);
  const [routes, setRoutes] = useState(true);
  const [layers, setLayers] = useState(false);
  const [size, setSize] = useState<L.Point | null>(null);
  const [tour, setTour] = useState<{
    key: string;
    tripId: Props['tripId'];
    focus: Props['focus'];
    playing: boolean;
  } | null>(null);
  const tourIndex = tour ? points.findIndex((s) => s.key === tour.key) : -1;
  const active = points[tourIndex];
  const playing = tour?.playing;
  const picking = !!onPick;
  const overview = zoom < 5 && !streets && !picking;
  const fitted = useRef<{ tripId: string | null; hasStops: boolean; size: L.Point } | null>(null);
  const layerMenu = useRef<HTMLDivElement>(null);
  const fitting = useRef(false);
  const lastFeatured = useRef<string | undefined>(undefined);

  // Let an explicit trip or stop selection take precedence over a running journey.
  if (tour && (!active || picking || points.length < 2 || tour.tripId !== tripId || tour.focus !== focus)) {
    setTour(null);
  } else if (tour?.playing && dialogOpen) {
    setTour({ ...tour, playing: false });
  }

  const frameStops = useCallback(
    (map: L.Map, animate: boolean) => {
      fitting.current = true;
      map.once('moveend', () => {
        fitting.current = false;
      });
      fit(map, points, !!tripId, animate);
    },
    [points, tripId],
  );

  useEffect(() => {
    callbacks.current = { onSelect, onWorld, onPhoto, onPick };
  }, [onSelect, onWorld, onPhoto, onPick]);

  useEffect(() => {
    if (!host.current) return;
    const map = L.map(host.current, {
      zoomControl: false,
      minZoom: 0,
      maxZoom: 18,
      zoomSnap: 0.1,
      zoomDelta: 1,
      zoomAnimation: motion(),
      fadeAnimation: motion(),
    }).setView([20, 8], 2);
    ref.current = map;
    map.attributionControl.setPrefix(false);
    const land = map.createPane('atlasOffline');
    land.style.zIndex = '190';
    land.style.pointerEvents = 'none';
    map.createPane('atlasLabels').style.zIndex = '380';
    map.createPane('atlasRoutes').style.zIndex = '420';
    L.geoJSON(countries, {
      pane: 'atlasOffline',
      interactive: false,
      style: (feature) => ({
        className:
          feature?.properties?.name === 'Antarctica' ? 'atlas-coastline atlas-antarctica' : 'atlas-coastline',
        weight: 0.85,
        fillOpacity: 1,
      }),
      attribution: 'Natural Earth',
    }).addTo(map);
    map.on('zoomend', () => setZoom(map.getZoom()));
    const endReveal = () => map.getContainer().classList.remove('revealing');
    map.on('dragstart zoomstart', endReveal);
    map.on('dragstart', () => {
      map.stop();
      setTour((t) => (t?.playing ? { ...t, playing: false } : t));
    });
    map.on('click', (e: L.LeafletMouseEvent) => {
      setLayers(false);
      callbacks.current.onPick?.({ lat: e.latlng.lat, lng: e.latlng.wrap().lng });
    });
    const observer = new ResizeObserver(() => {
      map.invalidateSize();
      const next = map.getSize();
      setSize((previous) => (previous?.equals(next) ? previous : next));
    });
    observer.observe(host.current);
    return () => {
      observer.disconnect();
      map.remove();
      ref.current = null;
      fitted.current = null;
    };
  }, []);

  useEffect(() => {
    if (!overview && ref.current) return addCalendarBasemap(ref.current);
  }, [overview]);

  // Leave a manually panned map alone during the journal's background refreshes.
  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const hasStops = points.length > 0;
    const previous = fitted.current;
    map.invalidateSize();
    const currentSize = map.getSize();
    if (
      previous &&
      previous.tripId === tripId &&
      previous.hasStops === hasStops &&
      previous.size.equals(currentSize)
    )
      return;
    const animate = !!previous?.hasStops && hasStops;
    fitted.current = { tripId, hasStops, size: currentSize };
    if (!focus && !active) frameStops(map, animate);
  }, [points, tripId, focus, size, active, frameStops]);

  const populated = points.length > 0;
  useEffect(() => {
    const host = ref.current?.getContainer();
    if (!populated || !host || !motion()) return;
    host.classList.add('revealing');
    const end = window.setTimeout(() => host.classList.remove('revealing'), 1250);
    return () => {
      window.clearTimeout(end);
      host.classList.remove('revealing');
    };
  }, [populated]);

  useEffect(() => {
    const map = ref.current;
    if (!map || !focus) return;
    map.invalidateSize();
    map.flyTo(focus.place, Math.max(13, map.getZoom()), { animate: motion(), duration: 1.1 });
  }, [focus]);

  useEffect(() => {
    const map = ref.current;
    if (!map || !picked) return;
    if (!map.getBounds().contains(picked)) map.flyTo(picked, 13, { animate: motion(), duration: 0.65 });
  }, [picked]);

  useEffect(() => {
    const map = ref.current;
    if (!map || !tripId || picking) return;
    const leave = () => {
      if (zoom > 3 && map.getZoom() <= 3 && !active && !fitting.current) callbacks.current.onWorld();
    };
    map.on('zoomend', leave);
    return () => {
      map.off('zoomend', leave);
    };
  }, [tripId, picking, zoom, active]);

  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const layer = L.layerGroup().addTo(map);
    const footprints: L.Bounds[] = [];
    if (routes) addRoutes(layer, map, points, overview, active?.key);
    const preview = picking
      ? null
      : stopPreview(map, (stop) => {
          setTour(null);
          callbacks.current.onSelect(stop);
        });
    const displayPhotos = photos && !picking;
    const width = printWidth(map);
    const groups = groupStops(map, points, zoom, displayPhotos, active?.key || focus?.key);
    for (const [index, group] of groups.entries()) {
      const { stop, members } = group;
      const count = members.reduce((n, s) => n + s.photos.length, 0);
      if (displayPhotos && stop.photos.length) {
        const below = overview && stop.place.lat < 0;
        const anchor = map.project(stop.place, zoom);
        const featured = active?.key === stop.key;
        const scaled = width * (featured ? 1.4 : 1);
        const edge = anchor.add([0, (below ? 1 : -1) * (scaled * 1.2 + 20)]);
        const right = featured && stop.event.description ? 1.6 : 0.57;
        footprints.push(L.bounds(anchor.subtract([scaled * 0.57, 0]), edge.add([scaled * right, 0])));
        addPrint(
          layer,
          stop,
          { index, count, width, below, featured, lift: featured && lastFeatured.current !== stop.key },
          (el) => {
            callbacks.current.onPhoto(stop, el, count > 1 ? members : undefined);
          },
        );
      }
      const dot = !tripId || overview;
      const marker = document.createElement('span');
      marker.className = dot ? 'atlas-dot' : 'atlas-stop-marker';
      if ((active ?? focus)?.key === stop.key) marker.classList.add('current');
      if (!dot) {
        const time = document.createElement('b');
        time.textContent = stop.time;
        const place = document.createElement('span');
        place.textContent = stop.place.name;
        marker.append(time, place);
      }
      const pin = L.marker(stop.place, {
        icon: L.divIcon({
          className: dot ? 'atlas-dot-target' : 'time-pin',
          html: marker,
          iconSize: dot ? [32, 32] : [140, 32],
          iconAnchor: dot ? [16, 16] : [70, 16],
        }),
        keyboard: true,
        riseOnHover: true,
      }).addTo(layer);
      if (preview) preview.bind(pin, stop, overview);
      else pin.on('click', () => callbacks.current.onPick?.(stop.place));
    }
    lastFeatured.current = active?.key;
    if (overview && size && size.x >= 650) addAtlasLabels(layer, map, footprints);
    if (picked)
      L.circleMarker(picked, {
        pane: 'atlasRoutes',
        radius: 8,
        color: '#ad3620',
        fillColor: '#df5836',
        fillOpacity: 1,
      }).addTo(layer);
    return () => {
      preview?.remove();
      map.removeLayer(layer);
    };
  }, [points, zoom, size, tripId, focus, picked, overview, picking, routes, photos, active]);

  const recenter = useCallback(() => {
    setTour(null);
    if (ref.current) frameStops(ref.current, true);
  }, [frameStops]);
  const step = useCallback(
    (delta: number) => {
      const next = (tourIndex + delta + points.length) % points.length;
      if (tour) setTour({ ...tour, key: points[next].key });
    },
    [tour, tourIndex, points],
  );
  useEffect(() => {
    if (!active || !ref.current) return;
    const map = ref.current;
    const target =
      tripId && map.getZoom() >= 5 ? 13 : Math.min(4, Math.max(2.8, Math.log2(map.getSize().x / 96)));
    const below = target < 5 && !streets && active.place.lat < 0;
    const width = photos && active.photos.length ? printWidth(map) : 0;
    const center = map
      .project(active.place, target)
      .add([active.event.description ? width * 0.6 : 0, width * (below ? 0.8 : -0.8) + 28]);
    map.flyTo(map.unproject(center, target), target, { animate: motion(), duration: 1.1 });
  }, [active, tripId, photos, streets, size]);
  useEffect(() => {
    if (!tour?.playing || !active) return;
    const timer = window.setTimeout(() => {
      const next = points[tourIndex + 1];
      setTour(next ? { ...tour, key: next.key } : { ...tour, playing: false });
    }, 3700);
    return () => window.clearTimeout(timer);
  }, [active, points, tour, tourIndex]);
  useEffect(() => {
    const closeMenus = (e: KeyboardEvent) => {
      if (document.querySelector('dialog[open]')) return;
      if (
        active &&
        (e.key === 'ArrowLeft' || e.key === 'ArrowRight') &&
        !(e.target instanceof HTMLInputElement)
      ) {
        e.preventDefault();
        step(e.key === 'ArrowLeft' ? -1 : 1);
      }
      if (e.key === 'Escape') {
        setLayers(false);
        if (active) recenter();
      }
    };
    const outside = (e: PointerEvent) => {
      if (!layerMenu.current?.contains(e.target as Node)) setLayers(false);
    };
    document.addEventListener('keydown', closeMenus);
    document.addEventListener('pointerdown', outside);
    return () => {
      document.removeEventListener('keydown', closeMenus);
      document.removeEventListener('pointerdown', outside);
    };
  }, [active, recenter, step]);

  return (
    <div className={'atlas-canvas' + (picking ? ' picking' : '') + (overview ? ' atlas-overview' : '')}>
      <div ref={host} className="atlas-map calendar-basemap" aria-label="Interactive travel map" />
      <div className="layer-menu" ref={layerMenu}>
        {layers && (
          <div className="map-options">
            <button aria-pressed={photos} onClick={() => setPhotos(!photos)}>
              <Image />
              Pinned photos
            </button>
            <button aria-pressed={routes} onClick={() => setRoutes(!routes)}>
              <Route />
              Routes
            </button>
            {zoom < 5 && !picking && (
              <button aria-pressed={streets} onClick={() => setStreets(!streets)}>
                <Layers />
                Street map
              </button>
            )}
            {!overview && (
              <button onClick={toggleTheme}>
                {theme === 'bright' ? <Moon /> : <Sun />}{' '}
                {theme === 'bright' ? 'Use dark map' : 'Use light map'}
              </button>
            )}
          </div>
        )}
        <button
          className="map-control layers-toggle"
          aria-label="Layers"
          aria-expanded={layers}
          onClick={() => setLayers(!layers)}
        >
          <Layers />
          <span>Layers</span>
        </button>
      </div>
      <div className="atlas-map-tools">
        <button
          className="map-control"
          aria-label="Fit all visible stops"
          title="Fit all visible stops"
          onClick={recenter}
        >
          <Maximize />
        </button>
        <div className="map-control zoom-pair">
          <button aria-label="Zoom in" onClick={() => ref.current?.zoomIn()}>
            <Plus />
          </button>
          <button aria-label="Zoom out" onClick={() => ref.current?.zoomOut()}>
            <Minus />
          </button>
        </div>
      </div>
      {picking ? (
        <span className="map-pick-hint">Tap the map to place your stop</span>
      ) : (
        points.length > 1 && (
          <div className={'journey ' + (active ? 'tour-open' : '')}>
            {active && (
              <button aria-label="Previous stop" onClick={() => step(-1)}>
                <ChevronLeft />
              </button>
            )}
            <button
              className="tour-play"
              aria-label={playing && active ? 'Pause journey' : 'Play journey'}
              onClick={() => {
                const first = !active || (!playing && tourIndex === points.length - 1);
                setTour({ key: first ? points[0].key : active.key, tripId, focus, playing: !playing });
              }}
            >
              {active && playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
              {!active && <span>Play journey</span>}
            </button>
            {active && (
              <>
                <button aria-label="Next stop" onClick={() => step(1)}>
                  <ChevronRight />
                </button>
                <button
                  className="tour-info"
                  aria-live="polite"
                  onClick={() => {
                    setTour(null);
                    onSelect(active);
                  }}
                >
                  <strong>{active.place.name}</strong>
                  <span>
                    {dayLabel(active.trip, active.event.dayIndex)} · {active.time}
                  </span>
                </button>
                <button aria-label="End journey" onClick={recenter}>
                  <X />
                </button>
              </>
            )}
          </div>
        )
      )}
    </div>
  );
}
