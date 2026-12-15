import { useCallback, useEffect, useEffectEvent, useRef, useState } from 'react';
import L from 'leaflet';
import { AtlasViewport } from '../map/smoothProjection';
import 'leaflet/dist/leaflet.css';
import {
  ArrowLeft,
  Box,
  ChevronLeft,
  ChevronRight,
  Image,
  Layers,
  LoaderCircle,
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
import { useMiniature } from '../map/miniature/useMiniature';
import { streetZoom } from '../map/miniature/tiles';
import { maxNativeZoom } from '../map/basemap';
import { enableWheelZoom } from '../map/trackpadZoom';
import { useCalendarTheme } from '../useCalendarTheme';
import {
  albumLimit,
  FlightRenderer,
  frameStops,
  installGeography,
  motion,
  printWidth,
  routeNear,
  routeView,
  type Camera,
  type Expansion,
} from './atlasCamera';
import { nearestStops, routeScale, worldIndex, zoomDestination } from './atlasProjection';
import { createAtlasScene } from './atlasScene';
import type { PrintFrame } from './printMotion';
import { addRoutes, groupStops } from './atlasLayers';
import { dayLabel, type Photo, type Stop } from './model';
import type { LocationData } from '../types';
import './atlas.css';

interface Props {
  points: Stop[];
  tripId: string | null;
  onTripChange: (id: string | null) => void;
  focus: { key: string; place: Pick<LocationData, 'lat' | 'lng'> } | null;
  onSelect: (stop: Stop) => void;
  onPhoto: (stop: Stop, photo: Photo, origin: HTMLElement) => void;
  dialogOpen: boolean;
  hoveredEventId: string | null;
  onPick?: (place: Pick<LocationData, 'lat' | 'lng'>) => void;
  picked?: Pick<LocationData, 'lat' | 'lng'> | null;
}

type Detail = Expansion & Pick<Props, 'tripId' | 'focus'> & { focusPhoto?: string; unfold: boolean };

// Start a bounded set of thumbnails before street tiles fill the request
// queue. The papers can then separate as the camera arrives.
function preloadCovers(covers: Photo[]) {
  for (const photo of covers.slice(0, 12)) {
    const image = new window.Image();
    image.fetchPriority = 'high';
    image.src = photo.thumb;
  }
}

export default function AtlasMap({
  points,
  tripId,
  onTripChange,
  focus,
  onSelect,
  onPhoto,
  onPick,
  picked,
  dialogOpen,
  hoveredEventId,
}: Props) {
  const { theme, toggleTheme } = useCalendarTheme();
  const host = useRef<HTMLDivElement>(null);
  const ref = useRef<AtlasViewport | null>(null);
  const callbacks = useRef({ onSelect, onPhoto, onPick });
  const [expansion, setExpansion] = useState<Detail | null>(null);
  const pending = useRef<Detail | null>(null);
  const arriving = useRef<{ stop: Stop; camera?: Camera } | null>(null);
  const flight = useRef<Camera | null>(null);
  const scripted = useRef(false);
  const scene = useRef<ReturnType<typeof createAtlasScene> | null>(null);
  const previousPrints = useRef<PrintFrame[]>([]);
  const [meridian, setMeridian] = useState(0);
  const [{ zoom, route }, setScale] = useState({ zoom: 2, route: false });
  const [voyager, setVoyager] = useState(() => localStorage.getItem('calendar-basemap') === 'voyager');
  const [streets, setStreets] = useState(false);
  const [photos, setPhotos] = useState(true);
  const [routes, setRoutes] = useState(true);
  const [layers, setLayers] = useState(false);
  const [size, setSize] = useState<L.Point | null>(null);
  const [tour, setTour] = useState<{
    key: string;
    route: boolean;
    tripId: Props['tripId'];
    focus: Props['focus'];
    playing: boolean;
  } | null>(null);
  const tourIndex = tour ? points.findIndex((s) => s.key === tour.key) : -1;
  const active = points[tourIndex];
  const playing = tour?.playing;
  const picking = !!onPick;
  const overview = !route && !picking;
  const showStreets = !overview || streets;
  const miniature = useMiniature(ref, zoom, !!size && showStreets, voyager, picking || !!active);
  const { leave: leaveModel } = miniature;
  const fitted = useRef<{
    scope: string;
    hasStops: boolean;
    size: L.Point;
    frame: Camera;
  } | null>(null);
  const layerMenu = useRef<HTMLDivElement>(null);
  const lastFeatured = useRef<string | undefined>(undefined);

  // Let an explicit trip or stop selection take precedence over a running journey.
  if (tour && (!active || picking || points.length < 2 || tour.tripId !== tripId || tour.focus !== focus)) {
    setTour(null);
  } else if (tour?.playing && dialogOpen) {
    setTour({ ...tour, playing: false });
  }

  if (
    expansion &&
    (picking ||
      expansion.tripId !== tripId ||
      expansion.focus !== focus ||
      !points.some((stop) => expansion.keys.has(stop.key)))
  ) {
    setExpansion(null);
  }

  // Keep the requested frame through arrival (including an instant fit
  // with reduced motion). A manual move releases it for free placement.
  const fly = useCallback(
    (target: Camera, duration = 1.1, animate = true) => {
      const map = ref.current;
      if (!map) return;
      if (
        map.getZoom() >= streetZoom &&
        (target.zoom < streetZoom || !map.getBounds().pad(0.5).contains(target.center))
      )
        leaveModel();
      flight.current = target;
      scripted.current = true;
      try {
        map.flyTo(target.center, target.zoom, { animate: animate && motion(), duration });
      } finally {
        scripted.current = false;
      }
    },
    [leaveModel],
  );

  const zoomBy = (delta: number) => {
    const map = ref.current;
    if (!map) return;
    if (!miniature.active) map.zoomIn(delta);
    else fly({ center: map.getCenter(), zoom: Math.min(map.getMaxZoom(), map.getZoom() + delta) }, 0.32);
  };

  const closeExpansion = useCallback(() => {
    if (!expansion) return;
    pending.current = null;
    setExpansion(null);
    fly(expansion.origin);
  }, [expansion, fly]);

  const settleZoom = useEffectEvent((map: L.Map, from: number, anchor?: L.LatLng, key?: string) => {
    const frame = fitted.current?.frame;
    if (!frame || picking || dialogOpen || !points.length) return;
    const zoom = map.getZoom();
    const destination = zoomDestination(from, zoom, frame.zoom, !!tripId, !!key);
    if (destination === 'global') {
      setTour(null);
      if (tripId) onTripChange(null);
      else fly(frame, 0.65);
    } else if (destination === 'trip') {
      const pin = key ? points.find((s) => s.key === key) : undefined;
      const stop = pin ?? routeNear(map, points, anchor ?? map.getCenter());
      if (!stop) return;
      const center = pin ? L.latLng(pin.place) : (anchor ?? map.getCenter());
      arriving.current = { stop, camera: { center, zoom } };
      onTripChange(stop.trip.id);
    }
  });

  useEffect(() => {
    callbacks.current = { onSelect, onPhoto, onPick };
  }, [onSelect, onPhoto, onPick]);

  useEffect(() => {
    if (!host.current) return;
    const map = new AtlasViewport(host.current, {
      zoomControl: false,
      renderer: new FlightRenderer({ pane: 'atlasRoutes', padding: 0.25 }),
      minZoom: 0,
      maxZoom: 24,
      worldCopyJump: true,
      zoomSnap: 0,
      scrollWheelZoom: false,
      zoomDelta: 1,
      zoomAnimation: motion(),
      fadeAnimation: motion(),
    }).setView([20, 8], 2);
    ref.current = map;
    map.attributionControl.setPrefix(false);
    installGeography(map);
    const takeControl = () => {
      pending.current = null;
      setTour((t) => (t?.playing ? { ...t, playing: false } : t));
    };
    let gesture: { from: number; anchor?: L.LatLng; key?: string } | null = null;
    map.on('zoomstart', () => {
      gesture = scripted.current ? null : { from: map.getZoom() };
    });
    enableWheelZoom(map, (event) => {
      takeControl();
      if (!gesture) return;
      gesture.anchor = map.mouseEventToLatLng(event);
      if (event.target instanceof Element) {
        gesture.key = event.target.closest<HTMLElement>('[data-stop-key]')?.dataset.stopKey;
      }
    });
    // Leaflet moves the pins on every frame. Regroup at intervals on long
    // flights and continuous trackpad gestures, then settle at the exact scale.
    let scale = { zoom: map.getZoom(), route: false };
    let lastUpdate = 0;
    const updateScale = (settled: boolean) => {
      const zoom = map.getZoom();
      const route = routeScale(zoom, scale.route);
      const now = performance.now();
      if (route === scale.route) {
        if (zoom === scale.zoom) return;
        if (!settled && (Math.abs(zoom - scale.zoom) < 0.55 || now - lastUpdate < 140)) return;
      }
      lastUpdate = now;
      scale = { zoom, route };
      setScale(scale);
      setExpansion((previous) =>
        previous && (!route || zoom < previous.target.zoom - 0.65) ? null : previous,
      );
    };
    map.on('zoom', () => updateScale(false));
    map.on('zoomend', () => {
      updateScale(true);
      const arrival = pending.current;
      pending.current = null;
      if (arrival && scale.route && Math.abs(arrival.target.zoom - scale.zoom) < 0.01) {
        setExpansion(arrival);
      }
      const input = gesture;
      gesture = null;
      if (input) settleZoom(map, input.from, input.anchor, input.key);
    });
    const container = map.getContainer();
    map.on('movestart', () => {
      if (!scripted.current) flight.current = null;
      container.classList.remove('revealing');
      container.classList.add('atlas-moving');
      container.querySelector('.over-print')?.classList.remove('over-print');
    });
    map.on('moveend', () => container.classList.remove('atlas-moving'));
    map.on('dragstart', () => {
      takeControl();
      map.stop();
      updateScale(true);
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
      pending.current = null;
      flight.current = null;
      fitted.current = null;
    };
  }, []);

  // Leave a manually panned map alone during the journal's background refreshes.
  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const hasStops = points.length > 0;
    const previous = fitted.current;
    const scope = tripId ?? JSON.stringify([...new Set(points.map((s) => s.trip.id))]);
    map.invalidateSize();
    const currentSize = map.getSize();
    if (
      previous &&
      previous.scope === scope &&
      previous.hasStops === hasStops &&
      previous.size.equals(currentSize)
    )
      return;
    const animate = !!previous?.hasStops && hasStops;
    if (previous && previous.scope !== scope) leaveModel();
    const extent = frameStops(map, points, !!tripId);
    let frame = extent;
    // A transcontinental itinerary cannot fit on screen at street scale.
    // Open its first local stretch and keep "Fit all" for the complete extent.
    if (tripId && hasStops && !routeScale(frame.zoom, false)) {
      const start = points[0];
      const local = points.filter(
        (s) => s.event.dayIndex === start.event.dayIndex && map.distance(start.place, s.place) < 100_000,
      );
      frame = frameStops(map, local, true);
    }
    fitted.current = { scope, hasStops, size: currentSize, frame };
    pending.current = null;
    const arrival = arriving.current;
    arriving.current = null;
    if (focus || active || expansion) return;
    if (tripId && animate && photos && motion()) {
      const groups = groupStops(map, points, frame.zoom, true, !routeScale(frame.zoom, false));
      preloadCovers(groups.flatMap(({ stop }) => stop.photos.slice(0, 1)));
    }
    if (arrival && arrival.stop.trip.id === tripId) {
      // Frame a local trip in the resized map. For a trip spanning the
      // world, stay on the part of the journey the user just approached.
      if (arrival.camera && arrival.camera.zoom >= extent.zoom && routeScale(arrival.camera.zoom, false)) {
        if (!map.getBounds().pad(-0.15).contains(arrival.camera.center)) fly(arrival.camera, 0.35);
      } else if (!routeScale(extent.zoom, false)) {
        const local = routeView(map, [arrival.stop], points, points, routes);
        fly(local.target);
      } else {
        fly(frame, arrival.camera ? 0.65 : 1.1);
      }
    } else {
      fly(frame, tripId ? 1.1 : 0.75, animate);
    }
  }, [points, tripId, focus, size, active, expansion, fly, routes, photos, leaveModel]);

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
    pending.current = null;
    map.invalidateSize();
    fly({ center: L.latLng(focus.place), zoom: Math.max(streetZoom, map.getZoom()) });
  }, [focus, fly]);

  useEffect(() => {
    const map = ref.current;
    if (!map || !picked) return;
    if (!map.getBounds().contains(picked)) fly({ center: L.latLng(picked), zoom: 13 }, 0.65);
  }, [picked, fly]);

  // Only rebuild markers during a pan when a stop crosses the world seam.
  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const wrap = () => {
      const lng = map.getCenter().lng;
      setMeridian((old) =>
        points.some(({ place }) => worldIndex(place.lng, old) !== worldIndex(place.lng, lng)) ? lng : old,
      );
    };
    wrap();
    map.on('drag moveend', wrap);
    return () => {
      map.off('drag moveend', wrap);
    };
  }, [points]);

  const album = expansion?.unfold ? expansion : null;
  const activeKey = active?.key;
  // Road geometry has its own lifetime. Splitting a photo stack never
  // detaches a street path, its tooltip, or a pending route request.
  useEffect(() => {
    const map = ref.current;
    if (!map || !routes || !route) return;
    const layer = L.layerGroup().addTo(map);
    addRoutes(layer, map, points, meridian, activeKey, album?.keys);
    return () => {
      map.removeLayer(layer);
    };
  }, [points, routes, route, meridian, activeKey, album]);

  useEffect(() => {
    const map = ref.current;
    if (!map || !picked) return;
    const pin = L.circleMarker(picked, {
      pane: 'atlasRoutes',
      radius: 8,
      color: '#ad3620',
      weight: 2,
      fillColor: '#df5836',
      fillOpacity: 1,
    }).addTo(map);
    return () => {
      pin.remove();
    };
  }, [picked]);

  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const visible = nearestStops(points, meridian);
    const original = (s: Stop) => points.find((p) => p.key === s.key) ?? s;
    const current = createAtlasScene(
      map,
      {
        visible,
        overview,
        photos: photos && !picking,
        picking,
        album,
        allTrips: !tripId,
        centerKey: activeKey ?? focus?.key,
        featuredKey: activeKey,
        lift: lastFeatured.current !== activeKey,
        select(stop) {
          if (picking) callbacks.current.onPick?.(original(stop).place);
          else {
            setTour(null);
            callbacks.current.onSelect(original(stop));
          }
        },
        view: (stop, photo, el) => callbacks.current.onPhoto(original(stop), photo, el),
        open({ stop, members }, el) {
          setTour(null);
          if (!tripId) {
            arriving.current = { stop: original(stop) };
            onTripChange(stop.trip.id);
            return;
          }
          const route = routeView(map, members, visible, points, routes);
          const next = groupStops(map, members, route.target.zoom, true, false);
          const count = members.reduce((total, s) => total + s.photos.length, 0);
          const unfold = count <= albumLimit || next.length === 1;
          const view = {
            ...route,
            unfold,
            tripId,
            focus,
            focusPhoto: el.matches(':focus-visible') ? stop.photos[0].id : undefined,
          };
          // Let the grouped thumbnails load while the camera approaches.
          const covers = unfold
            ? members.flatMap((s) => s.photos)
            : next.flatMap((g) => g.stop.photos.slice(0, 1));
          preloadCovers(covers);
          pending.current = view;
          fly(view.target);
          if (view.target.zoom === view.origin.zoom) {
            pending.current = null;
            setExpansion(view);
          }
        },
      },
      previousPrints.current,
    );
    current.update(flight.current);
    previousPrints.current = [];
    lastFeatured.current = activeKey;
    scene.current = current;
    return () => {
      previousPrints.current = current.remove();
      scene.current = null;
    };
  }, [
    points,
    meridian,
    size,
    tripId,
    focus,
    overview,
    fly,
    onTripChange,
    picking,
    routes,
    photos,
    activeKey,
    album,
  ]);

  useEffect(() => {
    scene.current?.update(flight.current);
  }, [zoom]);

  useEffect(() => {
    if (expansion?.focusPhoto) scene.current?.focus(expansion.focusPhoto);
  }, [expansion]);

  useEffect(() => {
    scene.current?.highlight(hoveredEventId);
  }, [hoveredEventId, points, zoom, overview, photos, album]);

  const recenter = useCallback(() => {
    leaveModel();
    setTour(null);
    pending.current = null;
    setExpansion(null);
    const map = ref.current;
    if (map) fly(frameStops(map, points, !!tripId));
  }, [points, tripId, fly, leaveModel]);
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
    // A long flight can temporarily zoom out. Keep the scale selected at
    // playback start so crossing the boundary cannot restart the flight.
    const local = tripId && tour?.route;
    const target = local ? 13 : Math.min(4, Math.max(2.8, Math.log2(map.getSize().x / 96)));
    const below = !local && !streets && active.place.lat < 0;
    const width = photos && active.photos.length ? printWidth(map) : 0;
    const center = map
      .project(active.place, target)
      .add([active.event.description ? width * 0.6 : 0, width * (below ? 0.8 : -0.8) + 28]);
    fly({ center: map.unproject(center, target), zoom: target });
  }, [active, tripId, tour?.route, photos, streets, size, fly]);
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
        if (layers) return;
        if (expansion) closeExpansion();
        else if (active) recenter();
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
  }, [active, recenter, step, expansion, closeExpansion, layers]);

  return (
    <div className={'atlas-canvas' + (picking ? ' picking' : '') + (!showStreets ? ' atlas-overview' : '')}>
      <div
        ref={host}
        className="atlas-map calendar-basemap"
        data-overzoom={zoom > maxNativeZoom || undefined}
        data-local={zoom >= 9 || undefined}
        aria-label="Interactive travel map"
      />
      <div className="layer-menu" ref={layerMenu}>
        {layers && (
          <div className="map-options">
            <button aria-pressed={photos} onClick={() => setPhotos(!photos)}>
              <Image />
              Pinned photos
            </button>
            {route && (
              <button aria-pressed={routes} onClick={() => setRoutes(!routes)}>
                <Route />
                Routes
              </button>
            )}
            {!route && !picking && (
              <button aria-pressed={streets} onClick={() => setStreets(!streets)}>
                <Layers />
                Street map
              </button>
            )}
            {showStreets && !miniature.active && (
              <button
                aria-pressed={voyager}
                onClick={() => {
                  localStorage.setItem('calendar-basemap', voyager ? 'original' : 'voyager');
                  setVoyager(!voyager);
                }}
              >
                <Layers /> Voyager
              </button>
            )}
            <button onClick={toggleTheme}>
              {theme === 'bright' ? <Moon /> : <Sun />}
              {theme === 'bright' ? 'Use dark theme' : 'Use light theme'}
            </button>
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
      {miniature.mode === 'failed' && (
        <span className="model-error" role="status">
          3D unavailable here. Showing the street map.
        </span>
      )}
      <div className="atlas-map-tools">
        {miniature.available && (
          <button
            className="map-control model-toggle"
            aria-label={
              miniature.mode === 'loading'
                ? 'Cancel loading 3D'
                : miniature.active
                  ? 'Return to 2D'
                  : 'Show 3D miniature'
            }
            title={miniature.active ? 'Return to 2D' : '3D miniature'}
            aria-pressed={miniature.active}
            aria-busy={miniature.mode === 'loading'}
            onClick={miniature.toggle}
          >
            {miniature.mode === 'loading' ? <LoaderCircle /> : <Box />}
            {miniature.active ? '2D' : '3D'}
          </button>
        )}
        <button
          className="map-control"
          aria-label="Fit all visible stops"
          title="Fit all visible stops"
          onClick={recenter}
        >
          <Maximize />
        </button>
        <div className="map-control zoom-pair">
          <button aria-label="Zoom in" onClick={() => zoomBy(1)}>
            <Plus />
          </button>
          <button aria-label="Zoom out" onClick={() => zoomBy(-1)}>
            <Minus />
          </button>
        </div>
      </div>
      {picking ? (
        <span className="map-pick-hint">Tap the map to place your stop</span>
      ) : expansion ? (
        <button className="journey exit-detail" aria-label="Back to map" onClick={closeExpansion}>
          <ArrowLeft /> Back to map
        </button>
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
                setTour({ key: first ? points[0].key : active.key, tripId, focus, route, playing: !playing });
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
