import { useCallback, useEffect, useEffectEvent, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  ArrowLeft,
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
import { addCalendarBasemap, maxNativeZoom } from '../map/basemap';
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
import { movePrints, type Print, type PrintFrame } from './printMotion';
import { stopPreview } from './stopPreview';
import {
  addExpandedPrints,
  addPrint,
  addRoutes,
  groupStops,
  positionStacks,
} from './atlasLayers';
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
  onPick?: (place: Pick<LocationData, 'lat' | 'lng'>) => void;
  picked?: Pick<LocationData, 'lat' | 'lng'> | null;
}

type Detail = Expansion & Pick<Props, 'tripId' | 'focus'> & { focusPhoto?: string; unfold: boolean };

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
}: Props) {
  const { theme, toggleTheme } = useCalendarTheme();
  const host = useRef<HTMLDivElement>(null);
  const ref = useRef<L.Map | null>(null);
  const callbacks = useRef({ onSelect, onPhoto, onPick });
  const [expansion, setExpansion] = useState<Detail | null>(null);
  const pending = useRef<Detail | null>(null);
  const arriving = useRef<{ stop: Stop; camera?: Camera } | null>(null);
  const scripted = useRef(false);
  const lastExpansion = useRef<Expansion | null>(null);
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
  const overview = !route && !streets && !picking;
  const fitted = useRef<{
    tripId: string | null;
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

  // Leaflet starts a flight synchronously, even with reduced motion.
  // Only a user's zoom should change which itinerary is open.
  const fly = useCallback((target: Camera, duration = 1.1, animate = true) => {
    scripted.current = true;
    try {
      ref.current?.flyTo(target.center, target.zoom, { animate: animate && motion(), duration });
    } finally {
      scripted.current = false;
    }
  }, []);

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
      const center = pin ? L.latLng(pin.place) : anchor ?? map.getCenter();
      arriving.current = { stop, camera: { center, zoom } };
      onTripChange(stop.trip.id);
    }
  });

  useEffect(() => {
    callbacks.current = { onSelect, onPhoto, onPick };
  }, [onSelect, onPhoto, onPick]);

  useEffect(() => {
    if (!host.current) return;
    const map = L.map(host.current, {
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
    const endReveal = () => map.getContainer().classList.remove('revealing');
    map.on('dragstart zoomstart', endReveal);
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
      fitted.current = null;
    };
  }, []);

  useEffect(() => {
    if (!overview && ref.current) return addCalendarBasemap(ref.current, { voyager });
  }, [overview, voyager]);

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
    const frame = frameStops(map, points, !!tripId);
    fitted.current = { tripId, hasStops, size: currentSize, frame };
    pending.current = null;
    const arrival = arriving.current;
    arriving.current = null;
    if (focus || active || expansion) return;
    if (arrival && arrival.stop.trip.id === tripId) {
      // Frame a local trip in the resized map. For a trip spanning the
      // world, stay on the part of the journey the user just approached.
      if (arrival.camera && arrival.camera.zoom >= frame.zoom && routeScale(arrival.camera.zoom, false)) {
        if (!map.getBounds().pad(-0.15).contains(arrival.camera.center)) fly(arrival.camera, 0.35);
      } else if (!routeScale(frame.zoom, false)) {
        const local = routeView(map, [arrival.stop], points, points, routes);
        fly(local.target);
      } else {
        fly(frame, arrival.camera ? 0.65 : 1.1);
      }
    } else {
      fly(frame, tripId ? 1.1 : 0.75, animate);
    }
  }, [points, tripId, focus, size, active, expansion, fly, routes]);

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
    fly({ center: L.latLng(focus.place), zoom: Math.max(13, map.getZoom()) });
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

  useEffect(() => {
    const map = ref.current;
    if (!map) return;
    const layer = L.layerGroup().addTo(map);
    const visible = nearestStops(points, meridian);
    const original = (s: Stop) => points.find((p) => p.key === s.key) ?? s;
    const preview = picking
      ? null
      : stopPreview(map, (stop) => {
          setTour(null);
          callbacks.current.onSelect(original(stop));
        });
    const displayPhotos = photos && !picking;
    const prints: Print[] = [];
    const width = printWidth(map);
    const centerKey = active?.key ?? focus?.key;
    // A regional stack can split into smaller stacks as the camera gets closer.
    // Only spread individual prints when the user reaches a local cluster.
    const album = expansion?.unfold ? expansion : null;
    const expandedStops = album ? visible.filter((s) => album.keys.has(s.key)) : [];
    const rest = album ? visible.filter((s) => !album.keys.has(s.key)) : visible;
    const groups = groupStops(map, rest, zoom, displayPhotos, overview, centerKey);
    const stacks =
      !album && !active && displayPhotos && !overview && rest.length > albumLimit
        ? positionStacks(map, groups)
        : null;
    if (routes) {
      const board = overview ? new Map<string, Stop>() : null;
      if (board) {
        for (const { stop, members } of groups) {
          for (const member of members) board.set(member.key, stop);
        }
      }
      addRoutes(layer, map, points, board, meridian, active?.key, album?.keys);
    }
    if (album) {
      groups.push(...groupStops(map, expandedStops, zoom, false, overview, centerKey));
      if (displayPhotos) {
        const individual = addExpandedPrints(layer, map, expandedStops, album.target, (s, photo, el) =>
          callbacks.current.onPhoto(original(s), photo, el),
        );
        prints.push(...individual);
      }
    }
    for (const [index, group] of groups.entries()) {
      const { stop, members } = group;
      const stack = stacks?.get(stop.key);
      const expanded = album?.keys.has(stop.key);
      if (displayPhotos && stop.photos.length && !expanded) {
        const ids = members.flatMap((s) => s.photos.map((photo) => photo.id));
        const featured = active?.key === stop.key;
        // Keep a vertical route visible on a short split-screen map by
        // moving the bottom print beside the label when it won't fit below.
        const pin = map.latLngToContainerPoint(stop.place);
        const size = map.getSize();
        const southern = !featured && pin.y > size.y / 2;
        const below = overview ? stop.place.lat < 0 : southern && pin.y + width * 1.12 + 86 < size.y;
        const offset =
          !overview && southern && !below && size.y < 470 && size.x > 190 + 2 * width
            ? L.point((pin.x < size.x / 2 ? 1 : -1) * (90 + width / 2), -width * 0.3)
            : undefined;
        const zoomIn = ids.length > 1 || ((!tripId || overview) && !featured);
        const print = addPrint(
          layer,
          stop,
          {
            index,
            ids,
            width: stack?.width ?? width,
            below,
            board: overview,
            offset: stack?.offset ?? offset,
            featured,
            lift: featured && lastFeatured.current !== stop.key,
            zoomIn,
          },
          (el) => {
            if (!zoomIn) {
              callbacks.current.onPhoto(original(stop), stop.photos[0], el);
              return;
            }
            setTour(null);
            if (!tripId) {
              arriving.current = { stop: original(stop) };
              onTripChange(stop.trip.id);
              return;
            }
            const route = routeView(map, members, visible, points, routes);
            const next = groupStops(map, members, route.target.zoom, true, false);
            const unfold = ids.length <= albumLimit || next.length === 1;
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
            for (const photo of covers.slice(0, 12)) new window.Image().src = photo.thumb;
            pending.current = view;
            fly(view.target);
            // At maximum zoom there may be no zoom event to wait for.
            if (view.target.zoom === view.origin.zoom) {
              pending.current = null;
              setExpansion(view);
            }
          },
        );
        prints.push(print);
      }
      const dot = overview || picking;
      const marker = document.createElement('span');
      marker.className = dot ? 'atlas-dot' : 'atlas-stop-marker';
      marker.dataset.stopKey = stop.key;
      if ((active ?? focus)?.key === stop.key) marker.classList.add('current');
      if (!dot) {
        const time = document.createElement('b');
        time.textContent = stop.time;
        const place = document.createElement('span');
        place.textContent = stop.place.name;
        marker.append(time);
        if (!stack) marker.append(place);
      }
      const pin = L.marker(stop.place, {
        icon: L.divIcon({
          className: dot ? 'atlas-dot-target' : 'time-pin',
          html: marker,
          iconSize: dot ? [32, 32] : [stack ? 60 : 140, 32],
        }),
        keyboard: true,
        zIndexOffset: overview ? 5000 : 1000,
        riseOnHover: true,
      }).addTo(layer);
      if (preview) preview.bind(pin, stop, overview);
      else pin.on('click', () => callbacks.current.onPick?.(original(stop).place));
    }
    const focusPhoto = expansion?.focusPhoto;
    if (focusPhoto && lastExpansion.current !== expansion) {
      const owner = prints.find(({ ids }) => ids.includes(focusPhoto));
      owner?.face.parentElement?.focus({ preventScroll: true });
    }
    lastExpansion.current = expansion;
    lastFeatured.current = active?.key;
    if (map.getContainer().classList.contains('revealing')) previousPrints.current = [];
    const capture = displayPhotos && !active && motion() ? movePrints(previousPrints.current, prints) : null;
    previousPrints.current = [];
    if (picked)
      L.circleMarker(picked, {
        pane: 'atlasRoutes',
        radius: 8,
        color: '#ad3620',
        fillColor: '#df5836',
        fillOpacity: 1,
      }).addTo(layer);
    return () => {
      previousPrints.current = capture?.() ?? [];
      preview?.remove();
      map.removeLayer(layer);
    };
  }, [
    points,
    meridian,
    zoom,
    size,
    tripId,
    focus,
    picked,
    overview,
    fly,
    onTripChange,
    picking,
    routes,
    photos,
    active,
    expansion,
  ]);

  const recenter = useCallback(() => {
    setTour(null);
    pending.current = null;
    setExpansion(null);
    const map = ref.current;
    if (map) fly(frameStops(map, points, !!tripId));
  }, [points, tripId, fly]);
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
    <div className={'atlas-canvas' + (picking ? ' picking' : '') + (overview ? ' atlas-overview' : '')}>
      <div
        ref={host}
        className="atlas-map calendar-basemap"
        data-overzoom={zoom > maxNativeZoom || undefined}
        aria-label="Interactive travel map"
      />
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
            {!route && !picking && (
              <button aria-pressed={streets} onClick={() => setStreets(!streets)}>
                <Layers />
                Street map
              </button>
            )}
            {!overview && (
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
