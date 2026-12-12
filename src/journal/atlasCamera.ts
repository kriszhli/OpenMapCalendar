import L from 'leaflet';
import { countries } from './world';
import { connections, type Stop } from './model';
import { worldIndex } from './atlasProjection';

export const motion = () => !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Leaflet drops wheel input while its discrete CSS zoom is running. Integrate
// every delta, retarget the flight once per frame and keep its anchor fixed.
export function enableWheelZoom(map: L.Map) {
  const container = map.getContainer();
  let goal: number | undefined;
  let pointer: L.Point;
  let anchor: L.LatLng;
  let frame = 0;
  const reset = () => {
    cancelAnimationFrame(frame);
    frame = 0;
    goal = undefined;
  };
  const move = () => {
    frame = 0;
    if (goal === undefined) return;
    const offset = pointer.subtract(map.getSize().divideBy(2));
    const center = map.unproject(map.project(anchor, goal).subtract(offset), goal);
    map.flyTo(center, goal, { animate: motion(), duration: 0.12 });
  };
  const wheel = (e: WheelEvent) => {
    const delta = L.DomEvent.getWheelDelta(e);
    if (!delta) return;
    e.preventDefault();
    const next = map.mouseEventToContainerPoint(e);
    if (goal === undefined || !next.equals(pointer)) anchor = map.containerPointToLatLng(next);
    pointer = next;
    // Trackpads send pixel deltas, with Ctrl set for a pinch. Preserve
    // the existing step size for wheels that report lines or pages.
    const pixelsPerLevel = e.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? (e.ctrlKey ? 32 : 80) : 155;
    const z = (goal ?? map.getZoom()) + delta / pixelsPerLevel;
    goal = Math.max(map.getMinZoom(), Math.min(map.getMaxZoom(), z));
    if (!frame) frame = requestAnimationFrame(move);
  };
  container.addEventListener('wheel', wheel, { passive: false });
  map.on('zoomend dragstart', reset);
  map.once('unload', () => {
    reset();
    container.removeEventListener('wheel', wheel);
  });
}

// Leaflet normally scales the starting SVG until a flight lands. A flight
// from continent to street level can magnify a two-pixel line 4,000 times.
// Reproject at intermediate scales, using Leaflet's own view reset handler.
export class FlightRenderer extends L.SVG {
  override getEvents() {
    const events = super.getEvents!();
    const zoom = events.zoom;
    const geography = this.options.pane === 'atlasOffline';
    let last = -Infinity;
    events.zoom = (event) => {
      const z = event.target.getZoom();
      // Refresh sooner on the way out, before the clipped SVG shrinks
      // inside the viewport. On the way in we can reuse more coastline.
      const step = geography ? (z < last ? 0.6 : 1.5) : 0.35;
      if (('flyTo' in event || 'pinch' in event) && Math.abs(z - last) > step) {
        last = z;
        events.viewreset.call(this, event);
      } else zoom.call(this, event);
    };
    return events;
  }
}

// Fade the map beneath the route. The pane moves with Leaflet, so compensate
// for the drag offset to keep the fade fixed to the edges of the viewport.
export function installGeography(map: L.Map) {
  const land = map.createPane('atlasOffline');
  land.style.zIndex = '190';
  land.style.pointerEvents = 'none';
  const fade = map.createPane('atlasFade');
  const align = () => {
    const { x, y } = map.getSize();
    fade.style.width = x + 'px';
    fade.style.height = y + 'px';
    L.DomUtil.setPosition(fade, map.containerPointToLayerPoint([0, 0]));
  };
  align();
  map.on('move resize', align);
  map.createPane('atlasRoutes').style.zIndex = '420';
  const renderer = new FlightRenderer({ pane: 'atlasOffline', padding: 0.5 });
  const limitFade = () => {
    const world = map.getPixelWorldBounds().getSize().x;
    fade.style.setProperty('--fade-x', Math.min(world * 0.51, map.getSize().x * 0.5) + 'px');
    fade.style.setProperty('--fade-y', Math.min(world * 0.39, map.getSize().y * 0.5) + 'px');
  };
  map.on('zoom resize', limitFade);
  limitFade();

  // The raster tiles wrap by default. Extend the offline coastlines across
  // the date line too, so panning through the Pacific has no empty seam.
  for (const shift of [0, -360, 360]) {
    L.geoJSON(countries, {
      interactive: false,
      coordsToLatLng: ([lng, lat]) => L.latLng(lat, lng + shift),
      style: (feature) => ({
        renderer,
        className:
          feature?.properties?.name === 'Antarctica' ? 'atlas-coastline atlas-antarctica' : 'atlas-coastline',
        weight: 0.8,
        fillOpacity: 1,
      }),
      attribution: 'Natural Earth',
    }).addTo(map);
  }
}

export interface Camera {
  center: L.LatLng;
  zoom: number;
}

export interface Expansion {
  keys: Set<string>;
  origin: Camera;
  target: Camera;
}

// Keep regional views grouped until a stack is small enough to open as an album.
export const albumLimit = 6;

export function fly(map: L.Map, target: Camera) {
  map.flyTo(target.center, target.zoom, { animate: motion(), duration: 1.1 });
}

// A road can double back past either end of a leg. Frame the bends as
// well as the stops, preserving the chosen copy of the world.
export function includeRoads(bounds: L.LatLngBounds, points: Stop[], keys?: Set<string>) {
  const meridian = bounds.getCenter().lng;
  for (const { road, from, to } of connections(points)) {
    if (!road || (keys && (!keys.has(from.key) || !keys.has(to.key)))) continue;
    if (road.cached) {
      for (const [lat, lng] of road.cached) bounds.extend([lat, lng + worldIndex(lng, meridian) * 360]);
    } else if (keys) {
      // Start local lookups during the flight, even for tiny stacks.
      void road.load();
    }
  }
}

export function routeView(
  map: L.Map,
  members: Stop[],
  points: Stop[],
  originals: Stop[],
  routes: boolean,
): Expansion {
  const origin = { center: map.getCenter(), zoom: map.getZoom() };
  const keys = new Set(members.map((s) => s.key));
  const bounds = L.latLngBounds(members.map((s) => s.place));
  // A stack can contain several exposures from one stop. Include its nearby
  // itinerary neighbors for context without zooming out to a distant leg.
  const { x, y } = map.getSize();
  const regional = members.length > albumLimit;
  const padding = regional
    ? L.point(Math.min(x * 0.42, 360), Math.min(y * 0.36, 240))
    : L.point(Math.min(x * 0.49, 440), Math.min(y * 0.54, 400));
  const first = members[0];
  if (map.distance(bounds.getNorthEast(), bounds.getSouthWest()) < 50) {
    for (const stop of points) {
      if (stop.trip.id !== first.trip.id || map.distance(first.place, stop.place) > 15000) continue;
      const extended = L.latLngBounds([bounds.getNorthEast(), bounds.getSouthWest(), stop.place]);
      if (map.getBoundsZoom(extended, false, padding) < origin.zoom + 1) continue;
      bounds.extend(stop.place);
      keys.add(stop.key);
    }
  }
  if (routes) includeRoads(bounds, originals, keys);
  const zoom = Math.min(
    map.getMaxZoom(),
    Math.max(
      origin.zoom + 0.5,
      Math.min(Math.max(15.5, origin.zoom + 2), map.getBoundsZoom(bounds, false, padding)),
    ),
  );
  const nw = map.project(bounds.getNorthWest(), zoom);
  const se = map.project(bounds.getSouthEast(), zoom);
  const center = map.unproject(nw.add(se).divideBy(2), zoom);
  return { keys, origin, target: { center, zoom } };
}
