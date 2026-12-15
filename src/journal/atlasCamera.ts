import L from 'leaflet';
import { pixelOrigin } from '../map/smoothProjection';
import { countries } from './world';
import { connections, type Stop } from './model';
import { nearestStops, stackCover, worldIndex } from './atlasProjection';

export const motion = () => !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Transform the route group inside the SVG so non-scaling strokes keep
// their screen width. A new projection is only needed for more detail or
// when the clipped edges of the previous frame would enter the viewport.
export class FlightRenderer extends L.SVG {
  declare protected _rootGroup: SVGGElement;
  declare protected _bounds: L.Bounds;

  override getEvents() {
    const events = super.getEvents!();
    const scaleCoastlines = events.zoom;
    const geography = this.options.pane === 'atlasOffline';
    const map = this._map;
    let origin = map.getPixelOrigin();
    let level = map.getZoom();
    const reset = () => {
      origin = map.getPixelOrigin();
      level = map.getZoom();
      if (!geography) this._rootGroup.removeAttribute('transform');
    };
    this.on('update', reset);
    this.once('remove', () => this.off('update', reset));

    const reproject = (event: L.LeafletEvent) => {
      events.zoomend.call(this, event);
      events.moveend.call(this, event);
    };
    const transform = (shift: L.Point, scale: number) => {
      this._rootGroup.setAttribute('transform', `translate(${shift.x} ${shift.y}) scale(${scale})`);
    };
    events.zoom = (event) => {
      const delta = map.getZoom() - level;
      if (geography) {
        // Leave coastlines on the compositor during short movements.
        if (delta < -0.6 || delta > 1.5) reproject(event);
        else scaleCoastlines.call(this, event);
        return;
      }
      const scale = map.getZoomScale(map.getZoom(), level);
      const shift = origin.multiplyBy(scale).subtract(map.getPixelOrigin());
      const start = map.containerPointToLayerPoint([0, 0]);
      const end = start.add(map.getSize());
      const inFrame = (p: L.Point) => this._bounds.contains(p.subtract(shift).divideBy(scale));
      if (delta > 1 || !inFrame(start) || !inFrame(end)) {
        reproject(event);
      } else transform(shift, scale);
    };
    if (!geography) {
      events.viewreset = reproject;
      events.pitch = reproject;
      // Leaflet finishes a two-finger pinch with a native zoom animation.
      // Use the same group for that last frame and for the zoom buttons.
      // Scaling the outer SVG here would apply the whole gesture twice.
      if (events.zoomanim) {
        events.zoomanim = (event) => {
          const { center, zoom } = event as L.ZoomAnimEvent;
          const scale = map.getZoomScale(zoom, level);
          transform(origin.multiplyBy(scale).subtract(pixelOrigin(map, center, zoom)), scale);
        };
      }
      // A road can finish loading mid-gesture. It arrives in the current
      // coordinate system, so bring older paths into that frame first.
      events.layeradd = (event) => {
        const layer = (event as L.LayerEvent).layer;
        if (
          layer instanceof L.Polyline &&
          layer.getElement()?.parentNode === this._rootGroup &&
          this._rootGroup.hasAttribute('transform')
        ) reproject(event);
      };
    }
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

// Prefer the stop under the gesture. At regional scales several visits
// can be indistinguishable, so resolve them as one small stack.
export function routeNear(map: L.Map, points: Stop[], anchor: L.LatLng): Stop | undefined {
  const size = map.getSize();
  const radius = Math.min(180, Math.min(size.x, size.y) * 0.3);
  const bounds = map.getBounds();
  const target = map.project(anchor);
  const visible = nearestStops(points, map.getCenter().lng).filter((s) => bounds.contains(s.place));
  const nearby = visible
    .map((stop) => ({ stop, distance: map.project(stop.place).distanceTo(target) }))
    .filter(({ distance }) => distance <= radius)
    .sort((a, b) => a.distance - b.distance);
  if (nearby.length && nearby[0].distance <= 24) {
    return stackCover(nearby.filter((s) => s.distance <= 24).map((s) => s.stop));
  }

  // Leaflet already clips road geometry to the viewport. Hit-test those
  // visible segments when the user zooms in between distant pins.
  let closest: Stop | undefined = nearby[0]?.stop;
  let distance = nearby[0]?.distance ?? radius;
  const point = map.latLngToLayerPoint(anchor);
  map.eachLayer((line) => {
    if (!(line instanceof L.Polyline)) return;
    const key = line.getElement()?.getAttribute('data-road-stop');
    if (!key) return;
    const hit = line.closestLayerPoint(point);
    if (!hit || hit.distanceTo(point) >= distance) return;
    closest = points.find((s) => s.key === key);
    distance = hit.distanceTo(point);
  });
  if (closest) return closest;
  // The gesture can land inside a loop, far from every pin. Only infer
  // the route if the visible stops surround the anchor and agree.
  if (visible.length > 1 && visible.every((s) => s.trip.id === visible[0].trip.id)) {
    if (L.latLngBounds(visible.map((s) => s.place)).contains(anchor)) return visible[0];
  }
}

export function printWidth(map: L.Map) {
  const { x, y } = map.getSize();
  return Math.round(Math.max(y < 470 ? 52 : 74, Math.min(154, x * (x < 650 ? 0.2 : 0.13), y * 0.158)));
}

export function frameStops(map: L.Map, points: Stop[], detail: boolean): Camera {
  const { x, y } = map.getSize();
  const pad = x * (x < 650 ? 0.15 : 0.18);
  let bounds = L.latLngBounds(points.map((stop) => stop.place));
  if (!bounds.isValid()) {
    return { center: L.latLng(20, 8), zoom: Math.max(0, Math.log2(x / 256)) };
  }
  if (bounds.getEast() - bounds.getWest() > 180) {
    const pacific = L.latLngBounds(nearestStops(points, 180).map((stop) => stop.place));
    if (pacific.getEast() - pacific.getWest() <= 180) bounds = pacific;
  }
  if (detail) includeRoads(bounds, points);
  // In the split phone layout, leave a clear row below both pins and captions.
  const compact = y < 470;
  const regional = detail && points.length > albumLimit && points.some((s) => s.photos.length);
  const vertical = regional
    ? Math.min(y * 0.14, 100)
    : Math.min(y * 0.32, printWidth(map) * 1.12 + (compact ? 29 : 102));
  const bottom = regional ? vertical + 56 : compact ? (bounds.getSouth() < 0 ? vertical : 22) + 70 : vertical;
  const padding = L.point(2 * pad, vertical + bottom);
  const zoom = Math.min(detail ? 15 : 3.25, map.getBoundsZoom(bounds, false, padding));
  const nw = map.project(bounds.getNorthWest(), zoom);
  const se = map.project(bounds.getSouthEast(), zoom);
  const center = map.unproject(nw.add(se).add([0, bottom - vertical]).divideBy(2), zoom);
  return { center, zoom };
}

// A road can double back past either end of a leg. Frame the bends as
// well as the stops, preserving the chosen copy of the world.
function includeRoads(bounds: L.LatLngBounds, points: Stop[], keys?: Set<string>) {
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
