import L from 'leaflet';
import { modeLabels } from '../types';
import { connections, dayLabel, type Leg, type Photo, type Stop } from './model';
import { addCord } from './atlasCord';
import { routeAttribution } from '../map/roadRoutes';
import { routeCopies, stackCover, worldIndex } from './atlasProjection';
import { spreadPrints } from './printLayout';
import type { Print } from './printMotion';
import { albumLimit, type Camera } from './atlasCamera';

function label(text: string, className = '') {
  const span = document.createElement('span');
  span.textContent = text;
  span.className = className;
  return span;
}

export function addRoutes(
  layer: L.LayerGroup,
  map: L.Map,
  points: Stop[],
  board: Map<string, Stop> | null,
  meridian: number,
  active?: string,
  expanded?: Set<string>,
) {
  const deferred = new Set<Leg>();
  const draw = (leg: Leg, coords: [number, number][] | null) => {
    // A mode change, pan across the date line or layer toggle can discard
    // this group while the request is in flight.
    if (!map.hasLayer(layer)) return;
    const local = expanded?.has(leg.from.key) && expanded.has(leg.to.key);
    const from = (board?.get(leg.from.key) ?? leg.from).place;
    const to = (board?.get(leg.to.key) ?? leg.to).place;
    if (from === to) return;
    const schematic: [number, number][] = [
      [from.lat, from.lng],
      [to.lat, to.lng],
    ];
    const longLeg = !coords && map.distance(from, to) > 300_000;
    // Keep world transfers out of the way of local streets.
    if (!board && longLeg && map.getZoom() >= 9 && !local) return;
    for (const geometry of routeCopies(coords ?? schematic, meridian)) {
      const a = geometry[0];
      const b = geometry[geometry.length - 1];
      const featured = active === leg.to.key;
      const line = coords
        ? L.polyline(geometry, {
            className: 'atlas-leg road-leg' + (featured ? ' active-leg' : ''),
            attribution: routeAttribution,
            color: '#ce3e34',
            weight: 3.4,
            opacity: expanded && !local ? 0.42 : 0.9,
            smoothFactor: 0.25,
          }).addTo(layer)
        : addCord(layer, map, a, b, featured);
      const transport = coords ? leg.road?.profile : leg.to.event.transport;
      const mode = transport ? modeLabels[transport] : '';
      const description = [
        leg.from.place.name + ' → ' + leg.to.place.name,
        leg.depart + ' – ' + leg.arrive,
        mode,
        !coords && !board && 'Schematic connection',
      ]
        .filter(Boolean)
        .join(' · ');
      line.bindTooltip(label(description));
      const length = map.project(a).distanceTo(map.project(b));
      if (local && mode && length > 108) {
        // Anchor the label to the path near the midpoint of the two
        // pins. Half the walking distance can fall beside the start.
        const midpoint = map.latLngToLayerPoint(a).add(map.latLngToLayerPoint(b)).divideBy(2);
        const position = line.closestLayerPoint(midpoint);
        L.marker(position ? map.layerPointToLatLng(position) : line.getCenter(), {
          interactive: false,
          keyboard: false,
          pane: 'atlasRoutes',
          icon: L.divIcon({ className: 'route-mode', html: label(mode, 'mode-label'), iconSize: [110, 24] }),
        }).addTo(layer);
      }
    }
  };

  for (const leg of connections(points)) {
    if (leg.to.event.routeMode === 'hidden' || L.latLng(leg.from.place).equals(leg.to.place)) continue;
    // The overview connects visible pins. Street geometry is only
    // needed when the user zooms into a route or enables the street map.
    if (board) draw(leg, null);
    else if (leg.road && !leg.road.cached) deferred.add(leg);
    else draw(leg, leg.road?.cached ?? null);
  }
  if (!deferred.size) return;
  // Don't route an entire photo library on startup. Resolve only visible
  // connections, including newly visible legs after panning.
  const loadVisible = () => {
    const viewport = map.getBounds().pad(0.12);
    for (const leg of deferred) {
      const [a, b] = [leg.from, leg.to].map(({ place }) =>
        L.latLng(place.lat, place.lng + 360 * worldIndex(place.lng, map.getCenter().lng)),
      );
      if (!viewport.intersects(L.latLngBounds([a, b]))) continue;
      deferred.delete(leg);
      void leg.road!.load().then((coords) => draw(leg, coords));
    }
    if (!deferred.size) map.off('moveend', loadVisible);
  };
  map.on('moveend', loadVisible);
  layer.once('remove', () => map.off('moveend', loadVisible));
  loadVisible();
}

export function printWidth(map: L.Map) {
  const { x, y } = map.getSize();
  return Math.round(Math.max(y < 470 ? 52 : 74, Math.min(154, x * (x < 650 ? 0.2 : 0.13), y * 0.158)));
}

export function groupStops(
  map: L.Map,
  points: Stop[],
  zoom: number,
  photos: boolean,
  overview: boolean,
  focus?: string,
) {
  const sorted = [...points].sort((a, b) => Number(!!b.photos.length) - Number(!!a.photos.length));
  const groups: { point: L.Point; stop: Stop; members: Stop[] }[] = [];
  const width = printWidth(map);
  const regional = !overview && points.length > albumLimit;
  for (const stop of sorted) {
    const point = map.project(stop.place, zoom);
    const group = groups.find((g) => {
      const offset = point.subtract(g.point);
      const bothPhotos = photos && stop.photos.length && g.stop.photos.length;
      const opposite = overview && g.stop.place.lat > 0 !== stop.place.lat > 0;
      if (regional && bothPhotos)
        return Math.abs(offset.x) < Math.max(64, width * 0.68) && Math.abs(offset.y) < width * 1.08;
      const x = bothPhotos ? width * 1.12 : overview ? 30 : 134;
      const y = bothPhotos && !opposite ? width * 1.25 + 16 : overview ? 24 : 36;
      return Math.abs(offset.x) < x && Math.abs(offset.y) < y;
    });
    if (group) {
      group.members.push(stop);
      if (stop.key === focus) group.stop = stop;
    } else groups.push({ point, stop, members: [stop] });
  }
  for (const group of groups) {
    if (group.stop.key !== focus && group.members.some((s) => s.trip !== group.stop.trip)) {
      group.stop = stackCover(group.members);
    }
  }
  return groups;
}

// Use the same collision layout as an open album, one print per visible
// group. Off-screen stops keep their geographic positions when panning.
export function positionStacks(map: L.Map, groups: ReturnType<typeof groupStops>) {
  const size = map.getSize();
  const inset = L.point(size.x < 650 ? 8 : 30, size.y < 470 ? 0 : 42);
  const area = size.subtract(inset.multiplyBy(2)).subtract([0, 60]);
  const stacks = groups
    .filter(({ stop }) => stop.photos.length)
    .map(({ stop }) => ({ stop, pin: map.latLngToContainerPoint(stop.place).subtract(inset) }))
    .filter(({ pin }) => pin.x >= 0 && pin.x <= area.x && pin.y >= 0 && pin.y <= area.y);
  const anchors = stacks.map(({ pin }) => pin);
  const layout = spreadPrints(anchors, area.x, area.y, printWidth(map), [], 60);
  return new Map(
    stacks.map(({ stop, pin }, i) => {
      const { x, y } = layout.centers[i];
      return [stop.key, { width: layout.width, offset: L.point(x, y).subtract(pin) }];
    }),
  );
}

const angles = [-7, 5, 6, -5, -6, 5, 4];

interface PrintOptions {
  index: number;
  ids: string[];
  width: number;
  below?: boolean;
  board?: boolean;
  featured?: boolean;
  lift?: boolean;
  offset?: L.Point;
  photo?: Photo;
  zoomIn?: boolean;
}

export function addPrint(
  layer: L.LayerGroup,
  stop: Stop,
  { index, ids, width, below, board, featured, lift, offset, photo, zoomIn }: PrintOptions,
  open: (origin: HTMLElement) => void,
): Print {
  const cover = photo ?? stop.photos[0];
  const count = ids.length;
  const tilt = angles[index % angles.length];
  // Leaflet positions the marker, the face travels between stacks, and
  // the inner paper remains free to tilt on hover.
  const face = document.createElement('div');
  face.className = 'print-face';
  const print = document.createElement('div');
  print.className = 'travel-print';
  face.append(print);
  print.style.setProperty('--order', String(Math.min(8, index)));
  print.style.setProperty('--tilt', tilt + 'deg');
  const image = document.createElement('img');
  if (index >= 12 && !featured) image.loading = 'lazy';
  image.src = cover.thumb;
  image.alt = '';
  image.draggable = false;
  print.append(image, label(stop.place.name, 'print-caption'));
  if (count > 1) print.append(label('+' + (count - 1), 'print-count'));
  const height = Math.round(width * 1.12);
  // One real stop, one pin. Rotate and lift the print around the point
  // where that pin pierces the paper, even during hover or playback.
  const anchor = board ? (below ? 3 : height) : below ? -20 : height + 18;
  if (board) {
    print.classList.add('on-board');
    if (!below) print.classList.add('pinned-bottom');
    print.style.transformOrigin = 'center ' + anchor + 'px';
  }
  const marker = L.marker(stop.place, {
    icon: L.divIcon({
      className: 'print-pin',
      html: face,
      iconSize: [width, height],
      iconAnchor: offset ? [width / 2 - offset.x, height / 2 - offset.y] : [width / 2, anchor],
    }),
    keyboard: true,
    riseOnHover: true,
    autoPanOnFocus: false,
    zIndexOffset: 300,
  }).addTo(layer);
  const element = marker.getElement()!;
  if (count > 1) element.classList.add('stacked');
  let thread;
  if (offset) {
    if (photo) element.classList.add('individual');
    thread = label('', 'print-thread');
    thread.style.width = Math.hypot(offset.x, offset.y) + 'px';
    thread.style.transform = 'rotate(' + Math.atan2(offset.y, offset.x) + 'rad)';
    // Threads belong beneath every print, including those at neighboring stops.
    L.marker(stop.place, {
      interactive: false,
      keyboard: false,
      pane: 'shadowPane',
      icon: L.divIcon({ className: 'thread-anchor', html: thread, iconSize: [0, 0] }),
    }).addTo(layer);
  }
  if (featured) {
    element.classList.add('featured');
    if (lift) element.classList.add('lifting');
    if (!board) print.style.transformOrigin = below ? 'center top' : 'center bottom';
    if (stop.event.description) {
      const note = label('', 'print-memo');
      note.append(label(stop.event.description, 'memo-text'));
      print.append(note);
    }
  }
  if (window.matchMedia('(hover: hover) and (prefers-reduced-motion: no-preference)').matches) {
    element.addEventListener('pointermove', (e) => {
      const bounds = element.getBoundingClientRect();
      print.style.setProperty('--pitch', (0.5 - (e.clientY - bounds.top) / height) * 9 + 'deg');
      print.style.setProperty('--yaw', ((e.clientX - bounds.left) / width - 0.5) * 9 + 'deg');
    });
  }
  element.setAttribute(
    'aria-label',
    zoomIn
      ? 'Zoom to ' + stop.place.name + ', ' + count + (count === 1 ? ' photo' : ' photos')
      : 'Open photo of ' + stop.place.name + ', ' + dayLabel(stop.trip, stop.event.dayIndex),
  );
  marker.on('click', () => open(element));
  element.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      e.stopPropagation();
      open(element);
    }
  });
  return { cover: cover.id, ids, face, image, tilt, thread, offset };
}

// Keep the true stop positions on the route. Only the paper prints fan out.
// An offset stays in screen pixels during a pan, like a Leaflet icon anchor.
export function addExpandedPrints(
  layer: L.LayerGroup,
  map: L.Map,
  stops: Stop[],
  target: Camera,
  open: (stop: Stop, photo: Photo, el: HTMLElement) => void,
) {
  const size = map.getSize();
  const inset = L.point(Math.min(45, size.x * 0.05), Math.min(94, size.y * 0.2));
  const area = size.subtract(inset.multiplyBy(2));
  const entries = stops.flatMap((stop) => stop.photos.map((photo) => ({ stop, photo })));
  // Solve in the arrival view. Re-solving against the current center would
  // drag distant prints back onto the screen every time the user zooms.
  const center = L.latLng(
    target.center.lat,
    target.center.lng + worldIndex(target.center.lng, map.getCenter().lng) * 360,
  );
  const origin = map.project(center, target.zoom).subtract(area.divideBy(2));
  const anchors = entries.map(({ stop }) => map.project(stop.place, target.zoom).subtract(origin));
  // Leave the middle of each leg free for the route and travel-mode label.
  const midpoints = [];
  for (let i = 1; i < stops.length; i++) {
    if (stops[i].trip.id !== stops[i - 1].trip.id) continue;
    const a = map.project(stops[i - 1].place, target.zoom);
    const b = map.project(stops[i].place, target.zoom);
    if (a.distanceTo(b) > 108) midpoints.push(a.add(b).divideBy(2).subtract(origin));
  }
  const layout = spreadPrints(anchors, area.x, area.y, Math.min(164, area.x * 0.32), midpoints);
  return entries.map(({ stop, photo }, index) => {
    const center = layout.centers[index];
    const offset = L.point(center.x, center.y).subtract(anchors[index]);
    return addPrint(layer, stop, { index, ids: [photo.id], width: layout.width, offset, photo }, (el) =>
      open(stop, photo, el),
    );
  });
}
