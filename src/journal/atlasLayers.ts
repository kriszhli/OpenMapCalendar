import L from 'leaflet';
import { AtlasMarker } from '../map/smoothProjection';
import { modeLabels } from '../types';
import { connections, dayLabel, type Leg, type Photo, type Stop } from './model';
import { routeAttribution } from '../map/roadRoutes';
import { routeCopies, stackCover, worldIndex } from './atlasProjection';
import { printTilt, retainPositions, spreadPrints, stackThreshold } from './printLayout';
import type { Print } from './printMotion';
import { albumLimit, printWidth, type Camera } from './atlasCamera';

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
    const from = leg.from.place;
    const to = leg.to.place;
    if (from === to) return;
    const schematic: [number, number][] = [
      [from.lat, from.lng],
      [to.lat, to.lng],
    ];
    const longLeg = !coords && map.distance(from, to) > 300_000;
    // Keep world transfers out of the way of local streets.
    const transfer = longLeg && !local;
    for (const geometry of routeCopies(coords ?? schematic, meridian)) {
      const a = geometry[0];
      const b = geometry[geometry.length - 1];
      const featured = active === leg.to.key;
      const line = L.polyline(geometry, {
        className:
          'atlas-leg ' +
          (coords ? 'road-leg' : 'schematic-leg') +
          (featured ? ' active-leg' : '') +
          (transfer ? ' long-transfer' : ''),
        attribution: coords ? routeAttribution : undefined,
        color: '#ce3e34',
        weight: coords ? 3.4 : 2,
        opacity: expanded && !local ? 0.42 : 0.9,
        smoothFactor: 0.25,
      }).addTo(layer);
      if (coords) line.getElement()?.setAttribute('data-road-stop', leg.to.key);
      const transport = coords ? leg.road?.profile : leg.to.event.transport;
      const mode = transport ? modeLabels[transport] : '';
      const description = [
        leg.from.place.name + ' → ' + leg.to.place.name,
        leg.depart + ' – ' + leg.arrive,
        mode,
        !coords && 'Schematic connection',
      ]
        .filter(Boolean)
        .join(' · ');
      line.bindTooltip(label(description));
      if (local && mode) {
        // Anchor the label to the path near the midpoint of the two
        // pins. Half the walking distance can fall beside the start.
        const midpoint = map.latLngToLayerPoint(a).add(map.latLngToLayerPoint(b)).divideBy(2);
        const position = line.closestLayerPoint(midpoint);
        const badge = new AtlasMarker(position ? map.layerPointToLatLng(position) : line.getCenter(), {
          interactive: false,
          keyboard: false,
          pane: 'atlasRoutes',
          icon: L.divIcon({ className: 'route-mode', html: label(mode, 'mode-label'), iconSize: [110, 24] }),
        }).addTo(layer);
        const syncLabel = () => {
          const length = map.project(a).distanceTo(map.project(b));
          badge.setOpacity(length > 108 ? 1 : 0);
        };
        syncLabel();
        map.on('zoomend', syncLabel);
        badge.once('remove', () => map.off('zoomend', syncLabel));
      }
    }
  };

  const legs = connections(points).filter(
    ({ from, to }) => to.event.routeMode !== 'hidden' && !L.latLng(from.place).equals(to.place),
  );
  for (const leg of legs) {
    if (leg.road && !leg.road.cached) deferred.add(leg);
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

export function groupStops(
  map: L.Map,
  points: Stop[],
  zoom: number,
  photos: boolean,
  overview: boolean,
  focus?: string,
  previous?: Map<string, Stop>,
) {
  const sorted = [...points].sort((a, b) => Number(!!b.photos.length) - Number(!!a.photos.length));
  const groups: { point: L.Point; stop: Stop; members: Stop[] }[] = [];
  const width = printWidth(map);
  const regional = !overview && points.length > albumLimit;
  for (const stop of sorted) {
    const point = map.project(stop.place, zoom);
    const group = groups.find((g) => {
      const threshold = stackThreshold(previous && previous.get(stop.key) === previous.get(g.members[0].key));
      const dx = Math.abs(point.x - g.point.x);
      const dy = Math.abs(point.y - g.point.y);
      const bothPhotos = photos && stop.photos.length && g.stop.photos.length;
      const opposite = overview && g.stop.place.lat > 0 !== stop.place.lat > 0;
      if (regional && bothPhotos)
        return dx < Math.max(64, width * 0.68) * threshold && dy < width * 1.08 * threshold;
      const x = bothPhotos ? width * 1.12 : overview ? 30 : 134;
      const y = bothPhotos && !opposite ? width * 1.25 + 16 : overview ? 24 : 36;
      return dx < x * threshold && dy < y * threshold;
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
export type StackPosition = { width: number; offset: L.Point };

export function positionStacks(
  map: L.Map,
  groups: ReturnType<typeof groupStops>,
  previous: Map<string, StackPosition>,
  target?: Camera,
) {
  const size = map.getSize();
  const inset = L.point(size.x < 650 ? 8 : 30, size.y < 470 ? 0 : 42);
  const area = size.subtract(inset.multiplyBy(2)).subtract([0, 60]);
  const center = map.project(target?.center ?? map.getCenter(), target?.zoom);
  const origin = center.subtract(size.divideBy(2)).add(inset);
  const stacks = groups
    .filter(({ stop }) => stop.photos.length)
    .map(({ stop }) => ({ stop, pin: map.project(stop.place, target?.zoom).subtract(origin) }))
    .filter(({ pin }) => pin.x >= 0 && pin.x <= area.x && pin.y >= 0 && pin.y <= area.y);
  const anchors = stacks.map(({ pin }) => pin);
  const layout = spreadPrints(anchors, area.x, area.y, printWidth(map), [], 60);
  const prior = stacks.map(({ stop, pin }) => {
    const offset = previous.get(stop.key)?.offset;
    // An explicit fit should bring the whole print into view. During a
    // gesture let it travel through the edge, just like its pin.
    if (offset && target) {
      const { x, y } = pin.add(offset);
      if (Math.min(x, area.x - x) < layout.width / 2 || Math.min(y, area.y - y) < layout.width * 0.56) return;
    }
    return offset;
  });
  const centers = retainPositions(anchors, prior, layout);
  const positions = new Map(previous);
  stacks.forEach(({ stop, pin }, i) => {
    const { x, y } = centers[i];
    const offset = L.point(x, y).subtract(pin);
    const last = previous.get(stop.key);
    if (last && last.offset.distanceTo(offset) < 1 && last.width === layout.width) return;
    positions.set(stop.key, { width: layout.width, offset });
  });
  return positions;
}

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
  open: (origin: HTMLElement, zoom: boolean) => void,
) {
  const cover = photo ?? stop.photos[0];
  // Leaflet positions the marker, the face travels between stacks, and
  // the inner paper remains free to tilt on hover.
  const face = document.createElement('div');
  face.className = 'print-face';
  const print = document.createElement('div');
  print.className = 'travel-print';
  face.append(print);
  print.style.setProperty('--order', String(Math.min(8, index)));
  print.style.setProperty('--tilt', printTilt(cover.id) + 'deg');
  const image = document.createElement('img');
  if (index >= 12 && !featured) image.loading = 'lazy';
  image.src = cover.thumb;
  image.alt = '';
  image.draggable = false;
  print.append(image, label(stop.place.name, 'print-caption'));
  const height = Math.round(width * 1.12);
  // One real stop, one pin. Rotate and lift the print around the point
  // where that pin pierces the paper, even during hover or playback.
  const anchor = board ? (below ? 3 : height) : below ? -20 : height + 18;
  if (board) {
    print.classList.add('on-board');
    if (!below) print.classList.add('pinned-bottom');
    print.style.transformOrigin = 'center ' + anchor + 'px';
  }
  const marker = new AtlasMarker(stop.place, {
    icon: L.divIcon({
      className: 'print-pin',
      html: face,
      iconSize: [width, height],
      iconAnchor: offset ? [width / 2 - offset.x, height / 2 - offset.y] : [width / 2, anchor],
    }),
    keyboard: true,
    autoPanOnFocus: false,
    zIndexOffset: 300,
  }).addTo(layer);
  const element = marker.getElement()!;
  element.dataset.stopKey = stop.key;
  let thread: HTMLElement | undefined;
  if (offset) {
    if (photo) element.classList.add('individual');
    thread = label('', 'print-thread');
    // Threads belong beneath every print, including those at neighboring stops.
    new AtlasMarker(stop.place, {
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
      if (!e.movementX && !e.movementY) return;
      if (e.buttons || e.pointerType === 'touch' || element.closest('.atlas-moving')) return;
      element.classList.add('over-print');
      const bounds = element.getBoundingClientRect();
      print.style.setProperty('--pitch', (0.5 - (e.clientY - bounds.top) / bounds.height) * 6 + 'deg');
      print.style.setProperty('--yaw', ((e.clientX - bounds.left) / bounds.width - 0.5) * 6 + 'deg');
    });
    element.addEventListener('pointerleave', () => element.classList.remove('over-print'));
  }
  const paper: Print = { cover: cover.id, ids: [], face, image, thread };
  const badge = label('', 'print-count');
  const update = (members: string[], stack?: StackPosition) => {
    const previousCount = paper.ids.length;
    paper.ids = members;
    const count = members.length;
    if (previousCount !== count) {
      element.classList.toggle('stacked', count > 1);
      if (count > 1) {
        badge.textContent = '+' + (count - 1);
        if (!badge.parentElement) print.append(badge);
      } else badge.remove();
      element.setAttribute(
        'aria-label',
        zoomIn || count > 1
          ? 'Zoom to ' + stop.place.name + ', ' + count + (count === 1 ? ' photo' : ' photos')
          : 'Open photo of ' + stop.place.name + ', ' + dayLabel(stop.trip, stop.event.dayIndex),
      );
    }
    if (!stack || !thread || paper.offset === stack.offset) return;
    const { x, y } = stack.offset;
    const height = Math.round(stack.width * 1.12);
    element.style.width = stack.width + 'px';
    element.style.height = height + 'px';
    element.style.marginLeft = x - stack.width / 2 + 'px';
    element.style.marginTop = y - height / 2 + 'px';
    thread.style.width = Math.hypot(x, y) + 'px';
    thread.style.transform = 'rotate(' + Math.atan2(y, x) + 'rad)';
    paper.offset = stack.offset;
  };
  update(ids, offset && { offset, width });
  const activate = () => open(element, !!zoomIn || paper.ids.length > 1);
  marker.on('click', activate);
  element.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      e.stopPropagation();
      activate();
    }
  });
  return { paper, update };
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
    ).paper;
  });
}
