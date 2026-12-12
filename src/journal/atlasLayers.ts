import L from 'leaflet';
import { modeLabels } from '../types';
import { connections, dayLabel, type Stop } from './model';

function label(text: string, className: string) {
  const span = document.createElement('span');
  span.textContent = text;
  span.className = className;
  return span;
}

// Project on the same Mercator plane as Leaflet so the bow stays stable while zooming.
function arc(map: L.Map, start: L.LatLngTuple, end: L.LatLngTuple) {
  const a = map.project(start, 0);
  const b = map.project(end, 0);
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const bend = Math.sign(dx || 1) * 0.58;
  return Array.from({ length: 49 }, (_, i) => {
    const t = i / 48;
    const k = bend * t * (1 - t);
    return map.unproject(L.point(a.x + t * dx + dy * k, a.y + t * dy - dx * k), 0);
  });
}

export function addRoutes(layer: L.LayerGroup, map: L.Map, points: Stop[], overview: boolean, active?: string) {
  const paths = new Map<string, Stop[]>();
  for (const point of points) {
    if (!paths.has(point.trip.id)) paths.set(point.trip.id, []);
    paths.get(point.trip.id)!.push(point);
  }
  for (const path of paths.values()) {
    for (const leg of connections(path)) {
      if (leg.to.event.routeMode === 'hidden') continue;
      const [a, b] = leg.geometry;
      const longLeg = leg.geometry.length === 2 && map.distance(a, b) > 300_000;
      const coords = longLeg ? arc(map, a, b) : leg.geometry;
      if (overview && longLeg && map.project(a).distanceTo(map.project(b)) > 130) {
        const mid = Math.floor(coords.length / 2);
        const tangent = map.project(coords[mid + 1]).subtract(map.project(coords[mid - 1]));
        const arrow = label('', 'direction');
        arrow.style.transform = 'rotate(' + (Math.atan2(tangent.y, tangent.x) + Math.PI / 4) + 'rad)';
        L.marker(coords[mid], {
          interactive: false,
          keyboard: false,
          pane: 'atlasRoutes',
          icon: L.divIcon({ className: 'route-arrow', html: arrow, iconSize: [14, 14] }),
        }).addTo(layer);
      }
      L.polyline(coords, {
        pane: 'atlasRoutes',
        className: active === leg.to.key ? 'active-leg' : '',
        color: overview ? '#bd583b' : '#b94729',
        weight: overview ? 2 : 3,
        opacity: 0.9,
        dashArray: leg.geometry.length === 2 ? '5 6' : undefined,
        smoothFactor: 0.25,
      })
        .addTo(layer)
        .bindTooltip(
          label(
            leg.from.place.name +
              ' → ' +
              leg.to.place.name +
              ' · ' +
              leg.depart +
              ' – ' +
              leg.arrive +
              (leg.mode ? ' · ' + modeLabels[leg.mode] : ''),
            'route-info',
          ),
        );
    }
  }
}

// Sparse labels for the unlabelled Natural Earth layer. They pan with the geography.
const labels: [string, number, number][] = [
  ['North America', 54, -99],
  ['South America', -16, -60],
  ['Africa', 13, 25],
  ['Europe', 54, 23],
  ['Asia', 49, 93],
  ['Australia', -24, 134],
  ['Pacific Ocean', -6, -136],
  ['Atlantic Ocean', 13, -39],
  ['Indian Ocean', -19, 78],
];

export function addAtlasLabels(layer: L.LayerGroup, map: L.Map, prints: L.Bounds[]) {
  for (const [text, lat, lng] of labels) {
    const ocean = text.endsWith('Ocean');
    const point = map.project([lat, lng]);
    const pad = L.point(text.length * (ocean ? 3.8 : 4.3), 12);
    const labelBounds = L.bounds(point.subtract(pad), point.add(pad));
    if (prints.some((print) => print.intersects(labelBounds))) continue;
    L.marker([lat, lng], {
      interactive: false,
      keyboard: false,
      pane: 'atlasLabels',
      icon: L.divIcon({
        className: 'world-label' + (ocean ? ' ocean' : ''),
        html: text,
        iconSize: [160, 20],
      }),
    }).addTo(layer);
  }
}

export function printWidth(map: L.Map) {
  const { x, y } = map.getSize();
  return Math.round(Math.max(y < 470 ? 52 : 74, Math.min(176, x * (x < 650 ? 0.206 : 0.146), y * 0.183)));
}

export function groupStops(map: L.Map, points: Stop[], zoom: number, photos: boolean, focus?: string) {
  const sorted = [...points].sort((a, b) => Number(!!b.photos.length) - Number(!!a.photos.length));
  const groups: { point: L.Point; stop: Stop; members: Stop[] }[] = [];
  const width = printWidth(map);
  for (const stop of sorted) {
    const point = map.project(stop.place, zoom);
    const group = groups.find((g) => {
      const offset = point.subtract(g.point);
      const bothPhotos = photos && stop.photos.length && g.stop.photos.length;
      const opposite = g.stop.place.lat > 0 !== stop.place.lat > 0;
      const x = bothPhotos ? width * 1.04 : 30;
      const y = bothPhotos && !opposite ? width * 1.16 : 24;
      return Math.abs(offset.x) < x && Math.abs(offset.y) < y;
    });
    if (group) {
      group.members.push(stop);
      if (stop.key === focus) group.stop = stop;
    } else groups.push({ point, stop, members: [stop] });
  }
  return groups;
}

const angles = [-7, 5, 6, -5, -6, 5, 4];

interface PrintOptions {
  index: number;
  count: number;
  width: number;
  below: boolean;
  featured: boolean;
  lift: boolean;
}

export function addPrint(
  layer: L.LayerGroup,
  stop: Stop,
  { index, count, width, below, featured, lift }: PrintOptions,
  open: (origin: HTMLElement) => void,
) {
  const print = document.createElement('div');
  print.className = 'travel-print';
  print.style.setProperty('--order', String(Math.min(8, index)));
  print.style.setProperty('--tilt', angles[index % angles.length] + 'deg');
  const image = document.createElement('img');
  if (index >= 12 && !featured) image.loading = 'lazy';
  image.src = stop.photos[0].thumb;
  image.alt = '';
  image.draggable = false;
  print.append(image, label(stop.place.name, 'print-caption'));
  if (count > 1) print.append(label('+' + (count - 1), 'print-count'));
  const height = Math.round(width * 1.12);
  const marker = L.marker(stop.place, {
    icon: L.divIcon({
      className: 'print-pin',
      html: print,
      iconSize: [width, height],
      iconAnchor: [width / 2, below ? -20 : height + 18],
    }),
    keyboard: true,
    riseOnHover: true,
    autoPanOnFocus: false,
    zIndexOffset: 300,
  }).addTo(layer);
  const element = marker.getElement()!;
  if (count > 1) element.classList.add('stacked');
  if (featured) {
    element.classList.add('featured');
    if (lift) element.classList.add('lifting');
    print.style.transformOrigin = below ? 'center top' : 'center bottom';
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
    'Open photo of ' + stop.place.name + ', ' + dayLabel(stop.trip, stop.event.dayIndex),
  );
  marker.on('click', () => open(element));
  element.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      e.stopPropagation();
      open(element);
    }
  });
}
