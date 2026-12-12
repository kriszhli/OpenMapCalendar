import type { LocationData, TimeBlock } from '../types';

type Coordinate = [number, number];
type Profile = 'walking' | 'driving' | 'bicycling';

export const routeAttribution =
  '<a href="https://routing.openstreetmap.de/about.html">OSRM</a> · ' +
  '<a href="https://www.openstreetmap.org/fixthemap">Fix the map</a>';

interface RoadRoute {
  profile: Profile;
  cached?: Coordinate[];
  load: () => Promise<Coordinate[] | null>;
}

// Reuse loaded legs across camera movements and share in-flight requests
// between Leaflet layers. The durable copy lives alongside the trip in SQLite.
const recent = new Map<string, Coordinate[]>();
const pending = new Map<string, Promise<Coordinate[] | null>>();
const retryAfter = new Map<string, number>();

function remember<T>(map: Map<string, T>, key: string, value: T) {
  if (map.size >= 128) map.delete(map.keys().next().value!);
  map.set(key, value);
}

function load(key: string) {
  const hit = recent.get(key);
  if (hit) return Promise.resolve(hit);
  const running = pending.get(key);
  if (running) return running;
  if ((retryAfter.get(key) ?? 0) > Date.now()) return Promise.resolve(null);
  const promise = fetch('/api/maps/route', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: key,
  })
    .then(async (response) => {
      if (!response.ok || response.status === 204) return null;
      const coords: Coordinate[] = await response.json();
      if (!Array.isArray(coords) || coords.length < 2) return null;
      remember(recent, key, coords);
      return coords;
    })
    .catch(() => null)
    .then((coords) => {
      pending.delete(key);
      if (!coords) remember(retryAfter, key, Date.now() + 60_000);
      return coords;
    });
  pending.set(key, promise);
  return promise;
}

function same(a: LocationData, b: LocationData) {
  return Math.abs(a.lat - b.lat) < 1e-6 && Math.abs(a.lng - b.lng) < 1e-6;
}

export function roadRoute(
  tripId: string | null,
  from: LocationData,
  to: LocationData,
  fromEventId: string,
  event: TimeBlock,
): RoadRoute | null {
  if (
    event.routeMode === 'hidden' ||
    event.routeMode === 'simple' ||
    event.transport === 'transit' ||
    same(from, to)
  ) {
    return null;
  }
  const profile = event.transport ?? 'driving';
  const legacy = event.preciseRouteCache;
  if (
    legacy &&
    profile === (legacy.profile ?? 'driving') &&
    legacy.coords?.length >= 2 &&
    same(from, legacy.from) &&
    same(to, legacy.to)
  ) {
    return { profile, cached: legacy.coords, load: async () => legacy.coords };
  }
  const key = JSON.stringify({
    tripId,
    fromEventId,
    toEventId: event.id,
    profile,
    from: [from.lat, from.lng],
    to: [to.lat, to.lng],
  });
  return { profile, cached: recent.get(key), load: () => load(key) };
}
