import { setTimeout as delay } from 'node:timers/promises';
import { deflateSync, inflateSync } from 'node:zlib';
import { z } from 'zod';

const point = z.tuple([z.number().min(-90).max(90), z.number().min(-180).max(180)]);
const id = z.string().min(1).max(512);
const request = z.strictObject({
  tripId: id.nullable(),
  fromEventId: id,
  toEventId: id,
  profile: z.enum(['walking', 'bicycling', 'driving']),
  from: point,
  to: point,
});
const modes = { walking: 'foot', bicycling: 'bike', driving: 'car' };

async function lookup({ from, to, profile }, fetchUpstream) {
  // Only the two coordinates and profile leave the calendar server.
  const pair = [from, to].map(([lat, lng]) => [lng, lat].join(',')).join(';');
  const url =
    'https://routing.openstreetmap.de/routed-' +
    modes[profile] +
    '/route/v1/driving/' +
    pair +
    '?overview=full&geometries=geojson';
  const response = await fetchUpstream(url, {
    signal: AbortSignal.timeout(10000),
    redirect: 'error',
    headers: { 'User-Agent': 'OpenMapCalendar/1.0 (+https://github.com/kriszhli/OpenMapCalendar)' },
  });
  if (!response.ok && response.status !== 400) throw new Error('Routing service unavailable');
  const data = await response.json();
  if (data.code === 'NoRoute' || data.code === 'NoSegment') return null;
  const coords = data.routes?.[0]?.geometry?.coordinates;
  if (data.code !== 'Ok' || !Array.isArray(coords) || coords.length < 2) throw new Error('Invalid route');
  return coords.map(([lng, lat]) => {
    if (!Number.isFinite(lat) || Math.abs(lat) > 90 || !Number.isFinite(lng) || Math.abs(lng) > 180) {
      throw new Error('Invalid position');
    }
    return [lat, lng];
  });
}

export function roadRoutes(app, db, { fetchUpstream = fetch, interval = 1050, online = true } = {}) {
  // Scope to the ordered events as well as coordinates. An event can have
  // both an inbound leg and its own origin-to-destination leg.
  db.exec(`CREATE TABLE IF NOT EXISTS road_routes (
    trip TEXT NOT NULL, origin TEXT NOT NULL, destination TEXT NOT NULL,
    profile TEXT NOT NULL, endpoints TEXT NOT NULL, geometry BLOB NOT NULL,
    PRIMARY KEY(trip, origin, destination, profile),
    FOREIGN KEY(trip, origin) REFERENCES events(trip,id) ON DELETE CASCADE,
    FOREIGN KEY(trip, destination) REFERENCES events(trip,id) ON DELETE CASCADE);
    CREATE INDEX IF NOT EXISTS route_destinations ON road_routes(trip,destination);`);
  const read = db.prepare(`SELECT geometry FROM road_routes
    WHERE trip=? AND origin=? AND destination=? AND profile=? AND endpoints=?`);
  const save = db.prepare(`INSERT OR REPLACE INTO road_routes
    SELECT ?,?,?,?,?,? WHERE EXISTS (SELECT 1 FROM events WHERE trip=? AND id=?)
    AND EXISTS (SELECT 1 FROM events WHERE trip=? AND id=?)`);
  const event = db.prepare('SELECT block FROM events WHERE trip=? AND id=?');

  // The public FOSSGIS service permits one request per second across all
  // profiles. Queue misses only, and coalesce retries and concurrent viewers.
  const pending = new Map();
  let nextStart = 0;
  app.post('/api/maps/route', async (req, res) => {
    res.set('Cache-Control', 'private, no-store');
    const parsed = request.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: 'Invalid route request' });
    const { tripId, fromEventId, toEventId, profile, from, to } = parsed.data;
    const params = [tripId, fromEventId, toEventId, profile, JSON.stringify([from, to])];
    const cached = read.get(...params);
    if (cached) return res.type('json').send(inflateSync(cached.geometry));
    // Older timeline builds saved full driving routes inside the event.
    if (profile === 'driving') {
      const row = event.get(tripId, toEventId);
      const saved = row && JSON.parse(row.block).preciseRouteCache;
      const matches = (place, [lat, lng]) =>
        place && Math.abs(place.lat - lat) < 1e-6 && Math.abs(place.lng - lng) < 1e-6;
      if (
        saved?.coords?.length >= 2 &&
        (saved.profile ?? 'driving') === profile &&
        matches(saved.from, from) &&
        matches(saved.to, to)
      )
        return res.json(saved.coords);
    }
    if (!online || (from[0] === to[0] && from[1] === to[1])) return res.status(204).end();
    const key = JSON.stringify(params);
    if (!pending.has(key)) {
      const wait = Math.max(0, nextStart - Date.now());
      if (wait > 30_000) return res.sendStatus(429);
      nextStart = Date.now() + wait + interval;
      const task = delay(wait)
        .then(async () => {
          const coords = await lookup(parsed.data, fetchUpstream);
          if (!coords) return null;
          const body = JSON.stringify(coords);
          if (tripId) save.run(...params, deflateSync(body), tripId, fromEventId, tripId, toEventId);
          return body;
        })
        .finally(() => pending.delete(key));
      pending.set(key, task);
    }
    try {
      const body = await pending.get(key);
      if (!body) return res.status(204).end();
      res.type('json').send(body);
    } catch {
      res.status(502).json({ error: 'Could not load a road route' });
    }
  });
}
