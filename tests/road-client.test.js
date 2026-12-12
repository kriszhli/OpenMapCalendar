import assert from 'node:assert/strict';
import test from 'node:test';
import { roadRoute } from '../src/map/roadRoutes.ts';

const from = { lat: 37.827, lng: -122.481, name: 'Start' };
const to = { lat: 37.81, lng: -122.477, name: 'End' };
const coords = [
  [from.lat, from.lng],
  [to.lat, to.lng],
];
const plan = (changes = {}) => roadRoute('trip', from, to, 'start', { id: 'end', ...changes });

test('road selection respects deliberate schematic, hidden and public transit choices', () => {
  assert.equal(plan().profile, 'driving');
  assert.equal(plan({ transport: 'walking' }).profile, 'walking');
  assert.equal(plan({ transport: 'bicycling' }).profile, 'bicycling');
  assert.equal(plan({ routeMode: 'simple' }), null);
  assert.equal(plan({ routeMode: 'hidden' }), null);
  assert.equal(plan({ transport: 'transit', routeMode: 'precise' }), null);
  assert.equal(roadRoute('trip', from, from, 'start', { id: 'end' }), null);
});

test('a legacy driving path cannot become a walking path or be used in reverse', () => {
  const preciseRouteCache = { from, to, coords };
  assert.equal(plan({ preciseRouteCache }).cached, coords);
  assert.equal(plan({ preciseRouteCache, transport: 'walking' }).cached, undefined);
  assert.equal(plan({ preciseRouteCache: { from: to, to: from, coords } }).cached, undefined);
});

test('redrawing a route shares the in-flight request and reuses the result', async (t) => {
  const send = t.mock.method(globalThis, 'fetch', async () => Response.json(coords));
  await Promise.all([plan().load(), plan().load()]);
  assert.deepEqual(plan().cached, coords);
  assert.equal(send.mock.callCount(), 1);
  assert.equal(plan({ transport: 'walking' }).cached, undefined);
  const [url, opts] = send.mock.calls[0].arguments;
  assert.equal(url, '/api/maps/route');
  assert.deepEqual(JSON.parse(opts.body), {
    tripId: 'trip',
    fromEventId: 'start',
    toEventId: 'end',
    profile: 'driving',
    from: coords[0],
    to: coords[1],
  });
});
