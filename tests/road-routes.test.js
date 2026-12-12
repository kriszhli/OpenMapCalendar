import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import express from 'express';
import { journalRoutes } from '../lib/journal-api.js';
import { openJournal } from '../lib/journal-db.js';
import { roadRoutes } from '../lib/road-routes.js';

const inbound = {
  tripId: 'trip',
  fromEventId: 'hotel',
  toEventId: 'walk',
  profile: 'walking',
  from: [40.75, -73.99],
  to: [40.76, -73.98],
};
const internal = { ...inbound, fromEventId: 'walk', from: inbound.to, to: [40.78, -73.97] };
const place = ([lat, lng]) => ({ lat, lng, name: 'Private place' });
const route = (coordinates) => Response.json({ code: 'Ok', routes: [{ geometry: { coordinates } }] });

async function fixture(t, fetchUpstream) {
  const dir = await mkdtemp(join(tmpdir(), 'openmapcalendar-routes-'));
  let server, journal;
  async function close() {
    if (server) await new Promise((resolve) => server.close(resolve));
    journal?.db.close();
  }
  t.after(async () => {
    await close();
    await rm(dir, { recursive: true, force: true });
  });
  async function start(online) {
    await close();
    journal = openJournal(dir, (state) => state);
    const app = express();
    app.use(express.json());
    journalRoutes(app, journal);
    roadRoutes(app, journal.db, { interval: 0, online, fetchUpstream });
    server = app.listen(0, '127.0.0.1');
    await once(server, 'listening');
  }
  await start(true);
  journal.save({
    id: 'trip',
    name: 'Private trip',
    revision: 1,
    updatedAt: '2026-01-01',
    state: {
      startDate: '2026-01-01',
      numDays: 2,
      events: {
        0: [
          { id: 'hotel', dayIndex: 0, startMinutes: 420, location: place(inbound.from) },
          {
            id: 'walk',
            dayIndex: 0,
            startMinutes: 540,
            location: place(internal.from),
            destination: place(internal.to),
          },
        ],
      },
    },
  });
  const post = (body) =>
    fetch(`http://127.0.0.1:${server.address().port}/api/maps/route`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  const index = (headers) => fetch(`http://127.0.0.1:${server.address().port}/api/atlas`, { headers });
  return { index, post, restartOffline: () => start(false), trip: () => journal.get('trip') };
}

test('road profiles send only coordinates to the router and convert GeoJSON to Leaflet order', async (t) => {
  const calls = [];
  const { post } = await fixture(t, async (url) => {
    calls.push(new URL(url));
    return route([
      [-73.99, 40.75],
      [-73.985, 40.751],
      [-73.98, 40.76],
    ]);
  });
  for (const [profile, mode] of [
    ['walking', 'foot'],
    ['bicycling', 'bike'],
    ['driving', 'car'],
  ]) {
    const response = await post({ ...inbound, profile });
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), [inbound.from, [40.751, -73.985], inbound.to]);
    const url = calls.at(-1);
    assert.equal(url.pathname, `/routed-${mode}/route/v1/driving/-73.99,40.75;-73.98,40.76`);
    assert.deepEqual(Object.fromEntries(url.searchParams), { overview: 'full', geometries: 'geojson' });
  }
  assert.equal(calls.length, 3);
});

test('inbound and within-event routes survive restart without changing calendar state', async (t) => {
  let calls = 0;
  const { post, index, restartOffline, trip } = await fixture(t, async () => {
    calls++;
    return calls === 1
      ? route([
          [-73.99, 40.75],
          [-73.98, 40.76],
        ])
      : route([
          [-73.98, 40.76],
          [-73.97, 40.78],
        ]);
  });
  const before = trip();
  const tag = (await index()).headers.get('etag');
  await Promise.all([post(inbound), post(inbound)]);
  await post(internal);
  await post(inbound);
  assert.equal(calls, 2);
  assert.equal((await index({ 'If-None-Match': tag })).status, 304);
  await restartOffline();
  for (const leg of [inbound, internal]) {
    assert.deepEqual(await (await post(leg)).json(), [leg.from, leg.to]);
  }
  assert.equal((await post({ ...inbound, from: inbound.to, to: inbound.from })).status, 204);
  assert.equal((await post({ ...inbound, profile: 'driving' })).status, 204);
  assert.equal(calls, 2);
  assert.deepEqual(trip(), before);
});

test('invalid requests never reach the router and failures do not poison the cache', async (t) => {
  const replies = [
    Response.json({ code: 'NoRoute' }, { status: 400 }),
    new Response('upstream error', { status: 503 }),
    route([
      [-73.99, 40.75],
      [-73.98, 100],
    ]),
    route([
      [-73.99, 40.75],
      [-73.98, 40.76],
    ]),
  ];
  const { post } = await fixture(t, async () => replies.shift());
  for (const invalid of [{ profile: 'transit' }, { from: [91, 0] }, { to: [0, -181] }]) {
    assert.equal((await post({ ...inbound, ...invalid })).status, 400);
  }
  assert.equal((await post({ ...inbound, to: inbound.from })).status, 204);
  assert.equal(replies.length, 4);
  for (const status of [204, 502, 502, 200]) assert.equal((await post(inbound)).status, status);
  assert.equal(replies.length, 0);
});
