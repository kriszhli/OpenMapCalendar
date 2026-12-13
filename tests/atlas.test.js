import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import test from 'node:test';
import {
  nearestStops,
  routeCopies,
  routeScale,
  stackCover,
  zoomDestination,
} from '../src/journal/atlasProjection.ts';
import { connections, stops } from '../src/journal/model.ts';
import { printMoves, printTilt, retainPositions, spreadPrints, stackThreshold } from '../src/journal/printLayout.ts';
import { samples } from '../src/journal/samples.ts';

test('the atlas holds its current view between the two zoom thresholds', () => {
  let route = false;
  const modes = [2, 4.99, 5, 4.9, 5.01, 4.51, 4.5, 4.95, 14, 2].map((zoom) => {
    route = routeScale(zoom, route);
    return route;
  });
  assert.deepEqual(modes, [false, false, true, true, true, true, false, false, true, false]);
});

test('a gesture enters a route only on zoom-in and snaps back relative to its fitted size', () => {
  assert.equal(zoomDestination(2, 4.9, 2, false), null);
  assert.equal(zoomDestination(2, 3, 2, false, true), null);
  assert.equal(zoomDestination(2, 3.5, 2, false, true), 'trip');
  assert.equal(zoomDestination(4.9, 5, 2, false), 'trip');
  assert.equal(zoomDestination(8, 7, 2, false), null);
  assert.equal(zoomDestination(5, 4.5, 2, false), 'global');
  assert.equal(zoomDestination(2, 1.5, 2, false), 'global');

  for (const fit of [6.4, 7.3, 8.4, 9.8]) {
    assert.equal(zoomDestination(fit, fit - 1, fit, true), null);
    assert.equal(zoomDestination(fit + 3, fit, fit, true), null);
    assert.equal(zoomDestination(fit, fit - 1.5, fit, true), 'global');
    assert.equal(zoomDestination(fit - 2, fit, fit, true), null);
  }
  assert.equal(zoomDestination(6, 4.5, 2, true), 'global');
  assert.equal(zoomDestination(15, 11, 15, true), null);
  assert.equal(zoomDestination(15, 10, 15, true), 'global');
});

test('a shared stack opens the trip with the most local photos and keeps ties stable', () => {
  const points = samples.flatMap(stops);
  const bay = points.filter((s) => s.place.lng < -121 && s.place.lng > -123);
  const europe = points.filter((s) => s.place.lat > 38 && Math.abs(s.place.lng) < 15);
  assert.equal(stackCover(bay).trip.id, 'bay-area');
  assert.equal(stackCover(europe).trip.id, 'italy');
  const [first, second] = europe;
  assert.equal(stackCover([first, second]), first);
  assert.equal(stackCover([second, first]), second);
  assert.equal(stackCover([{ ...first, photos: [] }, second]), second);
  assert.equal(stackCover(bay.map((s) => ({ ...s, photos: [] }))).trip.id, 'bay-area');
});

test('a small zoom reversal does not keep splitting and rejoining the same two pins', () => {
  let together;
  const grouped = [0.96, 1.02, 0.99, 1.12, 1.02, 0.97, 0.89, 1.03].map((distance) => {
    together = distance < stackThreshold(together);
    return together;
  });
  assert.deepEqual(grouped, [true, true, true, false, false, false, true, true]);
});

test('a new stack can take a spare slot without shifting the original print relative to its pin', () => {
  const anchors = [{ x: 300, y: 180 }, { x: 500, y: 180 }];
  const spare = { x: 440, y: 320 };
  const positions = retainPositions(anchors, [{ x: -115, y: 5 }, undefined], {
    width: 100,
    centers: [spare, { x: 200, y: 186 }],
  });
  assert.deepEqual(positions, [{ x: 185, y: 185 }, spare]);

  // An old offset is disposable if the new pin would be hidden under it.
  const clear = [{ x: 190, y: 180 }, { x: 620, y: 180 }];
  assert.deepEqual(retainPositions(anchors, [{ x: 180, y: 0 }, undefined], {
    width: 100, centers: [...clear],
  }), clear);
});

test('regrouping Bay Area photos keeps their individual angles', () => {
  const photos = stops(samples.find((trip) => trip.id === 'bay-area')).flatMap((s) => s.photos);
  const tilts = new Map(photos.map(({ id }) => [id, printTilt(id)]));
  assert.ok(new Set(tilts.values()).size > 1);
  for (const { id } of photos.reverse()) {
    assert.equal(printTilt(id), tilts.get(id));
    assert.ok(Math.abs(printTilt(id)) <= 5);
  }
});

test('prints split from and merge into the stack owning each photo', () => {
  const stack = { cover: 'pier', ids: ['pier', 'skyline', 'return'] };
  const singles = stack.ids.map((id) => ({ cover: id, ids: [id] })).reverse();
  const out = printMoves([stack], singles);
  assert.deepEqual(
    out.map((m) => m.kind),
    ['split', 'split', 'move'],
  );
  assert.ok(out.every((m) => m.from === stack));
  const back = printMoves(singles, [stack]);
  assert.deepEqual(
    back.map((m) => m.kind),
    ['move', 'merge', 'merge'],
  );
  assert.ok(back.every((m) => m.to === stack));

  // A reversal before the tuck finishes resumes from the moving paper.
  const halfMerged = singles[0];
  const reversed = printMoves([stack, halfMerged], singles);
  assert.equal(reversed[0].from, halfMerged);
  assert.equal(reversed[0].kind, 'move');
});

test('a changed grouping can release one cover and absorb another in a single frame', () => {
  const before = [
    { cover: 'a', ids: ['a', 'b'] },
    { cover: 'c', ids: ['c'] },
  ];
  const after = [
    { cover: 'b', ids: ['b', 'c'] },
    { cover: 'a', ids: ['a'] },
  ];
  const moves = printMoves(before, after);
  assert.deepEqual(
    moves.map(({ from, to, kind }) => [from.cover, to.cover, kind]),
    [
      ['a', 'b', 'split'],
      ['a', 'a', 'move'],
      ['c', 'b', 'merge'],
    ],
  );
  assert.deepEqual(printMoves(before, [{ cover: 'd', ids: ['d'] }]), []);
});

test('the Bay Area sample closes its loop with continuous offline walking and driving paths', async () => {
  const trip = samples.find((t) => t.id === 'bay-area');
  const pins = stops(trip);
  const legs = connections(pins);
  assert.equal(pins.length, 18);
  assert.deepEqual(pins[0].place, pins.at(-1).place);
  assert.notEqual(pins[0].key, pins.at(-1).key);
  assert.equal(legs.length, pins.length - 1);
  assert.deepEqual(new Set(legs.map((leg) => leg.mode)), new Set(['walking', 'driving']));
  for (const leg of legs) {
    assert.ok(leg.minutes > 0);
    const path = leg.road.cached;
    assert.ok(path.length > 2);
    assert.equal(await leg.road.load(), path);
    assert.deepEqual(path[0], [leg.from.place.lat, leg.from.place.lng]);
    assert.deepEqual(path.at(-1), [leg.to.place.lat, leg.to.place.lng]);
  }
});

test('sample stacks have unique photo IDs, local thumbnails and originals, and no inter-trip legs', () => {
  const pins = samples.flatMap(stops);
  const photos = pins.flatMap((stop) => stop.photos);
  assert.equal(new Set(photos.map((p) => p.id)).size, photos.length);
  assert.equal(connections(pins).length, pins.length - samples.length);
  const bay = pins.filter((s) => s.trip.id === 'bay-area');
  assert.equal(bay.flatMap((s) => s.photos).length, 22);
  assert.ok(bay.some((s) => s.photos.length > 1));
  for (const { thumb, url } of photos) {
    assert.ok(existsSync('public' + thumb), thumb);
    assert.ok(existsSync('public' + url), url);
  }
});

test('the pins and the route stay together when the map wraps across the Pacific', () => {
  const stops = [{ place: { lat: 20, lng: 177 } }, { place: { lat: 21, lng: -179 } }];
  const geometry = [
    [20, 177],
    [20.5, 179],
    [21, -179],
  ];
  const east = [
    [20, 177],
    [20.5, 179],
    [21, 181],
  ];
  const west = [
    [20, -183],
    [20.5, -181],
    [21, -179],
  ];
  assert.deepEqual(routeCopies(geometry, 0), [east, west]);
  assert.deepEqual(routeCopies(geometry, 180), [east]);
  assert.deepEqual(routeCopies(geometry, -180), [west]);
  for (const center of [-180, 0, 180, 540]) {
    const pins = nearestStops(stops, center);
    const lines = routeCopies(geometry, center);
    assert.equal(lines[0][0][1], pins[0].place.lng);
    assert.equal(lines.at(-1).at(-1)[1], pins[1].place.lng);
  }
  assert.equal(stops[1].place.lng, -179);
  assert.equal(geometry[2][1], -179);
});

test('prints from the same stop leave room for the time and for each other', () => {
  for (const [width, height] of [
    [350, 650],
    [1350, 712],
  ]) {
    const pin = { x: width / 2, y: height / 2 };
    const { centers, width: size } = spreadPrints([pin, pin, pin], width, height, 164);
    assert.equal(centers.length, 3);
    for (const [i, { x, y }] of centers.entries()) {
      assert.ok(x >= size / 2 && x <= width - size / 2);
      assert.ok(y >= size * 0.56 && y <= height - size * 0.56);
      assert.ok(Math.abs(x - pin.x) >= size / 2 + 70 || Math.abs(y - pin.y) >= size * 0.56 + 16);
      for (const other of centers.slice(i + 1)) {
        assert.ok(Math.abs(x - other.x) >= size || Math.abs(y - other.y) >= size * 1.12);
      }
    }
  }
});

test('large stacks extend into pannable rows without losing any photographs', () => {
  const anchors = Array(60).fill({ x: 130, y: 120 });
  const { centers, width } = spreadPrints(anchors, 260, 240, 90);
  assert.ok(width >= 64);
  assert.equal(new Set(centers.map(({ x, y }) => [x, y].join(','))).size, anchors.length);
});

test('photo placement protects the travel mode between pins', () => {
  const label = { x: 200, y: 370 };
  const { width, centers } = spreadPrints(
    [
      { x: 145, y: 207 },
      { x: 223, y: 539 },
    ],
    350,
    656,
    112,
    [label],
  );
  for (const point of centers) {
    assert.ok(
      Math.abs(point.x - label.x) > width / 2 + 25 || Math.abs(point.y - label.y) > width * 0.56 + 12,
    );
  }
});
