import assert from 'node:assert/strict';
import test from 'node:test';
import { nearestStops, routeCopies } from '../src/journal/atlasProjection.ts';
import { spreadPrints } from '../src/journal/printLayout.ts';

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
