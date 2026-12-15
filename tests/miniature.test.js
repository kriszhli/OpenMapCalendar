import assert from 'node:assert/strict';
import test from 'node:test';
import { PbfWriter } from 'pbf';
import { Vector2 } from 'three';
import { decodeTile, polygon } from '../src/map/miniature/geometry.ts';
import { tileMeters, tileUrl, visibleTiles, world } from '../src/map/miniature/tiles.ts';

test('the tilted viewport extends north and south and stays bounded at the poles', () => {
  const center = { x: 1.5, y: 2.5 };
  const tiles = visibleTiles(center, 512, 800, 1024);
  assert.deepEqual(
    tiles.map((t) => t.y),
    [2, 1, 3],
  );
  assert.deepEqual(visibleTiles(center, 800, 800, 1), []);
  const polar = visibleTiles({ x: 0, y: 0 }, 6400, 3200, 512);
  assert.equal(polar.length, 16);
  assert.ok(polar.every((t) => t.y >= 0));
  assert.ok(polar.some((t) => t.x === -1));
});

test('only the tile request wraps at the date line and it stays on OpenFreeMap', () => {
  const base = 'https://tiles.openfreemap.org/planet/20261122_124456_pt/';
  const template = base + '{z}/{x}/{y}.pbf';
  assert.equal(tileUrl(template, { x: -1, y: 14 }), base + '14/16383/14.pbf');
  assert.equal(tileUrl(template, { x: world, y: 14 }), base + '14/0/14.pbf');
  assert.throws(() => tileUrl(template.replace('.org', '.org.example.net'), { x: 0, y: 0 }));
});

test('a courtyard leaves a hole in the roof and has walls down to the raised base', () => {
  const square = (a, b) =>
    [
      [a, a],
      [a, b],
      [b, b],
      [b, a],
      [a, a],
    ].map(([x, y]) => new Vector2(x, y));
  const coords = [];
  polygon(coords, [square(0, 10), square(2, 8)], 12, 3);
  let area = 0;
  let walls = 0;
  for (let i = 0; i < coords.length; i += 9) {
    const [x, y, z, u, v, w, a, b, c] = coords.slice(i, i + 9);
    if (z === w && w === c) {
      assert.equal(z, 12);
      area += ((u - x) * (b - y) - (a - x) * (v - y)) / 2;
    } else {
      assert.deepEqual([Math.min(z, w, c), Math.max(z, w, c)], [3, 12]);
      walls++;
    }
  }
  assert.equal(area, 64);
  assert.equal(walls, 16);
});

// A tiny in-memory Mapbox vector tile keeps the decoder test independent
// of provider updates and network access.
function footprint(attributes) {
  const pbf = new PbfWriter();
  pbf.writeMessage(3, (_, layer) => {
    layer.writeVarintField(15, 2);
    layer.writeStringField(1, 'building');
    const tags = [];
    Object.entries(attributes).forEach(([key, value], i) => {
      layer.writeStringField(3, key);
      layer.writeMessage(4, (n, record) => record.writeVarintField(5, n), value);
      tags.push(i, i);
    });
    layer.writeMessage(2, (_, feature) => {
      feature.writePackedVarint(2, tags);
      feature.writeVarintField(3, 3);
      // Move to the origin, draw three sides of a 16-unit square, close.
      feature.writePackedVarint(4, [9, 0, 0, 26, 32, 0, 0, 32, 31, 0, 15]);
    });
  });
  return pbf.finish().slice().buffer;
}

test('the decoder scales real elevations with latitude and omits hidden or degenerate footprints', () => {
  for (const row of [8192, 6331]) {
    const tile = decodeTile(footprint({ render_height: 20, render_min_height: 4 }), row);
    const z = tile.buildings.filter((_, i) => i % 3 === 2);
    assert.ok(Math.abs(Math.min(...z) * tileMeters(row) - 4) < 0.001);
    assert.ok(Math.abs(Math.max(...z) * tileMeters(row) - 20) < 0.001);
    assert.equal(tile.streets.length, 0);
  }
  assert.equal(decodeTile(footprint({ hide_3d: 1 }), 0).buildings.length, 0);
  assert.equal(decodeTile(footprint({ render_height: 0 }), 0).buildings.length, 0);
  assert.equal(decodeTile(new ArrayBuffer(0), 0).buildings.length, 0);
});
