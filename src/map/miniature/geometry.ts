import { classifyRings, VectorTile, type VectorTileFeature } from '@mapbox/vector-tile';
import { PbfReader } from 'pbf';
import { ShapeUtils, Vector2 } from 'three';
import { tileMeters } from './tiles.ts';

type Rings = ReturnType<VectorTileFeature['loadGeometry']>;
export type Surface = 'buildings' | 'streets' | 'water' | 'parks';
export type ModelTile = Record<Surface, Float32Array>;

// Coordinates are local to one tile, east / north / up. Keep courtyard
// holes in the roof and wind the inner walls in the opposite direction.
export function polygon(out: number[], rings: Vector2[][], roof: number, base = roof) {
  const [outer, ...holes] = rings;
  const faces = ShapeUtils.triangulateShape(outer, holes);
  const points = rings.flat();
  for (const face of faces) {
    for (const i of face) out.push(points[i].x, points[i].y, roof);
  }
  if (roof <= base) return;
  for (const ring of rings) {
    const clockwise = ShapeUtils.isClockWise(ring);
    if (clockwise !== (ring === outer)) ring.reverse();
    let a = ring[ring.length - 1];
    for (const b of ring) {
      out.push(a.x, a.y, base, a.x, a.y, roof, b.x, b.y, roof);
      out.push(b.x, b.y, roof, b.x, b.y, base, a.x, a.y, base);
      a = b;
    }
  }
}

function street(out: number[], lines: Rings, extent: number, width: number) {
  for (const line of lines) {
    for (let i = 1; i < line.length; i++) {
      const a = line[i - 1],
        b = line[i];
      const dx = b.x - a.x,
        dy = a.y - b.y;
      const length = Math.hypot(dx, dy);
      if (!length) continue;
      const x = (width * dx) / (2 * length),
        y = (width * dy) / (2 * length);
      const ax = a.x / extent - x * 0.4,
        ay = -a.y / extent - y * 0.4;
      const bx = b.x / extent + x * 0.4,
        by = -b.y / extent + y * 0.4;
      const z = 0.00015;
      out.push(ax + y, ay - x, z, bx + y, by - x, z, bx - y, by + x, z);
      out.push(bx - y, by + x, z, ax - y, ay + x, z, ax + y, ay - x, z);
    }
  }
}

const roadWidths = new Map(
  Object.entries({
    motorway: 14,
    trunk: 13,
    primary: 12,
    secondary: 10,
    tertiary: 9,
    minor: 7,
    service: 4,
    path: 2,
    pedestrian: 5,
    track: 3,
    bridge: 8,
  }),
);

export function decodeTile(bytes: ArrayBuffer, y: number): ModelTile {
  const { layers } = new VectorTile(new PbfReader(new Uint8Array(bytes)));
  const meters = tileMeters(y);
  const buildings: number[] = [],
    streets: number[] = [],
    parks: number[] = [],
    water: number[] = [];
  for (const name of ['water', 'landcover', 'transportation', 'building']) {
    const layer = layers[name];
    if (!layer) continue;
    for (let i = 0; i < layer.length; i++) {
      const feature = layer.feature(i);
      const { extent, properties: props } = feature;
      if (name === 'transportation') {
        const width = roadWidths.get(String(props.class));
        if (width && props.brunnel !== 'tunnel' && feature.type === 2)
          street(streets, feature.loadGeometry(), extent, width / meters);
        continue;
      }
      if (feature.type !== 3 || props.hide_3d) continue;
      if (name === 'landcover' && !['grass', 'wood', 'farmland', 'scrub'].includes(String(props.class)))
        continue;
      const building = name === 'building';
      const top = building ? Number(props.render_height ?? 6) / meters : name === 'water' ? 0.0001 : 0.00005;
      const base = building ? Math.max(0, Number(props.render_min_height ?? 0)) / meters : top;
      if (!Number.isFinite(top + base) || (building && top <= base)) continue;
      for (const rings of classifyRings(feature.loadGeometry())) {
        const shape = rings.map((ring) => ring.map((p) => new Vector2(p.x / extent, -p.y / extent)));
        polygon(building ? buildings : name === 'water' ? water : parks, shape, top, base);
      }
    }
  }
  return {
    buildings: new Float32Array(buildings),
    streets: new Float32Array(streets),
    water: new Float32Array(water),
    parks: new Float32Array(parks),
  };
}
