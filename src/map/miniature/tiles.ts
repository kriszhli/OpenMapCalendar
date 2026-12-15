// OpenFreeMap includes its most detailed building geometry at level 14.
// The atlas uses 256 px tiles. Overzoom that geometry, never request z15+.
export const tileLevel = 14;
export const world = 2 ** tileLevel;
export const pitch = Math.PI * 0.28;
export const streetZoom = 15;
export const entryZoom = 16.75;

export interface Tile {
  x: number;
  y: number;
}

export function tileMeters(y: number) {
  return 40075016.686 / (world * Math.cosh(Math.PI * (1 - (2 * (y + 0.5)) / world)));
}

export function tileUrl(template: string, { x, y }: Tile) {
  // Never follow an external host supplied in remote TileJSON.
  if (!/^https:\/\/tiles\.openfreemap\.org\/planet\/(?:[\w-]+\/)?\{z\}\/\{x\}\/\{y\}\.pbf$/.test(template))
    throw new Error('Unsupported OpenFreeMap source');
  return template
    .replace('{z}', String(tileLevel))
    .replace('{x}', String(((x % world) + world) % world))
    .replace('{y}', String(y));
}

// Coordinates are unwrapped so the two sides of the date line stay adjacent.
export function visibleTiles(center: Tile, width: number, height: number, pixels: number) {
  if (pixels < 256 || !Number.isFinite(center.x + center.y)) return [];
  const dx = width / (2 * pixels);
  const dy = height / (2 * pixels * Math.cos(pitch));
  const tiles: Tile[] = [];
  const left = Math.floor(center.x - dx);
  const top = Math.max(0, Math.floor(center.y - dy));
  for (let y = top; y <= Math.min(world - 1, center.y + dy + 0.12); y++) {
    for (let x = left; x <= center.x + dx; x++) tiles.push({ x, y });
  }
  const distance = ({ x, y }: Tile) => (x + 0.5 - center.x) ** 2 + (y + 0.5 - center.y) ** 2;
  return tiles.sort((a, b) => distance(a) - distance(b)).slice(0, 16);
}
