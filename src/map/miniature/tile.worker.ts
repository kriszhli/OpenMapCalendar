import { decodeTile } from './geometry';
import { tileUrl, type Tile } from './tiles';

const requests = new Map<string, AbortController>();
const options = { credentials: 'omit', referrerPolicy: 'no-referrer' } as const;
const source = fetch('https://tiles.openfreemap.org/planet', {
  ...options,
  signal: AbortSignal.timeout(8000),
})
  .then((response) => response.json())
  .then((data) => data.tiles[0] as string)
  .catch(() => '');

self.onmessage = async ({ data }: MessageEvent<{ key: string; tile?: Tile }>) => {
  const { key, tile } = data;
  requests.get(key)?.abort();
  if (!tile) return;
  const controller = new AbortController();
  requests.set(key, controller);
  try {
    const url = tileUrl(await source, tile);
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]);
    const response = await fetch(url, { ...options, signal });
    if (!response.ok) throw new Error();
    const geometry = decodeTile(await response.arrayBuffer(), tile.y);
    self.postMessage({ key, geometry }, { transfer: Object.values(geometry).map((array) => array.buffer) });
  } catch {
    if (!controller.signal.aborted) self.postMessage({ key, error: true });
  } finally {
    if (requests.get(key) === controller) requests.delete(key);
  }
};
