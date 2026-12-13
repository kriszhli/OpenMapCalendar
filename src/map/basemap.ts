import L from 'leaflet';
import { AtlasTiles } from './smoothProjection';
import './basemap.css';

const attribution =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>';

export const maxNativeZoom = 18;

// Both map views use the original CARTO base and transparent place-label tiles.
export function addCalendarBasemap(map: L.Map, options?: { voyager: boolean }) {
  // The atlas can magnify the last available tile while vector routes and
  // photos continue to separate. Never ask the proxy for unsupported levels.
  const zoom = { maxZoom: options ? map.getMaxZoom() : 20, maxNativeZoom, updateWhenZooming: !options };
  const style = () => (document.documentElement.dataset.theme === 'bright' ? 'light' : 'dark');
  const url = (theme: string, layer: string) => `/api/maps/carto/tiles/${theme}_${layer}/{z}/{x}/{y}{r}.png`;
  const original = L.layerGroup();
  const voyager = new AtlasTiles('/api/maps/carto/tiles/voyager/{z}/{x}/{y}{r}.png', { attribution, ...zoom });
  let theme = style();
  function setOriginalTiles() {
    original.clearLayers();
    const base = new AtlasTiles(url(theme, 'nolabels'), { attribution, ...zoom, zIndex: 1 });
    original.addLayer(base);
    original.addLayer(new AtlasTiles(url(theme, 'only_labels'), { ...zoom, zIndex: 2 }));
    return base;
  }
  const base = setOriginalTiles();
  const useVoyager = options?.voyager ?? localStorage.getItem('calendar-basemap') === 'voyager';
  // Crossfade the first field of tiles together so the offline coastlines
  // don't turn into a checkerboard as individual requests complete.
  const first = useVoyager ? voyager : base;
  const reveal = () => map.getContainer().classList.add('tiles-ready');
  const fallback = options ? window.setTimeout(reveal, 1800) : undefined;
  if (options) first.once('load', reveal);
  (useVoyager ? voyager : original).addTo(map);
  map.getContainer().classList.toggle('voyager-basemap', useVoyager);
  const control = options
    ? null
    : L.control.layers({ 'Original CARTO': original, Voyager: voyager }, {}, { position: 'topleft' }).addTo(map);
  const changeLayer = (event: L.LayersControlEvent) => {
    const selected = event.layer === voyager;
    localStorage.setItem('calendar-basemap', selected ? 'voyager' : 'original');
    map.getContainer().classList.toggle('voyager-basemap', selected);
  };
  if (control) map.on('baselayerchange', changeLayer);
  const observer = new MutationObserver(() => {
    const next = style();
    if (next === theme) return;
    theme = next;
    setOriginalTiles();
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  const disconnect = () => observer.disconnect();
  map.once('unload', disconnect);
  return () => {
    window.clearTimeout(fallback);
    first.off('load', reveal);
    map.getContainer().classList.remove('tiles-ready');
    disconnect();
    map.off('unload', disconnect);
    map.off('baselayerchange', changeLayer);
    control?.remove();
    original.remove();
    voyager.remove();
    map.getContainer().classList.remove('voyager-basemap');
  };
}
