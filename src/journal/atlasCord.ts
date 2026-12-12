import L from 'leaflet';

// A short repeating sheen across the cord suggests twisted strands. Share
// paint servers between nearby angles, including when the map is redrawn.
function strandPaint(svg: SVGSVGElement, angle: number) {
  const direction = (Math.round((angle * 12) / Math.PI) + 12) % 12;
  const id = 'strand-' + L.stamp(svg) + '-' + direction;
  if (!svg.querySelector('#' + id)) {
    const paint = L.SVG.create('linearGradient');
    paint.id = id;
    paint.setAttribute('gradientUnits', 'userSpaceOnUse');
    paint.setAttribute('spreadMethod', 'repeat');
    paint.setAttribute('gradientTransform', 'rotate(' + (direction * 15 + 32) + ')');
    paint.setAttribute('x2', '3.2');
    const shades = ['#cb1921', '#ee3434', '#ff5545', '#e22a2b', '#cb1921'];
    shades.forEach((color, i) => {
      const stop = L.SVG.create('stop');
      stop.setAttribute('offset', String(i / (shades.length - 1)));
      stop.setAttribute('stop-color', color);
      paint.append(stop);
    });
    svg.prepend(paint);
  }
  return 'url(#' + id + ')';
}

// Draw both passes on Leaflet's renderer so the underside and the lit
// strands move as one during a flight. Gravity adds slack across wide spans.
export function addCord(
  layer: L.LayerGroup,
  map: L.Map,
  from: L.LatLngTuple,
  to: L.LatLngTuple,
  active: boolean,
  zoom = map.getZoom(),
) {
  // During a return flight, measure slack at the destination scale.
  const a = map.project(from, zoom);
  const b = map.project(to, zoom);
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const sag = Math.min(22, Math.abs(dx) * 0.065);
  const path = Array.from({ length: 9 }, (_, i) => {
    const t = i / 8;
    return map.unproject([a.x + t * dx, a.y + t * dy + 4 * sag * t * (1 - t)], zoom);
  });
  const width = (map.getSize().x < 650 ? 3.1 : 4.4) + (active ? 1 : 0);
  const underside = L.polyline(path, {
    className: 'cord-underlay',
    color: '#93101b',
    weight: width,
    smoothFactor: 0.25,
    interactive: false,
  }).addTo(layer);
  const svg = (underside.getElement() as SVGPathElement).ownerSVGElement!;
  const color = strandPaint(svg, Math.atan2(dy, dx));
  return L.polyline(path, {
    className: 'atlas-cord' + (active ? ' active-cord' : ''),
    color,
    weight: width * 0.74,
    smoothFactor: 0.25,
  }).addTo(layer);
}
