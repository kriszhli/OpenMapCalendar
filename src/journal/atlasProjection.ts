import type { Stop } from './model';

type Coordinate = [number, number];

const globalThreshold = 4.5;

// A small overlap keeps a slow pinch near the boundary from repeatedly
// switching between street tiles and the global photo board.
export function routeScale(zoom: number, wasRoute: boolean) {
  return wasRoute ? zoom > globalThreshold : zoom >= 5;
}

export function zoomDestination(
  from: number,
  zoom: number,
  fittedZoom: number,
  inTrip: boolean,
  overPin = false,
) {
  // A gesture directly over a photo or pin has an explicit target, even
  // on small screens where the world starts several levels farther out.
  const enter = routeScale(zoom, false) || (overPin && zoom >= fittedZoom + 1.5);
  if (zoom > from && !inTrip && enter) return 'trip';
  if (zoom >= from) return null;

  // A city loop becomes a tiny cluster long before a cross-country trip
  // does. Allow 1.5 levels beyond the fitted route, capped for single pins.
  if (inTrip) {
    const threshold = Math.max(globalThreshold, Math.min(10, fittedZoom - 1.5));
    return zoom <= threshold ? 'global' : null;
  }
  if (zoom < fittedZoom || (from > globalThreshold && zoom <= globalThreshold)) return 'global';
  return null;
}

// When trips overlap, use the same local majority for the visible cover
// and the itinerary. Keep the original order for ties.
export function stackCover(members: Stop[]) {
  const prints = members.filter((s) => s.photos.length);
  const candidates = prints.length ? prints : members;
  const counts = new Map<string, number>();
  for (const { trip, photos } of candidates) {
    counts.set(trip.id, (counts.get(trip.id) ?? 0) + Math.max(1, photos.length));
  }
  return candidates.reduce((best, stop) =>
    counts.get(stop.trip.id)! > counts.get(best.trip.id)! ? stop : best,
  );
}

export function worldIndex(lng: number, center: number) {
  return Math.round((center - lng) / 360);
}

// Move the display copies, never the source locations used for directions,
// database writes or matching the endpoints of a cached street route.
export function nearestStops(points: Stop[], center: number) {
  return points.map((stop) => {
    const shift = worldIndex(stop.place.lng, center) * 360;
    return shift ? { ...stop, place: { ...stop.place, lng: stop.place.lng + shift } } : stop;
  });
}

// Each segment follows the short way around the world. When the endpoints
// appear on opposite edges, draw the continuation at the other edge too.
export function routeCopies(geometry: Coordinate[], center: number) {
  let previous = center;
  const path = geometry.map(([lat, lng]): Coordinate => {
    previous = lng + 360 * worldIndex(lng, previous);
    return [lat, previous];
  });
  const shift = 360 * worldIndex(previous, center);
  return shift ? [path, path.map(([lat, lng]): Coordinate => [lat, lng + shift])] : [path];
}
