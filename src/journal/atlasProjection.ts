import type { Stop } from './model';

type Coordinate = [number, number];

// A small overlap keeps a slow pinch near the boundary from repeatedly
// switching between street tiles and the global photo board.
export function routeScale(zoom: number, wasRoute: boolean) {
  return wasRoute ? zoom > 4.5 : zoom >= 5;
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
