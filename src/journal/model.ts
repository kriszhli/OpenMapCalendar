import { roadRoute } from '../map/roadRoutes.ts';
import type { LocationData, TimeBlock } from '../types';
import { minutesToTime } from '../types.ts';

type Endpoint = 'location' | 'destination';
export interface Photo {
  id: string;
  thumb: string;
  url: string;
}
export interface Visit extends TimeBlock {
  photoOnlyEndpoints?: Endpoint[];
  photos: Partial<Record<Endpoint, Photo[]>>;
}
export interface Trip {
  id: string;
  name: string;
  startDate: string;
  endDate: string;
  events: Visit[];
}
export interface Stop {
  key: string;
  trip: Trip;
  event: Visit;
  endpoint: Endpoint;
  place: LocationData;
  photos: Photo[];
  time: string;
}
export interface Leg {
  from: Stop;
  to: Stop;
  depart: string;
  arrive: string;
  mode?: TimeBlock['transport'];
  minutes: number;
  road: ReturnType<typeof roadRoute>;
}

export function stops(trip: Trip): Stop[] {
  return trip.events.flatMap((event) =>
    (['location', 'destination'] as const).flatMap((endpoint) => {
      const place = event[endpoint];
      return place
        ? [
            {
              key: JSON.stringify([trip.id, event.id, endpoint]),
              trip,
              event,
              endpoint,
              place,
              photos: event.photos[endpoint] || [],
              time: minutesToTime(endpoint === 'location' ? event.startMinutes : event.endMinutes),
            },
          ]
        : [];
    }),
  );
}
export function connections(points: Stop[]): Leg[] {
  const result: Leg[] = [];
  for (let i = 1; i < points.length; i++) {
    const from = points[i - 1],
      to = points[i];
    // All-trips views concatenate itineraries. Never connect two trips.
    if (from.trip.id !== to.trip.id) continue;
    const same = from.event.id === to.event.id;
    const road = roadRoute(to.trip.id, from.place, to.place, from.event.id, to.event);
    const depart = same ? from.event.startMinutes : from.event.endMinutes;
    const arrive = to.endpoint === 'destination' ? to.event.endMinutes : to.event.startMinutes;
    result.push({
      from,
      to,
      depart: minutesToTime(depart),
      arrive: minutesToTime(arrive),
      mode: to.event.transport || road?.profile,
      minutes: (to.event.dayIndex - from.event.dayIndex) * 1440 + arrive - depart,
      road,
    });
  }
  return result;
}
export function dateLabel(iso: string, options: Intl.DateTimeFormatOptions) {
  return new Date(iso + 'T12:00:00').toLocaleDateString('en-US', options);
}
export function dayLabel(
  trip: Pick<Trip, 'startDate'>,
  index: number,
  format: Intl.DateTimeFormatOptions = {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
  },
) {
  const date = new Date(trip.startDate + 'T12:00:00');
  date.setDate(date.getDate() + index);
  return date.toLocaleDateString('en-US', format);
}
export function directions(leg: Leg) {
  const params = new URLSearchParams({
    api: '1',
    origin: `${leg.from.place.lat},${leg.from.place.lng}`,
    destination: `${leg.to.place.lat},${leg.to.place.lng}`,
  });
  if (leg.mode) params.set('travelmode', leg.mode);
  return 'https://www.google.com/maps/dir/?' + params;
}
