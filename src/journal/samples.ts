import type { Trip, Visit } from './model';
import paths from './sample-routes.json' with { type: 'json' };

// A read-only journal for an empty library. Its routes use the same stops and dates as a saved trip.
function visit(
  photo: string,
  dayIndex: number,
  hour: number,
  name: string,
  lat: number,
  lng: number,
  title: string,
  description: string,
  transport?: Visit['transport'],
): Visit {
  const url = '/samples/' + photo + '.jpg';
  return {
    id: photo,
    dayIndex,
    title,
    description,
    transport,
    routeMode: transport ? 'precise' : 'simple',
    color: '#aa503d',
    startMinutes: hour * 60,
    endMinutes: (hour + 1) * 60,
    location: { name, lat, lng },
    photos: { location: [{ id: photo, thumb: url, url }] },
  };
}

export const samples: Trip[] = [
  {
    id: 'world',
    name: 'Around the world',
    startDate: '2025-10-01',
    endDate: '2025-10-27',
    events: [
      visit(
        'san-francisco',
        0,
        7,
        'San Francisco',
        37.827,
        -122.481,
        'Sunrise at Battery Spencer',
        'We had the lookout to ourselves for about five minutes.',
      ),
      visit(
        'golden-gate',
        0,
        10,
        'Fort Point',
        37.81,
        -122.477,
        'Under the Golden Gate',
        'A little sailboat slipped under the bridge.',
        'walking',
      ),
      visit(
        'machu-picchu',
        4,
        8,
        'Machu Picchu',
        -13.163,
        -72.545,
        'Early entry to the citadel',
        'By the time we reached the last steps, the mist had lifted.',
      ),
      visit(
        'lisbon',
        9,
        11,
        'Lisbon',
        38.713,
        -9.13,
        'A tram through Alfama',
        'The sound of the bell around the corner, then that flash of yellow.',
      ),
      visit(
        'cape-town',
        13,
        16,
        'Cape Town',
        -33.924,
        18.424,
        'An afternoon by the mountain',
        'We watched the clouds spill slowly over the ridge.',
      ),
      visit(
        'kyoto',
        20,
        17,
        'Kyoto',
        34.998,
        135.78,
        'Dusk in Higashiyama',
        'Lanterns were coming on as we walked down the hill.',
      ),
      visit(
        'sydney',
        25,
        18,
        'Sydney',
        -33.857,
        151.215,
        'Sunset on the harbour',
        'One last ferry ride before heading home.',
      ),
    ],
  },
  {
    id: 'italy',
    name: 'Italian summer',
    startDate: '2025-06-08',
    endDate: '2025-06-14',
    events: [
      visit(
        'liguria',
        0,
        10,
        'Cinque Terre',
        44.107,
        9.728,
        'The path above Manarola',
        'We stayed on the rocks until the tide came in.',
      ),
      visit(
        'lake-como',
        3,
        14,
        'Lake Como',
        46.01,
        9.284,
        'The drive to Varenna',
        'We followed the lake road to Varenna and caught the ferry across for lunch.',
        'driving',
      ),
    ],
  },
];

// OSRM paths are keyed by arrival stop. The samples never need an online routing request.
const roads: Record<string, number[][]> = {
  'golden-gate': paths.walk,
  'lake-como': paths.drive,
};
for (const { events } of samples) {
  events.forEach((stop, i) => {
    if (!i || !stop.transport || stop.transport === 'transit') return;
    stop.preciseRouteCache = {
      from: events[i - 1].location!,
      to: stop.location!,
      profile: stop.transport,
      coords: roads[stop.id] as [number, number][],
    };
  });
}
