import type { Photo, Trip, Visit } from './model';
import paths from './sample-routes.json' with { type: 'json' };
import bayRoutes from './bay-routes.json' with { type: 'json' };

// A read-only journal for an empty library. Its routes use the same stops and dates as a saved trip.
function visit(
  photo: string | Photo[],
  dayIndex: number,
  hour: number,
  name: string,
  lat: number,
  lng: number,
  title: string,
  description: string,
  transport?: Visit['transport'],
): Visit {
  let photos: Photo[];
  if (typeof photo === 'string') {
    const url = '/samples/' + photo + '.jpg';
    photos = [{ id: photo, thumb: url, url }];
  } else photos = photo;
  return {
    id: photos[0].id,
    dayIndex,
    title,
    description,
    transport,
    routeMode: transport ? 'precise' : 'simple',
    color: '#aa503d',
    startMinutes: hour * 60,
    endMinutes: (hour + 1) * 60,
    location: { name, lat, lng },
    photos: { location: photos },
  };
}

// Pin each visit at its road or path entrance. The first and last stops
// share Pier 7, but have different times, photos and IDs.
function bayStop(
  id: keyof typeof bayRoutes | 'pier',
  day: number,
  hour: number,
  name: string,
  title: string,
  note: string,
  mode: 'walking' | 'driving' = 'driving',
  extra?: string,
) {
  const [lat, lng] = id === 'pier' ? bayRoutes.ferry[0] : bayRoutes[id].at(-1)!;
  const photos = (extra ? [id, extra] : [id]).map((key) => {
    const file = '/samples/bay-area/' + key;
    return { id: key, thumb: file + '-thumb.webp', url: file + '.webp' };
  });
  return visit(photos, day, hour, name, lat, lng, title, note, id === 'pier' ? undefined : mode);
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
  {
    id: 'bay-area',
    name: 'Bay Area loop',
    startDate: '2025-09-18',
    endDate: '2025-09-21',
    events: [
      bayStop(
        'pier',
        0,
        6,
        'Pier 7',
        'First light on the Embarcadero',
        'We walked out to the last lamp, then turned around to see the city waking up.',
        'walking',
        'pier-end',
      ),
      bayStop(
        'ferry',
        0,
        7.5,
        'Ferry Building',
        'Breakfast by the clock tower',
        'Coffee, a paper bag of pastries and a table facing the ferries.',
        'walking',
        'clock',
      ),
      bayStop(
        'pyramid',
        0,
        9.5,
        'Coit Tower',
        'Up the steps of Telegraph Hill',
        'We found the pier from above. The pyramid looked close enough to touch.',
        'walking',
        'tower',
      ),
      bayStop(
        'palace',
        0,
        11,
        'Palace of Fine Arts',
        'A lap of the lagoon',
        'The swans were asleep in the shade of the columns.',
      ),
      bayStop(
        'sausalito',
        0,
        13,
        'Sausalito',
        'Across the Golden Gate',
        'The wind dropped as soon as we turned onto Bridgeway. We ate lunch on the seawall.',
      ),
      bayStop(
        'mission',
        0,
        15.5,
        'San Rafael',
        'Mission San Rafael Arcángel',
        'Our last stop in Marin. The afternoon sun caught the white bell tower.',
      ),
      bayStop(
        'rosie',
        1,
        9,
        'Richmond',
        'Rosie the Riveter visitor center',
        'Over the Richmond–San Rafael Bridge to the old shipyards. We stayed to hear the oral histories.',
      ),
      bayStop(
        'sather',
        1,
        12,
        'Berkeley',
        'Up Sather Tower',
        'We could trace yesterday’s drive from the top of the Campanile.',
        'driving',
        'sather-view',
      ),
      bayStop(
        'merritt',
        1,
        18.5,
        'Lake Merritt',
        'Twilight in Oakland',
        'The string of lights along the shore came on while we waited by the water.',
      ),
      bayStop(
        'fox',
        1,
        20.25,
        'Fox Theater',
        'Neon on Telegraph Avenue',
        'We followed the red glow around the corner and stopped under the marquee.',
        'walking',
      ),
      bayStop(
        'london',
        1,
        22,
        'Jack London Square',
        'Down Broadway to the docks',
        'A freight train rolled past just as we reached the waterfront.',
        'walking',
      ),
      bayStop(
        'lake-elizabeth',
        2,
        10,
        'Fremont',
        'Pedal boats on Lake Elizabeth',
        'We raced the yellow boat to the far side of the lake. It won.',
      ),
      bayStop(
        'san-jose-city-hall',
        2,
        16.5,
        'San José',
        'City Hall rotunda',
        'The sky bent around the glass. We stood in the plaza trying to fit the dome in one frame.',
      ),
      bayStop(
        'st-joseph',
        2,
        18.5,
        'St. Joseph',
        'Cathedral at dusk',
        'A short walk from City Hall, just in time for the lights to come on.',
        'walking',
      ),
      bayStop(
        'hoover-tower',
        3,
        10,
        'Hoover Tower',
        'Stanford from above',
        'The paths all seemed to meet at the fountain.',
      ),
      bayStop(
        'stanford',
        3,
        11.25,
        'Main Quad',
        'Walk to Memorial Church',
        'We followed the arcade into the quad and found the mosaic in the sun.',
        'walking',
      ),
      bayStop(
        'san-mateo',
        3,
        14,
        'San Mateo',
        'Japanese Garden in Central Park',
        'A quiet hour watching the koi glide under the bridge.',
      ),
      bayStop(
        'bayside',
        3,
        18,
        'Pier 7',
        'Back at the first lamp',
        'Four days later, the same pier. This time the light came from behind the city.',
      ),
    ],
  },
];

// OSRM paths are keyed by arrival stop. The samples never need an online routing request.
const roads: Record<string, number[][]> = {
  'golden-gate': paths.walk,
  'lake-como': paths.drive,
  ...bayRoutes,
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
