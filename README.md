# Open Map Calendar

A local-first trip calendar with a photo atlas and an editable timeline. Follow your route from stop to stop, pin photos to each place and revisit your trips on the map. You can drag an event onto the timeline yourself or ask an external agent to schedule it. Both write to the same calendar.

![The travel atlas with six pinned prints and routes from San Francisco to Sydney](docs/screenshots/atlas.jpg)

## Run locally

Use Node.js 22.16 or newer and npm.

```sh
npm ci
npm run dev
```

Open the app at [localhost:5173](http://localhost:5173). Vite proxies calendar requests to the Express API on port 3000. For a single server, run `npm run host` and open [localhost:3000](http://localhost:3000). Shell agents only need the API, started with `npm start`. The app and API bind to loopback by default. Set `HOST=0.0.0.0` to share the journal on a trusted LAN. Devices with access can read and edit its contents.

In Calendar Manager, create or select a calendar. Choose its start date, hours and Day, Row or Grid view. Drag to create a block, resize it to adjust the time, and add notes or map locations. Route lines can use a simple curve or a driving route, or you can hide them. An open timeline checks for changes once per second. [Watch the timeline demo](docs/screenshots/DEMO.gif).

## Explore the travel atlas

The atlas opens on a world map of your trips. A fresh install shows two read-only sample journeys until you create your first trip.

- Select a pinned print to view the original and its journal note. A count shows how many more photographs are in the stack. Swipe, use the arrow keys, or choose the arrows to browse. **View stop** takes you to that entry in the itinerary.
- Hover or focus a red dot to preview the place and time. On a touch screen, tap the dot and choose **Open itinerary**. **Layers** lets you hide photos or routes independently.
- Choose **All trips** to search your library by trip or place. **Play journey** moves between the visible stops in itinerary order. Pause to explore, or choose **End journey** to fit the route back on screen.
- Switch to **Photo wall** to see individual prints from the selected trip or the whole library, including every photograph in each stack.

Use **New trip**, then **Add stop** to set its time, place and travel mode. Find a place by name, pick it on the map, or enter coordinates. **Calendar** opens the timeline editor for resizing events, adding a destination or changing the travel mode. The itinerary shows the departure and arrival times implied by the schedule. Dashed lines connect stops schematically. Previously cached driving geometry appears as a solid route. **Directions** opens the leg in Google Maps for navigation or transit options.

Enter a journal note when you add a stop, or edit the event description on the timeline. Select the stop and choose **Add photos**. JPEG, PNG and WebP files up to 16 MB and 64 megapixels each are supported. Each endpoint has its own photos. The atlas uses small WebP thumbnails and opens the original on demand. Deleting a trip or event removes its attached photographs.

## Storage and backup

The server keeps trips, events, route geometry, photos and thumbnails in SQLite at `calendars/journal.sqlite`. On first startup it imports previous calendar JSON files in one transaction. It retains the source files and records that migration completed, including when a trip is later deleted. Set `CALENDARS_DIR` to run an independent library.

Open **All trips** and choose **Back up journal** to download a consistent SQLite snapshot, including originals. To open a backup separately, place it in an empty directory as `journal.sqlite` and run the server with `CALENDARS_DIR` pointing there.

The world overview uses a bundled Natural Earth map and works offline. Zoom in or choose **Layers → Street map** for the detailed CARTO layers shared with the calendar. The layer menu also changes the street map theme. Detailed tiles, place search and external directions require an internet connection.

Sample photography from Unsplash includes [San Francisco](https://images.unsplash.com/photo-1449034446853-66c86144b0ad), [Fort Point by Mick Haupt](https://unsplash.com/photos/2Or2s-0OcPE), [Machu Picchu by Lucas Klein](https://unsplash.com/photos/sBG606yt0oQ), [Lisbon by Aayush Gupta](https://unsplash.com/photos/ljhCEaHYWJ8), [Cape Town by Ashley Jurius](https://unsplash.com/photos/53tN_APs-50), [Kyoto](https://images.unsplash.com/photo-1493976040374-85c8e12f0c0e), [Sydney by Nick Jones](https://unsplash.com/photos/mFgjYyCCZD4), [Liguria](https://images.unsplash.com/photo-1516483638261-f4dbaf036963) and [Lake Como by David Vives](https://unsplash.com/photos/Zn2TPX_QupA). Print captions use [Caveat](public/fonts/caveat-OFL.txt).

## CARTO account

The Node server reads `CARTO_API_KEY` from its environment or the gitignored `.env.carto.local` in the checkout root. Use a server-side variable and restart the API after changing it. Both map views request same-origin resources. The layer picker offers the original CARTO map and Voyager.

- Voyager raster tiles: `/api/maps/carto/tiles/voyager/{z}/{x}/{y}.png`
- Voyager vector style: `/api/maps/carto/voyager/style.json`. Its tile, glyph, and sprite URLs also use the local proxy.

## Connect an agent

An agent working in this checkout can follow [AGENTS.md](AGENTS.md) and use HTTP immediately. For an MCP client, start the API as above, then register the following local stdio server. Replace the path with the absolute path to this checkout. `OPENMAPCALENDAR_URL` can override the default API address if you run it elsewhere.

```json
{
  "mcpServers": {
    "open-map-calendar": {
      "command": "node",
      "args": ["/absolute/path/to/OpenMapCalendar/scripts/calendar-mcp.js"]
    }
  }
}
```

The tools are `list_calendars`, `create_calendar`, `list_events` and `add_event`. For example, ask a connected agent “Add a train to Albany to my November trip on November 20, 2026, from 9 to 11 AM.” The agent can select the calendar by ID, check its schedule and return the saved event. The browser can be closed throughout.

## Use HTTP directly

List calendars with `GET /api/calendars`. On a fresh install, create one with a name and an optional starting date and day count.

```sh
api=http://127.0.0.1:3000
curl -fsS "$api/api/calendars"
curl -fsS "$api/api/calendars" -H 'Content-Type: application/json' \
  -d '{"name":"November trip","startDate":"2026-11-19","numDays":5}'
```

Use the ID returned above in place of `CALENDAR_ID`. Generate a fresh UUID for each intended addition and reuse it for retries.

```sh
event_id=$(node -p "crypto.randomUUID()")
curl -fsS "$api/api/calendars/CALENDAR_ID/events" -H 'Content-Type: application/json' \
  -d "{\"eventId\":\"$event_id\",\"title\":\"Train to Albany\",\"date\":\"2026-11-20\",\"startTime\":\"09:00\",\"endTime\":\"11:00\"}"
curl -fsS "$api/api/calendars/CALENDAR_ID/events"
```

- Dates use `YYYY-MM-DD` and times use local 24-hour `HH:MM`. Each event fits within one day. Midnight at the end of the day can be written as `24:00`.
- Optional fields include `description`, a six-digit hex `color`, `location`, `destination`, `transport` (`walking`, `transit`, `driving`, or `bicycling`), and `routeMode` (`simple`, `precise`, or `hidden`). Both map positions take an object such as `{"name":"Penn Station","lat":40.75,"lng":-73.99}`.
- The timeline expands its hours and can extend forward to 31 days from its start. An empty calendar can start over on a more distant or earlier event date. A populated calendar returns HTTP 422 for a date outside that span. Existing events keep their dates. Overlapping events are allowed.
- A new event returns HTTP 201 with its calendar ID, revision and saved event. Repeating the same payload and UUID returns HTTP 200 and the same event. Reusing an existing UUID for different details returns HTTP 409. Invalid fields return HTTP 400 and an unknown calendar returns HTTP 404.

## Development

`npm test` runs event validation and a real MCP-to-HTTP integration test in a temporary calendar directory. `npm run lint` checks the source. `npm run build` type-checks the frontend and creates the production bundle.
