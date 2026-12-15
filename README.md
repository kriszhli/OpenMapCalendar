# Open Map Calendar

Plan an itinerary, pin photos to its stops and revisit the route in History. The map, schedule and timeline share one local journal. An agent can add events, adjust a route or attach photos to the same itinerary you see in the browser.

![The travel atlas with six pinned prints from San Francisco to Sydney](docs/screenshots/atlas.jpg)

## Run locally

Use Node.js 22.16 or newer and npm.

```sh
npm ci
npm run dev
```

Open the app at [localhost:5173](http://localhost:5173). Vite proxies calendar requests to the Express API on port 3000. For a single server, run `npm run host` and open [localhost:3000](http://localhost:3000). Shell agents only need the API, started with `npm start`. The app and API bind to loopback by default. Set `HOST=0.0.0.0` to share the journal on a trusted LAN. Devices with access can read and edit its contents.

## Plans and History

**All plans** lists upcoming and ongoing itineraries in start-date order. At local midnight after the last scheduled day, an itinerary moves to **History**, where the most recent entries come first. Its dates, photos, notes and routes stay together. Changing its date range updates the list it belongs to.

- Search either list by name or place. Select an entry to shrink the list into a strip of covers, open its **Schedule** and zoom to the route. Select another cover to switch schedules. On a phone the strip and schedule sit beneath the map.
- **Schedule** shows the stops in time order. Select a place to focus its pin, read the note and see the photos. Each connection shows the scheduled gap between stops. **Directions** opens Google Maps for navigation or transit options.
- **Timeline** shows the same events by **Day**, **Row** or **Grid**. For a saved plan, use the settings button to change the dates and hours. Drag to create an event, resize it to adjust its time or open it to edit its locations and notes. The open timeline checks for changes once per second.
- Choose **New plan** and set the start date and optional end date. Use **Add stop** to set a time, place and travel mode. Find a place by name, pick it on the map or enter coordinates. An itinerary can also contain events without map pins.

## Explore the travel atlas

The world overview shows pins and photos. Zoom in to follow roads and paths. On a fresh install, three read-only examples appear in **History** because their dates are in 2025. After creating a plan, choose **Explore sample schedules** from either list to browse the examples separately.

Try the [Bay Area schedule](http://localhost:5173/?sample=bay-area) and its [four-day timeline](http://localhost:5173/?sample=bay-area&view=timeline). Both use the same 18 stops and 22 photos. Zoom in on Pier 7 to separate the waterfront stops and see the first and last visits at the same pin. Zoom out to merge the prints again. The [sample photos and paths](docs/bay-area.md) are bundled separately from your journal.

- Click a cover or zoom in near a stop or road to open the schedule. Where several itineraries share a stack, its cover belongs to the one with the most photos there.
- Select a stack to spread its photos around their stops. Choose **Back to map** or press **Escape** to restore the previous view.
- Select an individual print up close to see the original and its journal note. Swipes, arrows and the viewer buttons stay within that itinerary, even from the combined **Photo wall**. **View stop** takes you to the entry in the schedule.
- Scroll or pinch to zoom around the pointer. Press the map or reverse direction to stop the glide. The atlas respects the system’s reduced motion setting.
- Pull back beyond the full route to close the schedule and snap to the global view. A worldwide itinerary opens on its first local stretch. Choose **Fit all visible stops** to see the full extent.
- Hover or focus a red dot to preview the place and time. On a touch screen, tap the dot and choose **View schedule**. **Play journey** moves between the visible stops in order.

Enter a journal note when you add a stop, or edit the event description on the timeline. Select the stop and choose **Add photos**. JPEG, PNG and WebP files up to 16 MB and 64 megapixels each are supported. Each endpoint has its own photos. The atlas uses small WebP thumbnails and opens the original on demand. Deleting an itinerary or event removes its attached photographs.

### Miniature map

Open [Pier 7 in the Bay Area sample](http://localhost:5173/?sample=bay-area&event=pier&endpoint=location) and choose **3D** beside the zoom controls. The button appears at street level (zoom 15). The map tilts north-up and moves closer if needed. Routes, times and pinned photos stay interactive. Use **Layers** to hide the photos or routes for a clearer view of the buildings. Select **2D**, zoom out below level 15 or fit the whole itinerary to return to the regular map.

![A white scale model of San Francisco with the waterfront route between Pier 7 and the Ferry Building](docs/screenshots/miniature.jpg)

The browser loads the renderer and requests [OpenFreeMap](https://openfreemap.org/) vector tiles only when you choose **3D**. The service sees your IP address and the area covered by the requested tiles. Names, event details, photos and the CARTO key stay out of those requests. No new API key is required. Building shapes and heights come from [OpenStreetMap](https://www.openstreetmap.org/copyright) via [OpenMapTiles](https://openmaptiles.org/docs/schema/#building). Heights can be estimates. If WebGL 2, the tile service or building coverage is unavailable, the atlas falls back to 2D.

### Roads and paths

Solid lines follow roads or paths for walking, cycling and driving. An unspecified mode uses driving for routing. The app calculates a suggested route between each pair of stops. It does not track your GPS history. A thin grey line marks public transit, schematic connections and legs with no available route. The route button on an event switches between road routing, hidden and schematic connections. Long transfers drop out at street level. Choose **Layers → Routes** to hide routes, or switch between light and dark themes in the same menu.

![The dark atlas showing the drive from Cinque Terre to Lake Como](docs/screenshots/atlas-road.jpg)

For a new route, the server sends the transport profile and the two coordinates to the [FOSSGIS OSRM service](https://routing.openstreetmap.de/about.html). The provider logs requests. Trip names, dates, notes and photographs stay local. The server spaces requests at least a second apart and stores successful paths in the journal. Set `ROAD_ROUTING=off` before starting the server to use only saved paths. The sample Golden Gate walk and drive from Cinque Terre to Lake Como include offline routes calculated with OSRM using [OpenStreetMap data © OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under the ODbL.

## Storage and backup

The server keeps trips, events, route geometry, photos and thumbnails in SQLite at `calendars/journal.sqlite`. On first startup it imports previous calendar JSON files in one transaction. It retains the source files and records that migration completed, including when a trip is later deleted. Set `CALENDARS_DIR` to run an independent library.

Open **All plans** or **History** and choose **Back up journal** to download a consistent SQLite snapshot, including originals. To open a backup separately, place it in an empty directory as `journal.sqlite` and run the server with `CALENDARS_DIR` pointing there.

The world overview uses a bundled Natural Earth map and works offline. Zoom in or choose **Layers → Street map** for the detailed CARTO layers. The layer menu also lets you switch to Voyager. Its tiles remain light in either theme. The atlas zooms to level 24. Above level 18 it enlarges the existing tiles as routes and pins spread farther apart. Detailed tiles, place search and external directions require an internet connection.

Sample photography from Unsplash includes [San Francisco](https://images.unsplash.com/photo-1449034446853-66c86144b0ad), [Fort Point by Mick Haupt](https://unsplash.com/photos/2Or2s-0OcPE), [Machu Picchu by Lucas Klein](https://unsplash.com/photos/sBG606yt0oQ), [Lisbon by Aayush Gupta](https://unsplash.com/photos/ljhCEaHYWJ8), [Cape Town by Ashley Jurius](https://unsplash.com/photos/53tN_APs-50), [Kyoto](https://images.unsplash.com/photo-1493976040374-85c8e12f0c0e), [Sydney by Nick Jones](https://unsplash.com/photos/mFgjYyCCZD4), [Liguria](https://images.unsplash.com/photo-1516483638261-f4dbaf036963) and [Lake Como by David Vives](https://unsplash.com/photos/Zn2TPX_QupA). Print captions use [Caveat](public/fonts/caveat-OFL.txt).

## CARTO account

The Node server reads `CARTO_API_KEY` from its environment or the gitignored `.env.carto.local` in the checkout root. Use a server-side variable and restart the API after changing it. The browser requests CARTO resources through the local server. The layer picker offers the original CARTO map and Voyager.

- Voyager raster tiles: `/api/maps/carto/tiles/voyager/{z}/{x}/{y}.png`
- Voyager vector style: `/api/maps/carto/voyager/style.json`. Its tile, glyph, and sprite URLs also use the local proxy.

## Connect an agent

Shell agents can use [AGENTS.md](AGENTS.md) and HTTP immediately. MCP is optional. Both interfaces use the running API and work with the browser closed. The app needs no model API key.

For MCP, start the app, then enable the project [MCP configuration](.mcp.json) in a client that launches commands from the repository root. For other clients, add this server to their settings with the absolute script path and reconnect.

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

The bridge connects to `http://127.0.0.1:3000`. Set `OPENMAPCALENDAR_URL` in the MCP process only if you run the API elsewhere. Choose a trusted server because uploads go there. Call `list_calendars` to check the connection.

### Ask an agent

- “Find my November trip and check whether I have two free hours after the train to Albany.”
- “Move the museum visit to 2–4 PM on the same day, keep the notes and photos, and set travel to walking.”
- “Find the sunset shot in my photo inbox, attach it to the arrival pin for the ferry and show me the saved photo.”

A saved itinerary has one ID across Plans and History. The MCP tools and HTTP API call it a calendar. The [tool and HTTP reference](AGENTS.md) covers itineraries, timeline settings, event search, notes, map pins, travel modes and photos. For a new place the agent needs verified coordinates. Event and photo saves return an `appPath` that opens the pin, timeline or photo in the web app. Links use `?plan=<id>` and accept `&view=photos` or `&view=timeline`. Existing `?trip=<id>` and `&view=calendar` links still work.

### Choose photos for MCP

Create a `photo-inbox/` folder in this checkout and copy in only the images you want available to the agent. Or set `OPENMAPCALENDAR_PHOTO_DIR` in the MCP process to a dedicated absolute folder. The inbox is ignored by Git. MCP reads regular files directly inside it and leaves the originals untouched. Nothing imports automatically.

`list_photo_inbox` returns names. `view_photo` lets the agent see a small preview using a staged filename or a saved photo ID. Previews and calendar details may be processed by your agent's model provider. `add_photo` sends the original directly to the calendar API. A shell agent with permission to read a supplied file can upload it directly using HTTP without an inbox.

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
- Optional fields include `description`, a six-digit hex `color`, `location`, `destination`, `transport` (`walking`, `transit`, `driving`, or `bicycling`), and `routeMode` (`precise` by default, `simple` for a schematic connection, or `hidden`). Both map positions take an object such as `{"name":"Penn Station","lat":40.75,"lng":-73.99}`.
- The timeline expands its hours and can extend forward to 31 days from its start. An empty calendar can start over on a more distant or earlier event date. A populated calendar returns HTTP 422 for a date outside that span. Existing events keep their dates. Overlapping events are allowed.
- A new event returns HTTP 201 with its calendar ID, revision and saved event. Repeating the same payload and UUID returns HTTP 200 and the same event. Reusing an existing UUID for different details returns HTTP 409. Invalid fields return HTTP 400 and an unknown calendar returns HTTP 404.

For a targeted edit, use the latest revision from `GET /api/calendars/CALENDAR_ID/events`. Here the revision is 3. An edit changes only the supplied fields. A stale revision returns HTTP 412. Reread before retrying.

```sh
event="$api/api/calendars/CALENDAR_ID/events/$event_id"
curl -fsS "$event" -X PATCH -H 'Content-Type: application/json' -H 'If-Match: "3"' \
  -d '{"description":"Meet by the clock","transport":"transit","location":{"name":"Penn Station","lat":40.75,"lng":-73.99}}'
```

Use the returned revision for the upload. Choose `location` for the start pin or `destination` for the arrival pin. Reuse the photo UUID when retrying the same bytes and stop.

```sh
photo_id=$(node -p "crypto.randomUUID()")
curl -fsS "$event/location/photos" -H 'Content-Type: image/jpeg' -H 'If-Match: "4"' \
  -H "Idempotency-Key: $photo_id" --data-binary @station.jpg
```

## Development

`npm test` runs validation and real MCP-to-HTTP tests against disposable calendar directories. `npm run lint` checks the source. `npm run build` type-checks the frontend and creates the production bundle.
