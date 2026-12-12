import express from 'express';
import { cartoRouter } from './lib/carto.js';
import { roadRoutes } from './lib/road-routes.js';
import { existsSync } from 'node:fs';
import { openJournal } from './lib/journal-db.js';
import { journalRoutes, photosByEvent } from './lib/journal-api.js';
import path from 'path';
import { fileURLToPath } from 'url';
import os from 'os';
import crypto from 'crypto';
import {
    addEvent, calendarInput, calendarPatch, calendarWindow, describeEvent, eventFilter, eventInput,
    eventPatch, localDate, transportPatch, updateEvent,
} from './lib/events.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const cartoEnv = path.join(__dirname, '.env.carto.local');
if (existsSync(cartoEnv)) process.loadEnvFile(cartoEnv);

const app = express();
const PORT = Number(process.env.PORT ?? 3000);
const SHOULD_SERVE_STATIC = process.env.SERVE_STATIC !== 'false';
const CALENDARS_DIR = process.env.CALENDARS_DIR || path.join(__dirname, 'calendars');
const LEGACY_DATA_FILE = path.join(__dirname, 'calendar-data.json');
const DEFAULT_STATE = {
    numDays: 5,
    startDate: localDate(),
    startHour: 7,
    endHour: 22,
    viewMode: 'row',
    events: {},
};

// Browser writes and private media use the same origin as the app. CLI and MCP
// clients send no Origin. Vite forwards the original Host through its API proxy.
app.use('/api', (req, res, next) => {
    const origin = req.get('Origin');
    if (origin) {
        let host;
        try { host = new URL(origin).host; } catch { /* opaque origin */ }
        if (host !== req.get('Host')) return res.status(403).json({ error: 'Unrecognized browser origin' });
    }
    next();
});
app.use('/api/maps/carto', cartoRouter({ key: process.env.CARTO_API_KEY }));
app.use(express.json({ limit: '8mb' }));

if (SHOULD_SERVE_STATIC) {
    // Serve static files from the build directory
    app.use(express.static(path.join(__dirname, 'dist')));
}

const deepEqual = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const normalizeState = (raw) => {
    const settings = raw?.settings ?? {};
    const numDays = Number(raw?.numDays ?? settings.numDays);
    const startHour = Number(raw?.startHour ?? settings.startHour);
    const endHour = Number(raw?.endHour ?? settings.endHour);
    return {
        numDays: Number.isFinite(numDays) && numDays > 0 ? numDays : DEFAULT_STATE.numDays,
        startDate: typeof raw?.startDate === 'string' ? localDate(raw.startDate) : DEFAULT_STATE.startDate,
        startHour: Number.isFinite(startHour) ? startHour : DEFAULT_STATE.startHour,
        endHour: Number.isFinite(endHour) ? endHour : DEFAULT_STATE.endHour,
        viewMode: raw?.viewMode ?? settings.viewMode ?? DEFAULT_STATE.viewMode,
        events: typeof raw?.events === 'object' && raw.events ? raw.events : {},
    };
};

const flattenEvents = (eventsByDay) => {
    const result = new Map();
    for (const dayEvents of Object.values(eventsByDay || {})) {
        for (const ev of dayEvents || []) {
            if (!ev?.id) continue;
            result.set(ev.id, ev);
        }
    }
    return result;
};

const groupByDay = (eventsMap) => {
    const grouped = {};
    for (const event of eventsMap.values()) {
        const dayKey = String(event.dayIndex);
        if (!grouped[dayKey]) grouped[dayKey] = [];
        grouped[dayKey].push(event);
    }
    for (const dayEvents of Object.values(grouped)) {
        dayEvents.sort((a, b) => a.startMinutes - b.startMinutes);
    }
    return grouped;
};

const mergeState = (current, base, incoming) => {
    const merged = { ...current };

    for (const key of ['numDays', 'startDate', 'startHour', 'endHour', 'viewMode']) {
        if (!deepEqual(incoming[key], base[key])) {
            merged[key] = incoming[key];
        }
    }

    const baseMap = flattenEvents(base.events);
    const incomingMap = flattenEvents(incoming.events);
    const currentMap = flattenEvents(current.events);

    for (const [id, incomingEvent] of incomingMap.entries()) {
        const baseEvent = baseMap.get(id);
        if (deepEqual(incomingEvent, baseEvent)) continue;
        const currentEvent = currentMap.get(id);
        if (baseEvent && !currentEvent) continue; // A stale browser edit cannot resurrect a deleted event.
        if (!baseEvent) {
            currentMap.set(id, incomingEvent);
            continue;
        }
        // A timeline edit to the title must preserve a travel mode edited in the atlas.
        const next = { ...currentEvent };
        for (const key of new Set([...Object.keys(baseEvent), ...Object.keys(incomingEvent)])) {
            if (deepEqual(baseEvent[key], incomingEvent[key])) continue;
            if (Object.hasOwn(incomingEvent, key)) next[key] = incomingEvent[key];
            else delete next[key];
        }
        currentMap.set(id, next);
    }

    for (const id of baseMap.keys()) {
        if (!incomingMap.has(id)) {
            currentMap.delete(id);
        }
    }

    merged.events = groupByDay(currentMap);
    return merged;
};

const calendars = openJournal(CALENDARS_DIR, normalizeState, process.env.CALENDARS_DIR ? null : LEGACY_DATA_FILE);
// Agents can condition a write on the revision they read. Browser saves
// instead pass their base snapshot for a three-way merge.
app.use('/api/calendars/:id', (req, res, next) => {
    const cal = calendars.get(req.params.id);
    if (!cal) return res.status(404).json({ error: 'Calendar not found' });
    const match = req.get('If-Match');
    if (match !== undefined && match !== '"' + cal.revision + '"')
        return res.status(412).json({ error: 'Calendar changed. Read it again before retrying.', revision: cal.revision });
    req.calendar = cal;
    next();
});
journalRoutes(app, calendars);
roadRoutes(app, calendars.db, { online: process.env.ROAD_ROUTING !== 'off' });
const saveState = (cal, state) => {
    const next = { ...cal, state, revision: cal.revision + 1, updatedAt: new Date().toISOString() };
    calendars.save(next);
    return next;
};

function summary({ id, name, revision, updatedAt, state }) {
    const { numDays, startHour, endHour, viewMode } = state;
    const appPath = '/?' + new URLSearchParams({ trip: id });
    return { id, name, revision, updatedAt, ...calendarWindow(state), numDays, startHour, endHour, viewMode, appPath };
}

app.get('/api/calendars', (_req, res) => res.json(calendars.list().map(summary)));

app.post('/api/calendars', (req, res) => {
    const input = calendarInput.safeParse({ name: 'Untitled', ...req.body });
    if (!input.success) return res.status(400).json({ error: input.error.message });
    const { name, ...settings } = input.data;
    const state = { ...DEFAULT_STATE, startDate: localDate(), ...settings };
    if (state.startHour >= state.endHour) return res.status(400).json({ error: 'Invalid hour range' });
    const cal = { id: crypto.randomUUID(), name, state, revision: 0, updatedAt: new Date().toISOString() };
    calendars.save(cal);
    res.json(summary(cal));
});

function editCalendar(req, res) {
    const cal = req.calendar;
    const input = (req.method === 'PUT' ? calendarInput.pick({ name: true }) : calendarPatch).safeParse(req.body);
    if (!input.success) return res.status(400).json({ error: input.error.message });
    const { name = cal.name, ...settings } = input.data;
    const state = { ...cal.state, ...settings };
    if (state.startHour >= state.endHour) return res.status(400).json({ error: 'Invalid hour range' });
    const hidden = Object.values(state.events).flat().some(e => e.dayIndex >= state.numDays ||
        e.startMinutes < state.startHour * 60 || e.endMinutes > state.endHour * 60);
    if (hidden && Object.keys(settings).length)
        return res.status(422).json({ error: 'The requested window would hide scheduled events.' });
    const saved = name === cal.name && deepEqual(state, cal.state) ? cal : saveState({ ...cal, name }, state);
    res.json({ success: true, ...summary(saved) });
}

app.patch('/api/calendars/:id', editCalendar);
app.put('/api/calendars/:id/rename', editCalendar);

// Photos are independent of timeline revisions. An agent must account for
// attachments added since it last read a trip before cascading a deletion.
function checkPhotos(req, res, eventId) {
    const { photoCount } = req.query;
    if (photoCount === undefined) return true;
    const { count } = calendars.db.prepare('SELECT count(*) AS count FROM photos WHERE trip=? AND (? IS NULL OR event=?)')
        .get(req.calendar.id, eventId ?? null, eventId ?? null);
    if (photoCount === String(count)) return true;
    res.status(409).json({ error: 'Photo count changed. Review attachments before deleting.', photoCount: count });
    return false;
}

app.delete('/api/calendars/:id', (req, res) => {
    if (!checkPhotos(req, res)) return;
    const { id, name } = req.calendar;
    calendars.delete(id);
    res.json({ success: true, id, name });
});

app.get('/api/calendars/:id', (req, res) => {
    const { state, revision, name, updatedAt } = req.calendar;
    res.json({ state, revision, name, updatedAt });
});

app.post('/api/calendars/:id', (req, res) => {
    const cal = req.calendar;
    try {
        const incoming = normalizeState(req.body?.state ?? req.body);
        const base = req.body?.baseState ? normalizeState(req.body.baseState) : null;
        const baseRevision = Number.isInteger(req.body?.baseRevision) ? req.body.baseRevision : null;

        const nextState =
            baseRevision !== null && baseRevision !== cal.revision && base
                ? mergeState(cal.state, base, incoming)
                : incoming;

        if (deepEqual(nextState, cal.state)) {
            return res.json({ success: true, state: cal.state, revision: cal.revision });
        }

        const saved = saveState(cal, nextState);
        res.json({ success: true, state: saved.state, revision: saved.revision });
    } catch (err) {
        res.status(500).json({ error: 'Failed to save data' });
    }
});

const eventPath = '/api/calendars/:id/events';
app.get(eventPath, (req, res) => {
    const cal = req.calendar;
    const filter = eventFilter.safeParse(req.query);
    if (!filter.success) return res.status(400).json({ error: filter.error.message });
    const { date, query } = filter.data;
    const photos = photosByEvent(calendars.db, cal.id);
    const events = Object.values(cal.state.events).flat()
        .sort((a, b) => a.dayIndex - b.dayIndex || a.startMinutes - b.startMinutes)
        .map(block => describeEvent(cal.state, block))
        .filter(e => (!date || e.date === date) && (!query ||
            [e.title, e.description, e.location?.name, e.destination?.name].some(text => text?.toLowerCase().includes(query.toLowerCase()))))
        .map(e => ({ ...e, photos: photos.get(e.id) ?? [] }));
    res.json({ calendarId: cal.id, name: cal.name, ...calendarWindow(cal.state), revision: cal.revision, events });
});

function saveEvent(res, cal, result) {
    if (result.error) return res.status(result.status).json({ error: result.error });
    const saved = result.state ? saveState(cal, result.state) : cal;
    const { event } = result;
    const target = event.location || event.destination
        ? { endpoint: event.location ? 'location' : 'destination' } : { view: 'calendar' };
    const appPath = '/?' + new URLSearchParams({ trip: cal.id, event: event.id, ...target });
    res.status(result.status).json({ calendarId: cal.id, name: cal.name, revision: saved.revision, event, appPath });
}

app.post(eventPath, (req, res) => {
    const input = eventInput.safeParse(req.body);
    if (!input.success) return res.status(400).json({ error: input.error.message });
    saveEvent(res, req.calendar, addEvent(req.calendar.state, input.data));
});

app.param('eventId', (req, res, next, id) => {
    req.block = Object.values(req.calendar.state.events).flat().find(e => e.id === id);
    if (!req.block) return res.status(404).json({ error: 'Event not found' });
    next();
});

const editEvent = schema => (req, res) => {
    const input = schema.safeParse(req.body);
    if (!input.success) return res.status(400).json({ error: input.error.message });
    saveEvent(res, req.calendar, updateEvent(req.calendar.state, req.block, input.data));
};
app.patch(eventPath + '/:eventId', editEvent(eventPatch));
app.patch(eventPath + '/:eventId/transport', editEvent(transportPatch));

app.delete(eventPath + '/:eventId', (req, res) => {
    const { calendar: cal, block } = req;
    if (!checkPhotos(req, res, block.id)) return;
    const day = cal.state.events[block.dayIndex];
    day.splice(day.indexOf(block), 1);
    const saved = saveState(cal, cal.state);
    res.json({ calendarId: cal.id, revision: saved.revision, deleted: describeEvent(cal.state, block) });
});

app.use('/api', (_req, res) => res.status(404).json({ error: 'Unknown API route' }));
app.use('/api', (err, _req, res, _next) => {
    res.status(err.status || 500).json({ error: err.status === 400 ? 'Invalid JSON request' : 'Calendar request failed' });
});

if (SHOULD_SERVE_STATIC) {
    // Fallback for SPA routing (must correspond to dist/index.html)
    app.use((req, res) => {
        res.sendFile(path.join(__dirname, 'dist', 'index.html'));
    });
}

const server = app.listen(PORT, process.env.HOST || '127.0.0.1', (error) => {
    if (error) {
        console.error('Calendar API could not start:', error.message);
        process.exitCode = 1;
        return;
    }
    const { address, port } = server.address();
    console.log(`Server running at http://${address}:${port}`);

    if (address !== '0.0.0.0') return;
    // Print LAN IP addresses
    const nets = os.networkInterfaces();
    const results = {};

    for (const name of Object.keys(nets)) {
        for (const net of nets[name]) {
            // Skip over non-IPv4 and internal (i.e. 127.0.0.1) addresses
            if (net.family === 'IPv4' && !net.internal) {
                if (!results[name]) {
                    results[name] = [];
                }
                results[name].push(net.address);
            }
        }
    }

    console.log('Available on your LAN:');
    Object.keys(results).forEach((name) => {
        results[name].forEach((ip) => {
            console.log(`  http://${ip}:${port}`);
        });
    });
});
