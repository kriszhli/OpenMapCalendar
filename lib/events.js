import { randomUUID } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { z } from 'zod';

const time = z.string().regex(/^([01]\d|2[0-3]):[0-5]\d$/, 'Use HH:MM in 24-hour time');
const place = z.strictObject({
    name: z.string().trim().min(1),
    lat: z.number().min(-90).max(90),
    lng: z.number().min(-180).max(180),
});

export const calendarInput = z.strictObject({
    name: z.string().trim().min(1),
    startDate: z.iso.date().optional(),
    numDays: z.number().int().min(1).max(31).optional(),
    startHour: z.number().int().min(0).max(23).optional(),
    endHour: z.number().int().min(1).max(24).optional(),
    viewMode: z.enum(['day', 'row', 'grid']).optional(),
});
const hasChanges = fields => Object.keys(fields).length > 0;
export const calendarPatch = calendarInput.partial().refine(hasChanges, 'Supply at least one calendar change');

export const eventInput = z.strictObject({
    title: z.string().trim().min(1),
    date: z.iso.date().describe('Calendar day, YYYY-MM-DD'),
    startTime: time,
    endTime: z.union([time, z.literal('24:00')]),
    description: z.string().optional(),
    color: z.string().regex(/^#[0-9a-f]{6}$/i).optional(),
    location: place.optional().describe('Start pin at startTime. Use verified coordinates.'),
    destination: place.optional().describe('Arrival pin at endTime. Use verified coordinates.'),
    transport: z.enum(['walking', 'transit', 'driving', 'bicycling']).optional().describe('Travel mode for reaching this stop or its destination'),
    routeMode: z.enum(['simple', 'precise', 'hidden']).optional(),
    eventId: z.uuid().optional().describe('Reuse this UUID when retrying the same addition'),
});

export const transportPatch = z.strictObject({ transport: eventInput.shape.transport.unwrap().nullable() });
export const eventPatch = eventInput.omit({ eventId: true }).partial().extend({
    location: place.nullish(),
    destination: place.nullish(),
    transport: transportPatch.shape.transport.optional(),
    routeMode: eventInput.shape.routeMode.nullable(),
}).refine(hasChanges, 'Supply at least one event change');

export const eventFilter = z.strictObject({
    date: z.iso.date().optional(),
    query: z.string().trim().min(1).optional(),
});

export function localDate(value = new Date()) {
    if (typeof value === 'string' && z.iso.date().safeParse(value).success) return value;
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return localDate();
    return [String(date.getFullYear()).padStart(4, '0'), String(date.getMonth() + 1).padStart(2, '0'), String(date.getDate()).padStart(2, '0')].join('-');
}

// UTC arithmetic here counts civil days across DST boundaries. Event times are wall-clock times.
const dayMs = 86_400_000;
const dateAt = (start, index) => new Date(Date.parse(start) + index * dayMs).toISOString().slice(0, 10);
const asMinutes = value => Number(value.slice(0, 2)) * 60 + Number(value.slice(3));
const asTime = minutes => [Math.floor(minutes / 60), minutes % 60].map(n => String(n).padStart(2, '0')).join(':');

export function calendarWindow(state) {
    return { startDate: state.startDate, endDate: dateAt(state.startDate, state.numDays - 1) };
}

export function describeEvent(state, block) {
    const { id, dayIndex, startMinutes, endMinutes, title, description, color, location, destination, transport, routeMode } = block;
    return {
        id,
        date: dateAt(state.startDate, dayIndex),
        startTime: asTime(startMinutes),
        endTime: asTime(endMinutes),
        title, description, color, location, destination, transport, routeMode,
    };
}

// A patch uses the same civil-day arithmetic and window checks as an addition.
// Keep the row ID (including non-UUID timeline IDs) so attached photos survive.
export function addEvent(state, input) {
    return schedule(state, input);
}

export function updateEvent(state, block, changes) {
    const { id, ...current } = describeEvent(state, block);
    return schedule(state, { ...current, ...changes, eventId: id }, block);
}

function schedule(state, input, previous) {
    const { date, startTime, endTime, eventId, description = '', color = '#5B7FBF', ...fields } = input;
    const startMinutes = asMinutes(startTime);
    const endMinutes = asMinutes(endTime);
    if (endMinutes <= startMinutes) return { status: 400, error: 'endTime must be later than startTime on the same day' };

    let startDate = state.startDate;
    let dayIndex = (Date.parse(date) - Date.parse(startDate)) / dayMs;
    const blocks = Object.values(state.events).flat();
    if ((dayIndex < 0 || dayIndex >= 31) && blocks.length === 0) {
        startDate = date;
        dayIndex = 0;
    }
    const block = { ...previous, id: eventId ?? randomUUID(), dayIndex, startMinutes, endMinutes, description, color, ...fields };
    for (const key of Object.keys(fields)) if (fields[key] == null) delete block[key];
    if (previous && isDeepStrictEqual(previous, block)) return { status: 200, event: describeEvent(state, previous) };
    const existing = !previous && eventId && blocks.find(item => item.id === eventId);
    if (existing) {
        const prior = describeEvent(state, existing);
        const requested = describeEvent({ startDate }, block);
        if (!isDeepStrictEqual(prior, requested)) {
            return { status: 409, error: 'This eventId already belongs to a different event' };
        }
        return { status: 200, event: prior };
    }
    if (dayIndex < 0 || dayIndex >= 31) {
        return { status: 422, error: `This calendar can accept dates from ${startDate} through ${dateAt(startDate, 30)}. Choose a calendar covering ${date}.` };
    }
    const numDays = Math.max(state.numDays, dayIndex + 1);
    const events = { ...state.events };
    if (previous) events[previous.dayIndex] = events[previous.dayIndex].filter(item => item.id !== previous.id);
    events[dayIndex] = [...(events[dayIndex] || []), block].sort((a, b) => a.startMinutes - b.startMinutes);
    const next = {
        ...state,
        startDate,
        numDays,
        startHour: Math.min(state.startHour, Math.floor(startMinutes / 60)),
        endHour: Math.max(state.endHour, Math.ceil(endMinutes / 60)),
        events,
    };
    return { status: previous ? 200 : 201, state: next, event: describeEvent(next, block) };
}
