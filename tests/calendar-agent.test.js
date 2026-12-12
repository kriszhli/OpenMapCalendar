import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, symlink, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import { addEvent, calendarInput, eventInput } from '../lib/events.js';

const event = { title: 'Train to Albany', date: '2026-11-02', startTime: '05:45', endTime: '07:30',
    location: { name: 'Penn Station', lat: 40.75, lng: -73.99 } };
const state = { startDate: '2026-10-31', numDays: 2, startHour: 7, endHour: 22, viewMode: 'row', events: {} };

test('calendar dates, extended hours and retry identity', () => {
    const input = eventInput.parse({ ...event, transport: 'transit', eventId: randomUUID() });
    const added = addEvent(state, input);
    assert.equal(added.state.numDays, 3);
    assert.equal(added.state.startHour, 5);
    assert.equal(added.state.events[2][0].startMinutes, 345);
    assert.deepEqual(added.event.location, event.location);
    assert.equal(added.event.transport, 'transit');
    assert.equal(addEvent(added.state, input).status, 200);
    assert.equal(addEvent(added.state, { ...input, title: 'Another train' }).status, 409);
    assert.equal(addEvent(added.state, { ...event, date: '2027-01-01' }).status, 422);
    const midnight = addEvent(state, { ...event, date: '2027-01-01', endTime: '24:00' });
    assert.equal(midnight.state.startDate, '2027-01-01');
    assert.equal(midnight.state.endHour, 24);
});

test('invalid dates, times, colors and coordinates are rejected', () => {
    for (const fields of [{ title: ' ' }, { date: '2026-02-30' }, { startTime: '24:00' },
        { endTime: '10:60' }, { color: 'invalid' }, { transport: 'plane' }, { location: { ...event.location, lng: 190 } }]) {
        assert.equal(eventInput.safeParse({ ...event, ...fields }).success, false);
    }
    assert.equal(addEvent(state, { ...event, endTime: event.startTime }).status, 400);
    assert.equal(calendarInput.safeParse({ name: 'Trip', numDays: 32 }).success, false);
});

async function startApi(dir) {
    const child = spawn(process.execPath, ['server.js'], { env: { ...process.env, TZ: 'America/New_York',
        CALENDARS_DIR: dir, HOST: '127.0.0.1', PORT: '0', SERVE_STATIC: 'false' }, stdio: ['ignore', 'pipe', 'inherit'] });
    for await (const line of createInterface({ input: child.stdout })) {
        const match = line.match(/Server running at (http:\/\/127\.0\.0\.1:\d+)/);
        if (match) return { url: match[1], close: async () => {
            const closed = once(child, 'exit');
            child.kill();
            await closed;
        } };
    }
    throw new Error('Calendar API exited before it was ready');
}

async function connect(t, api, dir) {
    const client = new Client({ name: 'calendar-test', version: '1' });
    const { mcpServers } = JSON.parse(await readFile('.mcp.json', 'utf8'));
    await client.connect(new StdioClientTransport({ ...mcpServers['open-map-calendar'],
        env: { OPENMAPCALENDAR_URL: api.url, OPENMAPCALENDAR_PHOTO_DIR: dir } }));
    t.after(() => client.close());
    const call = (name, args = {}) => client.callTool({ name, arguments: args });
    const value = async (name, args) => {
        const result = await call(name, args);
        assert.ok(!result.isError, result.content[0].text);
        const data = JSON.parse(result.content[0].text);
        assert.deepEqual(result.structuredContent, Array.isArray(data) ? { items: data } : data);
        return data;
    };
    return { client, call, value };
}

test('an external MCP client and a stale browser save share durable events', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'openmapcalendar-test-'));
    const legacyId = randomUUID();
    await writeFile(join(dir, legacyId + '.json'), JSON.stringify({ name: 'Existing trip',
        state: { ...state, startDate: '2026-11-01T02:30:00.000Z' } }));
    let api = await startApi(dir);
    t.after(async () => { await api.close(); await rm(dir, { recursive: true, force: true }); });
    const { client, value, call } = await connect(t, api, dir);
    const names = (await client.listTools()).tools.map(tool => tool.name).sort();
    assert.deepEqual(names, ['add_event', 'add_photo', 'create_calendar', 'delete_calendar', 'delete_event',
        'delete_photo', 'list_calendars', 'list_events', 'list_photo_inbox', 'update_calendar', 'update_event', 'view_photo']);
    const [legacy] = await value('list_calendars');
    assert.equal(legacy.startDate, '2026-10-31');
    // The old implicit target could overwrite a different trip after another client saved.
    for (const method of ['GET', 'POST']) {
        assert.equal((await fetch(api.url + '/api/calendar', { method })).status, 404);
    }
    const { id: calendarId } = await value('create_calendar', { name: 'Train trip', startDate: state.startDate });
    const path = '/api/calendars/' + calendarId;
    const browser = await (await fetch(api.url + path)).json();
    const input = { calendarId, ...event, eventId: randomUUID() };
    const first = await value('add_event', input);
    assert.equal(first.event.id, input.eventId);
    assert.equal((await value('add_event', input)).revision, first.revision);
    assert.equal((await call('add_event', { ...input, title: 'Other' })).isError, true);
    assert.equal((await call('add_event', { ...input, calendarId: 'missing' })).isError, true);
    const manual = { id: 'manual', dayIndex: 0, title: 'Pack', startMinutes: 600, endMinutes: 630, color: '#123456', description: '' };
    const save = await fetch(api.url + path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ baseRevision: browser.revision, baseState: browser.state,
            state: { ...browser.state, events: { 0: [manual] } } }) });
    const merged = await save.json();
    assert.equal(merged.state.events[2][0].id, first.event.id);
    assert.equal(merged.state.startHour, 5);
    const schedule = await value('list_events', { calendarId });
    assert.deepEqual(schedule.events.map(e => [e.title, e.date]), [['Pack', state.startDate], [event.title, event.date]]);
    assert.deepEqual((await value('list_events', { calendarId: legacyId })).events, []);
    assert.equal((await fetch(api.url + '/api/ai/plan-events', { method: 'POST' })).status, 404);
    await api.close();
    api = await startApi(dir);
    assert.deepEqual(await (await fetch(api.url + path + '/events')).json(), schedule);
    const edited = await fetch(api.url + path + '/events/manual', { method: 'PATCH',
        headers: { 'Content-Type': 'application/json', 'If-Match': '"' + schedule.revision + '"' },
        body: JSON.stringify({ title: 'Pack bags' }) });
    assert.equal(edited.status, 200);
    const { event: renamed } = await edited.json();
    assert.equal(renamed.id, 'manual');
    assert.equal(renamed.title, 'Pack bags');
    assert.equal(renamed.startTime, '10:00');
});

test('photos, thumbnails and routes survive restart, independent of calendar polling', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'openmapcalendar-photos-'));
    const block = { id:'pier',dayIndex:0,startMinutes:540,endMinutes:600,title:'Pier',color:'#447755',
        location:event.location, destination:{name:'Harbor',lat:40.76,lng:-73.9}, transport:'walking' };
    const file = join(dir,'coast.json');
    const snapshot = { name:'Coast',state:{...state,events:{0:[block]}},revision:12 };
    await writeFile(file,JSON.stringify(snapshot));
    let api = await startApi(dir);
    t.after(async()=>{await api.close();await rm(dir,{recursive:true,force:true});});
    const calendarUrl = api.url+'/api/calendars/coast';
    const stale = await (await fetch(calendarUrl)).json();
    const changeMode = await fetch(calendarUrl+'/events/pier/transport', {
        method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({transport:'transit'}) });
    assert.equal(changeMode.status,200);
    const draft = structuredClone(stale.state);
    draft.events[0][0].title = 'Harbor shuttle';
    const browserEdit = await fetch(calendarUrl,{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({baseState:stale.state,baseRevision:stale.revision,state:draft})});
    assert.equal(browserEdit.status,200);
    const photoPath = '/api/calendars/coast/events/pier/destination/photos';
    const { default:sharp } = await import('sharp');
    const image = await sharp({create:{width:800,height:600,channels:3,background:'#367d68'}}).jpeg().toBuffer();
    const send = data=>fetch(api.url+photoPath,{method:'POST',headers:{'Content-Type':'image/jpeg'},body:data});
    assert.equal((await send(Buffer.from('invalid'))).status,422);
    const upload = await send(image);
    assert.equal(upload.status,201);
    const {id} = await upload.json();
    const atlas = async()=> (await fetch(api.url+'/api/atlas')).json();
    const [trip] = await atlas();
    assert.equal(trip.events[0].transport,'transit');
    assert.equal(trip.events[0].title,'Harbor shuttle');
    assert.deepEqual(trip.events[0].photos.location,[]);
    const [photo] = trip.events[0].photos.destination;
    assert.equal(photo.id,id);
    const thumbnail = await fetch(api.url+photo.thumb);
    assert.equal(thumbnail.headers.get('content-type'),'image/webp');
    assert.equal((await sharp(Buffer.from(await thumbnail.arrayBuffer())).metadata()).width,360);
    assert.deepEqual(Buffer.from(await (await fetch(api.url+photo.url)).arrayBuffer()),image);
    await api.close();
    await writeFile(file,JSON.stringify({...snapshot,name:'Stale legacy file'}));
    api = await startApi(dir);
    assert.deepEqual(await atlas(),[trip]);
    const backupFile = join(dir,'export.sqlite');
    const exportResponse = await fetch(api.url+'/api/journal/backup');
    assert.equal(exportResponse.status,200);
    await writeFile(backupFile,Buffer.from(await exportResponse.arrayBuffer()));
    const exported = new DatabaseSync(backupFile,{ readOnly:true });
    assert.equal(exported.prepare('SELECT name FROM trips').get().name,'Coast');
    assert.deepEqual(Buffer.from(exported.prepare('SELECT original FROM photos').get().original),image);
    exported.close();
    assert.equal((await fetch(api.url+'/api/atlas',{headers:{Origin:'https://other.example'}})).status,403);
    const stateResult = await (await fetch(api.url+'/api/calendars/coast')).json();
    assert.equal(stateResult.revision,14);
    assert.equal(stateResult.state.events[0][0].photos,undefined);
    assert.equal((await fetch(api.url+'/api/calendars/coast',{method:'DELETE'})).status,200);
    assert.equal((await fetch(api.url+photo.thumb)).status,404);
    await api.close();
    api = await startApi(dir);
    assert.deepEqual(await atlas(),[]);
});

test('an agent can plan, photograph, reschedule and remove a trip without stale or duplicate writes', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'calendar-mcp-'));
    const api = await startApi(dir);
    t.after(async () => { await api.close(); await rm(dir, { recursive: true, force: true }); });
    const { value, call } = await connect(t, api, dir);
    const rejects = async (tool, args, pattern) => {
        const result = await call(tool, args);
        assert.equal(result.isError, true, tool);
        assert.match(result.content[0].text, pattern);
    };
    const { id: calendarId, revision } = await value('create_calendar', { name: 'Coast', startDate: event.date });
    const { event: saved, revision: next } = await value('add_event', { ...event, calendarId, revision,
        destination: { name: 'Hudson', lat: 42.25, lng: -73.79 }, transport: 'transit' });
    await rejects('add_event', { calendarId, ...event, revision }, /412/);
    const target = { calendarId, eventId: saved.id, revision: next };
    const changes = { date: '2026-11-05', startTime: '07:00', endTime: '09:00', description: 'Fall colors',
        transport: 'bicycling', routeMode: 'simple' };
    await rejects('update_event', { ...target, revision, changes }, /412/);
    await rejects('update_event', { ...target, changes: { startTime: '09:30' } }, /400/);
    await rejects('update_event', { ...target, changes: { date: '2026-12-10' } }, /422/);
    await rejects('update_event', { ...target, changes: { start: '08:00' } }, /start/);

    const { default: sharp } = await import('sharp');
    const image = await sharp({create:{width:20,height:40,channels:3,background:'#397788'}}).png().toBuffer();
    await writeFile(join(dir,'sunset.png'), image);
    await symlink(join(dir,'sunset.png'), join(dir,'link.png'));
    assert.deepEqual(await value('list_photo_inbox'), ['sunset.png']);
    assert.equal((await call('view_photo', { file: 'sunset.png' })).content[0].type, 'image');
    await rejects('view_photo', { file: 'sunset.png', photoId: randomUUID() }, /exactly one/);
    const upload = { ...target, file: 'sunset.png', photoId: randomUUID(), endpoint: 'destination' };
    await rejects('add_photo', { ...upload, file: '../sunset.png' }, /file/);
    await rejects('add_photo', { ...upload, file: 'link.png' }, /regular image/);
    const [photo, retry] = await Promise.all([value('add_photo', upload), value('add_photo', upload)]);
    assert.deepEqual(photo, retry);
    assert.equal(photo.place.name, 'Hudson');
    assert.equal(photo.id, upload.photoId);
    assert.equal(photo.appPath, '/?trip=' + calendarId + '&photo=' + photo.id);
    await rejects('add_photo', { ...upload, endpoint: 'location' }, /409/);
    const preview = (await call('view_photo', { photoId: photo.id })).content[0];
    assert.equal(preview.type, 'image');
    assert.equal(preview.mimeType, 'image/webp');
    assert.equal((await sharp(Buffer.from(preview.data, 'base64')).metadata()).height, 40);
    const moved = await value('update_event', { ...target, changes });
    assert.equal(moved.appPath, '/?trip=' + calendarId + '&event=' + saved.id + '&endpoint=location');
    assert.deepEqual(moved.event, { ...saved, ...changes });
    const { events } = await value('list_events', { calendarId, date: changes.date, query: 'HUDSON' });
    assert.equal(events.length, 1);
    assert.deepEqual(events[0].photos.map(p => [p.id, p.endpoint]), [[photo.id, 'destination']]);
    assert.deepEqual((await value('list_events', { calendarId, date: event.date })).events, []);
    await rejects('add_photo', { ...upload, photoId: randomUUID() }, /412/);
    await rejects('delete_event', { ...target, revision: moved.revision }, /409/);
    await rejects('update_calendar', { calendarId, revision: moved.revision, changes: { numDays: 1 } }, /422/);
    const trip = await value('update_calendar', { calendarId, revision: moved.revision,
        changes: { name: 'River', viewMode: 'day', startDate: '2026-11-03' } });
    assert.equal(trip.viewMode, 'day');
    assert.equal(trip.name, 'River');
    const cleared = await value('update_event', { ...target, revision: trip.revision,
        changes: { destination: null, transport: null, routeMode: null } });
    assert.equal(cleared.event.date, '2026-11-06');
    assert.equal(cleared.event.destination, undefined);
    assert.equal(cleared.event.transport, undefined);
    await rejects('delete_calendar', { calendarId, revision: cleared.revision }, /409/);
    assert.equal((await value('delete_photo', { photoId: photo.id })).deleted, photo.id);
    await rejects('view_photo', { photoId: photo.id }, /404/);

    const url = api.url + '/api/calendars/' + calendarId;
    const stale = await (await fetch(url)).json();
    const removed = await value('delete_event', { ...target, revision: cleared.revision });
    const draft = structuredClone(stale.state);
    draft.events[3][0].title = 'Late edit';
    const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ baseRevision: stale.revision, baseState: stale.state, state: draft }) });
    assert.equal(response.status, 200);
    assert.deepEqual((await value('list_events', { calendarId })).events, []);
    await rejects('delete_calendar', { calendarId, revision: stale.revision }, /412/);
    await value('delete_calendar', { calendarId, revision: removed.revision });
    assert.deepEqual(await value('list_calendars'), []);
});
