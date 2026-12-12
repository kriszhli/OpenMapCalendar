import express from 'express';
import sharp from 'sharp';
import { backup } from 'node:sqlite';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { z } from 'zod';
import { calendarWindow } from './events.js';

const mimeTypes = { jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp' };
const photoId = z.uuid();

function photoLinks(id) {
  const url = '/api/photos/' + id;
  return { id, url, thumb: url + '/thumb' };
}

export function photosByEvent(db, tripId) {
  const query = db.prepare('SELECT id,event,endpoint,lat,lng FROM photos WHERE trip=? ORDER BY rowid');
  const result = new Map();
  for (const { id, event, endpoint, lat, lng } of query.iterate(tripId)) {
    if (!result.has(event)) result.set(event, []);
    result.get(event).push({ endpoint, atUpload: { lat, lng }, ...photoLinks(id) });
  }
  return result;
}

export function journalRoutes(app, store) {
  const { db } = store;
  app.get('/api/journal/backup', async (_req, res) => {
    const folder = await mkdtemp(join(tmpdir(), 'calendar-backup-'));
    try {
      const file = join(folder, 'journal.sqlite');
      await backup(db, file);
      res.set('Cache-Control', 'no-store');
      await new Promise((resolve, reject) =>
        res.download(file, 'journal.sqlite', (error) => (error ? reject(error) : resolve())),
      );
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  });
  const allPhotos = db.prepare('SELECT id,trip,event,endpoint,lat,lng FROM photos ORDER BY rowid');
  const allEvents = db.prepare('SELECT trip,block FROM events ORDER BY trip,day,start');
  const findPlace = db.prepare('SELECT block FROM events WHERE trip=? AND id=?');
  function place(trip, event, endpoint) {
    if (!['location', 'destination'].includes(endpoint)) return;
    const row = findPlace.get(trip, event);
    return row && JSON.parse(row.block)[endpoint];
  }
  const version = db.prepare(
    "SELECT total_changes() || '-' || data_version AS value FROM pragma_data_version",
  );
  let cachedVersion;
  let payload = '';
  let tag;
  app.get('/api/atlas', (req, res) => {
    const { value } = version.get();
    function sendIndex() {
      res.set('ETag', tag).set('Cache-Control', 'private, no-cache');
      if (req.get('If-None-Match') === tag || req.fresh) return res.status(304).end();
      return res.type('json').send(payload);
    }
    if (cachedVersion === value) return sendIndex();
    const trips = new Map(
      store
        .list()
        .map((cal) => [cal.id, { id: cal.id, name: cal.name, ...calendarWindow(cal.state), events: [] }]),
    );
    const photos = new Map();
    for (const p of allPhotos.all()) {
      const key = JSON.stringify([p.trip, p.event, p.endpoint]);
      if (!photos.has(key)) photos.set(key, { place: { lat: p.lat, lng: p.lng }, list: [] });
      photos.get(key).list.push(photoLinks(p.id));
    }
    for (const row of allEvents.all()) {
      const block = JSON.parse(row.block);
      // Full-resolution legacy geometry is available on demand through
      // /api/maps/route. Keep the atlas index small even for long drives.
      if (block.preciseRouteCache?.coords?.length > 256) delete block.preciseRouteCache;
      const eventPhotos = {};
      for (const endpoint of ['location', 'destination']) {
        const saved = photos.get(JSON.stringify([row.trip, block.id, endpoint]));
        if (saved && !block[endpoint]) {
          // A photo stays reachable if its coordinates are cleared in the timeline.
          block[endpoint] = { ...saved.place, name: block.title || 'Photographed stop' };
          (block.photoOnlyEndpoints ??= []).push(endpoint);
        }
        if (block[endpoint]) eventPhotos[endpoint] = saved?.list || [];
      }
      trips.get(row.trip).events.push({ ...block, photos: eventPhotos });
    }
    // Saving route geometry also advances total_changes(). Avoid resetting
    // open previews or keyboard focus when the visible index hasn't changed.
    const next = JSON.stringify([...trips.values()]);
    if (next !== payload) tag = '"' + randomUUID() + '"';
    payload = next;
    cachedVersion = value;
    return sendIndex();
  });
  const priorPhoto = db.prepare('SELECT trip,event,endpoint,lat,lng,original FROM photos WHERE id=?');
  const addPhoto = db.prepare('INSERT INTO photos VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING');
  app.post(
    '/api/calendars/:trip/events/:event/:endpoint/photos',
    express.raw({ type: Object.values(mimeTypes), limit: '16mb' }),
    async (req, res) => {
      const { trip, event, endpoint } = req.params;
      const key = req.get('Idempotency-Key');
      if (key !== undefined && !photoId.safeParse(key).success)
        return res.status(400).json({ error: 'Idempotency-Key must be a UUID.' });
      if (!Buffer.isBuffer(req.body))
        return res.status(415).json({ error: 'Choose a JPEG, PNG or WebP photo.' });
      const id = key ?? randomUUID();
      // The calendar snapshot predates reading the upload body. Recheck the
      // pin after image processing in case it moved while the bytes arrived.
      const stop = ['location', 'destination'].includes(endpoint) &&
        Object.values(req.calendar.state.events).flat().find(e => e.id === event)?.[endpoint];
      const appPath = '/?' + new URLSearchParams({ trip, photo: id });
      const receipt = { ...photoLinks(id), calendarId: trip, eventId: event, endpoint, appPath };
      function replay(saved) {
        if (saved.trip !== trip || saved.event !== event || saved.endpoint !== endpoint || !req.body.equals(saved.original))
          return res.status(409).json({ error: 'This Idempotency-Key already belongs to a different photo or stop.' });
        res.json({ ...receipt, place: place(trip, event, endpoint) || { lat: saved.lat, lng: saved.lng } });
      }
      const prior = key && priorPhoto.get(id);
      if (prior) return replay(prior);
      if (!stop) return res.status(404).json({ error: 'This stop has no saved location.' });
      let thumb, mime;
      try {
        const image = sharp(req.body, { limitInputPixels: 64_000_000 });
        mime = mimeTypes[(await image.metadata()).format];
        if (!mime) throw new Error('Unsupported image');
        thumb = await image
          .rotate()
          .resize(360, 300, { fit: 'cover', withoutEnlargement: true })
          .webp({ quality: 77 })
          .toBuffer();
      } catch {
        return res
          .status(422)
          .json({ error: 'This image could not be read. Use a JPEG, PNG or WebP under 64 megapixels.' });
      }
      const current = place(trip, event, endpoint);
      if (!current || current.lat !== stop.lat || current.lng !== stop.lng)
        return res.status(409).json({ error: 'The location changed during upload.' });
      // A concurrent retry can finish processing its thumbnail first.
      const insert = addPhoto.run(id, trip, event, endpoint, stop.lat, stop.lng, mime, req.body, thumb);
      if (!insert.changes) return replay(priorPhoto.get(id));
      res.status(201).json({ ...receipt, place: current });
    },
  );
  app.delete('/api/photos/:id', (req, res) => {
    const deleted = db.prepare('DELETE FROM photos WHERE id=?').run(req.params.id);
    if (!deleted.changes) return res.status(404).json({ error: 'Photo not found.' });
    res.status(204).end();
  });
  for (const thumb of [false, true]) {
    const query = db.prepare(
      'SELECT mime,' + (thumb ? 'thumb' : 'original') + ' AS bytes FROM photos WHERE id=?',
    );
    app.get('/api/photos/:id' + (thumb ? '/thumb' : ''), (req, res) => {
      const p = query.get(req.params.id);
      if (!p) return res.status(404).end();
      res
        .set('Cache-Control', 'private, max-age=86400')
        .type(thumb ? 'image/webp' : p.mime)
        .send(Buffer.from(p.bytes));
    });
  }
}
