import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  History,
  PanelLeft,
  Ellipsis,
  CalendarDays,
  Camera,
  ChevronRight,
  Globe,
  Map as FoldedMap,
  Images,
  MapPin,
  Plus,
  Route,
  Upload,
  X,
} from 'lucide-react';
import { modeLabels, minutesToTime } from '../types';
import PlaceFinder from './PlaceFinder';
import PlanLibrary from './PlanLibrary';
import Timeline from '../components/Timeline';
import { byPeriod, dateRange, dayCount, periodOf, type Period } from './plans';
import AtlasMap from './AtlasMap';
import PhotoViewer from './PhotoViewer';
import { connections, dayLabel, directions, stops, type Photo, type Stop, type Trip } from './model';
import './journal.css';

async function request(url: string, options?: RequestInit) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const message = await response.json().catch(() => ({}));
    throw new Error(message.error || 'Request failed (' + response.status + ').');
  }
  return response.status === 204 ? null : response.json();
}
const post = (body: unknown) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
const messageOf = (e: unknown) => (e instanceof Error ? e.message : 'Please try again.');
type Coordinates = { lat: number; lng: number };
type Props = { today: string; entry: URLSearchParams };

function connectionTime(minutes: number) {
  const total = Math.abs(minutes);
  const days = Math.floor(total / 1440);
  const hours = Math.floor((total % 1440) / 60);
  const rest = total % 60;
  const duration = [days && days + 'd', hours && hours + 'h', rest && rest + ' min']
    .filter(Boolean)
    .join(' ');
  return (duration || '0 min') + (minutes < 0 ? ' overlap' : ' available');
}

function Dialog({ title, close, children }: { title: string; close: () => void; children: React.ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current;
    el?.showModal();
    return () => el?.close();
  }, []);
  return (
    <dialog ref={ref} className="journal-dialog" onCancel={close} aria-label={title}>
      <header>
        <h2>{title}</h2>
        <button className="icon-btn" aria-label="Close dialog" onClick={close}>
          <X />
        </button>
      </header>
      {children}
    </dialog>
  );
}

export default function Journal({ today, entry }: Props) {
  const [data, setData] = useState<{ trips: Trip[]; demo: boolean } | null>(null);
  const browsingSamples = entry.has('sample') || entry.has('samples');
  const sample = useRef(browsingSamples);
  const requested = entry.get('sample') ?? entry.get('plan') ?? entry.get('trip');
  const view = entry.get('view');
  const [id, setId] = useState(requested);
  const [wall, setWall] = useState(view === 'photos');
  const [timeline, setTimeline] = useState(view === 'calendar' || view === 'timeline');
  const [library, setLibrary] = useState<Period | null>(view === 'history' || view === 'plans' ? view : null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const opened = useRef(false);
  const [search, setSearch] = useState('');
  const [selection, setSelection] = useState<{ key: string } | null>(null);
  const selectedKey = selection?.key;
  const currentStop = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selectedKey)
      currentStop.current?.scrollIntoView({
        block: 'nearest',
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
      });
  }, [selectedKey, timeline]);
  const [newPlan, setNewPlan] = useState(false);
  const [adding, setAdding] = useState(false);
  const [picked, setPicked] = useState<Coordinates | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [viewer, setViewer] = useState<{
    photo: Photo;
    stop: Stop;
    origin: HTMLElement | null;
  } | null>(null);
  const version = useRef(0);
  const etag = useRef('');
  const refresh = useCallback(async () => {
    const seq = ++version.current;
    const response = await fetch('/api/atlas', {
      cache: 'no-store',
      headers: etag.current ? { 'If-None-Match': etag.current } : {},
    });
    if (response.status === 304) return;
    if (!response.ok) throw new Error('Could not load the travel atlas.');
    const result: Trip[] = await response.json();
    const demo = result.length === 0 || sample.current;
    const trips = demo ? (await import('./samples')).samples : result;
    if (seq === version.current) {
      if (!opened.current && (requested || view === 'calendar' || view === 'timeline')) {
        const trip = requested ? trips.find((t) => t.id === requested) : trips[0];
        setId(trip?.id ?? null);
        const pins = trip ? stops(trip) : [];
        const stop = entry.has('photo')
          ? pins.find((s) => s.photos.some((p) => p.id === entry.get('photo')))
          : pins.find(
              (s) =>
                s.event.id === entry.get('event') &&
                (!entry.has('endpoint') || s.endpoint === entry.get('endpoint')),
            );
        if (stop) {
          setSelection({ key: stop.key });
          const photo = stop.photos.find((p) => p.id === entry.get('photo'));
          if (photo) setViewer({ stop, photo, origin: null });
        } else if (
          !trip ||
          entry.has('photo') ||
          (entry.has('event') && !trip.events.some((e) => e.id === entry.get('event')))
        ) {
          setError('This link no longer matches an itinerary, stop or photo.');
        }
      }
      opened.current = true;
      etag.current = response.headers.get('ETag') || '';
      setData({ trips, demo });
    }
  }, [entry, requested, view]);
  useEffect(() => {
    const update = () => refresh().catch((e) => setError(messageOf(e)));
    void update();
    const timer = window.setInterval(update, 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);
  const { trips, demo } = data ?? {};
  const trip = trips?.find((t) => t.id === id);
  const sections = useMemo(() => byPeriod(trips ?? [], today), [trips, today]);
  const period = trip ? periodOf(trip, today) : library;
  const visible = period ? sections[period] : trips;
  const filtered = useMemo(
    () =>
      (visible ?? []).filter((t) =>
        (
          t.name +
          ' ' +
          t.events.map((e) => (e.location?.name || '') + ' ' + (e.destination?.name || '')).join(' ')
        )
          .toLowerCase()
          .includes(search.toLowerCase()),
      ),
    [visible, search],
  );
  // Retain the sample atlas beside an empty Plans list. Its covers open
  // History just as they do from the full-width map.
  const sampleHistory = demo && period === 'plans' && !visible?.length ? sections.history : undefined;
  const points = useMemo(
    () => (trip ? [trip] : (sampleHistory ?? filtered)).flatMap(stops),
    [trip, sampleHistory, filtered],
  );
  // Follow a moved stop without recentering the map on unrelated edits.
  const selectedStop = points.find((s) => s.key === selectedKey);
  const { lat, lng } = selectedStop?.place ?? {};
  const eventId =
    selectedStop?.event.id ??
    (trip?.id === requested && timeline ? (entry.get('event') ?? undefined) : undefined);
  // Keep reloads and shared links on the open schedule. Older agent links
  // using "trip" and "calendar" are still accepted on entry.
  useEffect(() => {
    if (!data) return;
    const url = new URL(window.location.href);
    const params = url.searchParams;
    for (const key of ['plan', 'trip', 'sample', 'samples', 'view', 'event', 'endpoint', 'photo'])
      params.delete(key);
    const target = viewer?.stop.trip ?? trip;
    if (target) params.set(demo ? 'sample' : 'plan', target.id);
    else if (demo && browsingSamples) params.set('samples', '1');
    if (wall) params.set('view', 'photos');
    else if (trip && timeline) params.set('view', 'timeline');
    else if (library) params.set('view', library);
    if (viewer) params.set('photo', viewer.photo.id);
    else if (eventId && trip) {
      params.set('event', eventId);
      if (selectedStop) params.set('endpoint', selectedStop.endpoint);
    }
    if (url.href !== window.location.href) window.history.replaceState(null, '', url);
  }, [data, demo, trip, library, timeline, wall, viewer, eventId, selectedStop, browsingSamples]);
  const focus = useMemo(
    () =>
      selection && lat !== undefined && lng !== undefined ? { ...selection, place: { lat, lng } } : null,
    [selection, lat, lng],
  );
  const legs = useMemo(() => connections(trip ? points : []), [points, trip]);
  const collection = useMemo(
    () => points.flatMap((stop) => stop.photos.map((photo) => ({ photo, stop }))),
    [points],
  );
  const navigate = useCallback((next: string | null) => {
    setId(next);
    setLibrary(null);
    setTimeline(false);
    setEditing(false);
    setHovered(null);
    setWall(false);
    setSelection(null);
    setAdding(false);
    setPicked(null);
    setSearch('');
    setError('');
  }, []);
  const openLibrary = (next: Period) => {
    navigate(null);
    setLibrary(next);
  };
  const select = (stop: Stop) => {
    if (trip?.id !== stop.trip.id) navigate(stop.trip.id);
    setSelection({ key: stop.key });
    setHovered(null);
    setTimeline(false);
    setWall(false);
  };
  async function createPlan(form: HTMLFormElement) {
    const values = new FormData(form);
    setBusy(true);
    setError('');
    try {
      const startDate = String(values.get('date'));
      const numDays = dayCount(startDate, String(values.get('end') || startDate));
      if (numDays < 1 || numDays > 31) throw new Error('Choose a date range of 1 to 31 days.');
      const cal = await request('/api/calendars', post({ name: values.get('name'), startDate, numDays }));
      sample.current = false;
      etag.current = '';
      await refresh();
      navigate(cal.id);
      setNewPlan(false);
      setAdding(true);
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
    }
  }
  async function manage(name?: string) {
    if (!trip || demo) return;
    const count = collection.length;
    if (
      !name &&
      !window.confirm('Delete “' + trip.name + '” with all its events and ' + tally(count, 'photo') + '?')
    )
      return;
    setBusy(true);
    setError('');
    try {
      const url = '/api/calendars/' + encodeURIComponent(trip.id);
      const { revision } = await request(url);
      const headers = { 'If-Match': '"' + revision + '"' };
      if (name) {
        await request(url, {
          method: 'PATCH',
          headers: { ...headers, 'Content-Type': 'application/json' },
          body: JSON.stringify({ name }),
        });
      } else {
        await request(url + '?photoCount=' + count, { method: 'DELETE', headers });
        navigate(null);
      }
      setEditing(false);
      await refresh();
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
    }
  }
  const retryId = useRef('');
  async function saveStop(form: HTMLFormElement) {
    if (!trip || demo) return;
    if (!picked) {
      setError('Choose the location on the map or enter its coordinates.');
      return;
    }
    const f = new FormData(form);
    setBusy(true);
    setError('');
    try {
      const saved = await request(
        '/api/calendars/' + encodeURIComponent(trip.id) + '/events',
        post({
          eventId: retryId.current || (retryId.current = crypto.randomUUID()),
          title: f.get('title'),
          description: f.get('note'),
          date: f.get('date'),
          startTime: f.get('start'),
          endTime: f.get('end'),
          location: { name: f.get('place'), ...picked },
          transport: f.get('transport') || undefined,
        }),
      );
      await refresh();
      setAdding(false);
      setPicked(null);
      setSelection({ key: JSON.stringify([trip.id, saved.event.id, 'location']) });
      retryId.current = '';
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
    }
  }
  async function changeTransport(stop: Stop, transport: string) {
    setBusy(true);
    setError('');
    try {
      const url =
        '/api/calendars/' +
        encodeURIComponent(stop.trip.id) +
        '/events/' +
        encodeURIComponent(stop.event.id) +
        '/transport';
      await request(url, { ...post({ transport: transport || null }), method: 'PATCH' });
      await refresh();
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
    }
  }
  async function upload(stop: Stop, files: File[]) {
    if (!files.length || demo) return;
    setBusy(true);
    setError('');
    try {
      const [tripId, eventId, endpoint] = [stop.trip.id, stop.event.id, stop.endpoint].map(
        encodeURIComponent,
      );
      for (const file of files) {
        if (file.size > 16 * 1024 * 1024) throw new Error(file.name + ' exceeds the 16 MB limit.');
        await request('/api/calendars/' + tripId + '/events/' + eventId + '/' + endpoint + '/photos', {
          method: 'POST',
          headers: { 'Content-Type': file.type },
          body: file,
        });
      }
    } catch (e) {
      setError(messageOf(e));
    } finally {
      await refresh().catch((e) => setError(messageOf(e)));
      setBusy(false);
    }
  }
  const tally = (n: number, noun: string) => n + ' ' + noun + (n === 1 ? '' : 's');
  const startAdd = () => {
    retryId.current = '';
    setAdding(true);
    setHovered(null);
    setTimeline(false);
    setWall(false);
    setPicked(null);
    setError('');
  };
  return (
    <main className="journal">
      <header className="journal-nav">
        <h1>
          <button className="journal-brand" aria-label="Open Map Calendar" onClick={() => navigate(null)}>
            <Globe />
            <span>Open Map Calendar</span>
          </button>
        </h1>
        <nav aria-label="Workspace">
          <button
            className="plan-switch"
            aria-controls={period ? 'plan-library' : undefined}
            aria-expanded={period === 'plans'}
            onClick={() => (library === 'plans' ? navigate(null) : openLibrary('plans'))}
          >
            <PanelLeft /> All plans
          </button>
          <button
            aria-label="History"
            title="History"
            aria-expanded={period === 'history'}
            onClick={() => (library === 'history' ? navigate(null) : openLibrary('history'))}
          >
            <History /> <span>History</span>
          </button>
          <button
            aria-label={wall ? 'Map' : 'Photo wall'}
            title={wall ? 'Map' : 'Photo wall'}
            onClick={() => {
              setWall(!wall);
              setAdding(false);
              setPicked(null);
            }}
          >
            {wall ? <FoldedMap /> : <Images />} <span>{wall ? 'Map' : 'Photo wall'}</span>
          </button>
          <button
            className="new-plan"
            aria-label="New plan"
            title="New plan"
            onClick={() => {
              setNewPlan(true);
              setError('');
            }}
          >
            <Plus /> <span>New plan</span>
          </button>
        </nav>
      </header>
      <div className="journal-content">
        {error && !newPlan && !editing && (
          <div className="journal-error" role="alert">
            {error}
            <button aria-label="Dismiss error" onClick={() => setError('')}>
              <X size={16} />
            </button>
          </div>
        )}
        <div className={'atlas-workspace' + (trip ? ' detail-open' : period ? ' list-open' : ' map-only')}>
          {period && (
            <PlanLibrary
              period={period}
              items={filtered}
              selected={trip}
              loading={!data}
              sample={!!demo}
              sampleHistory={sampleHistory}
              browsingSamples={!!demo && browsingSamples}
              search={search}
              onSearch={setSearch}
              onOpen={openLibrary}
              onSelect={navigate}
            />
          )}
          {trip && (
            <aside key={trip.id} className="schedule-panel" aria-label="Schedule">
              <header className="journal-heading">
                <div className="heading-tools">
                  {!demo && (
                    <button
                      className="icon-btn"
                      aria-label="Manage itinerary"
                      title="Manage itinerary"
                      onClick={() => {
                        setEditing(true);
                        setError('');
                      }}
                    >
                      <Ellipsis />
                    </button>
                  )}
                  <button className="icon-btn" aria-label="Close schedule" onClick={() => navigate(null)}>
                    <X />
                  </button>
                </div>
                <button className="period-link" onClick={() => openLibrary(periodOf(trip, today))}>
                  {period === 'plans' ? 'Plans' : 'History'}
                  {demo && <span> · Sample</span>}
                </button>
                <h2>{trip.name}</h2>
                <p>{dateRange(trip)}</p>
                <p className="schedule-totals">
                  {tally(points.length, 'stop')} <i /> {tally(collection.length, 'photo')}
                </p>
              </header>
              {adding ? (
                <h3 className="add-heading">Add a stop</h3>
              ) : (
                <div className="schedule-tabs">
                  <button
                    aria-pressed={!timeline}
                    onClick={() => {
                      setTimeline(false);
                      setHovered(null);
                    }}
                  >
                    Schedule
                  </button>
                  <button
                    aria-pressed={timeline}
                    onClick={() => {
                      setTimeline(true);
                      setHovered(null);
                      setWall(false);
                    }}
                  >
                    <CalendarDays /> Timeline
                  </button>
                  {!demo && (
                    <button onClick={startAdd}>
                      <Plus /> Add stop
                    </button>
                  )}
                </div>
              )}
              {adding ? (
                <form
                  className="stop-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void saveStop(e.currentTarget);
                  }}
                >
                  <label>
                    Event title
                    <input name="title" placeholder="Morning at the museum" required autoFocus />
                  </label>
                  <PlaceFinder onPick={setPicked} />
                  <label>
                    Date
                    <input type="date" name="date" defaultValue={trip.startDate} required />
                  </label>
                  <div className="form-pair">
                    <label>
                      From
                      <input name="start" type="time" defaultValue="09:00" required />
                    </label>
                    <label>
                      To
                      <input name="end" type="time" defaultValue="10:00" required />
                    </label>
                  </div>
                  <label>
                    Arrive by
                    <select name="transport">
                      <option value="">Unspecified</option>
                      {Object.entries(modeLabels).map(([v, t]) => (
                        <option key={v} value={v}>
                          {t}
                        </option>
                      ))}
                    </select>
                  </label>
                  <fieldset>
                    <legend>Map position</legend>
                    <p>Click the map or enter coordinates.</p>
                    <div className="form-pair">
                      <label>
                        Latitude
                        <input
                          aria-label="Latitude"
                          type="number"
                          step="any"
                          min="-90"
                          max="90"
                          required
                          value={picked?.lat ?? ''}
                          onChange={(e) => setPicked({ lat: Number(e.target.value), lng: picked?.lng ?? 0 })}
                        />
                      </label>
                      <label>
                        Longitude
                        <input
                          aria-label="Longitude"
                          type="number"
                          step="any"
                          min="-180"
                          max="180"
                          required
                          value={picked?.lng ?? ''}
                          onChange={(e) => setPicked({ lng: Number(e.target.value), lat: picked?.lat ?? 0 })}
                        />
                      </label>
                    </div>
                  </fieldset>
                  <label>
                    Journal note (optional)
                    <textarea rows={2} name="note" placeholder="What do you want to remember?" />
                  </label>
                  <div className="form-buttons">
                    <button
                      type="button"
                      onClick={() => {
                        setAdding(false);
                        setPicked(null);
                      }}
                    >
                      Cancel
                    </button>
                    <button className="primary" disabled={busy}>
                      Save stop
                    </button>
                  </div>
                </form>
              ) : timeline ? (
                <Timeline
                  item={trip}
                  sample={!!demo}
                  eventId={eventId}
                  onRefresh={refresh}
                  hovered={hovered}
                  onHover={setHovered}
                  onPreview={(event) => {
                    const pin = points.find((s) => s.event.id === event.id);
                    if (pin) select(pin);
                  }}
                />
              ) : (
                <div className="agenda">
                  {!trip.events.length && (
                    <p className="journal-empty">Add a timed stop to start this itinerary.</p>
                  )}
                  {trip.events.map((event, index) => (
                    <div
                      key={event.id}
                      className="visit"
                      onMouseEnter={() => setHovered(event.id)}
                      onMouseLeave={() => setHovered(null)}
                    >
                      {(index === 0 || event.dayIndex !== trip.events[index - 1].dayIndex) && (
                        <h3>{dayLabel(trip, event.dayIndex)}</h3>
                      )}
                      <div className="visit-title">
                        <time>
                          {minutesToTime(event.startMinutes)}–{minutesToTime(event.endMinutes)}
                        </time>
                        <strong>{event.title || 'Untitled event'}</strong>
                      </div>
                      {points
                        .filter((s) => s.event.id === event.id)
                        .map((s) => {
                          const leg = legs.find((l) => l.to.key === s.key);
                          return (
                            <div
                              className="visit-stop"
                              ref={s.key === selectedKey ? currentStop : null}
                              key={s.key}
                            >
                              {leg && (
                                <div className="connection">
                                  <Route size={14} />
                                  <div>
                                    {leg.mode ? modeLabels[leg.mode] : 'Transfer'} from {leg.from.place.name}
                                    <small>
                                      {leg.depart} → {leg.arrive} · {connectionTime(leg.minutes)} ·{' '}
                                      <a href={directions(leg)} target="_blank" rel="noreferrer">
                                        Directions ↗
                                      </a>
                                    </small>
                                  </div>
                                </div>
                              )}
                              <button
                                className={'stop-link ' + (selectedKey === s.key ? 'selected' : '')}
                                onClick={() => select(s)}
                              >
                                <MapPin />
                                {event.location && event.destination && s.time + ' · '}
                                {s.place.name}
                                <ChevronRight />
                              </button>
                              {s.key === selectedKey && (
                                <div className="stop-detail">
                                  {event.description && <p className="stop-note">{event.description}</p>}
                                  {!demo && (
                                    <label className="stop-mode">
                                      Travel mode
                                      <select
                                        disabled={busy}
                                        value={s.event.transport || ''}
                                        onChange={(e) => void changeTransport(s, e.target.value)}
                                      >
                                        <option value="">Unspecified</option>
                                        {Object.entries(modeLabels).map(([value, title]) => (
                                          <option key={value} value={value}>
                                            {title}
                                          </option>
                                        ))}
                                      </select>
                                    </label>
                                  )}
                                  {s.photos.map((photo) => (
                                    <button
                                      key={photo.id}
                                      aria-label={'View photo of ' + s.place.name}
                                      onClick={(e) => setViewer({ stop: s, photo, origin: e.currentTarget })}
                                    >
                                      <img src={photo.thumb} alt={s.place.name} />
                                    </button>
                                  ))}
                                  {!demo && !s.event.photoOnlyEndpoints?.includes(s.endpoint) && (
                                    <label className="upload-btn">
                                      <Upload />
                                      {busy ? 'Uploading…' : 'Add photos'}
                                      <input
                                        type="file"
                                        accept="image/jpeg,image/png,image/webp"
                                        multiple
                                        disabled={busy}
                                        onChange={(e) => {
                                          void upload(s, Array.from(e.target.files || []));
                                          e.target.value = '';
                                        }}
                                      />
                                    </label>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      {!event.location && !event.destination && (
                        <span className="muted">No mapped location</span>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </aside>
          )}
          <section className="map-board" aria-label={wall ? 'Photo wall' : 'Map board'}>
            {wall ? (
              <div className="photo-grid">
                {collection.map(({ photo, stop }) => (
                  <button
                    className="wall-print"
                    key={photo.id}
                    onClick={(e) => setViewer({ photo, stop, origin: e.currentTarget })}
                  >
                    <img src={photo.thumb} alt={stop.place.name} loading="lazy" />
                    <strong>{stop.place.name}</strong>
                    <span>
                      {dayLabel(stop.trip, stop.event.dayIndex)} · {stop.time}
                    </span>
                  </button>
                ))}
                {!collection.length && (
                  <div className="wall-empty">
                    <Camera />
                    <h2>No photographs yet</h2>
                    <p>Select a mapped stop in its itinerary to add photos.</p>
                  </div>
                )}
              </div>
            ) : (
              <AtlasMap
                hoveredEventId={hovered}
                onPhoto={(stop, photo, origin) => setViewer({ stop, photo, origin })}
                dialogOpen={newPlan || editing || !!viewer}
                points={points}
                tripId={trip?.id || null}
                onTripChange={navigate}
                focus={focus}
                onSelect={select}
                onPick={adding && trip ? setPicked : undefined}
                picked={trip ? picked : null}
              />
            )}
          </section>
        </div>
      </div>
      {editing && trip && !demo && (
        <Dialog
          title="Manage itinerary"
          close={() => {
            setError('');
            setEditing(false);
          }}
        >
          <form
            className="stop-form"
            onSubmit={(e) => {
              e.preventDefault();
              void manage(String(new FormData(e.currentTarget).get('name')));
            }}
          >
            <label>
              Name
              <input name="name" required defaultValue={trip.name} autoFocus />
            </label>
            {error && <p role="alert">{error}</p>}
            <div className="form-buttons">
              <button type="button" className="delete-item" disabled={busy} onClick={() => void manage()}>
                Delete
              </button>
              <button className="primary" disabled={busy}>
                Save name
              </button>
            </div>
          </form>
        </Dialog>
      )}
      {newPlan && (
        <Dialog
          title="New plan"
          close={() => {
            setError('');
            setNewPlan(false);
          }}
        >
          <form
            className="stop-form"
            onSubmit={(e) => {
              e.preventDefault();
              void createPlan(e.currentTarget);
            }}
          >
            <label>
              Plan name
              <input name="name" required autoFocus placeholder="A weekend in Montréal" />
            </label>
            <label>
              Start date
              <input required name="date" type="date" defaultValue={today} />
            </label>
            <label>
              End date (optional)
              <input name="end" type="date" />
            </label>
            {error && <p role="alert">{error}</p>}
            <button className="primary" disabled={busy}>
              Create plan <ArrowRight />
            </button>
          </form>
        </Dialog>
      )}
      {viewer && (
        <PhotoViewer
          items={collection.filter(({ stop }) => stop.trip.id === viewer.stop.trip.id)}
          initial={viewer}
          origin={viewer.origin}
          onClose={() => setViewer(null)}
          onSelect={(stop) => {
            setViewer(null);
            select(stop);
          }}
          onDelete={
            demo
              ? undefined
              : async (photo) => {
                  await request(photo.url, { method: 'DELETE' });
                  await refresh();
                }
          }
        />
      )}
    </main>
  );
}
