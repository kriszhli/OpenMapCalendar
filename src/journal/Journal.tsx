import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  CalendarDays,
  Camera,
  Download,
  ChevronRight,
  Globe,
  Map as FoldedMap,
  Images,
  MapPin,
  Plus,
  Route,
  Search,
  Upload,
  X,
} from 'lucide-react';
import { modeLabels, localDateString, minutesToTime } from '../types';
import PlaceFinder from './PlaceFinder';
import AtlasMap from './AtlasMap';
import PhotoViewer from './PhotoViewer';
import {
  connections,
  dateLabel,
  dayLabel,
  directions,
  stops,
  type Photo,
  type Stop,
  type Trip,
} from './model';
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
const dateRange = (trip: Trip) =>
  dateLabel(trip.startDate, { month: 'short', day: 'numeric', year: 'numeric' });
type Coordinates = { lat: number; lng: number };
type Props = { onTimeline: (id?: string) => void; entry: URLSearchParams };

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

export default function Journal({ onTimeline, entry }: Props) {
  const [data, setData] = useState<{ trips: Trip[]; demo: boolean } | null>(null);
  const sample = useRef(entry.get('sample'));
  const [id, setId] = useState(entry.get('sample') ?? entry.get('trip'));
  const [wall, setWall] = useState(entry.get('view') === 'photos');
  const [indexOpen, setIndexOpen] = useState(false);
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
  }, [selectedKey]);
  const [newTrip, setNewTrip] = useState(false);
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
    const demo = result.length === 0 || !!sample.current;
    const trips = demo ? (await import('./samples')).samples : result;
    if (seq === version.current) {
      if (!etag.current && (entry.has('trip') || sample.current)) {
        const trip = trips.find((t) => t.id === (sample.current ?? entry.get('trip')));
        const pins = trip ? stops(trip) : [];
        const stop = entry.has('photo')
          ? pins.find((s) => s.photos.some((p) => p.id === entry.get('photo')))
          : pins.find((s) => s.event.id === entry.get('event') && s.endpoint === entry.get('endpoint'));
        if (stop) {
          setSelection({ key: stop.key });
          const photo = stop.photos.find((p) => p.id === entry.get('photo'));
          if (photo) setViewer({ stop, photo, origin: null });
        } else if (!trip || entry.has('photo') || entry.has('event')) {
          setError('This link no longer matches a saved trip, pin or photo.');
        }
      }
      etag.current = response.headers.get('ETag') || '';
      setData({ trips, demo });
    }
  }, [entry]);
  useEffect(() => {
    const update = () => refresh().catch((e) => setError(messageOf(e)));
    void update();
    const timer = window.setInterval(update, 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);
  const { trips, demo } = data ?? {};
  const trip = trips?.find((t) => t.id === id);
  const filtered = useMemo(
    () =>
      (trips || []).filter((t) =>
        (
          t.name +
          ' ' +
          t.events.map((e) => (e.location?.name || '') + ' ' + (e.destination?.name || '')).join(' ')
        )
          .toLowerCase()
          .includes(search.toLowerCase()),
      ),
    [trips, search],
  );
  const points = useMemo(() => (trip ? [trip] : filtered).flatMap(stops), [trip, filtered]);
  // Follow a moved stop without recentering the map on unrelated edits.
  const { lat, lng } = points.find((s) => s.key === selectedKey)?.place ?? {};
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
    setIndexOpen(false);
    setSelection(null);
    setAdding(false);
    setPicked(null);
    setSearch('');
    setError('');
  }, []);
  const select = (stop: Stop) => {
    if (trip?.id !== stop.trip.id) navigate(stop.trip.id);
    setSelection({ key: stop.key });
    setWall(false);
  };
  async function createTrip(form: HTMLFormElement) {
    const values = new FormData(form);
    setBusy(true);
    setError('');
    try {
      const cal = await request(
        '/api/calendars',
        post({ name: values.get('name'), startDate: values.get('date') }),
      );
      sample.current = null;
      await refresh();
      navigate(cal.id);
      setWall(false);
      setNewTrip(false);
      setAdding(true);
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
        '/api/calendars/' + trip.id + '/events',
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
    setWall(false);
    setPicked(null);
    setError('');
  };
  return (
    <main className="journal">
      <header className="journal-nav">
        <h1>
          <button
            className="journal-brand"
            aria-label="Open Map Calendar"
            onClick={() => {
              navigate(null);
              setWall(false);
            }}
          >
            <Globe />
            <span>Open Map Calendar</span>
          </button>
        </h1>
        <nav aria-label="Workspace">
          <button
            className="trip-switch"
            aria-controls="trip-index"
            aria-expanded={indexOpen || !!trip}
            aria-label="All trips"
            onClick={() => {
              if (trip) {
                navigate(null);
                setIndexOpen(true);
              } else {
                setIndexOpen(!indexOpen);
                setSearch('');
              }
            }}
          >
            All trips <ChevronDown />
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
            aria-label="Calendar"
            title="Calendar"
            onClick={() => onTimeline(demo ? undefined : trip?.id)}
          >
            <CalendarDays /> <span>Calendar</span>
          </button>
          <button
            className="new-trip"
            aria-label="New trip"
            title="New trip"
            onClick={() => {
              setNewTrip(true);
              setError('');
            }}
          >
            <Plus /> <span>New trip</span>
          </button>
        </nav>
      </header>
      <div className="journal-content">
        {error && !newTrip && (
          <div className="journal-error" role="alert">
            {error}
            <button aria-label="Dismiss error" onClick={() => setError('')}>
              <X size={16} />
            </button>
          </div>
        )}
        <div className={'atlas-workspace' + (!trip && !indexOpen ? ' map-only' : '')}>
          <aside id="trip-index" className="trip-list" hidden={!trip && !indexOpen}>
            <header className="journal-heading">
              <button className="close-list icon-btn" aria-label="Close trips" onClick={() => navigate(null)}>
                <X />
              </button>
              {trip && (
                <button
                  className="back-link"
                  onClick={() => {
                    navigate(null);
                    setIndexOpen(true);
                  }}
                >
                  <ArrowLeft size={14} />
                  All trips
                </button>
              )}
              <h2>{trip ? trip.name : 'All trips'}</h2>
              <p>
                {trip ? dateRange(trip) : tally(filtered.length, 'trip')}
                <i /> {tally(points.length, 'stop')}
                <i />
                {tally(collection.length, 'photo')}
              </p>
            </header>
            {trip && (
              <div className="list-title">
                <h2>{adding ? 'Add a stop' : 'Itinerary'}</h2>
                {demo && <span className="sample-label">Sample trip</span>}
              </div>
            )}
            {adding && trip ? (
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
            ) : trip ? (
              <>
                {!demo && (
                  <div className="trip-actions">
                    <button onClick={startAdd}>
                      <Plus />
                      Add stop
                    </button>
                    <button onClick={() => onTimeline(trip.id)}>
                      <CalendarDays />
                      Timeline
                    </button>
                  </div>
                )}
                {!trip.events.length && (
                  <p className="journal-empty">Add a timed stop to start this itinerary.</p>
                )}
                {trip.events.map((event, index) => (
                  <div key={event.id} className="visit">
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
                              {s.time} · {s.place.name}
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
              </>
            ) : (
              <>
                <label className="trip-search">
                  <Search />
                  <input
                    aria-label="Search trips and places"
                    placeholder="Search trips or places"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                  />
                </label>
                <section className="trip-index" aria-label={demo ? 'Sample trips' : 'Trips'}>
                  <h2>{demo ? 'Sample trips' : 'Trips'}</h2>
                  {filtered.map((t) => {
                    const tripStops = stops(t);
                    const cover = tripStops.find((s) => s.photos.length)?.photos[0];
                    return (
                      <button className="trip-entry" key={t.id} onClick={() => navigate(t.id)}>
                        {cover && <img src={cover.thumb} alt="" loading="lazy" />}
                        <span>
                          <strong>{t.name}</strong>
                          <small>
                            <time dateTime={t.startDate}>{dateRange(t)}</time>
                            <span aria-hidden="true"> · </span>
                            {tally(tripStops.length, 'stop')}
                          </small>
                        </span>
                        <ChevronRight className="entry-arrow" />
                      </button>
                    );
                  })}
                </section>
                {!filtered.length && (
                  <p className="journal-empty">{data === null ? 'Loading trips…' : 'No matching trips.'}</p>
                )}
                {data && !demo && (
                  <footer className="library-links">
                    <a href="/?sample=bay-area">
                      <FoldedMap size={16} /> Explore the Bay Area sample
                    </a>
                    <a href="/api/journal/backup" download="journal.sqlite">
                      <Download size={16} /> Back up journal
                    </a>
                  </footer>
                )}
                {demo && entry.has('sample') && (
                  <footer className="library-links">
                    <a href="/">
                      <ArrowLeft size={16} /> Return to my atlas
                    </a>
                  </footer>
                )}
              </>
            )}
          </aside>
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
                onPhoto={(stop, photo, origin) => setViewer({ stop, photo, origin })}
                dialogOpen={newTrip || !!viewer}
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
      {newTrip && (
        <Dialog title="New trip" close={() => setNewTrip(false)}>
          <form
            className="stop-form"
            onSubmit={(e) => {
              e.preventDefault();
              void createTrip(e.currentTarget);
            }}
          >
            <label>
              Trip name
              <input name="name" required autoFocus placeholder="A weekend in Montréal" />
            </label>
            <label>
              Start date
              <input required name="date" type="date" defaultValue={localDateString(new Date())} />
            </label>
            {error && <p role="alert">{error}</p>}
            <button className="primary" disabled={busy}>
              Create trip <ArrowRight />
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
