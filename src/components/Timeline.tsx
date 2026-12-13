import { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, SlidersHorizontal } from 'lucide-react';
import type { TimeBlock, ViewMode } from '../types';
import { minutesToTime } from '../types';
import { dayLabel, type Trip } from '../journal/model';
import { sampleSchedule, type Schedule } from '../journal/plans';
import DayGrid from './DayGrid';
import './timeline.css';

interface Props {
  item: Trip;
  sample: boolean;
  eventId?: string;
  onPreview: (event: TimeBlock) => void;
  onRefresh: () => Promise<void>;
  onHover: (id: string | null) => void;
  hovered: string | null;
}

interface Session {
  base: Schedule;
  desired: Schedule;
  revision: number;
  busy: boolean;
}

// The editor is keyed by itinerary. A pending save always finishes against
// its original ID, even when another schedule is already open.
function useSchedule(item: Trip, sample: boolean, onRefresh: Props['onRefresh']) {
  const [state, setState] = useState(() => (sample ? sampleSchedule(item) : null));
  const [error, setError] = useState('');
  const session = useRef<Session | null>(null);
  const url = '/api/calendars/' + encodeURIComponent(item.id);

  const sync = useCallback(async () => {
    const current = session.current;
    if (!current || current.busy) return;
    current.busy = true;
    try {
      do {
        const submitted = current.desired;
        const dirty = submitted !== current.base;
        const response = await fetch(
          url,
          dirty
            ? {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  state: submitted,
                  baseState: current.base,
                  baseRevision: current.revision,
                }),
              }
            : undefined,
        );
        if (!response.ok) throw new Error('Schedule sync failed. Retrying…');
        const saved = await response.json();
        if (current.desired !== submitted) {
          if (dirty) {
            // Merge the next edit against what was actually on screen.
            current.base = submitted;
            current.revision = -1;
          }
          continue;
        }
        if (dirty || saved.revision !== current.revision) {
          current.revision = saved.revision;
          current.base = current.desired = saved.state;
          if (session.current === current) setState(saved.state);
          void onRefresh().catch(() => setError('Could not refresh the map.'));
        }
      } while (current.desired !== current.base);
      setError('');
    } catch {
      setError('Schedule sync failed. Retrying…');
    } finally {
      current.busy = false;
    }
  }, [onRefresh, url]);

  useEffect(() => {
    if (sample) return;
    const controller = new AbortController();
    let timer: number;
    async function load() {
      try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error();
        const { state, revision } = await response.json();
        if (controller.signal.aborted) return;
        session.current = { base: state, desired: state, revision, busy: false };
        setState(state);
        setError('');
        timer = window.setInterval(sync, 1000);
      } catch {
        if (controller.signal.aborted) return;
        setError('Could not load this schedule. Retrying…');
        timer = window.setTimeout(load, 3000);
      }
    }
    void load();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      session.current = null;
    };
  }, [url, sample, sync]);

  const change = useCallback(
    (edit: (prev: Schedule) => Schedule) => {
      const current = session.current;
      if (!current) return;
      current.desired = edit(current.desired);
      setState(current.desired);
      void sync();
    },
    [sync],
  );

  return { state, change, error };
}

export default function Timeline({ item, sample, eventId, onPreview, onRefresh, hovered, onHover }: Props) {
  const { state, change, error } = useSchedule(item, sample, onRefresh);
  const [sampleView, setSampleView] = useState<ViewMode>('day');
  const [settings, setSettings] = useState(false);
  const [day, setDay] = useState(() => item.events.find((e) => e.id === eventId)?.dayIndex ?? 0);
  const updateEvent = useCallback(
    (block: TimeBlock) =>
      change((prev) => ({
        ...prev,
        events: {
          ...prev.events,
          [block.dayIndex]: prev.events[block.dayIndex].map((e) => (e.id === block.id ? block : e)),
        },
      })),
    [change],
  );
  const createEvent = useCallback(
    (block: TimeBlock) =>
      change((prev) => ({
        ...prev,
        events: { ...prev.events, [block.dayIndex]: [...(prev.events[block.dayIndex] ?? []), block] },
      })),
    [change],
  );
  const deleteEvent = useCallback(
    (block: TimeBlock) =>
      change((prev) => ({
        ...prev,
        events: {
          ...prev.events,
          [block.dayIndex]: prev.events[block.dayIndex].filter((e) => e.id !== block.id),
        },
      })),
    [change],
  );
  if (!state)
    return (
      <p className="journal-empty" role="status">
        {error || 'Loading schedule…'}
      </p>
    );
  const { events, startDate, numDays, startHour, endHour } = state;
  const view = sample ? sampleView : state.viewMode;
  const currentDay = Math.min(day, numDays - 1);
  const update = (values: Partial<Schedule>) => change((prev) => ({ ...prev, ...values }));
  const blocks = Object.values(events).flat();
  const minDays = Math.max(1, ...blocks.map((e) => e.dayIndex + 1));
  const latestStart = Math.min(endHour - 1, ...blocks.map((e) => Math.floor(e.startMinutes / 60)));
  const earliestEnd = Math.max(startHour + 1, ...blocks.map((e) => Math.ceil(e.endMinutes / 60)));
  return (
    <div className="timeline" data-mode={view}>
      {error && <p role="alert">{error}</p>}
      <div className="timeline-nav">
        {(['day', 'row', 'grid'] as const).map((mode) => (
          <button
            key={mode}
            aria-pressed={mode === view}
            onClick={() => (sample ? setSampleView(mode) : update({ viewMode: mode }))}
          >
            {mode[0].toUpperCase() + mode.slice(1)}
          </button>
        ))}
        {!sample && (
          <button
            aria-label="Schedule settings"
            aria-expanded={settings}
            onClick={() => setSettings(!settings)}
          >
            <SlidersHorizontal />
          </button>
        )}
      </div>
      {settings && (
        <div className="schedule-settings">
          <label>
            Start date
            <input
              type="date"
              value={startDate}
              onChange={(e) => {
                if (e.target.value) update({ startDate: e.target.value });
              }}
            />
          </label>
          <label>
            Days
            <select value={numDays} onChange={(e) => update({ numDays: Number(e.target.value) })}>
              {Array.from({ length: 32 - minDays }, (_, i) => (
                <option key={i}>{minDays + i}</option>
              ))}
            </select>
          </label>
          <label>
            From
            <select value={startHour} onChange={(e) => update({ startHour: Number(e.target.value) })}>
              {Array.from({ length: latestStart + 1 }, (_, i) => (
                <option key={i} value={i}>
                  {minutesToTime(i * 60)}
                </option>
              ))}
            </select>
          </label>
          <label>
            To
            <select value={endHour} onChange={(e) => update({ endHour: Number(e.target.value) })}>
              {Array.from({ length: 25 - earliestEnd }, (_, i) => (
                <option key={i} value={i + earliestEnd}>
                  {minutesToTime((i + earliestEnd) * 60)}
                </option>
              ))}
            </select>
          </label>
        </div>
      )}
      {view === 'day' && numDays > 1 && (
        <div className="day-nav">
          <button
            aria-label="Previous day"
            disabled={currentDay === 0}
            onClick={() => setDay(currentDay - 1)}
          >
            <ChevronLeft />
          </button>
          <select
            aria-label="Schedule day"
            value={currentDay}
            onChange={(e) => setDay(Number(e.target.value))}
          >
            {Array.from({ length: numDays }, (_, i) => (
              <option key={i} value={i}>
                {dayLabel(state, i)}
              </option>
            ))}
          </select>
          <button
            aria-label="Next day"
            disabled={currentDay === numDays - 1}
            onClick={() => setDay(currentDay + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      )}
      <DayGrid
        numDays={numDays}
        startDate={new Date(startDate + 'T00:00:00')}
        startHour={startHour}
        endHour={endHour}
        viewMode={view}
        events={events}
        hoveredEventId={hovered}
        onBlockCreated={createEvent}
        onBlockUpdated={updateEvent}
        onBlockDeleted={deleteEvent}
        onPreview={sample ? onPreview : undefined}
        onHoverEvent={onHover}
        dayViewIndex={currentDay}
        focusEventId={eventId}
      />
    </div>
  );
}
