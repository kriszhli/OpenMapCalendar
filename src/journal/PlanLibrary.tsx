import { useEffect, useRef } from 'react';
import { ChevronRight, Download, History, Map as FoldedMap, PanelLeftOpen, Search, X } from 'lucide-react';
import { dateLabel, stops, type Trip } from './model';
import { dateRange, type Period } from './plans';

interface Props {
  period: Period;
  items: Trip[];
  selected?: Trip;
  loading: boolean;
  sample: boolean;
  sampleHistory?: Trip[];
  browsingSamples: boolean;
  search: string;
  onSearch: (value: string) => void;
  onOpen: (period: Period) => void;
  onSelect: (id: string | null) => void;
}

function Cover({ item }: { item: Trip }) {
  const photo = stops(item).find((stop) => stop.photos.length)?.photos[0];
  return photo ? (
    <img className="plan-cover" src={photo.thumb} alt="" loading="lazy" />
  ) : (
    <time className="plan-cover" dateTime={item.startDate} aria-hidden="true">
      <span>{dateLabel(item.startDate, { month: 'short' })}</span>
      {dateLabel(item.startDate, { day: 'numeric' })}
    </time>
  );
}

export default function PlanLibrary({
  period,
  items,
  selected,
  loading,
  sample,
  sampleHistory,
  browsingSamples,
  search,
  onSearch,
  onOpen,
  onSelect,
}: Props) {
  const active = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    active.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [selected?.id]);
  const upcoming = period === 'plans';
  const title = upcoming ? 'All plans' : 'History';
  return (
    <aside id="plan-library" className={'plan-library' + (selected ? ' compact' : '')} aria-label={title}>
      {selected ? (
        <button
          className="expand-library icon-btn"
          onClick={() => onOpen(period)}
          title={'Show ' + title.toLowerCase()}
          aria-label={'Show ' + title.toLowerCase()}
        >
          <PanelLeftOpen />
        </button>
      ) : (
        <>
          <header className="journal-heading">
            <h2>{title}</h2>
            <button className="close-list icon-btn" aria-label="Close list" onClick={() => onSelect(null)}>
              <X />
            </button>
          </header>
          {(items.length > 0 || search) && (
            <label className="plan-search">
              <Search />
              <input
                aria-label="Search names or places"
                placeholder="Search names or places"
                type="search"
                value={search}
                onChange={(e) => onSearch(e.target.value)}
              />
            </label>
          )}
        </>
      )}
      <div className="plan-entries">
        {sample && !selected && items.length > 0 && <p className="sample-label">Sample itineraries</p>}
        {items.map((item) => (
          <button
            key={item.id}
            ref={item.id === selected?.id ? active : undefined}
            className="plan-entry"
            aria-label={item.name}
            aria-current={item.id === selected?.id ? 'true' : undefined}
            title={selected ? item.name + ' · ' + dateRange(item) : undefined}
            onClick={() => onSelect(item.id)}
          >
            <Cover item={item} />
            {!selected && (
              <>
                <span>
                  <strong>{item.name}</strong>
                  <small>{dateRange(item)}</small>
                </span>
                <ChevronRight className="entry-arrow" />
              </>
            )}
          </button>
        ))}
        {!items.length && (
          <div className="library-empty">
            <p>
              {loading
                ? 'Loading…'
                : search
                  ? 'No matching itineraries'
                  : upcoming
                    ? 'No upcoming plans'
                    : 'No past itineraries'}
            </p>
            {!search && !loading && (
              <button onClick={() => onOpen(upcoming ? 'history' : 'plans')}>
                {sampleHistory ? (
                  <span className="sample-covers">
                    {sampleHistory.map((entry) => (
                      <Cover item={entry} key={entry.id} />
                    ))}
                  </span>
                ) : (
                  upcoming && <History />
                )}
                {upcoming ? (sample ? 'View samples in History' : 'View history') : 'View plans'}
              </button>
            )}
          </div>
        )}
      </div>
      {!selected && !loading && (
        <footer className="library-links">
          {!sample && (
            <>
              <a href="/?sample=bay-area">
                <FoldedMap /> Explore sample schedules
              </a>
              <a href="/api/journal/backup" download="journal.sqlite">
                <Download /> Back up journal
              </a>
            </>
          )}
          {browsingSamples && (
            <a href="/">
              <FoldedMap /> Return to my atlas
            </a>
          )}
        </footer>
      )}
    </aside>
  );
}
