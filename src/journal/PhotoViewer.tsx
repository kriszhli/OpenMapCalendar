import { useLayoutEffect, useRef, useState, type Touch } from 'react';
import { ArrowLeft, ArrowRight, ArrowUpRight, Trash2, X } from 'lucide-react';
import { dayLabel, type Photo, type Stop } from './model';
import './photoViewer.css';

interface Entry {
  photo: Photo;
  stop: Stop;
}

interface Props {
  items: Entry[];
  initial: Entry;
  origin: HTMLElement | null;
  onClose: () => void;
  onSelect: (stop: Stop) => void;
  onDelete?: (photo: Photo) => Promise<void>;
}

const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Translate the print's centre to the pin, preserving the original photo's proportions.
function pinTransform(print: HTMLElement, origin: HTMLElement | null) {
  if (!origin?.isConnected) return;
  const source = origin.getBoundingClientRect();
  if (!source.width || !source.height) return;
  const target = print.getBoundingClientRect();
  const x = source.left + source.width / 2 - (target.left + target.width / 2);
  const y = source.top + source.height / 2 - (target.top + target.height / 2);
  const scale = Math.min(source.width / print.offsetWidth, source.height / print.offsetHeight);
  return `translate(${x}px, ${y}px) rotate(-4deg) scale(${scale})`;
}

export default function PhotoViewer({ items, initial, origin, onClose, onSelect, onDelete }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const print = useRef<HTMLElement>(null);
  const touch = useRef<Touch | null>(null);
  const [photoId, setPhotoId] = useState(initial.photo.id);
  const [error, setError] = useState('');
  const [deleting, setDeleting] = useState(false);
  const [closing, setClosing] = useState(false);
  const [imageError, setImageError] = useState(false);
  const index = items.findIndex((item) => item.photo.id === photoId);
  const { photo, stop } = items[index] ?? initial;
  const canPage = items.length > 1 && index >= 0;
  const busy = deleting || closing;
  const direction = useRef(0);

  useLayoutEffect(() => {
    if (index < 0 && !deleting) onClose();
  }, [index, deleting, onClose]);

  useLayoutEffect(() => {
    const el = dialog.current!;
    el.showModal();
    closeButton.current?.focus({ preventScroll: true });
    return () => {
      el.close();
      origin?.focus({ preventScroll: true });
    };
  }, [origin]);

  function reveal(image: HTMLImageElement) {
    const frame = print.current;
    if (!frame || closing) return;
    frame.style.setProperty('--ratio', String(image.naturalWidth / image.naturalHeight));
    frame.removeAttribute('aria-busy');
    if (reducedMotion()) return;
    const from = direction.current === 0 && pinTransform(frame, origin);
    frame.animate(
      [
        { transform: from || `translateX(${direction.current * 32}px) scale(.97)`, opacity: from ? 1 : 0 },
        { transform: 'rotate(-1deg)', opacity: 1 },
      ],
      { duration: from ? 550 : 320, easing: 'cubic-bezier(.22,.8,.23,1)' },
    );
  }

  async function close() {
    if (busy) return;
    setClosing(true);
    const frame = print.current;
    if (frame && !reducedMotion()) {
      const to = photo.id === initial.photo.id && pinTransform(frame, origin);
      const exit = frame.animate(
        { transform: to || 'scale(.96)', opacity: to ? 1 : 0 },
        { duration: to ? 360 : 180, easing: 'cubic-bezier(.5,0,.33,1)', fill: 'forwards' },
      );
      await exit.finished.catch(() => {});
    }
    onClose();
  }

  function step(delta: number) {
    if (!canPage || busy) return;
    direction.current = delta;
    setImageError(false);
    setError('');
    setPhotoId(items[(index + delta + items.length) % items.length].photo.id);
  }

  async function remove() {
    if (!onDelete || busy || !window.confirm('Remove this photograph from the journal?')) return;
    setDeleting(true);
    try {
      await onDelete(photo);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove this photo.');
      setDeleting(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      className="photo-viewer"
      aria-label="Photo viewer"
      data-closing={closing}
      onCancel={(e) => {
        e.preventDefault();
        void close();
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') step(-1);
        if (e.key === 'ArrowRight') step(1);
      }}
    >
      <header className="viewer-bar">
        <h2>{stop.trip.name}</h2>
        {onDelete && (
          <button disabled={busy} aria-label="Remove photo" title="Remove photo" onClick={remove}>
            <Trash2 />
          </button>
        )}
        <button ref={closeButton} disabled={busy} aria-label="Close" title="Close" onClick={close}>
          <X />
        </button>
      </header>
      <div
        className="viewer-stage"
        onClick={(e) => {
          if (e.target === e.currentTarget) void close();
        }}
        onTouchStart={(e) => {
          touch.current = e.touches.length === 1 ? e.touches[0] : null;
        }}
        onTouchEnd={(e) => {
          if (!touch.current) return;
          const dx = e.changedTouches[0].clientX - touch.current.clientX;
          const dy = e.changedTouches[0].clientY - touch.current.clientY;
          if (Math.abs(dx) > 48 && Math.abs(dx) > 1.5 * Math.abs(dy)) step(dx < 0 ? 1 : -1);
          touch.current = null;
        }}
      >
        {imageError ? (
          <p role="alert">This photo couldn’t be loaded.</p>
        ) : (
          <figure className="viewer-print" ref={print} key={photo.id} aria-busy="true">
            <img
              className="viewer-image"
              src={photo.url}
              alt={stop.place.name}
              draggable={false}
              onLoad={(e) => reveal(e.currentTarget)}
              onError={() => setImageError(true)}
            />
            <figcaption title={stop.place.name}>{stop.place.name}</figcaption>
          </figure>
        )}
      </div>
      {stop.event.description && <p className="viewer-note">{stop.event.description}</p>}
      {error && (
        <p role="alert" className="viewer-error">
          {error}
        </p>
      )}
      <footer className="viewer-bar">
        <span aria-live="polite">
          {dayLabel(stop.trip, stop.event.dayIndex, { month: 'short', day: 'numeric', year: 'numeric' })}
          {' · '}
          {stop.time}
        </span>
        {canPage && (
          <div className="viewer-pager">
            <button disabled={busy} onClick={() => step(-1)} aria-label="Previous photo">
              <ArrowLeft />
            </button>
            <span aria-live="polite">
              {index + 1} of {items.length}
            </span>
            <button disabled={busy} onClick={() => step(1)} aria-label="Next photo">
              <ArrowRight />
            </button>
          </div>
        )}
        <button className="viewer-stop" disabled={busy} onClick={() => onSelect(stop)}>
          View stop <ArrowUpRight />
        </button>
      </footer>
    </dialog>
  );
}
