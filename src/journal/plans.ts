import type { TimeBlock, ViewMode } from '../types';
import type { Trip } from './model';

export type Period = 'plans' | 'history';

// ISO dates are local calendar days. A multi-day plan is still active
// throughout its last day, even if it started before today.
export function periodOf(item: Pick<Trip, 'endDate'>, today: string): Period {
  return item.endDate < today ? 'history' : 'plans';
}

export function byPeriod(items: Trip[], today: string) {
  const result: Record<Period, Trip[]> = { plans: [], history: [] };
  for (const item of items) result[periodOf(item, today)].push(item);
  result.plans.sort((a, b) => a.startDate.localeCompare(b.startDate) || a.name.localeCompare(b.name));
  result.history.sort((a, b) => b.endDate.localeCompare(a.endDate) || a.name.localeCompare(b.name));
  return result;
}

const dateFormat = new Intl.DateTimeFormat('en-US', { day: 'numeric', month: 'short', year: 'numeric' });

export function dateRange(item: Pick<Trip, 'startDate' | 'endDate'>) {
  const start = new Date(item.startDate + 'T12:00:00');
  const end = new Date(item.endDate + 'T12:00:00');
  return dateFormat.formatRange(start, end);
}

export function dayCount(start: string, end: string) {
  // Date-only inputs use UTC for the subtraction so DST cannot add or lose a day.
  return (Date.parse(end) - Date.parse(start)) / 86_400_000 + 1;
}

export interface Schedule {
  numDays: number;
  startDate: string;
  startHour: number;
  endHour: number;
  viewMode: ViewMode;
  events: Record<number, TimeBlock[]>;
}

// Read-only examples are projections of the same visits as the pins.
// Include empty days and early/late events, and never create a saved copy.
export function sampleSchedule(item: Trip): Schedule {
  const events: Schedule['events'] = {};
  let startHour = 7;
  let endHour = 20;
  for (const visit of item.events) {
    (events[visit.dayIndex] ??= []).push(visit);
    startHour = Math.min(startHour, Math.floor(visit.startMinutes / 60));
    endHour = Math.max(endHour, Math.ceil(visit.endMinutes / 60));
  }
  return {
    startDate: item.startDate,
    numDays: dayCount(item.startDate, item.endDate),
    startHour,
    endHour,
    viewMode: 'day',
    events,
  };
}
