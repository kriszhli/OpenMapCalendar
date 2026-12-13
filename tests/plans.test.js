import test from 'node:test';
import assert from 'node:assert/strict';
import { byPeriod, dayCount, dateRange, periodOf, sampleSchedule } from '../src/journal/plans.ts';
import { samples } from '../src/journal/samples.ts';

test('active itineraries stay in plans through their final local day', () => {
  const item = { startDate: '2026-12-10', endDate: '2026-12-13' };
  for (const today of ['2026-12-09', '2026-12-10', '2026-12-12', '2026-12-13']) {
    assert.equal(periodOf(item, today), 'plans');
  }
  assert.equal(periodOf(item, '2026-12-14'), 'history');
});

test('plans start soonest first and history ends most recently first without changing the atlas order', () => {
  const item = (name, startDate, endDate = startDate) => ({ name, startDate, endDate });
  const entries = [
    item('Oldest', '2024-03-10'),
    item('Future', '2028-11-09'),
    item('Today', '2026-12-13'),
    item('Yesterday', '2026-12-12'),
    item('Ongoing', '2026-12-11', '2026-12-15'),
  ];
  const { plans, history } = byPeriod(entries, '2026-12-13');
  assert.deepEqual(plans, [entries[4], entries[2], entries[1]]);
  assert.deepEqual(history, [entries[3], entries[0]]);
  assert.deepEqual(byPeriod([], '2026-12-13'), { plans: [], history: [] });
});

test('inclusive day counts handle leap days, year changes and daylight saving boundaries', () => {
  assert.equal(dayCount('2026-12-13', '2026-12-13'), 1);
  assert.equal(dayCount('2024-02-28', '2024-03-01'), 3);
  assert.equal(dayCount('2026-03-07', '2026-03-09'), 3);
  assert.equal(dayCount('2026-10-31', '2026-11-02'), 3);
  assert.equal(dayCount('2026-12-31', '2027-01-01'), 2);
  assert.match(dateRange({ startDate: '2026-12-31', endDate: '2027-01-01' }), /2026.*2027/);
});

test('sample schedules reuse every mapped visit with its times, day, notes and photos', () => {
  for (const item of samples) {
    const schedule = sampleSchedule(item);
    assert.equal(schedule.startDate, item.startDate);
    assert.equal(schedule.numDays, dayCount(item.startDate, item.endDate));
    assert.deepEqual(Object.values(schedule.events).flat(), item.events);
    for (const event of item.events) {
      assert.ok(event.dayIndex >= 0 && event.dayIndex < schedule.numDays);
      assert.ok(schedule.events[event.dayIndex].includes(event));
      assert.ok(schedule.startHour * 60 <= event.startMinutes);
      assert.ok(schedule.endHour * 60 >= event.endMinutes);
    }
  }
  const bay = sampleSchedule(samples.find((item) => item.id === 'bay-area'));
  assert.equal(bay.startHour, 6);
  assert.equal(bay.numDays, 4);
  assert.equal(Object.values(bay.events).flat().length, 18);
});
