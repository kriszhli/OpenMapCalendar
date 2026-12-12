import assert from 'node:assert/strict';
import test from 'node:test';
import { pixelZoom, ZoomMotion } from '../src/map/zoomMotion.ts';

test('a flick moves on the first frame and keeps coasting after the last input', () => {
  const motion = new ZoomMotion();
  for (let i = 0; i < 10; i++) {
    motion.push(pixelZoom(-30, false), true);
    assert.ok(motion.advance(1000 / 60) > 0.05);
  }
  const early = motion.advance(150);
  const late = motion.advance(150);
  assert.ok(early > late && late > 0.05);
  assert.ok(motion.advance(700) < late);
  assert.equal(motion.remaining, 0);
});

test('refresh rate and coalesced input do not change the final zoom distance', () => {
  const travel = (intervals, samples) => {
    const motion = new ZoomMotion();
    let zoom = 0;
    for (const delta of samples) {
      motion.push(pixelZoom(delta, true), true);
      for (const ms of intervals) zoom += motion.advance(ms);
    }
    return [zoom, zoom + motion.advance(Infinity)];
  };
  const samples = [3, 6, 12, 15, 9, 7, 5, 2, 1];
  const [at60, total] = travel([1000 / 60], samples);
  const [at120] = travel([1000 / 120, 1000 / 120], samples);
  assert.ok(Math.abs(at60 - at120) < 1e-9);
  assert.ok(Math.abs(total + 1.5) < 1e-9);
  assert.equal(travel([7, 25], [60])[1], -1.5);
});

test('a reversal drops outstanding travel on the very next frame', () => {
  const motion = new ZoomMotion();
  motion.push(2, true);
  motion.advance(35);
  motion.push(-0.1, true);
  const first = motion.advance(8);
  assert.ok(first < 0);
  assert.equal(first + motion.advance(Infinity), -0.1);
});

test('fine corrections and mouse wheel steps settle quickly, and large flicks have bounded glide', () => {
  for (const [delta, continuous] of [[pixelZoom(-4, false), true], [-0.4, false]]) {
    const motion = new ZoomMotion();
    motion.push(delta, continuous);
    assert.equal(motion.advance(120), delta);
    assert.equal(motion.remaining, 0);
  }
  const motion = new ZoomMotion();
  motion.push(8, true);
  motion.advance(100);
  assert.ok(motion.remaining > 0 && motion.remaining < 1);
});
