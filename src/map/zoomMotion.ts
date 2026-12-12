// Wheel pixel deltas are already in CSS pixels. Scaling them again by
// display density makes the same gesture much slower on a Retina screen.
export function pixelZoom(deltaY: number, pinch: boolean) {
  return -deltaY / (pinch ? 40 : 160);
}

// Each input supplies a finite distance in zoom levels. Spend part of it
// immediately and let the rest coast. This also works with trackpads that
// already send a decaying stream of wheel events after the fingers lift.
export class ZoomMotion {
  private direct = 0;
  private glide = 0;

  get remaining() {
    return this.direct + this.glide;
  }

  push(delta: number, continuous: boolean) {
    if (delta * this.remaining < 0) this.direct = this.glide = 0;
    // Fast strokes build momentum. Small corrections and wheel detents
    // should settle quickly, even if the last stroke was a flick.
    const distance = this.remaining + delta;
    const fraction = continuous ? Math.min(0.5, Math.abs(distance) * 1.8) : 0;
    this.glide = Math.max(-1.5, Math.min(1.5, this.glide + delta * fraction));
    this.direct = distance - this.glide;
  }

  advance(ms: number) {
    const before = this.remaining;
    // Exponential friction keeps the timing independent of the refresh rate.
    this.direct *= Math.exp(-ms / 19);
    this.glide *= Math.exp(-ms / 170);
    if (Math.abs(this.remaining) < 0.003) this.direct = this.glide = 0;
    return before - this.remaining;
  }
}
