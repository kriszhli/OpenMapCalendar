import L from 'leaflet';

// Leaflet 1.9 rounds the camera origin, each projected point and the
// translation of each tile level independently. A slow zoom then moves
// the pin, its road and the street beneath it on three different frames.
// Keep one fractional origin for the atlas, including after a drag.
export function pixelOrigin(map: L.Map, center: L.LatLng, zoom?: number) {
  return map.project(center, zoom).subtract(map.containerPointToLayerPoint(map.getSize().divideBy(2)));
}

export class AtlasViewport extends L.Map {
  // Orthographic, north-up tilt. The model and the interactive overlays
  // share the same ground projection, including drag and pointer zoom.
  private verticalScale = 1;

  setPitch(radians: number) {
    const next = Math.cos(radians);
    if (next === this.verticalScale) return;
    const center = this.getCenter();
    this.verticalScale = next;
    this.getPixelOrigin().y = pixelOrigin(this, center).y;
    this.fire('pitch');
  }

  override project(location: L.LatLngExpression, zoom?: number) {
    const point = super.project(location, zoom);
    point.y *= this.verticalScale;
    return point;
  }

  override unproject(point: L.PointExpression, zoom?: number) {
    if (this.verticalScale === 1) return super.unproject(point, zoom);
    const p = L.point(point);
    return super.unproject([p.x, p.y / this.verticalScale], zoom);
  }

  _getNewPixelOrigin(center: L.LatLng, zoom?: number) {
    return pixelOrigin(this, center, zoom);
  }

  override latLngToLayerPoint(location: L.LatLngExpression) {
    return this.project(location).subtract(this.getPixelOrigin());
  }
}

export class AtlasTiles extends L.TileLayer {
  _setZoomTransform(level: { el: HTMLElement; origin: L.Point; zoom: number }, center: L.LatLng, zoom: number) {
    const scale = this._map.getZoomScale(zoom, level.zoom);
    const offset = level.origin.multiplyBy(scale).subtract(pixelOrigin(this._map, center, zoom));
    L.DomUtil.setTransform(level.el, offset, scale);
  }
}

// These markers all use DivIcon. Only the stacking order needs an integer.
export class AtlasMarker extends L.Marker {
  override getEvents() {
    return { ...super.getEvents!(), pitch: this.update };
  }

  private place(point: L.Point) {
    const el = this.getElement()!;
    L.DomUtil.setPosition(el, point);
    el.style.zIndex = String(Math.round(point.y) + (this.options.zIndexOffset ?? 0));
  }

  _animateZoom({ center, zoom }: L.ZoomAnimEvent) {
    this.place(this._map.project(this.getLatLng(), zoom).subtract(pixelOrigin(this._map, center, zoom)));
  }

  update() {
    if (this._map && this.getElement()) this.place(this._map.latLngToLayerPoint(this.getLatLng()));
    return this;
  }
}
