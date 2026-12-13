import L from 'leaflet';

// Leaflet 1.9 rounds the camera origin, each projected point and the
// translation of each tile level independently. A slow zoom then moves
// the pin, its road and the street beneath it on three different frames.
// Keep one fractional origin for the atlas, including after a drag.
export function pixelOrigin(map: L.Map, center: L.LatLng, zoom?: number) {
  return map.project(center, zoom).subtract(map.containerPointToLayerPoint(map.getSize().divideBy(2)));
}

export class AtlasViewport extends L.Map {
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
