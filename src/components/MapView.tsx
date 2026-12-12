import { addCalendarBasemap } from '../map/basemap';
import { roadRoute, routeAttribution } from '../map/roadRoutes';
import React, { useEffect, useRef, useMemo } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import type { LocationData, TimeBlock } from '../types';
import { minutesToTime, modeLabels } from '../types';
import './MapView.css';

interface MapViewProps {
    events: Record<number, TimeBlock[]>;
    hoveredEventId: string | null;
    onHoverEvent: (id: string | null) => void;
    preciseZoomEnabled?: boolean;
    currentCalendarId: string | null;
}

const DEFAULT_CENTER: L.LatLngTuple = [30, 0];
const DEFAULT_ZOOM = 2;
const LABEL_CLUSTER_STEP = 0.0008;

const escapeHtml = (value: string): string =>
    value
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');

const tooltipPlacements: Array<{ direction: L.Direction; offset: L.PointExpression }> = [
    { direction: 'top', offset: [0, -12] },
    { direction: 'right', offset: [12, 0] },
    { direction: 'left', offset: [-12, 0] },
    { direction: 'bottom', offset: [0, 12] },
    { direction: 'top', offset: [10, -14] },
    { direction: 'top', offset: [-10, -14] },
    { direction: 'right', offset: [14, -8] },
    { direction: 'left', offset: [-14, -8] },
];

// Reserve the dashed curve for connections without street geometry.
function schematicRoute(from: LocationData, to: LocationData): L.LatLngTuple[] {
    const dLat = to.lat - from.lat;
    const dLng = to.lng - from.lng;
    return Array.from({ length: 31 }, (_, i) => {
        const t = i / 30;
        const bend = 0.4 * t * (1 - t);
        return [from.lat + t * dLat - bend * dLng, from.lng + t * dLng + bend * dLat];
    });
}

const normalLine = { weight: 3, opacity: 0.5 };
const activeLine = { weight: 4, opacity: 0.8 };

const MapView: React.FC<MapViewProps> = ({
    events,
    hoveredEventId,
    onHoverEvent,
    preciseZoomEnabled = false,
    currentCalendarId,
}) => {
    const mapRef = useRef<L.Map | null>(null);
    const containerRef = useRef<HTMLDivElement>(null);
    const hovered = useRef<string | null>(null);
    const highlights = useRef(new Map<string, { glows: L.CircleMarker[]; routes: L.Polyline[] }>());

    // Day view supplies just that day. The full timeline follows the atlas order.
    const located = useMemo(() => Object.values(events).flat()
        .filter((event) => event.location || event.destination)
        .sort((a, b) => a.dayIndex - b.dayIndex || a.startMinutes - b.startMinutes), [events]);

    // Initialize map
    useEffect(() => {
        if (!containerRef.current || mapRef.current) return;

        const map = L.map(containerRef.current, {
            center: DEFAULT_CENTER,
            zoom: DEFAULT_ZOOM,
            zoomControl: true,
            attributionControl: true,
            scrollWheelZoom: false,
            wheelPxPerZoomLevel: 36,
            wheelDebounceTime: 25,
            touchZoom: false,
            zoomSnap: 1,
            zoomDelta: 1,
        });

        addCalendarBasemap(map);
        mapRef.current = map;

        return () => {
            map.remove();
            mapRef.current = null;
        };
    }, []);

    useEffect(() => {
        const map = mapRef.current;
        if (!map) return;

        if (preciseZoomEnabled) {
            map.scrollWheelZoom.enable();
            map.touchZoom.enable();
            map.options.zoomSnap = 0.25;
            map.options.zoomDelta = 0.25;
        } else {
            map.scrollWheelZoom.disable();
            map.touchZoom.disable();
            map.options.zoomSnap = 1;
            map.options.zoomDelta = 1;
        }
    }, [preciseZoomEnabled]);

    useEffect(() => {
        hovered.current = hoveredEventId;
        highlights.current.forEach(({ glows, routes }, id) => {
            const active = id === hoveredEventId;
            glows.forEach((g) => g.setStyle({ opacity: active ? 0.6 : 0, fillOpacity: active ? 0.3 : 0 }));
            routes.forEach((line) => {
                line.setStyle(active ? activeLine : normalLine);
                if (active) line.bringToFront();
            });
        });
    }, [hoveredEventId]);

    // Each render owns one group. Detached groups ignore late routing responses.
    useEffect(() => {
        const map = mapRef.current;
        if (!map) return;

        const layers = L.layerGroup().addTo(map);
        const byEvent = highlights.current;
        const bounds: L.LatLng[] = [];
        const labelClusterCounts = new Map<string, number>();

        // Helper to create a pin pair (main + glow)
        const createPin = (
            latlng: L.LatLng,
            color: string,
            eventId: string,
            timeText: string,
            titleText: string,
        ) => {
            const active = hovered.current === eventId;
            const glow = L.circleMarker(latlng, {
                radius: 20,
                color,
                fillColor: color,
                fillOpacity: active ? 0.3 : 0,
                opacity: active ? 0.6 : 0,
                weight: 2,
                className: 'map-pin-highlight',
            }).addTo(layers);

            const marker = L.circleMarker(latlng, {
                radius: 8,
                color: '#fff',
                fillColor: color,
                fillOpacity: 1,
                weight: 1.5,
                opacity: 0.5,
            }).addTo(layers);

            const clusterKey = `${Math.round(latlng.lat / LABEL_CLUSTER_STEP)}:${Math.round(latlng.lng / LABEL_CLUSTER_STEP)}`;
            const clusterIndex = labelClusterCounts.get(clusterKey) ?? 0;
            labelClusterCounts.set(clusterKey, clusterIndex + 1);
            const placement = tooltipPlacements[clusterIndex % tooltipPlacements.length];

            marker.bindTooltip(
                `<span class="map-tooltip-label" style="color: ${color}">
                    <span class="map-tooltip-time">${escapeHtml(timeText)}</span>
                    <span class="map-tooltip-title">&nbsp;|&nbsp;${escapeHtml(titleText)}</span>
                </span>`,
                {
                    permanent: true,
                    direction: placement.direction,
                    offset: placement.offset,
                    className: 'map-tooltip',
                }
            );

            marker.on('mouseover', () => {
                onHoverEvent(eventId);
                marker.setStyle({ fillOpacity: 1, radius: 11, opacity: 1 });
                glow.setStyle({ opacity: 0.6, fillOpacity: 0.3 });
            });
            marker.on('mouseout', () => {
                onHoverEvent(null);
                marker.setStyle({ fillOpacity: 1, radius: 8, opacity: 0.5 });
                glow.setStyle({ opacity: 0, fillOpacity: 0 });
            });
            return glow;
        };

        let previous: { place: LocationData; eventId: string } | undefined;
        for (const event of located) {
            const color = event.color || '#5B7FBF';
            const glows: L.CircleMarker[] = [];
            const routes: L.Polyline[] = [];
            byEvent.set(event.id, { glows, routes });

            // An event with two places can have both an incoming leg and its own journey.
            for (const endpoint of ['location', 'destination'] as const) {
                const place = event[endpoint];
                if (!place) continue;
                const point = L.latLng(place.lat, place.lng);
                const time = endpoint === 'location' ? event.startMinutes : event.endMinutes;
                bounds.push(point);
                glows.push(createPin(point, color, event.id, minutesToTime(time), (event.title || 'Untitled').trim()));

                const start = previous;
                previous = { place, eventId: event.id };
                if (!start || event.routeMode === 'hidden' || point.equals(start.place)) continue;

                const route = roadRoute(currentCalendarId, start.place, place, start.eventId, event);
                const draw = (coords: [number, number][] | null) => {
                    if (!map.hasLayer(layers)) return;
                    const description = coords && route
                        ? modeLabels[route.profile]
                        : event.transport === 'transit' ? 'Public transit · schematic' : 'Schematic connection';
                    const line = L.polyline(coords ?? schematicRoute(start.place, place), {
                        color,
                        ...(hovered.current === event.id ? activeLine : normalLine),
                        dashArray: coords ? undefined : '8 6',
                        attribution: coords ? routeAttribution : undefined,
                        smoothFactor: 0.25,
                        className: 'map-route-line',
                    }).addTo(layers);
                    line.bindTooltip(escapeHtml(`${start.place.name} → ${place.name} · ${description}`));
                    line.on('mouseover', () => onHoverEvent(event.id));
                    line.on('mouseout', () => onHoverEvent(null));
                    routes.push(line);
                };
                if (route && !route.cached) void route.load().then(draw);
                else draw(route?.cached ?? null);
            }
        }

        // Fit bounds
        if (bounds.length > 0) {
            if (bounds.length === 1) {
                map.setView(bounds[0], 12);
            } else {
                map.fitBounds(L.latLngBounds(bounds), { padding: [60, 60], maxZoom: 14 });
            }
        }

        return () => {
            layers.remove();
            byEvent.clear();
        };
    }, [located, onHoverEvent, currentCalendarId]);

    const hasLocations = located.length > 0;

    return (
        <div className="map-section">
            <div ref={containerRef} className="map-container calendar-basemap" />
            {!hasLocations && (
                <div className="map-empty-state">
                    <div className="map-empty-text">
                        Add locations to your events to see them on the map
                    </div>
                </div>
            )}
        </div>
    );
};

export default React.memo(MapView);
