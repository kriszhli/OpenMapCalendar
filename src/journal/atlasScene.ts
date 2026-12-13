import L from 'leaflet';
import { AtlasMarker } from '../map/smoothProjection';
import { albumLimit, motion, printWidth, type Camera, type Expansion } from './atlasCamera';
import { addExpandedPrints, addPrint, groupStops, positionStacks, type StackPosition } from './atlasLayers';
import type { Photo, Stop } from './model';
import { movePrints, type Print, type PrintFrame } from './printMotion';
import { stopPreview } from './stopPreview';

type Group = ReturnType<typeof groupStops>[number];

interface MountedGroup {
  layer: L.LayerGroup;
  marker: HTMLElement;
  group: Group;
  print?: ReturnType<typeof addPrint>;
}

interface Scene {
  visible: Stop[];
  overview: boolean;
  photos: boolean;
  picking: boolean;
  allTrips: boolean;
  album: Expansion | null;
  centerKey?: string;
  featuredKey?: string;
  lift: boolean;
  select: (stop: Stop) => void;
  open: (group: Group, el: HTMLElement) => void;
  view: (stop: Stop, photo: Photo, el: HTMLElement) => void;
}

// Leaflet owns continuous camera motion. Keep a layer per displayed stop
// and only reconcile membership when photos actually separate or join.
export function createAtlasScene(map: L.Map, scene: Scene, before: PrintFrame[]) {
  const { visible, overview, photos, album, centerKey, featuredKey, picking } = scene;
  const layer = L.layerGroup().addTo(map);
  const preview = picking ? null : stopPreview(map, scene.select);
  const width = printWidth(map);
  const expanded = album ? visible.filter((s) => album.keys.has(s.key)) : [];
  const rest = album ? visible.filter((s) => !album.keys.has(s.key)) : visible;
  const regional = !album && !featuredKey && photos && !overview && rest.length > albumLimit;
  const individual = album && photos ? addExpandedPrints(layer, map, expanded, album.target, scene.view) : [];
  const mounted = new Map<string, MountedGroup>();
  let positions = new Map<string, StackPosition>();
  let owners: Map<string, Stop> | undefined;
  let planned: Camera | null = null;
  let capture: (() => PrintFrame[]) | undefined;

  function mount(group: Group, index: number, ids: string[], target: Camera | null) {
    const { stop } = group;
    const slot = L.layerGroup().addTo(layer);
    const dot = overview || picking;
    const marker = document.createElement('span');
    marker.className = dot ? 'atlas-dot' : 'atlas-stop-marker';
    marker.dataset.stopKey = stop.key;
    marker.classList.toggle('current', centerKey === stop.key);
    const compact = regional && !!stop.photos.length;
    if (!dot) {
      const time = document.createElement('b');
      time.textContent = stop.time;
      marker.append(time);
      if (!compact) {
        const place = document.createElement('span');
        place.textContent = stop.place.name;
        marker.append(place);
      }
    }
    const pin = new AtlasMarker(stop.place, {
      icon: L.divIcon({
        className: dot ? 'atlas-dot-target' : 'time-pin',
        html: marker,
        iconSize: dot ? [32, 32] : [compact ? 60 : 140, 32],
      }),
      keyboard: true,
      zIndexOffset: overview ? 5000 : 1000,
    }).addTo(slot);
    if (owners && motion()) marker.animate({ opacity: [0, 1] }, { duration: 160, easing: 'ease-out' });
    if (preview) preview.bind(pin, stop, overview);
    else pin.on('click', () => scene.select(stop));

    let print;
    if (photos && stop.photos.length && !album?.keys.has(stop.key)) {
      const stack = positions.get(stop.key);
      const featured = featuredKey === stop.key;
      // Pick a side once. Crossing the viewport midpoint must not flip
      // the paper from above its pin to below it during a zoom.
      const size = map.getSize();
      const point = target
        ? map
            .project(stop.place, target.zoom)
            .subtract(map.project(target.center, target.zoom))
            .add(size.divideBy(2))
        : map.latLngToContainerPoint(stop.place);
      const southern = !featured && point.y > size.y / 2;
      const below = overview ? stop.place.lat < 0 : southern && point.y + width * 1.12 + 86 < size.y;
      // Give offscreen regional photos a thread too. When a later split
      // brings them into view we can reposition them without remounting.
      let offset = stack?.offset;
      if (!offset && regional) offset = L.point(0, -width * 0.56 - 18);
      if (!offset && !overview && southern && !below && size.y < 470 && size.x > 190 + 2 * width) {
        offset = L.point((point.x < size.x / 2 ? 1 : -1) * (90 + width / 2), -width * 0.3);
      }
      print = addPrint(
        slot,
        stop,
        {
          index,
          ids,
          width: stack?.width ?? width,
          below,
          board: overview,
          offset,
          featured,
          lift: featured && scene.lift,
          zoomIn: (scene.allTrips || overview) && !featured,
        },
        (el, zoomIn) => {
          if (zoomIn) scene.open(group, el);
          else scene.view(stop, stop.photos[0], el);
        },
      );
    }
    mounted.set(stop.key, { layer: slot, group, print, marker });
    return print;
  }

  function update(target: Camera | null) {
    // During a flight solve once against the destination, then reveal
    // stacks progressively as their geographic anchors separate.
    const zoom = map.getZoom();
    const previousOwners = target ? undefined : owners;
    const groups = groupStops(map, rest, zoom, photos, overview, centerKey, previousOwners);
    if (album) groups.push(...groupStops(map, expanded, zoom, false, overview, centerKey, previousOwners));
    const next = new Map<string, Stop>();
    let changed = !owners;
    for (const { stop, members } of groups) {
      for (const member of members) {
        next.set(member.key, stop);
        if (owners?.get(member.key) !== stop) changed = true;
      }
    }
    const plan = regional && target && planned !== target;
    planned = target;
    if (!changed && !plan) return;

    const previous = capture?.() ?? before;
    before = [];
    if (plan) {
      const final =
        zoom === target.zoom ? groups : groupStops(map, rest, target.zoom, photos, overview, centerKey);
      positions = positionStacks(map, final, positions, target);
    } else if (regional && !target) {
      positions = positionStacks(map, groups, positions);
    }
    for (const [key, entry] of mounted) {
      if (next.get(key)?.key === key) continue;
      layer.removeLayer(entry.layer);
      mounted.delete(key);
    }
    const prints: Print[] = [...individual];
    for (const [index, group] of groups.entries()) {
      const { stop, members } = group;
      const ids = members.flatMap((s) => s.photos.map((photo) => photo.id));
      const entry = mounted.get(stop.key);
      if (entry) {
        // The existing click handler reads this same group.
        entry.group.members = members;
        entry.print?.update(ids, positions.get(stop.key));
        if (entry.print) prints.push(entry.print.paper);
      } else {
        const print = mount(group, index, ids, target);
        if (print) prints.push(print.paper);
      }
    }
    owners = next;
    if (photos && !featuredKey && motion()) {
      capture = movePrints(map.getContainer().classList.contains('revealing') ? [] : previous, prints);
    }
  }

  return {
    update,
    highlight(eventId: string | null) {
      for (const { group, marker } of mounted.values()) {
        marker.classList.toggle(
          'schedule-hover',
          group.members.some((s) => s.event.id === eventId),
        );
      }
    },
    focus(id: string) {
      const owner =
        individual.find((p) => p.ids.includes(id)) ??
        [...mounted.values()].find((item) => item.print?.paper.ids.includes(id))?.print?.paper;
      owner?.face.parentElement?.focus({ preventScroll: true });
    },
    remove() {
      const frame = capture?.() ?? [];
      preview?.remove();
      map.removeLayer(layer);
      return frame;
    },
  };
}
