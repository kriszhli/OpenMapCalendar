import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DirectionalLight,
  HemisphereLight,
  Mesh,
  MeshLambertMaterial,
  OrthographicCamera,
  PCFShadowMap,
  PlaneGeometry,
  Scene,
  WebGLRenderer,
} from 'three';
import L from 'leaflet';
import type { AtlasViewport } from '../smoothProjection';
import type { ModelTile, Surface } from './geometry';
import { streetZoom, pitch, tileLevel, visibleTiles, type Tile } from './tiles';

const attribution =
  '<a href="https://openfreemap.org/">OpenFreeMap</a> <a href="https://openmaptiles.org/">© OpenMapTiles</a> Data from <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';

interface Block {
  tile: Tile;
  meshes?: Mesh[];
}

export function createMiniature(map: AtlasViewport, ready: () => void, fail: () => void) {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { antialias: true, alpha: false });
  if (!context) throw new Error('3D requires WebGL 2');
  const renderer = new WebGLRenderer({ canvas, context });
  canvas.className = 'miniature-model';
  canvas.setAttribute('aria-hidden', 'true');
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  const scene = new Scene();
  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 32);
  const light = new DirectionalLight(0xfffaf3, 1.6);
  light.position.set(-5, 2, 7);
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  light.shadow.radius = 3;
  light.shadow.bias = -0.000012;
  light.shadow.normalBias = 0.00022;
  light.shadow.intensity = 0.78;
  scene.add(light, new HemisphereLight(0xf7faff, 0xdfe2ed, 1.98));
  const materials = {
    buildings: new MeshLambertMaterial(),
    water: new MeshLambertMaterial(),
    parks: new MeshLambertMaterial(),
    streets: new MeshLambertMaterial(),
  };
  const ground = new Mesh(new PlaneGeometry(24, 24), new MeshLambertMaterial());
  ground.receiveShadow = true;
  scene.add(ground);
  const blocks = new Map<string, Block>();
  const worker = new Worker(new URL('./tile.worker.ts', import.meta.url), { type: 'module' });
  let active = false;
  let loaded = false;
  let disposed = false;
  let angle = 0;
  let animation = 0;
  let width = 0,
    height = 0;

  // Render relative to the camera center to retain precision at high zoom.
  // One scene unit is the width of a z14 tile, regardless of device scale.
  const center = () => L.CRS.EPSG3857.latLngToPoint(map.getCenter(), tileLevel).divideBy(256);
  const pixels = () => 256 * map.getZoomScale(map.getZoom(), tileLevel);
  const draw = () => {
    if (!active) return;
    const size = map.getSize();
    if (!size.x || !size.y) return;
    if (width !== size.x || height !== size.y) {
      width = size.x;
      height = size.y;
      renderer.setSize(width, height);
    }
    L.DomUtil.setPosition(canvas, map.containerPointToLayerPoint([0, 0]));
    const origin = center();
    const scale = pixels();
    // Keep high-rise facades from filling the screen at extreme overzoom.
    const relief = Math.min(1, (Math.max(width, height) * 6) / scale);
    for (const { tile, meshes } of blocks.values()) {
      for (const mesh of meshes ?? []) {
        mesh.position.set(tile.x - origin.x, origin.y - tile.y, 0);
        mesh.scale.z = relief;
      }
    }
    camera.right = width / (2 * scale);
    camera.left = -camera.right;
    camera.top = height / (2 * scale);
    camera.bottom = -camera.top;
    camera.position.set(0, -10 * Math.sin(angle), 10 * Math.cos(angle));
    camera.up.set(0, Math.cos(angle), Math.sin(angle));
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    const range = Math.max(0.04, Math.hypot(camera.right, camera.top / Math.cos(angle)));
    Object.assign(light.shadow.camera, {
      left: -range,
      right: range,
      top: range,
      bottom: -range,
      near: 0.1,
      far: 20,
    });
    light.shadow.camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  };
  const recolor = () => {
    const dark = document.documentElement.dataset.theme === 'dark';
    materials.buildings.color.set(dark ? 0x686b71 : 0xffffff);
    materials.water.color.set(dark ? 0x171b20 : 0xc7d1d5);
    materials.parks.color.set(dark ? 0x323833 : 0xdbe1d7);
    materials.streets.color.set(dark ? 0x47484c : 0xffffff);
    ground.material.color.set(dark ? 0x292a2e : 0xedecea);
    scene.background = new Color(ground.material.color);
    draw();
  };
  const observer = new MutationObserver(recolor);
  const moving = () => map.getContainer().classList.contains('atlas-moving');
  const checkCoverage = () => {
    if (moving() || !blocks.size) return;
    let hasBuildings = false;
    for (const block of blocks.values()) {
      if (!block.meshes) return;
      if (block.meshes.some((mesh) => mesh.material === materials.buildings)) hasBuildings = true;
    }
    if (!hasBuildings) return fail();
    if (!loaded) {
      loaded = true;
      ready();
    }
  };

  const release = ({ meshes }: Block) => {
    for (const mesh of meshes ?? []) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
  };
  const load = () => {
    // Wait for the entry flight to settle before asking for detailed tiles.
    if (moving() || map.getZoom() < streetZoom) return;
    const size = map.getSize();
    if (!size.x || !size.y) return;
    const tiles = visibleTiles(center(), size.x, size.y, pixels());
    const needed = new Set<string>();
    for (const tile of tiles) {
      const key = tile.x + '/' + tile.y;
      needed.add(key);
      if (!blocks.has(key)) {
        blocks.set(key, { tile });
        worker.postMessage({ key, tile });
      }
    }
    for (const [key, block] of blocks) {
      if (needed.has(key)) continue;
      if (!block.meshes) worker.postMessage({ key });
      release(block);
      blocks.delete(key);
    }
    if (!tiles.length) fail();
    else checkCoverage();
  };
  worker.onmessage = ({ data }: MessageEvent<{ key: string; geometry?: ModelTile }>) => {
    const block = blocks.get(data.key);
    if (!block || disposed) return;
    if (!data.geometry) return fail();
    block.meshes = [];
    for (const surface of Object.keys(materials) as Surface[]) {
      const coords = data.geometry[surface];
      if (!coords.length) continue;
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', new BufferAttribute(coords, 3));
      geometry.computeVertexNormals();
      const mesh = new Mesh(geometry, materials[surface]);
      mesh.castShadow = surface === 'buildings';
      mesh.receiveShadow = true;
      scene.add(mesh);
      block.meshes.push(mesh);
    }
    checkCoverage();
    draw();
  };
  worker.onerror = fail;
  canvas.addEventListener('webglcontextlost', fail);
  map.on('moveend resize', load);
  load();

  function tilt(target: number, done?: () => void) {
    cancelAnimationFrame(animation);
    const start = performance.now();
    const from = angle;
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    function frame(now: number) {
      // Leaflet keeps the projected start and end points for a whole flight.
      if (moving()) {
        animation = requestAnimationFrame(frame);
        return;
      }
      const t = reduce ? 1 : Math.min(1, (now - start) / 520);
      angle = from + (target - from) * t * t * (3 - 2 * t);
      map.setPitch(angle);
      draw();
      if (t < 1) animation = requestAnimationFrame(frame);
      else done?.();
    }
    frame(start);
  }

  return {
    show() {
      active = true;
      map.getPane('mapPane')!.append(canvas);
      map.attributionControl.addAttribution(attribution);
      observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      map.on('move resize', draw);
      recolor();
      tilt(pitch);
    },
    flatten(done: () => void) {
      tilt(0, done);
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(animation);
      map.off('moveend resize', load);
      map.off('move resize', draw);
      if (active && canvas.isConnected) {
        map.setPitch(0);
        map.attributionControl.removeAttribution(attribution);
      }
      worker.terminate();
      observer.disconnect();
      canvas.removeEventListener('webglcontextlost', fail);
      canvas.remove();
      for (const block of blocks.values()) release(block);
      for (const material of Object.values(materials)) material.dispose();
      ground.material.dispose();
      ground.geometry.dispose();
      light.dispose();
      renderer.dispose();
      if (!context.isContextLost()) renderer.forceContextLoss();
    },
  };
}
