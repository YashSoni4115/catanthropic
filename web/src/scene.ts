// Procedural hologram board. All geometry is generated here; no external assets.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Board, GameState } from "./api";

export const PLAYER_COLORS: Record<string, string> = {
  RED: "#ff3b5c", BLUE: "#3d8bff", ORANGE: "#ff9a2e", WHITE: "#e9f6ff",
};
const RES_COLORS: Record<string, string> = {
  ore: "#9fd8ff", brick: "#ff5a4a", wood: "#3dffa2", wheat: "#ffd84d", sheep: "#a6ff6b", desert: "#ffb978",
};
const TILE_Y = 0.25;
const PIECE_Y = TILE_Y + 0.06;
const HEX_R = 0.78; // hologram footprint radius

export interface MarkerSpec { key: string; kind: "node" | "edge" | "tile"; id: number | string; label: string }
export interface SceneCallbacks {
  onPick: (key: string, clientX: number, clientY: number) => void;
  onHover: (label: string | null, clientX: number, clientY: number) => void;
}

function rng(seed: number) { // mulberry32, deterministic per tile
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampToHex(x: number, z: number, r: number): [number, number] {
  // pointy-top hex (vertices at +-z). Distance to boundary along the 6 face normals.
  const normals = [0, 60, 120, 180, 240, 300].map((d) => (d * Math.PI) / 180);
  const apothem = (r * Math.sqrt(3)) / 2;
  let k = 1;
  for (const a of normals) {
    const d = x * Math.cos(a) + z * Math.sin(a);
    if (d > apothem) k = Math.min(k, apothem / d);
  }
  return [x * k, z * k];
}

function hexField(seg: number, h: (x: number, z: number) => number): THREE.BufferGeometry {
  const g = new THREE.PlaneGeometry(2 * HEX_R, 2 * HEX_R, seg, seg);
  g.rotateX(-Math.PI / 2);
  const p = g.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const [x, z] = clampToHex(p.getX(i), p.getZ(i), HEX_R);
    p.setXYZ(i, x, h(x, z), z);
  }
  g.computeVertexNormals();
  return g;
}

function holoMat(color: string, opacity = 0.75, wireframe = true): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({
    color, wireframe, transparent: true, opacity, depthWrite: false, blending: THREE.AdditiveBlending,
  });
}

// Shared uniforms for every terrain hologram material (time + flicker), one update per frame.
const HOLO_U = { uTime: { value: 0 }, uFlick: { value: 1 } };

/** Hologram surface: fake directional shading, fresnel edge glow, scanlines, height contours,
 *  optional strata bands and wind ripple. Works on Mesh and InstancedMesh. */
function holoSurface(color: string, o: { opacity?: number; strata?: number; contour?: number; wave?: number; shade?: number } = {}) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: true,
    uniforms: {
      ...HOLO_U,
      uColor: { value: new THREE.Color(color) },
      uOpacity: { value: o.opacity ?? 0.82 },
      uStrata: { value: o.strata ?? 0 },
      uContour: { value: o.contour ?? 0.35 },
      uWave: { value: o.wave ?? 0 },
      uShade: { value: o.shade ?? 1 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime; uniform float uWave;
      varying vec3 vN; varying vec3 vW; varying float vH;
      void main() {
        vec4 p = vec4(position, 1.0);
        vec3 n = normal;
        #ifdef USE_INSTANCING
          p = instanceMatrix * p; n = mat3(instanceMatrix) * n;
        #endif
        vH = p.y;
        vec4 w = modelMatrix * p;
        w.y += uWave * max(position.y, 0.0) * 8.0 * sin(w.x * 6.0 + w.z * 2.5 + uTime * 2.2);
        vW = w.xyz;
        vN = normalize(mat3(modelMatrix) * n);
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor; uniform float uOpacity, uStrata, uContour, uTime, uFlick, uShade;
      varying vec3 vN; varying vec3 vW; varying float vH;
      void main() {
        vec3 n = normalize(vN);
        vec3 v = normalize(cameraPosition - vW);
        if (dot(n, v) < 0.0) n = -n;
        float diff = 0.28 + 0.72 * max(dot(n, normalize(vec3(-0.45, 0.85, 0.35))), 0.0);
        float fres = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.5);
        float scan = 0.82 + 0.18 * sin(vW.y * 140.0 - uTime * 5.0);
        float ct = 1.0 - smoothstep(0.0, 0.08, abs(fract(vH * 28.0) - 0.5) * 2.0 - 0.88);
        float band = uStrata * (0.5 + 0.5 * sin(vH * 95.0)) * smoothstep(0.25, 0.0, abs(n.y));
        vec3 c = uColor * mix(1.0, diff, uShade) * scan * (1.0 - 0.45 * band);
        c += uColor * (0.55 * fres + uContour * ct * 0.25);
        gl_FragColor = vec4(c * 0.8, uOpacity * uFlick * (0.75 + 0.25 * fres));
      }`,
  });
}

function instanced(geo: THREE.BufferGeometry, mat: THREE.Material, mats: THREE.Matrix4[]): THREE.InstancedMesh {
  const im = new THREE.InstancedMesh(geo, mat, mats.length);
  mats.forEach((m, i) => im.setMatrixAt(i, m));
  im.instanceMatrix.needsUpdate = true;
  return im;
}
const _q = new THREE.Quaternion(), _e = new THREE.Euler();
function trs(x: number, y: number, z: number, ry: number, sx: number, sy = sx, sz = sx, rx = 0): THREE.Matrix4 {
  return new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), _q.setFromEuler(_e.set(rx, ry, 0)), new THREE.Vector3(sx, sy, sz));
}
function inHex(R: () => number, r = 0.62): [number, number] {
  for (;;) {
    const x = (R() * 2 - 1) * r, z = (R() * 2 - 1) * r;
    const [cx, cz] = clampToHex(x, z, r);
    if (cx === x && cz === z) return [x, z];
  }
}
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// Geometry/material caches shared across tiles (identical meshes are built once).
const GEO: Record<string, THREE.BufferGeometry> = {};
const MAT: Record<string, THREE.Material> = {};
function cached<T>(store: Record<string, T>, k: string, make: () => T): T { return (store[k] ??= make()); }

const ni = (g: THREE.BufferGeometry) => (g.index ? g.toNonIndexed() : g);
function pineGeo() {
  return cached(GEO, "pine", () => {
    const parts: THREE.BufferGeometry[] = [0, 1, 2].map((i) => new THREE.ConeGeometry(0.5 - i * 0.12, 0.55, 7).translate(0, 0.35 + i * 0.28, 0));
    parts.push(new THREE.CylinderGeometry(0.06, 0.08, 0.3, 5).translate(0, 0.15, 0));
    return mergeGeometries(parts.map(ni))!;
  });
}
function broadGeo() {
  return cached(GEO, "broad", () => {
    const crown = new THREE.IcosahedronGeometry(0.42, 1).scale(1, 0.85, 1).translate(0, 0.72, 0);
    const crown2 = new THREE.IcosahedronGeometry(0.28, 1).translate(0.18, 0.95, 0.05);
    const trunk = new THREE.CylinderGeometry(0.05, 0.08, 0.45, 5).translate(0, 0.22, 0);
    return mergeGeometries([crown, crown2, trunk].map(ni))!;
  });
}
function sheepGeo() {
  return cached(GEO, "sheep", () => {
    const body = new THREE.IcosahedronGeometry(0.5, 1).scale(1.3, 0.85, 0.9).translate(0, 0.65, 0);
    const head = new THREE.SphereGeometry(0.22, 8, 6).translate(0.72, 0.8, 0);
    const legs = [[-0.35, -0.25], [-0.35, 0.25], [0.35, -0.25], [0.35, 0.25]].map(([x, z]) =>
      new THREE.CylinderGeometry(0.07, 0.07, 0.35, 4).translate(x, 0.17, z));
    return mergeGeometries([body, head, ...legs].map(ni))!;
  });
}

function makeHologram(res: string, seed: number): THREE.Object3D {
  const g = new THREE.Group();
  const c = RES_COLORS[res] || "#7ff";
  const R = rng(seed * 7919 + 17);
  const surf = (k: string, o: Parameters<typeof holoSurface>[1] = {}) => cached(MAT, k, () => holoSurface(c, o));
  if (res === "brick") {
    // Terraced clay canyon: meandering axis, narrow floor, 4 steep steps up to a plateau.
    const ph = R() * 6, ang = R() * Math.PI;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const h = (x0: number, z0: number) => {
      const x = x0 * ca - z0 * sa, z = x0 * sa + z0 * ca;
      const d = Math.abs(x - 0.12 * Math.sin(z * 4.2 + ph));
      const u = Math.min(1, Math.max(0, (d - 0.06) / 0.4));
      const steps = 4, s = u * steps, k = Math.floor(s);
      const terr = (k + smooth(0.55, 0.85, s - k)) / steps;
      const n = 0.012 * Math.sin(x * 23 + z * 17 + ph) * Math.sin(z * 31);
      return 0.02 + 0.36 * Math.min(1, terr) + (u > 0.02 ? n : 0);
    };
    g.add(new THREE.Mesh(hexField(110, h), surf("brick", { strata: 1, contour: 0.15, opacity: 0.9 })));
    const rocks: THREE.Matrix4[] = [];
    for (let i = 0; i < 10; i++) {
      const z0 = (R() * 2 - 1) * 0.55, x0 = 0.12 * Math.sin(z0 * 4.2 + ph) + (R() - 0.5) * 0.08;
      const x = x0 * ca + z0 * sa, z = -x0 * sa + z0 * ca;
      rocks.push(trs(x, 0.03, z, R() * 6, 0.025 + R() * 0.02));
    }
    g.add(instanced(cached(GEO, "rock", () => new THREE.DodecahedronGeometry(1, 0)), surf("brick"), rocks));
  } else if (res === "ore") {
    const peaks: [number, number, number, number][] = [[0, 0, 0.62 + R() * 0.12, 0.5]];
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + R() * 0.8, r = 0.3 + R() * 0.15;
      peaks.push([Math.cos(a) * r, Math.sin(a) * r, 0.25 + R() * 0.22, 0.32 + R() * 0.1]);
    }
    const h = (x: number, z: number) => {
      let m = 0.02;
      for (const [px, pz, ph, pr] of peaks) {
        const dx = x - px, dz = z - pz, d = Math.hypot(dx, dz);
        if (d >= pr) continue;
        const a = Math.atan2(dz, dx);
        const ridge = 0.8 + 0.2 * Math.abs(Math.sin(a * 3 + ph * 10)) + 0.06 * Math.abs(Math.sin(a * 11 + d * 30));
        m = Math.max(m, ph * (1 - d / pr) ** 1.35 * ridge);
      }
      return m + 0.01 * Math.abs(Math.sin(x * 40) * Math.sin(z * 37));
    };
    g.add(new THREE.Mesh(hexField(96, h), surf("ore", { contour: 0.5, opacity: 0.88 })));
    const cr: THREE.Matrix4[] = [];
    for (let i = 0; i < 4; i++) {
      const [x, z] = inHex(R, 0.5);
      cr.push(trs(x, h(x, z) - 0.01, z, R() * 6, 0.035, 0.1 + R() * 0.06, 0.035, (R() - 0.5) * 0.6));
    }
    const crystal = cached(GEO, "crystal", () => new THREE.OctahedronGeometry(1, 0).translate(0, 0.6, 0));
    g.add(instanced(crystal, cached(MAT, "crystal", () => holoSurface("#d9f4ff", { opacity: 0.95, contour: 0, shade: 0.6 })), cr));
  } else if (res === "wood") {
    const h = (x: number, z: number) => 0.02 + 0.025 * (Math.sin(x * 5 + seed) * Math.cos(z * 4) + 1);
    g.add(new THREE.Mesh(hexField(40, h), surf("woodground", { opacity: 0.6, contour: 0.2 })));
    const pine: THREE.Matrix4[] = [], broad: THREE.Matrix4[] = [];
    for (let i = 0; i < 34; i++) {
      const [x, z] = inHex(R, 0.64);
      const s = 0.12 + R() * 0.1, tall = 0.8 + R() * 0.7;
      (R() < 0.6 ? pine : broad).push(trs(x, h(x, z) - 0.01, z, R() * 6, s, s * tall, s * (0.85 + R() * 0.3)));
    }
    g.add(instanced(pineGeo(), surf("wood", { contour: 0.3 }), pine));
    g.add(instanced(broadGeo(), cached(MAT, "woodbroad", () => holoSurface("#7dffb8", { contour: 0.3 })), broad));
  } else if (res === "wheat") {
    const ang = R() * Math.PI;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const h = (x: number, z: number) => {
      const u = x * ca + z * sa;
      return 0.03 + 0.035 * Math.max(0, Math.sin(u * 42)) ** 0.6 + 0.012 * Math.sin(z * 3 + x * 2);
    };
    g.add(new THREE.Mesh(hexField(120, h), surf("wheatfield", { contour: 0.1, opacity: 0.75, wave: 0.004 })));
    const st: THREE.Matrix4[] = [];
    for (let row = -8; row <= 8; row++) {
      const u = (Math.PI / 2 + row * 2 * Math.PI) / 42;
      for (let v = -0.65; v <= 0.65; v += 0.06) {
        const x = u * ca - v * sa, z = u * sa + v * ca;
        const [cx, cz] = clampToHex(x, z, 0.7);
        if (cx !== x || cz !== z) continue;
        st.push(trs(x + (R() - 0.5) * 0.01, h(x, z), z, R() * 6, 0.012, 0.09 + R() * 0.04, 0.012));
      }
    }
    const stalk = cached(GEO, "stalk", () => new THREE.ConeGeometry(1, 1, 4).translate(0, 0.5, 0));
    g.add(instanced(stalk, surf("wheat", { contour: 0, wave: 0.02 }), st));
  } else if (res === "sheep") {
    const ph = R() * 6;
    const h = (x: number, z: number) => 0.06 + 0.06 * Math.sin(x * 4.2 + ph) * Math.cos(z * 3.6 - ph) + 0.025 * Math.sin(x * 9 + z * 7);
    g.add(new THREE.Mesh(hexField(72, h), surf("sheephills", { contour: 0.45, opacity: 0.7 })));
    const sh: THREE.Matrix4[] = [];
    for (let i = 0; i < 5; i++) {
      const [x, z] = inHex(R, 0.5);
      sh.push(trs(x, h(x, z) - 0.005, z, R() * 6, 0.07));
    }
    g.add(instanced(sheepGeo(), cached(MAT, "sheep", () => holoSurface("#f2fff0", { contour: 0, opacity: 0.95 })), sh));
  } else {
    const ph = R() * 6;
    const h = (x: number, z: number) => {
      const dune = Math.sin(x * 3.2 + Math.sin(z * 2.1 + ph) * 1.4 + ph) * 0.5 + 0.5;
      return 0.02 + 0.13 * dune ** 2 + 0.007 * Math.sin((x * 0.8 + z * 0.6) * 70 + dune * 4);
    };
    g.add(new THREE.Mesh(hexField(100, h), surf("desert", { contour: 0.2, opacity: 0.8 })));
  }
  return g;
}

let MAX_ANISO = 1;
function crispTexture(cv: HTMLCanvasElement): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = MAX_ANISO;
  return tex;
}

/** Number token: solid dark disc, thin bright rim, sharp digits, probability pips. 512px + mipmaps. */
function tokenTexture(n: number): THREE.CanvasTexture {
  const S = 512, cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const ctx = cv.getContext("2d")!;
  const hot = n === 6 || n === 8;
  const ink = hot ? "#ff3b4f" : "#f2fbff";
  ctx.beginPath(); ctx.arc(S / 2, S / 2, S * 0.46, 0, Math.PI * 2);
  ctx.fillStyle = "#060a12"; ctx.fill();
  ctx.lineWidth = S * 0.022; ctx.strokeStyle = hot ? "#ff6b7a" : "#5fe9ff"; ctx.stroke();
  ctx.fillStyle = ink; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.font = `800 ${S * 0.4}px "Helvetica Neue", Arial, system-ui, sans-serif`;
  ctx.fillText(String(n), S / 2, S * 0.45);
  const k = pips(n), r = S * 0.028, gap = S * 0.075;
  for (let i = 0; i < k; i++) {
    ctx.beginPath(); ctx.arc(S / 2 + (i - (k - 1) / 2) * gap, S * 0.72, r, 0, Math.PI * 2); ctx.fill();
  }
  return crispTexture(cv);
}

function labelTexture(lines: string[], color: string, ring: boolean, size = 256): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  const ctx = cv.getContext("2d")!;
  if (ring) {
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.4, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(4,8,16,0.92)";
    ctx.fill();
    ctx.lineWidth = size * 0.025;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const fs = lines.length > 1 ? size * 0.22 : size * 0.34;
  ctx.font = `700 ${fs}px "Helvetica Neue", Arial, system-ui, sans-serif`;
  lines.forEach((l, i) => ctx.fillText(l, size / 2, size / 2 + (i - (lines.length - 1) / 2) * fs * 1.05));
  return crispTexture(cv);
}

function pips(n: number) { return 6 - Math.abs(7 - n); }

export class HoloScene {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  composer: EffectComposer;
  bloom: UnrealBloomPass;
  private boardGroup = new THREE.Group();
  private pieceGroup = new THREE.Group();
  private markerGroup = new THREE.Group();
  private fxGroup = new THREE.Group();
  private robber: THREE.Group;
  private robberTarget = new THREE.Vector3();
  /** Overlay drawn after bloom, no depth test: tokens are never bloomed or occluded by terrain. */
  private overlay = new THREE.Scene();
  private tokenGroup = new THREE.Group();
  private tileRes = new Map<number, string>();
  fps = 0;
  private fpsFrames = 0;
  private fpsT0 = performance.now();
  private tokens: { sprite: THREE.Sprite; base: number; phase: number; tileId: number }[] = [];
  private nodePos = new Map<number, THREE.Vector3>();
  private tilePos = new Map<number, THREE.Vector3>();
  private boardKey = "";
  private markers = new Map<string, THREE.Mesh>();
  private hovered: string | null = null;
  private interacting = false;
  private lastInteract = 0;
  private downAt: { x: number; y: number } | null = null;
  private raycaster = new THREE.Raycaster();
  private ro: ResizeObserver;
  private raf = 0;
  private clock = new THREE.Clock();
  private fitDist = 12;
  private pulses: { mesh: THREE.Mesh; t0: number }[] = [];
  enabled = true;

  constructor(private container: HTMLElement, private cb: SceneCallbacks, private opts: { drift: boolean }) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.72;
    this.renderer.autoClear = false;
    MAX_ANISO = this.renderer.capabilities.getMaxAnisotropy();
    this.overlay.add(this.tokenGroup);
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.dataset.testid = "board-canvas";
    this.scene.background = new THREE.Color("#020309");
    this.scene.fog = new THREE.FogExp2("#020309", 0.035);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.camera.position.set(0, 9, 8);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minPolarAngle = 0.12;
    this.controls.maxPolarAngle = 1.2;
    this.controls.autoRotateSpeed = 0.25;
    this.controls.addEventListener("start", () => { this.interacting = true; this.controls.autoRotate = false; });
    this.controls.addEventListener("end", () => { this.interacting = false; this.lastInteract = performance.now(); });

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.42, 0.4, 0.38);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.buildRoom();
    this.robber = this.makeRobber();
    this.scene.add(this.boardGroup, this.pieceGroup, this.markerGroup, this.fxGroup, this.robber);

    const el = this.renderer.domElement;
    el.addEventListener("pointermove", this.onMove);
    el.addEventListener("pointerdown", this.onDown);
    el.addEventListener("pointerup", this.onUp);
    el.addEventListener("pointerleave", this.onLeave);
    el.addEventListener("wheel", this.touch, { passive: true });
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.loop();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener("pointermove", this.onMove);
    el.removeEventListener("pointerdown", this.onDown);
    el.removeEventListener("pointerup", this.onUp);
    el.removeEventListener("pointerleave", this.onLeave);
    el.removeEventListener("wheel", this.touch);
    this.controls.dispose();
    this.renderer.dispose();
  }

  private touch = () => { this.lastInteract = performance.now(); this.controls.autoRotate = false; };

  private buildRoom() {
    this.scene.add(new THREE.AmbientLight("#334466", 0.45));
    const l1 = new THREE.PointLight("#25e6ff", 18, 30); l1.position.set(-6, 6, 4);
    const l2 = new THREE.PointLight("#a24dff", 18, 30); l2.position.set(6, 5, -4);
    this.scene.add(l1, l2);
    const table = new THREE.Mesh(new THREE.CircleGeometry(8.5, 96),
      new THREE.MeshStandardMaterial({ color: "#04070e", metalness: 0.9, roughness: 0.25, transparent: true, opacity: 0.95 }));
    table.rotation.x = -Math.PI / 2;
    this.scene.add(table);
    for (const [r, col, op] of [[8.5, "#25e6ff", 0.45], [8.2, "#a24dff", 0.22], [6.2, "#25e6ff", 0.08]] as const) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.03, r, 128),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: op, side: THREE.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.y = 0.01;
      this.scene.add(ring);
    }
    const grid = new THREE.PolarGridHelper(8.4, 12, 8, 64, "#103040", "#0a1a28");
    grid.position.y = 0.005;
    this.scene.add(grid);
  }

  private makeRobber(): THREE.Group {
    const g = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color: "#1a0630", emissive: "#b04dff", emissiveIntensity: 0.9, transparent: true, opacity: 0.92 });
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.13, 0.32, 6, 12), mat);
    body.position.y = 0.32;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.015, 8, 48), holoMat("#d08bff", 0.9, false));
    ring.rotation.x = Math.PI / 2; ring.position.y = 0.08;
    g.add(body, ring);
    g.visible = false;
    return g;
  }

  /** Static board, rebuilt only when the game changes. */
  setBoard(id: string, b: Board) {
    if (this.boardKey === id) return;
    this.boardKey = id;
    this.robber.visible = false; // snap (not glide) to the new game's robber tile
    this.clearGroup(this.boardGroup);
    this.clearGroup(this.tokenGroup);
    this.tokens = []; this.tileRes.clear();
    this.nodePos.clear(); this.tilePos.clear();
    for (const n of b.nodes) this.nodePos.set(n.id, new THREE.Vector3(n.x, PIECE_Y, n.y));
    for (const t of b.tiles) {
      const g = new THREE.Group();
      g.position.set(t.x, TILE_Y, t.y);
      this.tilePos.set(t.id, g.position.clone());
      this.tileRes.set(t.id, t.resource);
      const col = RES_COLORS[t.resource];
      const hex = new THREE.Mesh(new THREE.CylinderGeometry(0.97, 0.97, 0.05, 6),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.06, depthWrite: false }));
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(0.97, 0.97, 0.05, 6)),
        new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.6 }));
      const inner = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(0.86, 0.86, 0.001, 6)),
        new THREE.LineBasicMaterial({ color: "#25e6ff", transparent: true, opacity: 0.18 }));
      inner.position.y = 0.03;
      const holo = makeHologram(t.resource, t.id + 1);
      holo.position.y = 0.04;
      g.add(hex, edge, inner, holo);
      if (t.number) {
        const sp = new THREE.Sprite(new THREE.SpriteMaterial({
          map: tokenTexture(t.number), transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
        }));
        sp.scale.setScalar(0.5);
        sp.position.set(t.x, 1.0, t.y);
        this.tokens.push({ sprite: sp, base: 1.0, phase: t.id * 0.7, tileId: t.id });
        this.tokenGroup.add(sp);
      }
      this.boardGroup.add(g);
    }
    for (const p of b.ports) {
      const dir = new THREE.Vector3(p.x, 0, p.y).normalize();
      const pos = new THREE.Vector3(p.x, 0, p.y).addScaledVector(dir, -0.25);
      const col = "#c77dff";
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({
        map: labelTexture(p.ratio === 3 ? ["3:1"] : ["2:1", (p.resource || "").toUpperCase()], p.ratio === 3 ? col : RES_COLORS[p.resource || "desert"], true),
        transparent: true, depthWrite: false,
      }));
      sp.scale.setScalar(0.55);
      sp.position.set(pos.x, 0.55, pos.z);
      this.boardGroup.add(sp);
      const pts: THREE.Vector3[] = [];
      for (const n of p.nodes) {
        const np = this.nodePos.get(n);
        if (np) pts.push(new THREE.Vector3(pos.x, 0.4, pos.z), np.clone());
      }
      this.boardGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineDashedMaterial({ color: col, transparent: true, opacity: 0.8, dashSize: 0.06, gapSize: 0.05 })).computeLineDistances());
    }
    this.fit();
  }

  private clearGroup(g: THREE.Group) {
    for (const o of [...g.children]) {
      g.remove(o);
      o.traverse((x) => {
        const m = x as THREE.Mesh;
        const shared = !!m.geometry && Object.values(GEO).includes(m.geometry);
        if (!shared) m.geometry?.dispose();
        const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : [];
        for (const mm of mats) {
          if (Object.values(MAT).includes(mm)) continue;
          (mm as THREE.SpriteMaterial).map?.dispose(); mm.dispose();
        }
      });
    }
  }

  /** Dynamic state: pieces, robber, last-action pulse. */
  update(s: GameState) {
    this.clearGroup(this.pieceGroup);
    for (const r of s.roads) {
      const [a, b] = r.edge.split("-").map(Number);
      const pa = this.nodePos.get(a)!, pb = this.nodePos.get(b)!;
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.06, 0.08), this.pieceMat(r.color));
      mesh.position.copy(pa).add(pb).multiplyScalar(0.5);
      mesh.rotation.y = -Math.atan2(pb.z - pa.z, pb.x - pa.x);
      this.pieceGroup.add(mesh);
    }
    for (const bd of s.buildings) {
      const p = this.nodePos.get(bd.node)!;
      const g = new THREE.Group();
      const m = this.pieceMat(bd.color);
      if (bd.kind === "city") {
        const base = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.14, 0.2), m); base.position.y = 0.07;
        const tower = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.3, 0.13), m); tower.position.set(-0.08, 0.15, 0);
        const roof = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.12, 4), m); roof.position.set(-0.08, 0.36, 0); roof.rotation.y = Math.PI / 4;
        g.add(base, tower, roof);
      } else {
        const base = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.12, 0.16), m); base.position.y = 0.06;
        const roof = new THREE.Mesh(new THREE.ConeGeometry(0.135, 0.12, 4), m); roof.position.y = 0.18; roof.rotation.y = Math.PI / 4;
        g.add(base, roof);
      }
      g.position.copy(p);
      this.pieceGroup.add(g);
    }
    const rp = this.tilePos.get(s.robber);
    if (rp) {
      this.robberTarget.set(rp.x + 0.38, TILE_Y, rp.z - 0.2);
      if (!this.robber.visible) { this.robber.position.copy(this.robberTarget); this.robber.visible = true; }
    }
    for (const t of this.tokens) (t.sprite.material as THREE.SpriteMaterial).opacity = t.tileId === s.robber ? 0.3 : 1;
    if (s.last?.target !== undefined) this.pulseAt(s.last.type, s.last.target);
  }

  private pieceMat(color: string) {
    const c = PLAYER_COLORS[color] || "#fff";
    return new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 0.45, metalness: 0.2, roughness: 0.4 });
  }

  private pulseAt(type: string, target: number | string) {
    let pos: THREE.Vector3 | undefined;
    if (type === "MOVE_ROBBER") pos = this.tilePos.get(Number(target));
    else if (typeof target === "string") {
      const [a, b] = target.split("-").map(Number);
      const pa = this.nodePos.get(a), pb = this.nodePos.get(b);
      if (pa && pb) pos = pa.clone().add(pb).multiplyScalar(0.5);
    } else pos = this.nodePos.get(target);
    if (!pos) return;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.15, 0.2, 40), holoMat("#ffffff", 1, false));
    ring.rotation.x = -Math.PI / 2;
    ring.position.copy(pos).setY(TILE_Y + 0.08);
    this.fxGroup.add(ring);
    this.pulses.push({ mesh: ring, t0: performance.now() });
  }

  /** Legal-move markers. Replaces all markers and clears hover (no stuck highlight). */
  setMarkers(specs: MarkerSpec[]) {
    this.clearHover();
    this.clearGroup(this.markerGroup);
    this.markers.clear();
    for (const s of specs) {
      let mesh: THREE.Mesh;
      if (s.kind === "node") {
        mesh = new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 12), holoMat("#25e6ff", 0.35, false));
        mesh.position.copy(this.nodePos.get(Number(s.id))!).setY(PIECE_Y + 0.08);
      } else if (s.kind === "edge") {
        const [a, b] = String(s.id).split("-").map(Number);
        const pa = this.nodePos.get(a)!, pb = this.nodePos.get(b)!;
        mesh = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.05, 0.12), holoMat("#25e6ff", 0.3, false));
        mesh.position.copy(pa).add(pb).multiplyScalar(0.5).setY(PIECE_Y + 0.03);
        mesh.rotation.y = -Math.atan2(pb.z - pa.z, pb.x - pa.x);
      } else {
        mesh = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.62, 0.04, 6), holoMat("#b04dff", 0.22, false));
        mesh.position.copy(this.tilePos.get(Number(s.id))!).setY(TILE_Y + 0.5);
      }
      mesh.userData = { key: s.key, label: s.label, baseOpacity: (mesh.material as THREE.MeshBasicMaterial).opacity };
      this.markers.set(s.key, mesh);
      this.markerGroup.add(mesh);
    }
  }

  clearHover() {
    if (this.hovered) {
      const m = this.markers.get(this.hovered);
      if (m) { (m.material as THREE.MeshBasicMaterial).opacity = m.userData.baseOpacity; m.scale.setScalar(1); }
    }
    this.hovered = null;
    this.renderer.domElement.style.cursor = "";
    this.cb.onHover(null, 0, 0);
  }

  private pick(e: PointerEvent): THREE.Mesh | null {
    if (!this.enabled || this.markers.size === 0) return null;
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObjects(this.markerGroup.children, false)[0];
    return (hit?.object as THREE.Mesh) || null;
  }

  private onMove = (e: PointerEvent) => {
    this.lastInteract = performance.now();
    this.controls.autoRotate = false;
    const m = this.pick(e);
    const key = m ? (m.userData.key as string) : null;
    if (key !== this.hovered) {
      this.clearHover();
      if (m && key) {
        this.hovered = key;
        (m.material as THREE.MeshBasicMaterial).opacity = 1;
        m.scale.setScalar(1.35);
        this.renderer.domElement.style.cursor = "pointer";
      }
    }
    if (m) this.cb.onHover(m.userData.label, e.clientX, e.clientY);
  };
  private onDown = (e: PointerEvent) => { this.downAt = { x: e.clientX, y: e.clientY }; this.touch(); };
  private onUp = (e: PointerEvent) => {
    const d = this.downAt; this.downAt = null;
    if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 6) return; // a drag, not a click
    const m = this.pick(e);
    if (m) this.cb.onPick(m.userData.key, e.clientX, e.clientY);
  };
  private onLeave = () => { this.downAt = null; this.clearHover(); };

  /** Client (CSS px) position of a marker, for tests and popover anchoring. */
  project(key: string): { x: number; y: number } | null {
    const m = this.markers.get(key);
    if (!m) return null;
    this.controls.update();
    this.camera.updateMatrixWorld();
    const v = m.getWorldPosition(new THREE.Vector3()).project(this.camera);
    const r = this.renderer.domElement.getBoundingClientRect();
    return { x: r.left + ((v.x + 1) / 2) * r.width, y: r.top + ((1 - v.y) / 2) * r.height };
  }

  private fit() {
    const R = 5.6; // board incl. ports
    const vf = (this.camera.fov * Math.PI) / 180;
    const hf = 2 * Math.atan(Math.tan(vf / 2) * this.camera.aspect);
    this.fitDist = R / Math.sin(Math.min(vf, hf) / 2);
    this.controls.minDistance = this.fitDist * 0.45;
    this.controls.maxDistance = this.fitDist * 1.5;
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(dir, this.fitDist);
    this.controls.update();
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth), h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = w + "px";
    this.renderer.domElement.style.height = h + "px";
    this.composer.setSize(w, h);
    this.bloom.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.fit();
    this.clearHover();
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    const t = this.clock.getElapsedTime();
    const now = performance.now();
    this.controls.autoRotate = this.opts.drift && !this.interacting && now - this.lastInteract > 6000;
    this.controls.update();
    HOLO_U.uTime.value = t;
    HOLO_U.uFlick.value = 0.94 + 0.06 * Math.sin(t * 37) * Math.sin(t * 3.1) - (Math.sin(t * 0.7) > 0.995 ? 0.15 : 0);
    for (const k of this.tokens) k.sprite.position.y = k.base + 0.05 * Math.sin(t * 1.4 + k.phase);
    this.robber.position.lerp(this.robberTarget, 0.12);
    this.robber.rotation.y = t * 0.8;
    this.pulses = this.pulses.filter((p) => {
      const a = (now - p.t0) / 1400;
      if (a >= 1) { this.fxGroup.remove(p.mesh); p.mesh.geometry.dispose(); (p.mesh.material as THREE.Material).dispose(); return false; }
      p.mesh.scale.setScalar(1 + a * 3);
      (p.mesh.material as THREE.MeshBasicMaterial).opacity = 1 - a;
      return true;
    });
    this.renderer.clear();
    this.composer.render();
    this.renderer.clearDepth();
    this.renderer.render(this.overlay, this.camera);
    this.fpsFrames++;
    if (now - this.fpsT0 > 1000) { this.fps = (this.fpsFrames * 1000) / (now - this.fpsT0); this.fpsFrames = 0; this.fpsT0 = now; }
  };

  /** Camera close-up on the first tile of a resource (screenshots/tests). */
  focusResource(res: string, dist = 2.4): boolean {
    for (const [id, r] of this.tileRes) {
      if (r !== res) continue;
      const p = this.tilePos.get(id)!;
      this.controls.minDistance = 0.5;
      this.controls.target.set(p.x, TILE_Y + 0.2, p.z);
      this.camera.position.set(p.x, TILE_Y + dist * 0.75, p.z + dist * 0.66);
      this.controls.update();
      return true;
    }
    return false;
  }
}
