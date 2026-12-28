// Hologram board. Ground fields are procedural; props, mountains, trees, animals, wheat and port
// boats are real CC0 models (web/public/assets/models, credits in web/ASSETS.md) drawn with the
// shared hologram shader.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Board, GameState } from "./api";
import { resIconImageSrc } from "./icons";
import { turnOwner } from "./api";

// Pieces of the player whose turn it is glow and pulse. Set to false (or open with ?noglow) to switch it off.
const TOUCH_SLOP = 26; // px
const GLOW_CURRENT_PLAYER = !new URLSearchParams(location.search).has("noglow");

/** How strongly a colour may glow: bright colours (white) blow out under bloom, so they get a gentler glow. */
function glowK(color: string): number {
  const c = new THREE.Color(PLAYER_COLORS[color] || "#fff");
  const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b; // linear luminance
  return Math.min(1, Math.max(0.2, 1.2 - 1.05 * lum));
}

export const PLAYER_COLORS: Record<string, string> = {
  RED: "#ff3b5c", BLUE: "#3d8bff", ORANGE: "#ff9a2e", WHITE: "#e9f6ff",
};
const RES_COLORS: Record<string, string> = {
  ore: "#9fd8ff", brick: "#ff5a4a", wood: "#3dffa2", wheat: "#ffd84d", sheep: "#a6ff6b", desert: "#ffb978",
};
const TILE_Y = 0.25;
const PIECE_Y = TILE_Y + 0.06;
const HEX_R = 0.78; // hologram footprint radius
// Hologram boot (seconds): a scan front crosses the table and objects materialize as it passes them.
const SCAN_R = 8.6, SCAN_T = 1.6, ITEM_T = 0.45, PIECES_AT = 1.0, POP_T = 0.35, BOOT_T = 1.9;
type Reveal = "rise" | "grow" | "pop" | "show";
type RevealItem = { o: THREE.Object3D; mode: Reveal; start: number; base: number };
const backOut = (p: number) => { const q = p - 1; return 1 + 2.70158 * q * q * q + 1.70158 * q * q; };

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

// ------------------------------------------------------------------ CC0 models
const MODEL_BASE = "/assets/models/";
const MODEL_FILES = {
  mountainA: "mountain_A.gltf", mountainB: "mountain_B.gltf", mountainC: "mountain_C.gltf",
  treesA: "trees_A_medium.gltf", treesB: "trees_B_medium.gltf",
  treeA: "tree_single_A.gltf", treeB: "tree_single_B.gltf",
  rockA: "rock_single_A.gltf", rockB: "rock_single_B.gltf", rockC: "rock_single_C.gltf", rockE: "rock_single_E.gltf",
  hillsA: "hills_A.gltf", hillsB: "hills_B.gltf", hillsC: "hills_C.gltf",
  hillA: "hill_single_A.gltf", hillB: "hill_single_B.gltf",
  sheep: "Alpaca.glb", ship: "Sail_ship.glb", wheatB: "Wheat.glb",
} as const;
type ModelName = keyof typeof MODEL_FILES;
/** geo: centred on x/z, base at y=0, largest horizontal extent 1. h: height in those units. */
interface Model { geo: THREE.BufferGeometry; h: number }
type Models = Record<ModelName, Model>;

/** One position+normal geometry per file, every node transform baked in, then normalised. */
function flattenModel(root: THREE.Object3D): Model {
  root.updateMatrixWorld(true);
  const parts: THREE.BufferGeometry[] = [];
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || !m.geometry) return;
    let g = m.geometry.clone();
    for (const k of Object.keys(g.attributes)) if (k !== "position" && k !== "normal") g.deleteAttribute(k);
    g.morphAttributes = {};
    if (g.index) g = g.toNonIndexed();
    g.applyMatrix4(m.matrixWorld);
    if (!g.attributes.normal) g.computeVertexNormals();
    parts.push(g);
  });
  const g = mergeGeometries(parts)!;
  g.computeBoundingBox();
  const b = g.boundingBox!;
  const w = Math.max(b.max.x - b.min.x, b.max.z - b.min.z) || 1;
  g.translate(-(b.min.x + b.max.x) / 2, -b.min.y, -(b.min.z + b.max.z) / 2);
  g.scale(1 / w, 1 / w, 1 / w);
  g.computeBoundingBox(); g.computeBoundingSphere();
  return { geo: g, h: g.boundingBox!.max.y };
}

let modelsPromise: Promise<Models> | null = null;
function loadModels(): Promise<Models> {
  return (modelsPromise ??= (async () => {
    const loader = new GLTFLoader();
    const names = Object.keys(MODEL_FILES) as ModelName[];
    const out = await Promise.all(names.map(async (n) => flattenModel((await loader.loadAsync(MODEL_BASE + MODEL_FILES[n])).scene)));
    const ms = Object.fromEntries(names.map((n, i) => [n, out[i]])) as Models;
    for (const n of names) GEO[`model:${n}`] = ms[n].geo; // shared: never disposed with a board
    return ms;
  })());
}

/** Instanced hologram copies of a model. mats come from trs(...) with scale = footprint in board units. */
function modelMesh(M: Models, name: ModelName, mat: THREE.Material, mats: THREE.Matrix4[]): THREE.InstancedMesh {
  return instanced(M[name].geo, mat, mats);
}

function makeHologram(res: string, seed: number, M: Models | null): THREE.Object3D {
  const g = new THREE.Group();
  const c = RES_COLORS[res] || "#7ff";
  const R = rng(seed * 7919 + 17);
  const surf = (k: string, o: Parameters<typeof holoSurface>[1] = {}) => cached(MAT, k, () => holoSurface(c, o));
  /** Scatter n instances of a few models at random spots inside the hex, sitting on the ground h. */
  const scatter = (names: ModelName[], n: number, r: number, size: [number, number], h: (x: number, z: number) => number, mat: THREE.Material, ok: (x: number, z: number) => boolean = () => true) => {
    if (!M) return;
    const by = new Map<ModelName, THREE.Matrix4[]>();
    for (let i = 0, tries = 0; i < n && tries < n * 30; tries++) {
      const [x, z] = inHex(R, r);
      if (!ok(x, z)) continue;
      const nm = names[Math.floor(R() * names.length)];
      const s = size[0] + R() * (size[1] - size[0]);
      (by.get(nm) ?? by.set(nm, []).get(nm)!).push(trs(x, h(x, z) - 0.005, z, R() * Math.PI * 2, s));
      i++;
    }
    for (const [nm, mats] of by) g.add(modelMesh(M, nm, mat, mats));
  };
  if (res === "brick") {
    // A brickyard: stepped stacks of bricks and a kiln with a chimney on a low clay floor.
    const ph = R() * 6;
    const h = (x: number, z: number) => 0.025 + 0.012 * Math.sin(x * 6 + ph) * Math.cos(z * 5 - ph);
    g.add(new THREE.Mesh(hexField(40, h), surf("brickground", { contour: 0.3, opacity: 0.45, shade: 1 })));
    const BW = 0.175, BH = 0.085, BD = 0.095, GAP = 0.012;
    const brick = cached(GEO, "brick", () => new THREE.BoxGeometry(BW, BH, BD).translate(0, BH / 2, 0));
    const bricks: THREE.Matrix4[] = [];
    const a0 = R() * Math.PI * 2;
    /** A stepped wall of bricks in running bond, centred at (cx, cz) and running along ry. */
    const wall = (cx: number, cz: number, ry: number, base: number, rows: number) => {
      for (let row = 0; row < rows; row++) {
        for (let i = 0; i < base - row; i++) {
          const u = (i - (base - row - 1) / 2) * (BW + GAP); // each row is half a brick off the one below
          bricks.push(trs(cx + Math.cos(ry) * u, 0.035 + row * (BH + GAP), cz - Math.sin(ry) * u, ry, 1));
        }
      }
    };
    [[0, 4, 3], [2.3, 3, 3]].forEach(([da, base, rows]) => {
      const a = a0 + da;
      wall(Math.cos(a) * 0.38, Math.sin(a) * 0.38, Math.PI / 2 - a, base, rows);
    });
    const brickMat = cached(MAT, "brickface", () => holoSurface("#ff7a52", { contour: 0, opacity: 0.95 }));
    g.add(instanced(brick, brickMat, bricks));
    const kiln = cached(GEO, "kiln", () => {
      const drum = new THREE.CylinderGeometry(0.14, 0.16, 0.12, 14).translate(0, 0.06, 0);
      const dome = new THREE.SphereGeometry(0.14, 14, 6, 0, Math.PI * 2, 0, Math.PI / 2).translate(0, 0.12, 0);
      const chimney = new THREE.CylinderGeometry(0.035, 0.05, 0.26, 8).translate(0.085, 0.27, 0);
      return mergeGeometries([drum, dome, chimney])!;
    });
    const ka = a0 + 4.2;
    g.add(instanced(kiln, surf("brickkiln", { strata: 0.8, contour: 0.2, opacity: 0.9 }), [trs(Math.cos(ka) * 0.37, 0.03, Math.sin(ka) * 0.37, -ka, 1.25)]));
    // loose bricks lying about
    const loose: THREE.Matrix4[] = [];
    for (let i = 0; i < 5; i++) {
      const [x, z] = inHex(R, 0.6);
      if (Math.hypot(x, z) > 0.18) continue;
      loose.push(trs(x, h(x, z), z, R() * 6, 0.8));
    }
    // bright outlines, so each brick reads on its own from the default camera
    const edges = new THREE.EdgesGeometry(brick);
    const outline = mergeGeometries([...bricks, ...loose].map((m) => edges.clone().applyMatrix4(m)))!;
    edges.dispose();
    g.add(new THREE.LineSegments(outline, cached(MAT, "brickedge", () => new THREE.LineBasicMaterial({ color: "#ffd2bd", transparent: true, opacity: 0.85 }))));
    if (loose.length) g.add(instanced(brick, brickMat, loose));
  } else if (res === "ore") {
    // Real mountain models: one tall massif in the middle, two smaller peaks, scree around them.
    const h = (x: number, z: number) => 0.02 + 0.015 * Math.abs(Math.sin(x * 13 + seed) * Math.sin(z * 11));
    g.add(new THREE.Mesh(hexField(48, h), surf("oreground", { contour: 0.4, opacity: 0.7 })));
    if (M) {
      const big: ModelName = (["mountainA", "mountainB", "mountainC"] as ModelName[])[seed % 3];
      g.add(modelMesh(M, big, surf("ore", { contour: 0.5, opacity: 0.9 }), [trs(0.02, 0.01, 0, R() * 6, 0.9, 0.9 * 1.15)]));
      const small: ModelName = (["mountainC", "mountainA", "mountainB"] as ModelName[])[seed % 3];
      const a0 = R() * Math.PI * 2;
      g.add(modelMesh(M, small, surf("ore"), [0, 1].map((i) => {
        const a = a0 + i * 2.6;
        return trs(Math.cos(a) * 0.4, 0.01, Math.sin(a) * 0.4, R() * 6, 0.42);
      })));
    }
    scatter(["rockB", "rockC", "rockE"], 6, 0.62, [0.06, 0.1], h, surf("orerock", { contour: 0 }), (x, z) => Math.hypot(x, z) > 0.42);
    const cr: THREE.Matrix4[] = [];
    for (let i = 0; i < 3; i++) {
      const [x, z] = inHex(R, 0.6);
      if (Math.hypot(x, z) < 0.45) continue;
      cr.push(trs(x, h(x, z) - 0.01, z, R() * 6, 0.03, 0.08 + R() * 0.05, 0.03, (R() - 0.5) * 0.6));
    }
    const crystal = cached(GEO, "crystal", () => new THREE.OctahedronGeometry(1, 0).translate(0, 0.6, 0));
    g.add(instanced(crystal, cached(MAT, "crystal", () => holoSurface("#d9f4ff", { opacity: 0.95, contour: 0, shade: 0.6 })), cr));
  } else if (res === "wood") {
    const h = (x: number, z: number) => 0.02 + 0.025 * (Math.sin(x * 5 + seed) * Math.cos(z * 4) + 1);
    g.add(new THREE.Mesh(hexField(40, h), surf("woodground", { opacity: 0.6, contour: 0.2 })));
    if (M) { // two dense groves plus scattered single trees
      const a0 = R() * Math.PI * 2;
      g.add(modelMesh(M, "treesA", surf("wood", { contour: 0.3 }), [trs(Math.cos(a0) * 0.28, h(0, 0), Math.sin(a0) * 0.28, R() * 6, 0.62)]));
      g.add(modelMesh(M, "treesB", cached(MAT, "woodbroad", () => holoSurface("#7dffb8", { contour: 0.3 })),
        [trs(Math.cos(a0 + 2.8) * 0.3, h(0, 0), Math.sin(a0 + 2.8) * 0.3, R() * 6, 0.58)]));
    }
    scatter(["treeA", "treeB"], 9, 0.64, [0.13, 0.2], h, surf("wood", { contour: 0.3 }));
  } else if (res === "wheat") {
    // Smooth, low-frequency swells under a dense stand of real 3D stalks. (The old field had 42-cycle furrows
    // across a 120-segment grid, which aliased and shimmered under the scanline and contour shading.)
    const ph = R() * 6;
    const h = (x: number, z: number) => 0.03 + 0.012 * Math.sin(x * 3 + ph) * Math.cos(z * 2.6 - ph);
    g.add(new THREE.Mesh(hexField(48, h), surf("wheatfield", { contour: 0, opacity: 0.6, shade: 0.7 })));
    const tuft = cached(GEO, "wheatTuft", () => {
      const parts: THREE.BufferGeometry[] = [];
      for (let i = 0; i < 3; i++) {
        const a = i * 2.1, lean = 0.1 + 0.05 * i;
        const stalk = new THREE.CylinderGeometry(0.0035, 0.007, 0.16, 4, 1).translate(0, 0.08, 0);
        const ear = new THREE.ConeGeometry(0.013, 0.06, 5).translate(0, 0.19, 0);
        const one = mergeGeometries([stalk, ear])!;
        one.rotateZ(lean); one.rotateY(a); one.translate(Math.cos(a) * 0.014, 0, Math.sin(a) * 0.014);
        parts.push(one);
      }
      return mergeGeometries(parts)!;
    });
    const st: THREE.Matrix4[] = [];
    const step = 0.078;
    let row = 0;
    for (let z = -0.7; z <= 0.7; z += step, row++) {
      for (let x = -0.7; x <= 0.7; x += step) {
        const px = x + (row % 2 ? step / 2 : 0) + (R() - 0.5) * 0.03, pz = z + (R() - 0.5) * 0.03;
        const [cx, cz] = clampToHex(px, pz, 0.64);
        if (cx !== px || cz !== pz) continue;
        st.push(trs(px, h(px, pz) - 0.005, pz, R() * 6, 1, 0.85 + R() * 0.3, 1, (R() - 0.5) * 0.15));
      }
    }
    g.add(instanced(tuft, surf("wheat", { contour: 0, wave: 0.01, shade: 0.6, opacity: 0.9 }), st));
  } else if (res === "sheep") {
    const ph = R() * 6;
    const h = (x: number, z: number) => 0.06 + 0.06 * Math.sin(x * 4.2 + ph) * Math.cos(z * 3.6 - ph) + 0.025 * Math.sin(x * 9 + z * 7);
    g.add(new THREE.Mesh(hexField(72, h), surf("sheephills", { contour: 0.45, opacity: 0.7 })));
    scatter(["sheep"], 5, 0.5, [0.15, 0.19], h, cached(MAT, "sheep", () => holoSurface("#f2fff0", { contour: 0, opacity: 0.95 })));
    scatter(["treeA"], 2, 0.62, [0.13, 0.17], h, surf("sheeptree", { contour: 0.2 }), (x, z) => Math.hypot(x, z) > 0.45);
    scatter(["rockA", "rockB"], 3, 0.6, [0.06, 0.09], h, surf("sheeprock", { contour: 0 }));
  } else {
    const ph = R() * 6;
    const h = (x: number, z: number) => {
      const dune = Math.sin(x * 3.2 + Math.sin(z * 2.1 + ph) * 1.4 + ph) * 0.5 + 0.5;
      return 0.02 + 0.13 * dune ** 2 + 0.007 * Math.sin((x * 0.8 + z * 0.6) * 70 + dune * 4);
    };
    g.add(new THREE.Mesh(hexField(100, h), surf("desert", { contour: 0.2, opacity: 0.8 })));
    scatter(["rockC", "rockE"], 4, 0.6, [0.08, 0.14], h, surf("desertrock", { strata: 0.6, contour: 0 }));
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

function pips(n: number) { return 6 - Math.abs(7 - n); }

/** Port hologram: resource icon over the trade ratio, on a dark disc with a resource-coloured rim. */
function portTexture(resource: string | null, ratio: number): THREE.CanvasTexture {
  const S = 512, cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const ctx = cv.getContext("2d")!;
  const col = resource ? RES_COLORS[resource] : "#c77dff";
  ctx.beginPath(); ctx.arc(S / 2, S / 2, S * 0.46, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(4,8,16,0.9)"; ctx.fill();
  ctx.lineWidth = S * 0.025; ctx.strokeStyle = col; ctx.stroke();
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  const iconBox = { x: S * 0.3, y: S * 0.12, w: S * 0.4, h: S * 0.4 };
  if (!resource) { ctx.fillStyle = col; ctx.font = `800 ${S * 0.17}px "Helvetica Neue", Arial, sans-serif`; ctx.fillText("ANY", S / 2, S * 0.37); }
  ctx.fillStyle = col;
  ctx.font = `800 ${S * 0.22}px "Helvetica Neue", Arial, system-ui, sans-serif`;
  ctx.fillText(`${ratio}:1`, S / 2, S * 0.68);
  const tex = crispTexture(cv);
  if (resource) { // the line icon loads as an image, then is drawn onto the badge
    const img = new Image();
    img.onload = () => { ctx.drawImage(img, iconBox.x, iconBox.y, iconBox.w, iconBox.h); tex.needsUpdate = true; };
    img.src = resIconImageSrc(resource, RES_COLORS[resource] || "#ffffff");
  }
  return tex;
}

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
  private portLabels: { sprite: THREE.Sprite; base: number; phase: number }[] = [];
  private boats: { obj: THREE.Object3D; phase: number }[] = [];
  private portPos: THREE.Vector3[] = [];
  /** CC0 models, null until loaded (the board is rebuilt once they arrive). */
  models: Models | null = null;
  modelError: string | null = null;
  private lastBoard: { id: string; b: Board } | null = null;
  private nodePos = new Map<number, THREE.Vector3>();
  private tilePos = new Map<number, THREE.Vector3>();
  private boardKey = "";
  private markers = new Map<string, THREE.Mesh>();
  private hovered: string | null = null;
  private interacting = false;
  private lastInteract = 0;
  private downAt: { x: number; y: number } | null = null;
  private bootT0 = 0;
  private dolly = false;
  private roomFade: { m: THREE.Material; op: number; at: number; span: number; flare: number }[] = [];
  private scan!: THREE.Mesh<THREE.CircleGeometry, THREE.ShaderMaterial>;
  private wave: { t0: number; board: boolean; end: number } | null = null;
  private waveItems: RevealItem[] = [];
  private revealedId = "";
  private raycaster = new THREE.Raycaster();
  private ro: ResizeObserver;
  private raf = 0;
  private clock = new THREE.Clock();
  private fitDist = 12;
  private pulses: { mesh: THREE.Mesh; t0: number; grow?: number }[] = [];
  enabled = true;

  constructor(private container: HTMLElement, private cb: SceneCallbacks, private opts: { drift: boolean; intro: boolean }) {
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
    this.controls.addEventListener("start", () => { this.interacting = true; this.controls.autoRotate = false; this.dolly = false; });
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
    if (opts.intro) { this.bootT0 = performance.now(); this.dolly = true; this.startWave(false); }
    this.loop();
    loadModels().then((m) => {
      this.models = m;
      if (this.lastBoard) { this.boardKey = ""; this.setBoard(this.lastBoard.id, this.lastBoard.b); }
    }, (e) => { this.modelError = String(e); console.warn("3D models unavailable, using bare terrain:", e); });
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
    table.renderOrder = -1; // floor first, else it paints over far-side depthWrite:false overlays (rings, beams)
    this.scene.add(table);
    for (const [r, col, op] of [[8.5, "#25e6ff", 0.45], [8.2, "#a24dff", 0.22], [6.2, "#25e6ff", 0.08]] as const) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.03, r, 128),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: op, side: THREE.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.y = 0.01;
      this.scene.add(ring);
      this.roomFade.push({ m: ring.material, op, at: (r / SCAN_R) * SCAN_T, span: 0.35, flare: 0.4 });
    }
    const grid = new THREE.PolarGridHelper(8.4, 12, 8, 64, "#103040", "#0a1a28");
    grid.position.y = 0.005;
    (grid.material as THREE.LineBasicMaterial).transparent = true;
    this.scene.add(grid);
    this.roomFade.push({ m: grid.material as THREE.Material, op: 1, at: 0, span: SCAN_T, flare: 0 });
    this.scan = new THREE.Mesh(new THREE.CircleGeometry(SCAN_R, 128), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uR: { value: 0 }, uCore: { value: 0 }, uFade: { value: 0 }, uColor: { value: new THREE.Color("#25e6ff") } },
      vertexShader: /* glsl */ `
        varying vec2 vP;
        void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: /* glsl */ `
        uniform float uR, uCore, uFade; uniform vec3 uColor; varying vec2 vP;
        void main() {
          float d = length(vP);
          float front = smoothstep(uR - 0.06, uR, d) * (1.0 - smoothstep(uR, uR + 0.02, d));
          float wake = smoothstep(uR - 1.5, uR, d) * step(d, uR) * (0.08 + 0.05 * sin(d * 38.0));
          gl_FragColor = vec4(uColor, (1.3 * front + wake + uCore * exp(-d * d * 4.0)) * uFade);
        }`,
    }));
    this.scan.rotation.x = -Math.PI / 2; this.scan.position.y = 0.012; this.scan.visible = false;
    this.scene.add(this.scan);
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
    this.lastBoard = { id, b };
    this.robber.visible = false; // snap (not glide) to the new game's robber tile
    this.clearGroup(this.boardGroup);
    this.clearGroup(this.tokenGroup);
    this.tokens = []; this.tileRes.clear(); this.portLabels = []; this.boats = []; this.portPos = [];
    this.nodePos.clear(); this.tilePos.clear();
    // reveal order: the scan front reaches an object at its distance from the centre, plus a per-part delay
    const tag = (o: THREE.Object3D, mode: Reveal, at: THREE.Vector3, delay = 0) => { o.userData.reveal = { mode, d: Math.hypot(at.x, at.z), delay }; };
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
      const holo = makeHologram(t.resource, t.id + 1, this.models);
      holo.position.y = 0.04;
      g.add(hex, edge, inner, holo);
      if (t.number) {
        const sp = new THREE.Sprite(new THREE.SpriteMaterial({
          map: tokenTexture(t.number), transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
        }));
        sp.scale.setScalar(0.5);
        sp.position.set(t.x, 1.0, t.y);
        tag(sp, "pop", g.position, 0.3);
        this.tokens.push({ sprite: sp, base: 1.0, phase: t.id * 0.7, tileId: t.id });
        this.tokenGroup.add(sp);
      }
      tag(g, "rise", g.position);
      this.boardGroup.add(g);
    }
    for (const [i, p] of b.ports.entries()) {
      const dir = new THREE.Vector3(p.x, 0, p.y).normalize();
      const pos = new THREE.Vector3(p.x, 0, p.y).addScaledVector(dir, -0.15);
      const col = p.ratio === 3 || !p.resource ? "#c77dff" : RES_COLORS[p.resource];
      this.portPos.push(pos.clone());
      // the boat, broadside to the coast, rocking on the water
      const boat = new THREE.Group();
      boat.position.set(pos.x, 0.03, pos.z);
      boat.rotation.y = -Math.atan2(dir.z, dir.x);
      if (this.models) {
        const ship = new THREE.Mesh(this.models.ship.geo, cached(MAT, "boat", () => holoSurface("#9fe9ff", { contour: 0.25, opacity: 0.9 })));
        ship.scale.setScalar(0.5);
        boat.add(ship);
      }
      // not parented to the rocking boat: the tilt/bob used to dip it below the floor (y=0)
      const wake = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.33, 48), holoMat(col, 0.35, false));
      wake.rotation.x = -Math.PI / 2;
      wake.position.set(pos.x, 0.02, pos.z);
      tag(wake, "grow", pos, 0.1);
      this.boardGroup.add(wake);
      this.boats.push({ obj: boat, phase: i * 1.3 });
      tag(boat, "rise", pos);
      this.boardGroup.add(boat);
      // light beam from the deck up to the floating trade hologram
      const top = 0.5 * ((this.models?.ship.h ?? 0.8) + 0.25) + 0.75;
      const bh = top - 0.35;
      const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.12, bh, 16, 1, true).translate(0, bh / 2, 0), holoMat(col, 0.16, false));
      beam.position.set(pos.x, 0.35, pos.z);
      tag(beam, "rise", pos, 0.25);
      this.boardGroup.add(beam);
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({
        map: portTexture(p.ratio === 3 ? null : p.resource, p.ratio), transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
      }));
      sp.scale.setScalar(0.48);
      sp.position.set(pos.x, top, pos.z);
      tag(sp, "pop", pos, 0.45);
      this.portLabels.push({ sprite: sp, base: top, phase: i * 0.9 });
      this.tokenGroup.add(sp);
      const pts: THREE.Vector3[] = [];
      for (const n of p.nodes) {
        const np = this.nodePos.get(n);
        if (np) pts.push(new THREE.Vector3(pos.x, 0.1, pos.z), np.clone());
      }
      const links = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineDashedMaterial({ color: col, transparent: true, opacity: 0.8, dashSize: 0.06, gapSize: 0.05 }));
      links.computeLineDistances();
      tag(links, "show", pos, 0.3);
      this.boardGroup.add(links);
    }
    this.fit();
    if (this.opts.intro) {
      if (id !== this.revealedId) { this.revealedId = id; this.startWave(true); }
      if (this.wave) this.collectReveal(); // also re-collects when the models arrive mid-reveal
    }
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
          const map = (mm as THREE.SpriteMaterial).map;
          if (map && !map.userData.keep) map.dispose();
          mm.dispose();
        }
      });
    }
  }

  /** Dynamic state: pieces, robber, last-action pulse. Pieces are oversized, solid, self-lit and
   *  outlined in black so they read clearly against the translucent terrain. */
  update(s: GameState) {
    this.clearGroup(this.pieceGroup);
    const owner = turnOwner(s); // answering a trade does not move the glow off the player whose turn it is
    const solid = (geo: THREE.BufferGeometry, color: string, parent: THREE.Object3D, pos: THREE.Vector3, rotY = 0) => {
      const active = GLOW_CURRENT_PLAYER && color === owner && !s.done;
      const m = new THREE.Mesh(geo, this.pieceMat(color, active));
      const o = new THREE.Mesh(geo, this.outlineMat);
      o.scale.setScalar(1.12);
      const parts = [m, o];
      for (const x of parts) { x.position.copy(pos); x.rotation.y = rotY; x.renderOrder = 2; parent.add(x); }
    };
    for (const r of s.roads) {
      const [a, b] = r.edge.split("-").map(Number);
      const pa = this.nodePos.get(a)!, pb = this.nodePos.get(b)!;
      const mid = pa.clone().add(pb).multiplyScalar(0.5).setY(PIECE_Y + 0.07);
      solid(cached(GEO, "road", () => new THREE.BoxGeometry(0.62, 0.1, 0.13)), r.color, this.pieceGroup, mid, -Math.atan2(pb.z - pa.z, pb.x - pa.x));
    }
    for (const bd of s.buildings) {
      const p = this.nodePos.get(bd.node)!;
      const g = new THREE.Group();
      g.position.copy(p);
      // ground halo in the owner's colour
      const halo = new THREE.Mesh(cached(GEO, "halo", () => new THREE.CircleGeometry(0.26, 32)),
        cached(MAT, `halo:${bd.color}`, () => holoMat(PLAYER_COLORS[bd.color] || "#fff", 0.5, false)));
      halo.rotation.x = -Math.PI / 2; halo.position.y = 0.01;
      g.add(halo);
      if (bd.kind === "city") {
        solid(cached(GEO, "cityBase", () => new THREE.BoxGeometry(0.42, 0.2, 0.28)), bd.color, g, new THREE.Vector3(0, 0.1, 0));
        solid(cached(GEO, "cityTower", () => new THREE.BoxGeometry(0.19, 0.42, 0.19)), bd.color, g, new THREE.Vector3(-0.11, 0.21, 0));
        solid(cached(GEO, "cityRoof", () => new THREE.ConeGeometry(0.16, 0.18, 4).rotateY(Math.PI / 4)), bd.color, g, new THREE.Vector3(-0.11, 0.51, 0));
      } else {
        solid(cached(GEO, "setBase", () => new THREE.BoxGeometry(0.24, 0.18, 0.24)), bd.color, g, new THREE.Vector3(0, 0.09, 0));
        solid(cached(GEO, "setRoof", () => new THREE.ConeGeometry(0.2, 0.17, 4).rotateY(Math.PI / 4)), bd.color, g, new THREE.Vector3(0, 0.265, 0));
      }
      this.pieceGroup.add(g);
    }
    this.aura = GLOW_CURRENT_PLAYER && !s.done ? this.makeAura(s, owner) : null;
    if (this.aura) this.pieceGroup.add(this.aura);
    const rp = this.tilePos.get(s.robber);
    if (rp) {
      this.robberTarget.set(rp.x + 0.38, TILE_Y, rp.z - 0.2);
      if (!this.robber.visible) { this.robber.position.copy(this.robberTarget); this.robber.visible = true; }
    }
    for (const t of this.tokens) (t.sprite.material as THREE.SpriteMaterial).opacity = t.tileId === s.robber ? 0.3 : 1;
    if (s.last?.target !== undefined) this.pulseAt(s.last.type, s.last.target);
  }

  private outlineMat = cached(MAT, "outline", () => new THREE.MeshBasicMaterial({ color: "#000000", side: THREE.BackSide }));
  private pieceMat(color: string, active = false) {
    const c = PLAYER_COLORS[color] || "#fff";
    return cached(MAT, `piece${active ? "Lit" : ""}:${color}`, () => new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: active ? 0.85 + 0.55 * glowK(color) : 0.85, metalness: 0.1, roughness: 0.35 }));
  }
  /** The turn glow: one soft light under all of the player's roads, houses and cities together, so a connected
   *  network glows as a single shape. Drawn once into a top-down canvas (roads as thick lines, buildings as discs,
   *  blurred), shown as a flat additive plane; the loop makes it breathe. */
  private aura: THREE.Mesh | null = null;
  private auraCache = new Map<string, { key: string; tex: THREE.CanvasTexture }>(); // one drawing per player
  private makeAura(s: GameState, owner: string): THREE.Mesh | null {
    const mine = { roads: s.roads.filter((r) => r.color === owner), houses: s.buildings.filter((b) => b.color === owner) };
    if (!mine.roads.length && !mine.houses.length) return null;
    const pts = [...this.nodePos.values()];
    const x0 = Math.min(...pts.map((p) => p.x)), x1 = Math.max(...pts.map((p) => p.x)), z0 = Math.min(...pts.map((p) => p.z)), z1 = Math.max(...pts.map((p) => p.z));
    const size = Math.max(x1 - x0, z1 - z0) + 2.4, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
    const N = 512, k = N / size, q = N / 1024; // a blurred glow needs no more; a big mipmapped texture is costly to draw every frame
    // The drawing is the slow part (two big blurs). It only changes when this player's pieces do, so keep one per player.
    const key = `${owner}|${mine.roads.map((r) => r.edge).sort().join(",")}|${mine.houses.map((h) => h.node + h.kind[0]).sort().join(",")}`;
    const hit = this.auraCache.get(owner);
    let tex = hit?.key === key ? hit.tex : null;
    if (!tex) {
      hit?.tex.dispose();
      const px = (p: THREE.Vector3): [number, number] => [(p.x - cx) * k + N / 2, (p.z - cz) * k + N / 2];
      const cv = document.createElement("canvas");
      cv.width = cv.height = N;
      const ctx = cv.getContext("2d")!;
      const col = PLAYER_COLORS[owner] || "#fff";
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.shadowColor = col;
      const layer = (width: number, radius: number, blur: number, alpha: number) => {
        ctx.globalAlpha = alpha; ctx.shadowBlur = blur * q; ctx.strokeStyle = ctx.fillStyle = col; ctx.lineWidth = width * k;
        ctx.beginPath();
        for (const r of mine.roads) { const [a, b] = r.edge.split("-").map(Number); const [ax, ay] = px(this.nodePos.get(a)!), [bx, by] = px(this.nodePos.get(b)!); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); }
        ctx.stroke(); // every road in one stroke: where roads meet they are one shape, not two glows added up
        ctx.beginPath();
        for (const h of mine.houses) { const [hx, hy] = px(this.nodePos.get(h.node)!); const rr = radius * k * (h.kind === "city" ? 1.25 : 1); ctx.moveTo(hx + rr, hy); ctx.arc(hx, hy, rr, 0, Math.PI * 2); }
        ctx.fill();
      };
      layer(0.46, 0.46, 64, 0.95); // wide soft light
      layer(0.24, 0.3, 26, 1); // brighter core along the pieces
      tex = new THREE.CanvasTexture(cv); // uploaded to the GPU once per piece set: a canvas upload every move made each move slow
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.generateMipmaps = false;
      tex.minFilter = tex.magFilter = THREE.LinearFilter;
      tex.userData.keep = true; // clearGroup must not dispose it with the rest of the pieces
      this.auraCache.set(owner, { key, tex });
    }
    // One material per player, kept (clearGroup skips the MAT cache): disposing the only material that uses a shader makes
    // three.js drop the program, and compiling it again on every move is what made each move slow.
    const mat = cached(MAT, `aura:${owner}`, () => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })) as THREE.MeshBasicMaterial;
    mat.map = tex; mat.opacity = glowK(owner);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size).rotateX(-Math.PI / 2), mat);
    m.position.set(cx, PIECE_Y + 0.035, cz);
    m.renderOrder = 1;
    m.userData.glowK = glowK(owner);
    return m;
  }

  /** Bright expanding rings on every tile that just produced (roll animation). */
  flashTiles(number: number, robber: number) {
    for (const [id, p] of this.tilePos) {
      const tok = this.tokens.find((k) => k.tileId === id);
      if (!tok || !this.lastBoard?.b.tiles.some((t) => t.id === id && t.number === number)) continue;
      const blocked = id === robber;
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.55, 0.75, 6), holoMat(blocked ? "#ff3b4f" : "#fff6b0", 1, false));
      ring.rotation.x = -Math.PI / 2; ring.rotation.z = Math.PI / 6;
      ring.position.copy(p).setY(TILE_Y + 0.12);
      this.fxGroup.add(ring);
      this.pulses.push({ mesh: ring, t0: performance.now(), grow: 0.4 });
    }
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
    if (!this.enabled || !this.markerGroup.visible || this.markers.size === 0) return null;
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObjects(this.markerGroup.children, false)[0];
    if (hit || e.pointerType !== "touch") return (hit?.object as THREE.Mesh) || null;
    let best: THREE.Mesh | null = null, bestD = TOUCH_SLOP;
    const v = new THREE.Vector3();
    for (const m of this.markerGroup.children as THREE.Mesh[]) {
      m.getWorldPosition(v).project(this.camera);
      const d = Math.hypot(r.left + ((v.x + 1) / 2) * r.width - e.clientX, r.top + ((1 - v.y) / 2) * r.height - e.clientY);
      if (d < bestD) { best = m; bestD = d; }
    }
    return best;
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
    const R = this.camera.aspect < 0.8 ? 4.9 : 5.6; // board incl. ports; only a clearly tall screen (a phone) crops the margin: a near-square stage must show the whole board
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
    // the board is framed above your hand and buttons (--reserve-bottom) but drawn all the way down, under them
    const reserve = parseFloat(getComputedStyle(this.container).getPropertyValue("--reserve-bottom")) || 0;
    const fh = Math.max(1, h - reserve);
    this.camera.aspect = w / fh;
    if (reserve) this.camera.setViewOffset(w, fh, 0, 0, w, h);
    else this.camera.clearViewOffset();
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
    if (GLOW_CURRENT_PLAYER) { // the turn glow breathes
      const br = 0.5 + 0.5 * Math.sin(t * 3.2);
      for (const [k, m] of Object.entries(MAT)) {
        if (k.startsWith("pieceLit:")) (m as THREE.MeshStandardMaterial).emissiveIntensity = 0.85 + glowK(k.split(":")[1] ?? "") * 0.5;
      }
      if (this.aura) (this.aura.material as THREE.MeshBasicMaterial).opacity = this.aura.userData.glowK * (0.55 + 0.45 * br);
    }
    for (const k of this.tokens) k.sprite.position.y = k.base + 0.05 * Math.sin(t * 1.4 + k.phase);
    for (const k of this.portLabels) k.sprite.position.y = k.base + 0.04 * Math.sin(t * 1.1 + k.phase);
    for (const bt of this.boats) {
      bt.obj.rotation.z = 0.05 * Math.sin(t * 1.3 + bt.phase);
      bt.obj.position.y = 0.03 + 0.015 * Math.sin(t * 1.7 + bt.phase);
    }
    if (this.bootT0) this.tickBoot(now);
    if (this.wave) this.tickWave(now);
    this.robber.position.lerp(this.robberTarget, 0.12);
    this.robber.rotation.y = t * 0.8;
    this.pulses = this.pulses.filter((p) => {
      const a = (now - p.t0) / 1400;
      if (a >= 1) { this.fxGroup.remove(p.mesh); p.mesh.geometry.dispose(); (p.mesh.material as THREE.Material).dispose(); return false; }
      p.mesh.scale.setScalar(1 + a * (p.grow ?? 3));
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

  /** Jump to the end of any running boot animation (the user pressed a key or clicked). */
  skipIntro() {
    if (this.bootT0) this.finishBoot();
    if (this.wave) this.finishWave();
  }

  private startWave(board: boolean) {
    const now = performance.now();
    // a front that has barely left the centre is reused, so a quickly restored game joins the page-open scan
    if (this.wave && now - this.wave.t0 < 350) this.wave.board = this.wave.board || board;
    else this.wave = { t0: now, board, end: SCAN_T };
    this.scan.visible = true;
  }

  private collectReveal() {
    const w = this.wave!;
    this.waveItems = [];
    for (const o of [...this.boardGroup.children, ...this.tokenGroup.children]) {
      const r = o.userData.reveal as { mode: Reveal; d: number; delay: number } | undefined;
      if (!r) continue;
      const start = (r.d / SCAN_R) * SCAN_T + r.delay;
      this.waveItems.push({ o, mode: r.mode, start, base: o.scale.x });
      w.end = Math.max(w.end, start + ITEM_T);
    }
    if (w.board) w.end = Math.max(w.end, PIECES_AT + POP_T);
  }

  private applyReveal(it: RevealItem, te: number) {
    const p = Math.min(1, Math.max(0, (te - it.start) / ITEM_T));
    const s = Math.max(1e-3, backOut(p));
    it.o.visible = p > 0 && !(p > 0.1 && p < 0.18); // one hologram blink as it lands
    if (it.mode === "rise") it.o.scale.y = s;
    else if (it.mode === "grow") it.o.scale.setScalar(s);
    else if (it.mode === "pop") it.o.scale.setScalar(it.base * s);
  }

  private tickWave(now: number) {
    const w = this.wave!;
    const te = (now - w.t0) / 1000;
    const u = this.scan.material.uniforms;
    u.uR.value = SCAN_R * Math.min(1, te / SCAN_T);
    u.uFade.value = 1 - smooth(SCAN_T - 0.35, SCAN_T, te);
    u.uCore.value = 1.2 * (1 - smooth(0, 0.5, te));
    for (const it of this.waveItems) this.applyReveal(it, te);
    if (w.board) {
      const p = Math.min(1, Math.max(0, (te - PIECES_AT) / POP_T));
      const s = Math.max(1e-3, backOut(p));
      this.pieceGroup.visible = this.markerGroup.visible = p > 0;
      this.pieceGroup.scale.y = s;
      this.robber.scale.setScalar(s);
      this.pieceGroup.position.y = PIECE_Y * (1 - s); // pieces grow up from the tile tops
    }
    if (te >= w.end) this.finishWave();
  }

  private finishWave() {
    for (const it of this.waveItems) this.applyReveal(it, Infinity);
    this.waveItems = [];
    this.pieceGroup.visible = this.markerGroup.visible = true;
    this.pieceGroup.scale.y = 1;
    this.robber.scale.setScalar(1);
    this.pieceGroup.position.y = 0;
    this.scan.visible = false;
    this.wave = null;
  }

  /** Page-open only: the floor grid and rings power on behind the front while the camera dollies in. */
  private tickBoot(now: number) {
    const te = (now - this.bootT0) / 1000;
    for (const f of this.roomFade) {
      const k = smooth(f.at, f.at + f.span, te);
      f.m.opacity = f.op * k + f.flare * Math.sin(Math.PI * k);
    }
    if (this.dolly) {
      const e = 1 - Math.pow(1 - Math.min(1, te / BOOT_T), 3);
      const dir = this.camera.position.clone().sub(this.controls.target).normalize();
      this.camera.position.copy(this.controls.target).addScaledVector(dir, this.fitDist * (1 + 0.3 * (1 - e)));
    }
    if (te >= BOOT_T) this.finishBoot();
  }

  private finishBoot() {
    for (const f of this.roomFade) f.m.opacity = f.op;
    if (this.dolly) { this.dolly = false; this.fit(); }
    this.bootT0 = 0;
  }

  /** Camera close-up on a port boat (screenshots/tests). */
  focusPort(i = 0, dist = 2.2): boolean {
    const p = this.portPos[i];
    if (!p) return false;
    this.controls.minDistance = 0.5;
    this.controls.target.set(p.x, 0.5, p.z);
    const out = p.clone().setY(0).normalize();
    this.camera.position.set(p.x + out.x * dist * 0.8, 0.5 + dist * 0.55, p.z + out.z * dist * 0.8);
    this.controls.update();
    return true;
  }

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
