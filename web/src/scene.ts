// Procedural hologram board. All geometry is generated here; no external assets.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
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

interface Anim { update: (t: number) => void }

function makeHologram(res: string, seed: number, anims: Anim[]): THREE.Object3D {
  const g = new THREE.Group();
  const c = RES_COLORS[res] || "#7ff";
  const R = rng(seed * 7919 + 17);
  if (res === "ore") {
    for (let i = 0; i < 4; i++) {
      const hgt = 0.35 + R() * 0.35;
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.2 + R() * 0.1, hgt, 5, 3), holoMat(c, 0.8));
      const a = (i / 4) * Math.PI * 2 + R();
      const rad = i === 0 ? 0 : 0.32;
      cone.position.set(Math.cos(a) * rad, hgt / 2, Math.sin(a) * rad);
      g.add(cone);
    }
  } else if (res === "brick") {
    const geo = hexField(22, (x, z) => {
      const d = Math.abs(x - 0.18 * Math.sin(z * 3.5));
      return 0.26 * Math.min(1, (d / 0.32) ** 2) + 0.02 * Math.sin(z * 9);
    });
    g.add(new THREE.Mesh(geo, holoMat(c, 0.55)));
  } else if (res === "wood") {
    for (let i = 0; i < 11; i++) {
      const a = R() * Math.PI * 2, rad = Math.sqrt(R()) * 0.58;
      const hgt = 0.28 + R() * 0.32;
      const sp = new THREE.Mesh(new THREE.ConeGeometry(0.055 + R() * 0.03, hgt, 4, 2), holoMat(c, 0.85));
      sp.position.set(Math.cos(a) * rad, hgt / 2, Math.sin(a) * rad);
      g.add(sp);
    }
  } else if (res === "wheat") {
    const geo = hexField(26, () => 0.05);
    const pts = new THREE.Points(geo, new THREE.PointsMaterial({
      color: c, size: 0.035, transparent: true, opacity: 0.9, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    const p = geo.attributes.position as THREE.BufferAttribute;
    const base = Float32Array.from(p.array as Float32Array);
    anims.push({
      update: (t) => {
        for (let i = 0; i < p.count; i++) {
          const x = base[i * 3], z = base[i * 3 + 2];
          p.setY(i, 0.06 + 0.04 * Math.sin(x * 9 + z * 3 + t * 2.2 + seed));
        }
        p.needsUpdate = true;
      },
    });
    g.add(pts);
  } else if (res === "sheep") {
    const geo = hexField(20, (x, z) => 0.07 * (Math.sin(x * 4.2 + seed) * Math.cos(z * 3.6) + 1.1));
    g.add(new THREE.Mesh(geo, holoMat(c, 0.5)));
  } else {
    const geo = hexField(24, (x, z) => 0.05 * (Math.sin(x * 7 + 2 * Math.sin(z * 3)) + 1));
    g.add(new THREE.Mesh(geo, holoMat(c, 0.45)));
  }
  return g;
}

function labelTexture(lines: string[], color: string, ring: boolean, size = 128): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  const ctx = cv.getContext("2d")!;
  if (ring) {
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.4, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(4,10,20,0.75)";
    ctx.fill();
    ctx.lineWidth = size * 0.045;
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 12;
    ctx.stroke();
  }
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.shadowColor = color;
  ctx.shadowBlur = 10;
  const fs = lines.length > 1 ? size * 0.24 : size * 0.38;
  ctx.font = `700 ${fs}px "Segoe UI", system-ui, sans-serif`;
  lines.forEach((l, i) => ctx.fillText(l, size / 2, size / 2 + (i - (lines.length - 1) / 2) * fs * 1.05));
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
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
  private anims: Anim[] = [];
  private holoMats: THREE.Material[] = [];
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
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.85, 0.55, 0.12);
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
    this.scene.add(new THREE.AmbientLight("#334466", 0.6));
    const l1 = new THREE.PointLight("#25e6ff", 30, 30); l1.position.set(-6, 6, 4);
    const l2 = new THREE.PointLight("#a24dff", 30, 30); l2.position.set(6, 5, -4);
    this.scene.add(l1, l2);
    const table = new THREE.Mesh(new THREE.CircleGeometry(8.5, 96),
      new THREE.MeshStandardMaterial({ color: "#04070e", metalness: 0.9, roughness: 0.25, transparent: true, opacity: 0.95 }));
    table.rotation.x = -Math.PI / 2;
    this.scene.add(table);
    for (const [r, col, op] of [[8.5, "#25e6ff", 0.7], [8.2, "#a24dff", 0.35], [6.2, "#25e6ff", 0.12]] as const) {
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
    const mat = new THREE.MeshStandardMaterial({ color: "#1a0630", emissive: "#b04dff", emissiveIntensity: 1.6, transparent: true, opacity: 0.92 });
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
    this.anims = []; this.holoMats = []; this.tokens = [];
    this.nodePos.clear(); this.tilePos.clear();
    for (const n of b.nodes) this.nodePos.set(n.id, new THREE.Vector3(n.x, PIECE_Y, n.y));
    for (const t of b.tiles) {
      const g = new THREE.Group();
      g.position.set(t.x, TILE_Y, t.y);
      this.tilePos.set(t.id, g.position.clone());
      const col = RES_COLORS[t.resource];
      const hex = new THREE.Mesh(new THREE.CylinderGeometry(0.97, 0.97, 0.05, 6),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.09, depthWrite: false }));
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(0.97, 0.97, 0.05, 6)),
        new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.9 }));
      const inner = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(0.86, 0.86, 0.001, 6)),
        new THREE.LineBasicMaterial({ color: "#25e6ff", transparent: true, opacity: 0.25 }));
      inner.position.y = 0.03;
      const holo = makeHologram(t.resource, t.id + 1, this.anims);
      holo.position.y = 0.04;
      holo.traverse((o) => { const m = (o as THREE.Mesh).material as THREE.Material | undefined; if (m) this.holoMats.push(m); });
      g.add(hex, edge, inner, holo);
      if (t.number) {
        const hot = t.number === 6 || t.number === 8;
        const dots = "•".repeat(pips(t.number));
        const sp = new THREE.Sprite(new THREE.SpriteMaterial({
          map: labelTexture([String(t.number), dots], hot ? "#ff3b4f" : "#bff6ff", true), transparent: true, depthWrite: false,
        }));
        sp.scale.setScalar(0.52);
        sp.position.set(t.x, 1.05, t.y);
        this.tokens.push({ sprite: sp, base: 1.05, phase: t.id * 0.7, tileId: t.id });
        this.boardGroup.add(sp);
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
        m.geometry?.dispose();
        const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : [];
        for (const mm of mats) { (mm as THREE.SpriteMaterial).map?.dispose(); mm.dispose(); }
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
    return new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 0.9, metalness: 0.2, roughness: 0.4 });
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
    for (const a of this.anims) a.update(t);
    const flick = 0.88 + 0.12 * Math.sin(t * 37) * Math.sin(t * 3.1) - (Math.sin(t * 0.7) > 0.995 ? 0.3 : 0);
    for (const m of this.holoMats) (m as THREE.MeshBasicMaterial).opacity = ((m.userData.base ??= (m as THREE.MeshBasicMaterial).opacity) as number) * flick;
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
    this.composer.render();
  };
}
