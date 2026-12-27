// Says where something is on the board by the hexes around it ("6 brick, 3 wheat, Desert, 3:1 port") instead of by id.
// Everything is read from the public board: a corner touches the hexes whose centres are one hex radius away.
import type { Board, Port, Tile } from "./api";
import { resTag } from "./icons";

interface Index { tilesOf: Map<number, Tile[]>; portOf: Map<number, Port>; tile: Map<number, Tile> }
const cache = new WeakMap<Board, Index>();

function index(b: Board): Index {
  let ix = cache.get(b);
  if (ix) return ix;
  // the closest two hex centres are one hex-width apart; a corner is that / sqrt(3) from the centres of its hexes
  let d = Infinity;
  for (const p of b.tiles) for (const q of b.tiles) if (p !== q) d = Math.min(d, Math.hypot(p.x - q.x, p.y - q.y));
  const reach = (d / Math.sqrt(3)) * 1.2;
  const rank = (t: Tile) => (t.number ? 6 - Math.abs(7 - t.number) : -1); // likeliest numbers first, the desert last
  const tilesOf = new Map<number, Tile[]>();
  for (const n of b.nodes) tilesOf.set(n.id, b.tiles.filter((t) => Math.hypot(t.x - n.x, t.y - n.y) < reach).sort((p, q) => rank(q) - rank(p)));
  const portOf = new Map<number, Port>();
  for (const p of b.ports) for (const n of p.nodes) portOf.set(n, p);
  ix = { tilesOf, portOf, tile: new Map(b.tiles.map((t) => [t.id, t])) };
  cache.set(b, ix);
  return ix;
}

const hex = (t: Tile) => t.number && t.resource !== "desert"
  ? `<span class="wh${t.number === 6 || t.number === 8 ? " hot" : ""}">${t.number}${resTag(t.resource, 16)}</span>`
  : `<span class="wh">Desert</span>`;
const port = (p: Port) => `<span class="wh port">${p.resource ? `${p.ratio}:1${resTag(p.resource, 16)}` : `${p.ratio}:1`} port</span>`;

/** A corner (settlement or city spot): the hexes around it, and its port if it has one. HTML; "" if unknown. */
export function nodeWhere(b: Board, id: number | string): string {
  const ix = index(b), n = Number(id), ts = ix.tilesOf.get(n);
  if (!ts?.length) return "";
  const p = ix.portOf.get(n);
  return ts.map(hex).join("") + (p ? port(p) : "");
}

/** A road: the hexes on its two sides (one on the coast). HTML; "" if unknown. */
export function edgeWhere(b: Board, id: number | string): string {
  const ix = index(b), [x, y] = String(id).split("-").map(Number);
  const a = ix.tilesOf.get(x), c = ix.tilesOf.get(y);
  if (!a || !c) return "";
  return a.filter((t) => c.includes(t)).map(hex).join("");
}

/** A hex by its number and resource. HTML; "" if unknown. */
export function tileWhere(b: Board, id: number | string): string {
  const t = index(b).tile.get(Number(id));
  return t ? hex(t) : "";
}
