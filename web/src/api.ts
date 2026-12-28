export interface Tile { id: number; coord: number[]; x: number; y: number; resource: string; number: number | null }
export interface NodeP { id: number; x: number; y: number }
export interface EdgeP { id: string; a: number; b: number }
export interface Port { x: number; y: number; resource: string | null; ratio: number; nodes: number[] }
export interface Board { tiles: Tile[]; nodes: NodeP[]; edges: EdgeP[]; ports: Port[] }
export interface Target {
  kind: "node" | "edge" | "tile" | "resource" | "trade" | "yop" | "monopoly";
  id?: number | string; victim?: string | null; give?: string; n?: number; get?: string;
  res?: string | string[]; // UX1: the cards a Year of plenty (list) or Monopoly (one resource) takes
}
export interface Legal { index: number; type: string; group: string; label: string; target: Target | null }
export interface PlayerRow {
  color: string; kind: string; is_human: boolean; vp: number; cards: number; dev_cards: number;
  knights: number; road_length: number; longest_road: boolean; largest_army: boolean;
  roads_left: number; settlements_left: number; cities_left: number;
  devs_used?: Record<string, number>;
  hand?: Record<string, number>; dev_hand?: Record<string, number>; actual_vp?: number;
}
export interface LogLine { n: number; color: string; text: string }
export interface TradeOffer {
  offerer: string; to: string | null; give: Record<string, number>; get: Record<string, number>;
  responses: Record<string, "pending" | "accept" | "reject">; stage: "responding" | "confirming"; can_accept?: boolean;
  promise?: { type: string; by: string; promiser: string | null; promisee: string; text: string;
    kind?: string; or?: string } | null; // VA6: a deal (VA6b: a bot's threat names what it stands on, kind and or)
}
export interface TradeDone { offerer: string; partner: string; give: Record<string, number>; get: Record<string, number> }
export interface GameState {
  id: string; version: number; human: string; awaiting: "human" | "ai" | "over";
  current: string; prompt: string; turn: number; initial_phase: boolean; done: boolean; winner: string | null;
  trade: TradeOffer | null; can_offer: boolean;
  question?: { bot: string; line: number }; // a bot asked about your offer: your chat answer decides
  // VA6b: a bot's threat at its 7, before its robber moves (its side: it gives `give`, asks `get`); you answer it
  threat?: { offerer: string; kind: string; give: Record<string, number>; get: Record<string, number>;
    can_accept: boolean; text: string; or: string } | null;
  board: Board; robber: number; buildings: { node: number; color: string; kind: string }[];
  roads: { edge: string; color: string }[]; bank: Record<string, number>; dev_deck: number;
  players: PlayerRow[]; legal: Legal[]; last: { n?: number; color: string; type: string; dice?: number[]; target?: number | string;
    gains?: Record<string, Record<string, number>>; steal?: { thief: string; victim: string; card: string | null };
    trade?: TradeDone; monopoly?: { res: string; total: number } } | null;
  log: LogLine[]; vp_to_win: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, (j as { error?: string }).error || r.statusText);
  return j as T;
}

export const api = {
  meta: () => call<{ opponents: string[] }>("GET", "/api/meta"),
  newGame: (human_seat: number, opponents: string[], seed?: number) =>
    call<GameState>("POST", "/api/games", { human_seat, opponents, ...(seed !== undefined ? { seed } : {}) }),
  get: (id: string) => call<GameState>("GET", `/api/games/${id}`),
  act: (id: string, version: number, index: number) => call<GameState>("POST", `/api/games/${id}/action`, { version, index }),
  step: (id: string, version: number) => call<GameState>("POST", `/api/games/${id}/step`, { version, n: 1 }),
  trade: (id: string, version: number, body: Record<string, unknown>) =>
    call<GameState>("POST", `/api/games/${id}/trade`, { version, ...body }),
};

/** Whose turn it is. The server's `current` flips to whoever is answering while a trade or a 7-time threat is open,
 *  but the turn stays with the player who made the offer, so highlights follow the offerer. */
export const turnOwner = (s: GameState): string => s.trade?.offerer ?? s.threat?.offerer ?? s.current;
