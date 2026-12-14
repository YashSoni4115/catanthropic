// Spec VA6: deals (a trade plus a promise) in the trade window and in the offer popups. A promise is written from your
// side: by "me" (you promise: you won't rob or block them) or by "you" (they promise not to rob or block you). Shown
// only in games with deals (the payload's `deals`). Text is escaped by the caller (trade.ts builds HTML strings).
import "./deal.css";

export interface DealPromise { type: "no_rob" | "no_block"; by: "me" | "you" }
/** The open offer's promise as the server words it (public: who promises whom what). */
export interface OfferPromise { type: string; by: string; promiser: string | null; promisee: string; text: string }

const CYCLE: (DealPromise | null)[] = [null, { type: "no_rob", by: "me" }, { type: "no_block", by: "me" },
  { type: "no_rob", by: "you" }, { type: "no_block", by: "you" }];

/** The next promise in the builder's cycle (none, you won't rob, you won't block, they won't rob, they won't block). */
export function nextPromise(p: DealPromise | null): DealPromise | null {
  const i = CYCLE.findIndex((x) => (x === null && p === null) || (x !== null && p !== null && x.type === p.type && x.by === p.by));
  return CYCLE[(i + 1) % CYCLE.length];
}

export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** "You won't rob Red for 2 turns" / "Red won't block you for 2 turns" (to null: whoever takes the deal). */
export function promiseText(p: DealPromise, to: string | null, pname: (c: string) => string): string {
  const verb = p.type === "no_rob" ? "rob" : "block";
  if (p.by === "me") return `You won't ${verb} ${to ? pname(to) : "them"} for 2 turns`;
  return `${to ? pname(to) : "They"} won't ${verb} you for 2 turns`;
}
