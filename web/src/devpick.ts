// Spec UX1: Year of plenty and Monopoly pickers, colonist.io style. Pure logic (no DOM): the options come only from
// the legal action list (each action's structured target, never its label), and a full selection maps to exactly one
// legal action's index.
import type { Legal } from "./api";

export type PickKind = "yop" | "monopoly";
/** One legal play of the card: its action index and the cards it takes, in RES order. */
export interface PickOption { index: number; res: string[] }

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const inOrder = (xs: readonly string[]) => [...xs].sort((a, b) => RES.indexOf(a) - RES.indexOf(b));
const same = (a: readonly string[], b: readonly string[]) => inOrder(a).join("+") === inOrder(b).join("+");

/** True if the multiset ``whole`` contains every card of ``part`` (as many times as ``part`` has it). */
function covers(whole: readonly string[], part: readonly string[]): boolean {
  const left = [...whole];
  return part.every((r) => {
    const i = left.indexOf(r);
    if (i < 0) return false;
    left.splice(i, 1);
    return true;
  });
}

/** Every legal play of the picker's card, read from the targets. */
export function pickOptions(legal: readonly Legal[], kind: PickKind): PickOption[] {
  const out: PickOption[] = [];
  for (const a of legal) {
    const t = a.target;
    if (a.group !== "play_dev" || !t || t.kind !== kind || t.res === undefined) continue;
    out.push({ index: a.index, res: inOrder(Array.isArray(t.res) ? t.res : [t.res]) });
  }
  return out;
}

/** A picker's selection. Slots: 1 for Monopoly; 2 for Year of plenty, or 1 when the engine offers only single-card
 *  options (the bank has one card left). A card fills the first empty slot, and a filled slot empties when clicked. */
export class DevPick {
  readonly size: number;
  readonly slots: (string | null)[];

  constructor(readonly kind: PickKind, readonly options: readonly PickOption[]) {
    this.size = kind === "monopoly" ? 1 : Math.max(1, ...options.map((o) => o.res.length));
    this.slots = Array<string | null>(this.size).fill(null);
  }

  /** The picked cards, in slot order. */
  get sel(): string[] { return this.slots.filter((r): r is string => r !== null); }

  /** Card ``r`` can still complete a legal choice from the current selection (else it is greyed out). */
  canPick(r: string): boolean {
    const sel = this.sel, want = [...sel, r];
    return sel.length < this.size && this.options.some((o) => o.res.length === this.size && covers(o.res, want));
  }

  pick(r: string): boolean {
    if (!this.canPick(r)) return false;
    this.slots[this.slots.indexOf(null)] = r;
    return true;
  }

  unpick(slot: number): boolean {
    if (!(slot >= 0 && slot < this.size) || this.slots[slot] === null) return false;
    this.slots[slot] = null;
    return true;
  }

  /** The legal action the selection takes once every slot is filled (null until then: Take stays off). */
  choice(): PickOption | null {
    const sel = this.sel;
    if (sel.length !== this.size) return null;
    return this.options.find((o) => same(o.res, sel)) ?? null;
  }
}
