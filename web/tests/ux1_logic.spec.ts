// Spec UX1 gate: unit tests of the dev card pickers' logic (web/src/devpick.ts), no browser. The option lists are the
// engine's own for these bank states (catanatron's year_of_plenty_possibilities, with the indices of catan_rl's action
// space), written [index, ...cards].
import { expect, test } from "@playwright/test";
import type { Legal } from "../src/api";
import { DevPick, pickOptions } from "../src/devpick";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const yop = (rows: (number | string)[][]): Legal[] => rows.map(([index, ...res]) => ({
  index: index as number, type: "PLAY_YEAR_OF_PLENTY", group: "play_dev", label: `Year of plenty: ${res.join(" + ")}`,
  target: { kind: "yop", res: res as string[] },
}));
const MONO: Legal[] = ([[347, "wood"], [343, "brick"], [345, "sheep"], [346, "wheat"], [344, "ore"]] as [number, string][])
  .map(([index, r]) => ({ index, type: "PLAY_MONOPOLY", group: "play_dev", label: `Monopoly: ${r}`, target: { kind: "monopoly", res: r } }));
const OTHERS: Legal[] = [
  { index: 342, type: "PLAY_KNIGHT_CARD", group: "play_dev", label: "Knight", target: null },
  { index: 348, type: "PLAY_ROAD_BUILDING", group: "play_dev", label: "Road building", target: null },
  { index: 369, type: "ROLL", group: "roll", label: "Roll dice", target: null },
];
const FULL = yop([[349, "brick", "brick"], [350, "brick", "ore"], [351, "brick", "sheep"], [352, "brick", "wheat"],
  [354, "ore", "ore"], [356, "sheep", "ore"], [357, "sheep", "sheep"], [358, "sheep", "wheat"], [360, "wheat", "ore"],
  [361, "wheat", "wheat"], [363, "wood", "brick"], [364, "wood", "ore"], [365, "wood", "sheep"], [366, "wood", "wheat"],
  [367, "wood", "wood"]]);
const ORE1 = yop([[349, "brick", "brick"], [350, "brick", "ore"], [351, "brick", "sheep"], [352, "brick", "wheat"],
  [355, "ore"], [356, "sheep", "ore"], [357, "sheep", "sheep"], [358, "sheep", "wheat"], [360, "wheat", "ore"],
  [361, "wheat", "wheat"], [363, "wood", "brick"], [364, "wood", "ore"], [365, "wood", "sheep"], [366, "wood", "wheat"],
  [367, "wood", "wood"]]); // the bank has 1 ore
const ORE0 = yop([[353, "brick"], [349, "brick", "brick"], [351, "brick", "sheep"], [352, "brick", "wheat"], [359, "sheep"],
  [357, "sheep", "sheep"], [358, "sheep", "wheat"], [362, "wheat"], [361, "wheat", "wheat"], [368, "wood"],
  [363, "wood", "brick"], [365, "wood", "sheep"], [366, "wood", "wheat"], [367, "wood", "wood"]]); // no ore in the bank
const WOOD1_ORE1 = yop([[355, "ore"], [368, "wood"], [364, "wood", "ore"]]); // the bank holds 1 wood and 1 ore
const ONLY_ORE1 = yop([[355, "ore"]]); // the bank's last card

const picker = (yops: Legal[], kind: "yop" | "monopoly" = "yop") => new DevPick(kind, pickOptions([...OTHERS, ...yops, ...MONO], kind));
const enabled = (p: DevPick) => RES.filter((r) => p.canPick(r));
const take = (p: DevPick, ...cards: string[]) => { for (const r of cards) expect(p.pick(r), r).toBe(true); return p.choice()?.index ?? null; };

test("Year of plenty: two of the same resource take that pair", () => {
  const p = picker(FULL);
  expect(p.size).toBe(2);
  expect(take(p, "brick")).toBeNull(); // one card of two: nothing to take yet
  expect(take(p, "brick")).toBe(349);
  expect(take(picker(FULL), "wood", "wood")).toBe(367);
});

test("Year of plenty: two different resources map to their pair in either order (wood + ore = ore + wood)", () => {
  expect(take(picker(FULL), "wood", "ore")).toBe(364);
  expect(take(picker(FULL), "ore", "wood")).toBe(364);
  for (const a of FULL) { // every legal pair, both orders, reaches exactly its own index
    const [x, y] = a.target!.res as string[];
    expect(take(picker(FULL), x, y)).toBe(a.index);
    expect(take(picker(FULL), y, x)).toBe(a.index);
  }
});

test("Year of plenty: single-card options when the bank is short", () => {
  const last = picker(ONLY_ORE1); // the engine offers only (ore): one slot, and one ore is the take
  expect(last.size).toBe(1);
  expect(enabled(last)).toEqual(["ore"]);
  expect(take(last, "ore")).toBe(355);

  const ore1 = picker(ORE1); // 2-card takes exist: one ore alone is not a choice, and there is no second ore
  expect(ore1.size).toBe(2);
  expect(take(ore1, "ore")).toBeNull();
  expect(enabled(ore1)).toEqual(["wood", "brick", "sheep", "wheat"]);
  expect(take(ore1, "wood")).toBe(364);

  const two = picker(WOOD1_ORE1); // singles (wood) and (ore) plus the pair: only the pair is takeable
  expect(enabled(two)).toEqual(["wood", "ore"]);
  expect(take(two, "wood")).toBeNull();
  expect(enabled(two)).toEqual(["ore"]);
  expect(take(two, "ore")).toBe(364);

  const ore0 = picker(ORE0); // no ore: greyed from the start
  expect(enabled(ore0)).toEqual(["wood", "brick", "sheep", "wheat"]);
  expect(take(ore0, "wheat")).toBeNull();
  expect(take(ore0, "wheat")).toBe(361);
});

test("illegal combos are greyed out and refused; a filled slot empties", () => {
  const p = picker(ORE1);
  expect(take(p, "ore")).toBeNull();
  expect(p.canPick("ore")).toBe(false); // no second ore in the bank
  expect(p.pick("ore")).toBe(false);
  expect(p.sel).toEqual(["ore"]);

  const full = picker(FULL);
  take(full, "wood", "ore");
  expect(enabled(full)).toEqual([]); // both slots full
  expect(full.pick("sheep")).toBe(false);
  expect(full.slots).toEqual(["wood", "ore"]);
  expect(full.unpick(0)).toBe(true); // clicking the wood slot empties it; ore stays in its slot
  expect(full.slots).toEqual([null, "ore"]);
  expect(full.choice()).toBeNull();
  expect(enabled(full)).toEqual(RES);
  expect(take(full, "sheep")).toBe(356); // the next card fills the empty slot
  expect(full.slots).toEqual(["sheep", "ore"]);
  expect(full.unpick(1)).toBe(true);
  expect(full.unpick(1)).toBe(false); // already empty
  expect(full.unpick(2)).toBe(false);
  expect(full.unpick(-1)).toBe(false);
});

test("Monopoly: one slot, and the pick takes that resource", () => {
  const p = picker(FULL, "monopoly");
  expect(p.size).toBe(1);
  expect(enabled(p)).toEqual(RES);
  expect(take(p, "ore")).toBe(344);
  expect(enabled(p)).toEqual([]);
  expect(p.unpick(0)).toBe(true);
  expect(p.choice()).toBeNull();
  expect(take(p, "wood")).toBe(347);
});

test("options come from the targets only: labels are never read, other actions are ignored", () => {
  const blank = FULL.map((a) => ({ ...a, label: "?" }));
  expect(take(new DevPick("yop", pickOptions(blank, "yop")), "ore", "wheat")).toBe(360);
  expect(pickOptions([...OTHERS, ...MONO], "yop")).toEqual([]);
  expect(pickOptions([...OTHERS, ...FULL], "monopoly")).toEqual([]);
  expect(pickOptions([...OTHERS, ...FULL, ...MONO], "monopoly").map((o) => o.index).sort()).toEqual([343, 344, 345, 346, 347]);
});

test("nothing is chosen until every slot is filled, so closing the picker sends nothing", () => {
  for (const kind of ["yop", "monopoly"] as const) {
    const p = picker(FULL, kind);
    expect(p.choice()).toBeNull();
    if (kind === "yop") { p.pick("wheat"); expect(p.choice()).toBeNull(); }
  }
});
