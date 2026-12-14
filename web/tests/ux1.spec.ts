// Spec UX1: the Year of plenty and Monopoly pickers, end to end. Test seeds 301910-301929 (UX1 test-only,
// docs/baselines.md): a game created with one of them starts with the human holding a knight, a year of plenty, a
// monopoly and a road building card. Each game is played by the API to the human's first turn, then opened in the page.
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const OPP = ["weighted_random", "weighted_random", "weighted_random"];
const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const SHOTS = "/tmp/catan_pw_ux1";

const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !/status of 40[49]/.test(m.text())) errs.push(m.text()); });
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** A UX1 game at the human's first turn, after the roll (setup: the first legal spot each time; on a 7 the robber
 * moves without stealing). Playing the card before the roll would leave the roll as the only move, which auto-plays. */
async function rolledTurn(request: APIRequestContext, seed: number) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: 0, opponents: OPP } })).json();
  while (!(s.awaiting === "human" && s.legal.some((a: any) => a.group === "end"))) {
    const a = s.legal.find((x: any) => x.group === "roll") ?? s.legal.find((x: any) => x.group === "robber" && x.target.victim === null)
      ?? s.legal.find((x: any) => x.group !== "play_dev");
    const r = s.awaiting === "ai" ? await request.post(`/api/games/${s.id}/step`, { data: { version: s.version, n: 50 } })
      : await request.post(`/api/games/${s.id}/action`, { data: { version: s.version, index: a.index } });
    expect(r.status()).toBe(200);
    s = await r.json();
  }
  expect(s.legal.some((a: any) => a.group === "play_dev")).toBe(true);
  return s;
}

/** Opens the game and returns the indices of every action POST the page makes from then on. */
async function open(page: Page, id: string): Promise<number[]> {
  await page.goto(`/?still&fast&opp=weighted_random#g=${id}`);
  await expect(page.getByTestId("btn-dev")).toBeEnabled();
  const posts: number[] = [];
  page.on("request", (r) => { if (r.method() === "POST" && r.url().endsWith("/action")) posts.push(r.postDataJSON().index); });
  return posts;
}

const handOf = (page: Page) => page.evaluate(() =>
  ({ ...(window as any).__catan.app.state.players.find((p: any) => p.is_human).hand }) as Record<string, number>);
const version = (page: Page) => page.evaluate(() => (window as any).__catan.app.state.version as number);
const yopIndex = (s: any, cards: string) => s.legal.find((a: any) => a.target?.kind === "yop" && a.target.res.join("+") === cards).index;

test("Play dev lists one entry per card; Year of plenty: pick ore then wood, Take, the hand gains exactly them", async ({ page, request }) => {
  const s = await rolledTurn(request, 301910);
  expect(s.legal.filter((a: any) => a.target?.kind === "yop").length).toBe(15);
  const posts = await open(page, s.id);
  await page.getByTestId("btn-dev").click();
  await expect(page.locator("#popover .pop-item")).toHaveText(["Knight", "Road building", "Year of plenty", "Monopoly"]);
  await page.getByTestId("dev-yop").click();
  await expect(page.getByTestId("yop-picker")).toBeVisible();
  await expect(page.getByTestId("yop-take")).toBeDisabled();
  for (const r of RES) await expect(page.getByTestId(`yop-card-${r}`)).toBeEnabled();
  await page.getByTestId("yop-card-ore").click();
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "ore");
  await expect(page.getByTestId("yop-slot-1")).toHaveAttribute("data-r", "");
  await expect(page.getByTestId("yop-take")).toBeDisabled();
  await page.getByTestId("yop-card-wood").click();
  await expect(page.getByTestId("yop-slot-1")).toHaveAttribute("data-r", "wood");
  for (const r of RES) await expect(page.getByTestId(`yop-card-${r}`)).toBeDisabled(); // both slots are full
  await expect(page.getByTestId("yop-take")).toBeEnabled();
  await page.getByTestId("yop-slot-0").click(); // a filled slot empties; wood stays in its slot
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "");
  await expect(page.getByTestId("yop-slot-1")).toHaveAttribute("data-r", "wood");
  await expect(page.getByTestId("yop-take")).toBeDisabled();
  await page.getByTestId("yop-card-ore").click(); // fills the empty slot
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "ore");
  await expect(page.getByTestId("yop-take")).toBeEnabled();
  await page.screenshot({ path: `${SHOTS}_yop.png` });
  const before = await handOf(page), v0 = await version(page);
  await page.getByTestId("yop-take").click();
  await expect.poll(() => version(page)).toBe(v0 + 1);
  expect(posts).toEqual([yopIndex(s, "wood+ore")]);
  const after = await handOf(page);
  expect(after).toEqual({ ...before, wood: before.wood + 1, ore: before.ore + 1 });
  for (const r of ["wood", "ore"]) await expect(page.getByTestId(`hand-${r}`).locator("b")).toHaveText(String(after[r]));
  await expect(page.getByTestId("log")).toContainText("You played year of plenty: wood + ore");
  await expect(page.getByTestId("popover")).toBeHidden();
});

test("Year of plenty by keyboard, the same resource twice; Escape, Cancel and a click outside send nothing", async ({ page, request }) => {
  const s = await rolledTurn(request, 301911);
  const posts = await open(page, s.id);
  const v0 = await version(page);
  const pickerOpen = async (item: string) => { await page.getByTestId("btn-dev").click(); await page.getByTestId(item).click(); };
  await pickerOpen("dev-yop");
  await page.getByTestId("yop-card-brick").click();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("popover")).toBeHidden();
  await pickerOpen("dev-yop");
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", ""); // a fresh pick every time
  await page.getByTestId("yop-card-wheat").click();
  await page.getByTestId("yop-cancel").click();
  await expect(page.getByTestId("popover")).toBeHidden();
  await pickerOpen("dev-yop");
  await page.getByTestId("yop-card-sheep").click();
  await page.mouse.click(400, 300); // the board
  await expect(page.getByTestId("popover")).toBeHidden();
  await pickerOpen("dev-mono");
  await page.getByTestId("mono-card-ore").click();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("popover")).toBeHidden();
  await page.waitForTimeout(300);
  expect(posts).toEqual([]);
  expect(await version(page)).toBe(v0);

  // keyboard only: Enter opens the menu, Tab to Year of plenty, Enter; Tab to brick, Enter picks it
  await page.getByTestId("btn-dev").focus();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("dev-knight")).toBeFocused();
  await page.keyboard.press("Tab");
  await page.keyboard.press("Tab");
  await expect(page.getByTestId("dev-yop")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("yop-card-wood")).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByTestId("yop-card-brick")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "brick");
  await expect(page.getByTestId("yop-card-brick")).toBeFocused();
  for (let i = 0; i < 4; i++) await page.keyboard.press("Tab"); // sheep, wheat, ore, then the filled slot
  await expect(page.getByTestId("yop-slot-0")).toBeFocused();
  await page.keyboard.press("Enter"); // the slot empties and focus goes back to the cards
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "");
  await expect(page.getByTestId("yop-card-wood")).toBeFocused();
  await page.keyboard.press("Escape"); // closes without sending, and focus lands back on Play dev
  await expect(page.getByTestId("popover")).toBeHidden();
  await expect(page.getByTestId("btn-dev")).toBeFocused();
  await page.keyboard.press("Enter");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("yop-card-wood")).toBeFocused();
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("yop-slot-0")).toHaveAttribute("data-r", "brick");
  await expect(page.getByTestId("yop-slot-1")).toHaveAttribute("data-r", "brick");
  await expect(page.getByTestId("yop-take")).toBeFocused();
  expect(posts).toEqual([]);
  const before = await handOf(page);
  await page.keyboard.press("Enter");
  await expect.poll(() => version(page)).toBe(v0 + 1);
  expect(posts).toEqual([yopIndex(s, "brick+brick")]);
  expect(await handOf(page)).toEqual({ ...before, brick: before.brick + 2 });
  await expect(page.getByTestId("log")).toContainText("You played year of plenty: brick + brick");
});

test("Monopoly: pick a resource, Take all; the log shows the take and the hand gains exactly it", async ({ page, request }) => {
  const s = await rolledTurn(request, 301912);
  expect(s.legal.filter((a: any) => a.target?.kind === "monopoly").length).toBe(5);
  // so far the bots only received cards (setup payouts, this roll; no robbery), and the log shows each ("  Red got 1 brick, 2 ore")
  const held: Record<string, number> = {};
  for (const l of s.log) {
    const stole = /^You moved the robber .* and stole from \w+ \((\w+)\)$/.exec(l.text); // only if no tile was free of bots
    if (stole) held[stole[1]] -= 1;
    const m = /^\s+(\w+) got (.+)$/.exec(l.text);
    if (!m || m[1] === "You") continue;
    for (const part of m[2].split(", ")) { const [n, r] = part.split(" "); held[r] = (held[r] ?? 0) + Number(n); }
  }
  const res = RES.filter((r) => held[r]).sort((a, b) => held[b] - held[a])[0];
  expect(held[res]).toBeGreaterThan(0);
  const posts = await open(page, s.id);
  await page.getByTestId("btn-dev").click();
  await expect(page.locator("#popover .pop-item")).toHaveText(["Knight", "Road building", "Year of plenty", "Monopoly"]);
  await page.getByTestId("dev-mono").click();
  await expect(page.getByTestId("mono-picker")).toBeVisible();
  await expect(page.getByTestId("mono-take")).toBeDisabled();
  await expect(page.getByTestId("mono-take")).toHaveText("Take all");
  await page.getByTestId(`mono-card-${res}`).click();
  await expect(page.getByTestId("mono-slot-0")).toHaveAttribute("data-r", res);
  await expect(page.getByTestId("mono-take")).toHaveText(`Take all ${res}`);
  await expect(page.getByTestId("mono-take")).toBeEnabled();
  await page.screenshot({ path: `${SHOTS}_mono.png` });
  const before = await handOf(page), v0 = await version(page);
  await page.getByTestId("mono-take").click();
  await expect.poll(() => version(page)).toBe(v0 + 1);
  expect(posts).toEqual([s.legal.find((a: any) => a.target?.kind === "monopoly" && a.target.res === res).index]);
  await expect(page.getByTestId("log")).toContainText(`You played monopoly on ${res} and took ${held[res]}`);
  expect(await handOf(page)).toEqual({ ...before, [res]: before[res] + held[res] });
});
