// UI behaviour tests (Spec U0). Fixed test seeds 300600-300699 via the test-only ?seed= param.
import { expect, test, type Page, type APIRequestContext } from "@playwright/test";

const shot = (page: Page, name: string) => page.screenshot({ path: `/tmp/catan_pw_${name}.png` });
const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  // 409/404 responses are expected in some flows and logged by the browser as resource errors
  page.on("console", (m) => { if (m.type() === "error" && !/status of 40[49]/.test(m.text())) errs.push(m.text()); });
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

async function startGame(page: Page, seed: number, seat = 0, fast = true, opp = "weighted_random") {
  const url = `/?still${fast ? "&fast" : ""}&seed=${seed}${opp === "L2" ? "" : `&opp=${opp}`}`;
  await page.goto(url);
  await page.evaluate(() => localStorage.clear());
  await page.goto(url);
  await expect(page.getByTestId("setup-modal")).toBeVisible();
  await expect(page.getByTestId("opponents")).toContainText("3 × Catanthropic bots");
  await page.getByTestId("seat").selectOption(String(seat));
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
}

const markers = (page: Page) => page.evaluate(() => (window as any).__catan.markers() as string[]);
const project = (page: Page, key: string) => page.evaluate((k) => (window as any).__catan.project(k), key);
const appState = (page: Page) => page.evaluate(() => {
  const a = (window as any).__catan.app;
  return { version: a.state?.version, awaiting: a.state?.awaiting, id: a.state?.id, busy: a.busy, hovered: a.scene.hovered, done: a.state?.done };
});

async function waitHuman(page: Page) {
  await expect.poll(async () => (await appState(page)).awaiting, { timeout: 30_000 }).toMatch(/human|over/);
  if ((await appState(page)).awaiting === "over") return;
  await expect.poll(async () => (await markers(page)).length
    + (await page.locator("#actionbar button[data-act]:not([disabled]):not([data-act=new])").count())
    + (await page.locator("#trade-root button:not([disabled])").count())).toBeGreaterThan(0);
}

test("hover glow + tooltip, Esc and outside click clear it, single click places", async ({ page }) => {
  await startGame(page, 300620, 0);
  await waitHuman(page);
  const ms = await markers(page);
  expect(ms.length).toBeGreaterThan(10);
  expect(ms.every((k) => k.startsWith("node:"))).toBeTruthy();
  const p = await project(page, ms[0]);
  await page.mouse.move(p.x, p.y);
  await expect(page.getByTestId("tooltip")).toBeVisible();
  expect((await appState(page)).hovered).toBe(ms[0]);
  await shot(page, "hover");
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("tooltip")).toBeHidden();
  expect((await appState(page)).hovered).toBeNull();
  await page.mouse.move(p.x + 1, p.y + 1);
  await expect(page.getByTestId("tooltip")).toBeVisible();
  await page.getByTestId("panel").click({ position: { x: 20, y: 20 } });
  await expect(page.getByTestId("tooltip")).toBeHidden();
});

test("double click on a board spot submits exactly once", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", (r) => { if (r.method() === "POST" && r.url().includes("/action")) posts.push(r.url()); });
  await startGame(page, 300621, 0);
  await waitHuman(page);
  const v0 = (await appState(page)).version;
  const key = (await markers(page))[3];
  const p = await project(page, key);
  await page.mouse.dblclick(p.x, p.y);
  await expect.poll(async () => (await appState(page)).version).toBeGreaterThan(v0);
  await page.waitForTimeout(300);
  expect(posts.length).toBe(1);
  // after the action: no stuck hover/tooltip, markers now edges for the road
  const st = await appState(page);
  expect(st.hovered).toBeNull();
  await expect(page.getByTestId("tooltip")).toBeHidden();
  expect((await markers(page)).every((k) => k.startsWith("edge:"))).toBeTruthy();
  // double click on the action bar's road chooser: still one request per action
  const before = posts.length;
  const e = (await markers(page))[0];
  const q = await project(page, e);
  await page.mouse.dblclick(q.x, q.y);
  await expect.poll(() => posts.length).toBe(before + 1);
  await page.waitForTimeout(300);
  expect(posts.length).toBe(before + 1);
});

test("menus close on outside click, Esc and toggle; no stuck open state", async ({ page }) => {
  await startGame(page, 300622, 0);
  await waitHuman(page);
  const build = page.getByTestId("btn-build");
  await expect(build).toBeEnabled();
  await build.click();
  await expect(page.getByTestId("popover")).toBeVisible();
  await expect(build).toHaveClass(/open/);
  await shot(page, "build_menu");
  await page.mouse.click(400, 300); // board click outside the menu
  await expect(page.getByTestId("popover")).toBeHidden();
  await expect(page.locator("#actionbar button.open")).toHaveCount(0);
  await build.click();
  await expect(page.getByTestId("popover")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("popover")).toBeHidden();
  await build.click();
  await build.click(); // toggle
  await expect(page.getByTestId("popover")).toBeHidden();
  await build.click();
  await page.getByTestId("build-settlement").click();
  await expect(page.getByTestId("popover")).toBeHidden();
  await expect(page.locator(".pill")).toHaveText("settlement");
  await page.keyboard.press("Escape"); // clears the build filter
  await expect(page.locator(".pill")).toHaveCount(0);
  // the new-game dialog closes on outside click and Esc
  await page.getByTestId("btn-new").click();
  await expect(page.getByTestId("setup-modal")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await page.getByTestId("btn-new").click();
  await page.mouse.click(10, 10);
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
});

test("controls are disabled during AI turns and re-enabled after", async ({ page }) => {
  await startGame(page, 300623, 3, false); // human is 4th: three AIs place first (normal speed)
  await expect(page.locator("body")).toHaveClass(/ai-turn/);
  await shot(page, "ai_turn");
  const enabled = page.locator("#actionbar button[data-act]:not([data-act=new]):not([disabled])");
  await expect(enabled).toHaveCount(0);
  expect(await markers(page)).toEqual([]);
  await waitHuman(page);
  await expect(page.locator("body")).not.toHaveClass(/ai-turn/);
  expect((await markers(page)).length).toBeGreaterThan(0);
  await expect(page.getByTestId("btn-build")).toBeEnabled();
  await expect(page.getByTestId("tooltip")).toBeHidden();
  await expect(page.getByTestId("popover")).toBeHidden();
});

test("refresh resumes; resize refits", async ({ page }) => {
  await startGame(page, 300624, 0);
  await waitHuman(page);
  // place settlement + road -> AI turns follow
  for (let i = 0; i < 2; i++) {
    const k = (await markers(page))[0];
    const p = await project(page, k);
    await page.mouse.click(p.x, p.y);
    await page.waitForTimeout(150);
  }
  await waitHuman(page);
  const s1 = await appState(page);
  await page.reload();
  await expect.poll(async () => (await appState(page)).id).toBe(s1.id);
  expect((await appState(page)).version).toBe(s1.version);
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await page.setViewportSize({ width: 900, height: 640 });
  // ResizeObserver fires on the next frame; software GL in CI can take a few hundred ms per frame
  await expect.poll(async () => {
    const b = await page.locator("canvas").boundingBox(), s = await page.locator("#stage").boundingBox();
    return Math.abs(b!.width - s!.width) + Math.abs(b!.height - s!.height);
  }, { timeout: 15_000 }).toBeLessThan(2);
  await page.waitForTimeout(300);
  const box = await page.locator("canvas").boundingBox();
  const stage = await page.locator("#stage").boundingBox();
  expect(Math.abs(box!.width - stage!.width)).toBeLessThan(2);
  expect(Math.abs(box!.height - stage!.height)).toBeLessThan(2);
  for (const k of (await markers(page)).slice(0, 10)) {
    const p = await project(page, k);
    expect(p.x).toBeGreaterThan(stage!.x); expect(p.x).toBeLessThan(stage!.x + stage!.width);
    expect(p.y).toBeGreaterThan(stage!.y); expect(p.y).toBeLessThan(stage!.y + stage!.height);
  }
  await shot(page, "resized");
});

const PRIORITY = ["city", "settlement", "road", "buy_dev", "play_dev", "robber", "discard", "trade", "roll", "end"];
async function playToEnd(request: APIRequestContext, seed: number) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: 1, opponents: ["weighted_random", "weighted_random", "weighted_random"] } })).json();
  let i = 0;
  while (!s.done) {
    if (s.awaiting === "ai") s = await (await request.post(`/api/games/${s.id}/step`, { data: { version: s.version, n: 50 } })).json();
    else if (!s.legal.length) {
      const kind = s.trade.stage === "responding" ? "reject" : "cancel";
      s = await (await request.post(`/api/games/${s.id}/trade`, { data: { version: s.version, kind } })).json();
    } else {
      const g = PRIORITY.find((p) => s.legal.some((a: any) => a.group === p))!;
      const opts = s.legal.filter((a: any) => a.group === g);
      s = await (await request.post(`/api/games/${s.id}/action`, { data: { version: s.version, index: opts[i++ % opts.length].index } })).json();
    }
  }
  return s;
}

test("game over screen with New game", async ({ page, request }) => {
  const s = await playToEnd(request, 300625);
  await page.goto(`/?still&fast&opp=weighted_random#g=${s.id}`);
  await expect(page.getByTestId("gameover")).toBeVisible();
  await shot(page, "game_over");
  await expect(page.locator("#actionbar button[data-act]:not([data-act=new]):not([disabled])")).toHaveCount(0);
  await page.getByTestId("new-game").click();
  await expect(page.getByTestId("setup-modal")).toBeVisible();
  await page.keyboard.press("Escape"); // not dismissable: the old game is over
  await expect(page.getByTestId("setup-modal")).toBeVisible();
  await page.getByTestId("start").click();
  // the old game reports awaiting=over until the new one arrives: wait for the id to change first
  await expect.poll(async () => (await appState(page)).id, { timeout: 15_000 }).not.toBe(s.id);
  await expect(page.getByTestId("gameover")).toHaveCount(0);
  await waitHuman(page);
  expect((await appState(page)).done).toBeFalsy();
});

// Single-option moves are auto-played by the server, so "roll" only reaches the human when a dev card is
// also playable before the roll. Prefer rolling then (play_dev is still exercised after the roll).
const UI_PRIORITY = ["city", "settlement", "discard", "robber", "roll", "play_dev", "buy_dev", "road", "trade", "end"];

test("a scripted human plays through the real UI (board clicks, menus, discard, robber)", async ({ page }) => {
  test.setTimeout(360_000); // ~3.5 min on software GL; headroom for a busy machine
  await startGame(page, 300627, 0);
  const used = new Set<string>();
  let roads = 0, offeredRoll = false;
  for (let step = 0; step < 400; step++) {
    await waitHuman(page);
    const s = await page.evaluate(() => (window as any).__catan.app.state);
    if (s.done) break;
    if (s.trade && !s.legal.length) { // a bot's offer to us, or our own offer waiting to be confirmed
      const v0 = s.version;
      if (s.trade.stage === "responding") {
        used.add("trade-answer");
        await page.getByTestId(s.trade.can_accept && step % 2 ? "offer-accept" : "offer-decline").click();
      } else await page.getByTestId("offer-cancel").click();
      await expect.poll(async () => (await appState(page)).version, { timeout: 20_000 }).toBeGreaterThan(v0);
      continue;
    }
    if (s.legal.some((a: any) => a.group === "roll")) offeredRoll = true;
    let g = UI_PRIORITY.find((p) => s.legal.some((a: any) => a.group === p))!;
    if (g === "road" && s.prompt === "PLAY_TURN" && roads++ % 3 === 2 && s.legal.some((a: any) => a.group === "end")) g = "end";
    const a = s.legal.find((x: any) => x.group === g);
    const v0 = s.version;
    used.add(g);
    if (a.target && ["node", "edge", "tile"].includes(a.target.kind)) {
      const p = await project(page, `${a.target.kind}:${a.target.id}`);
      await page.mouse.move(p.x, p.y);
      await page.mouse.click(p.x, p.y);
      if (g === "robber" && s.legal.filter((x: any) => x.group === "robber" && x.target.id === a.target.id).length > 1) {
        await expect(page.getByTestId("popover")).toBeVisible();
        used.add("victim-popover");
        await page.locator("#popover .pop-item").first().click();
      }
    } else if (g === "discard") {
      await page.getByTestId(`btn-discard-${a.target.id}`).click();
    } else if (g === "trade") { // bank/port trade in the trade window: offer your cards at the best rate, ask for one
      const n = Math.min(...s.legal.filter((x: any) => x.group === "trade" && x.target.give === a.target.give).map((x: any) => x.target.n));
      for (let i = 0; i < n; i++) await page.getByTestId(`hand-${a.target.give}`).click();
      await page.getByTestId(`want-${a.target.get}`).click();
      await page.getByTestId("trade-bank").click();
    } else if (g === "play_dev") {
      await page.getByTestId("btn-dev").click();
      const kind = a.target?.kind; // UX1: Year of plenty and Monopoly open a picker: pick the cards, then Take
      if (kind === "yop" || kind === "monopoly") {
        const pre = kind === "yop" ? "yop" : "mono";
        const opt = kind === "monopoly" ? a : s.legal.filter((x: any) => x.target?.kind === "yop")
          .sort((x: any, y: any) => y.target.res.length - x.target.res.length)[0]; // a single card only if the bank has one left
        used.add(`picker-${pre}`);
        await page.getByTestId(`dev-${pre}`).click();
        for (const r of [opt.target.res].flat()) await page.getByTestId(`${pre}-card-${r}`).click();
        await page.getByTestId(`${pre}-take`).click();
      } else await page.getByTestId(a.type === "PLAY_KNIGHT_CARD" ? "dev-knight" : "dev-road").click();
    } else {
      await page.getByTestId({ roll: "btn-roll", end: "btn-end", buy_dev: "btn-buy" }[g as "roll"]).click();
    }
    await expect.poll(async () => (await appState(page)).version, { timeout: 20_000 }).toBeGreaterThan(v0);
    if (step === 60) await shot(page, "midgame");
  }
  for (const g of ["settlement", "road", "end"]) expect(used.has(g), g).toBeTruthy();
  if (offeredRoll) expect(used.has("roll"), "roll").toBeTruthy();
  console.log("UI groups exercised:", [...used].sort().join(","));
});

test("hologram board screenshot (L2 opponents, mid-game)", async ({ page }) => {
  await startGame(page, 300626, 0, true, "L2");
  await waitHuman(page);
  for (let i = 0; i < 4; i++) { // both setup rounds
    await waitHuman(page);
    const k = (await markers(page))[i * 3 % (await markers(page)).length];
    const p = await project(page, k);
    await page.mouse.click(p.x, p.y);
    await page.waitForTimeout(200);
  }
  await waitHuman(page);
  await page.waitForTimeout(500);
  await shot(page, "board");
});
