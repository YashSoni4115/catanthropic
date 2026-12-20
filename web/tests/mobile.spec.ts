import { expect, test } from "@playwright/test";

// The phone layout (mobile.css): everything needed to play is on screen, and the log and chat open on demand.
for (const [name, viewport] of [["portrait", { width: 360, height: 640 }], ["landscape", { width: 844, height: 390 }]] as const) {
  test.describe(`phone ${name}`, () => {
    test.use({ viewport, isMobile: true, hasTouch: true });

    test("start by touch, controls on screen, chat opens and closes", async ({ page }) => {
      await page.goto("/?fast&noboot");
      await page.getByTestId("start").tap();
      await expect(page.getByTestId("btn-roll")).toBeVisible();
      await expect(page.getByTestId("btn-new")).toBeHidden(); // New game is tucked away in the Log sheet
      for (const id of ["turn-banner", "m-chat", "m-info"]) await expect(page.getByTestId(id)).toBeInViewport({ ratio: 1 });
      await expect(page.locator(".players li")).toHaveCount(4);
      for (const li of await page.locator(".players li").all()) await expect(li).toBeInViewport({ ratio: 1 });
      await expect(page.getByTestId("chat-input")).toBeHidden();
      await page.getByTestId("m-chat").tap();
      await expect(page.getByTestId("chat-input")).toBeInViewport({ ratio: 1 });
      // a bot's offer must not cover the chat you are typing in
      await page.evaluate(() => { document.getElementById("trade-root")!.innerHTML =
        `<div class="trade-box incoming"><h3>Blue (L2) offers you a trade</h3><div class="deal"><span>You get <b>1</b> + <b>1</b></span><span>You give <b>1</b></span></div>
         <div class="countdown"><i></i></div><div class="trade-actions"><button>Decline</button><button>Accept</button></div></div>`; });
      const offer = (await page.locator(".trade-box").boundingBox())!, input = (await page.getByTestId("chat-input").boundingBox())!;
      expect(offer.x >= input.x + input.width || offer.x + offer.width <= input.x || offer.y >= input.y + input.height).toBe(true);
      await expect(page.locator(".trade-box")).toBeInViewport({ ratio: 1 });
      await page.screenshot({ path: `/tmp/catan_pw_mobile_offer_${viewport.width}.png` });
      await page.evaluate(() => { document.getElementById("trade-root")!.innerHTML = ""; });
      await page.getByTestId("m-info").tap();
      await expect(page.getByTestId("chat-input")).toBeHidden();
      await expect(page.getByTestId("log")).toBeVisible();
      await expect(page.getByTestId("btn-new")).toBeVisible();
    });
  });
}
