// Phone layout (mobile.css): the player strip, the board and the action bar always show; the log and the chat are
// sheets opened from two buttons. The buttons exist on every screen and are only displayed on a phone.
import "./mobile.css";

/** The same condition as the media query in mobile.css. */
export const PHONE = window.matchMedia("(max-width: 820px), (max-height: 500px) and (pointer: coarse)");

export function initMobile() {
  const nav = document.createElement("nav");
  nav.id = "mnav";
  const sheets = [["info", "Log"], ["chat", "Chat"]] as const;
  const buttons = sheets.map(([name, label]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.dataset.testid = `m-${name}`;
    b.setAttribute("aria-pressed", "false");
    nav.append(b);
    return b;
  });
  const open = (name: string | null) => {
    sheets.forEach(([n], i) => {
      document.body.classList.toggle(`m-${n}`, n === name);
      buttons[i].setAttribute("aria-pressed", String(n === name));
      if (n === name) buttons[i].classList.remove("unread");
    });
    window.dispatchEvent(new Event("resize")); // re-anchor the speech bubbles
  };
  buttons.forEach((b, i) => b.addEventListener("click", () => {
    const name = sheets[i][0];
    open(document.body.classList.contains(`m-${name}`) ? null : name);
  }));
  // a tap on the board closes an open sheet
  document.getElementById("stage")!.addEventListener("pointerdown", () => {
    if (document.body.classList.contains("m-info") || document.body.classList.contains("m-chat")) open(null);
  });
  document.getElementById("app")!.append(nav);
  // a dot on the Chat button when a line arrives while the chat is closed
  const log = document.querySelector(".voice-log");
  if (log) new MutationObserver((ms) => {
    if (!document.body.classList.contains("m-chat") && ms.some((m) => m.addedNodes.length)) buttons[1].classList.add("unread");
  }).observe(log, { childList: true });
}
