import { defineConfig } from "@playwright/test";

// PW_PORT lets two checkouts run Playwright side by side (each gets its own server and store dir). Tests serve their
// own build (web/dist-test, built fresh by the server command) so a live play server's web/dist is never touched;
// the local reply model stays off (template replies keep the tests deterministic), and so do deals (the server's own
// default is on since the VA6 gate passed): the VA6 specs ask for deals per game, and PW_DEALS=on starts the server with
// deals on instead (chat_fuzz.spec.ts's deals-on pass, PM 2026-12-13). Games with deals keep VA6's rules (the server's
// own default is VA6b's since the VA6b gate passed): the VA6b specs ask for VA6b's rules per game, and PW_DEAL_RULES=va6b
// starts the server with them. TTS (Spec VA8) is off, as the app ships (va8.spec.ts gives its pages voices itself).
// PW_TTS=fake runs the server's fake engine instead (a tone as long as the real voice would take, no model) to test
// the audio path end to end.
const TTS = process.env.PW_TTS || "off";
const DEALS = process.env.PW_DEALS || "off";
const DEAL_RULES = process.env.PW_DEAL_RULES || "va6";
const PORT = Number(process.env.PW_PORT || 8799);
const STORE = `/tmp/catan_pw_store_${PORT}`;
const DIST = process.env.PW_DIST || "web/dist-test";
export default defineConfig({
  testDir: "./tests",
  timeout: 90_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    viewport: { width: 1400, height: 860 },
    launchOptions: { args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  webServer: {
    command: `npm run build:test >/dev/null && cd .. && rm -rf ${STORE} && CATAN_REPLY_MODEL=off CATAN_DEALS=${DEALS} CATAN_DEAL_RULES=${DEAL_RULES} CATAN_TTS=${TTS} CATAN_TTS_CACHE=${STORE}/tts_cache .venv-rl/bin/python -m catan_rl.web.app --port ${PORT} --store ${STORE} --dist ${DIST}`,
    url: `http://127.0.0.1:${PORT}/api/meta`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
