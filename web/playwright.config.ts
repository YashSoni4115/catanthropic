import { defineConfig } from "@playwright/test";

// PW_PORT lets two checkouts run Playwright side by side (each gets its own server and store dir)
const PORT = Number(process.env.PW_PORT || 8799);
const STORE = `/tmp/catan_pw_store_${PORT}`;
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
    command: `cd .. && rm -rf ${STORE} && .venv-rl/bin/python -m catan_rl.web.app --port ${PORT} --store ${STORE}`,
    url: `http://127.0.0.1:${PORT}/api/meta`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
