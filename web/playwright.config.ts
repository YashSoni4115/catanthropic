import { defineConfig } from "@playwright/test";

const PORT = 8799;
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
    command: `cd .. && rm -rf /tmp/catan_pw_store && .venv-rl/bin/python -m catan_rl.web.app --port ${PORT} --store /tmp/catan_pw_store`,
    url: `http://127.0.0.1:${PORT}/api/meta`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
