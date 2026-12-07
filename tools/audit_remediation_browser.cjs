const assert = require("node:assert/strict");
const { spawn, spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

async function main() {
  const { chromium } = require(process.env.AUDIT_PLAYWRIGHT);
  const url = "http://127.0.0.1:8769";
  const workspace = fs.mkdtempSync(path.join(require("node:os").tmpdir(), "dataset-doctor-browser-"));
  fs.mkdirSync(workspace, { recursive: true });
  const server = spawn(process.env.AUDIT_PYTHON, ["-m", "uvicorn", "app.main:app",
    "--host", "127.0.0.1", "--port", "8769"], { stdio: "inherit" });
  server.on("error", (error) => console.error(error));
  let browser;
  try {
    for (let attempt = 0; attempt < 60; attempt++) {
      if (await fetch(url).then(r => r.ok).catch(() => false)) break;
      if (server.exitCode !== null || attempt === 59) throw Error("Local server unavailable");
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    browser = await chromium.launch({ channel: "chrome" });
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await page.goto(url);
    const sample = path.resolve("data/samples/accident.csv");
    await page.locator("#fileInput").setInputFiles(sample);
    await page.waitForURL("**/profile");
    await page.locator("#target_column").selectOption("severe_accident");
    await page.getByRole("button", { name: "LOCK TARGET" }).click();
    await page.getByText("TARGET LOCKED", { exact: false }).first().waitFor();
    await page.goto(url + "/module/quality_assessment");
    await page.getByText("DIAGNOSTIC RISK ASSESSMENT", { exact: true }).waitFor();
    const cure = await page.request.post(url + "/decide/cure_all", { timeout: 60000 });
    assert.equal(cure.status(), 200);
    assert.equal((await cure.json()).status, "success");
    await page.goto(url + "/module/multi_model", { timeout: 60000 });
    await page.getByText("MULTI-MODEL EVALUATION MATRIX (LOCKED TEST SET)", { exact: true }).first().waitFor();
    await page.goto(url + "/module/pipeline");
    const experimentDownload = page.waitForEvent("download", { timeout: 60000 });
    await page.getByRole("button", { name: "EXPORT CORE EXPERIMENT" }).click();
    const experimentPath = path.join(workspace, "experiment.json");
    await (await experimentDownload).saveAs(experimentPath);
    const experiment = JSON.parse(fs.readFileSync(experimentPath, "utf8"));
    assert.equal(experiment.format, "dataset-doctor-experiment-v1");
    assert.equal(experiment.test_positions.length, experiment.expected.test_predictions.length);
    const exportResponse = await page.request.get(url + "/decide/export");
    assert.equal(exportResponse.status(), 200);
    fs.writeFileSync(path.join(workspace, "reproduce.py"), await exportResponse.text());
    fs.copyFileSync(sample, path.join(workspace, "raw_data.csv"));
    const run = spawnSync(process.env.AUDIT_PYTHON, ["-I", "reproduce.py"],
      { cwd: workspace, encoding: "utf8", timeout: 30000 });
    assert.equal(run.status, 0, run.stderr);
    assert.ok(fs.existsSync(path.join(workspace, "cleaned_data.csv")));
    console.log("Browser upload, target, diagnosis, remediation API, benchmark render, experiment download and export subprocess passed.");
  } finally {
    if (browser) await browser.close();
    server.kill();
    for (const name of ["reproduce.py", "raw_data.csv", "cleaned_data.csv", "experiment.json"]) {
      fs.rmSync(path.join(workspace, name), { force: true });
    }
    fs.rmdirSync(workspace);
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
