const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const { tmpdir } = require("node:os");
const path = require("node:path");

async function main() {
  const { chromium } = require(process.env.AUDIT_PLAYWRIGHT);
  const workspace = fs.mkdtempSync(path.join(tmpdir(), "dataset-doctor-research-"));
  const database = path.join(workspace, "research.sqlite3");
  const url = "http://127.0.0.1:8770";
  const server = spawn(process.env.AUDIT_PYTHON, ["-m", "uvicorn", "app.main:app",
    "--host", "127.0.0.1", "--port", "8770"], {
    stdio: "inherit",
    env: { ...process.env, DATASET_DOCTOR_RESEARCH_WEB: "1", DATASET_DOCTOR_RESEARCH_DB: database },
  });
  let browser;
  try {
    for (let attempt = 0; attempt <= 60; attempt++) {
      if (await fetch(url + "/research/").then(response => response.ok).catch(() => false)) break;
      if (server.exitCode !== null || attempt === 60) throw Error("Research web server unavailable");
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    browser = await chromium.launch({ channel: "chrome" });
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await page.goto(url + "/research/");
    await page.getByLabel("Original CSV").setInputFiles(process.argv[2]);
    await page.getByLabel("Target column").fill("target");
    await page.getByRole("button", { name: "Create experiment" }).click();
    await page.waitForFunction(text => document.querySelector("#research-result").textContent.includes(text), "PARTITIONED", { timeout: 60000 });
    const id = await page.getByLabel("Experiment ID").inputValue();
    const capability = await page.getByLabel("Experiment token").inputValue();
    await page.getByRole("button", { name: "Explore development" }).click();
    await page.waitForFunction(text => document.querySelector("#research-result").textContent.includes(text), "EXPLORING", { timeout: 60000 });
    await page.getByRole("button", { name: "Freeze configuration" }).click();
    await page.waitForFunction(text => document.querySelector("#research-result").textContent.includes(text), "CONFIGURATION_FROZEN", { timeout: 60000 });
    await page.getByRole("button", { name: "Score final holdout" }).click();
    await page.waitForFunction(text => document.querySelector("#research-result").textContent.includes(text), "balanced_accuracy", { timeout: 60000 });
    const first = await page.getByRole("status").textContent();
    await page.reload();
    await page.getByLabel("Experiment ID").fill(id);
    await page.getByLabel("Experiment token").fill(capability);
    await page.getByRole("button", { name: "Score final holdout" }).click();
    await page.waitForFunction(text => document.querySelector("#research-result").textContent.includes(text), "balanced_accuracy", { timeout: 60000 });
    assert.equal(await page.getByRole("status").textContent(), first);
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download manifest" }).click();
    assert.equal((await download).suggestedFilename(), "research-experiment.json");
    console.log("Research browser creation, development, freeze, scoring, session recovery and export passed.");
  } finally {
    if (browser) await browser.close();
    server.kill();
    await new Promise(resolve => {
      if (server.exitCode !== null || server.signalCode !== null) resolve();
      else server.once("exit", resolve);
    });
    for (const filename of ["research.sqlite3", "research.sqlite3-journal"]) {
      fs.rmSync(path.join(workspace, filename), { force: true });
    }
    fs.rmdirSync(workspace);
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
