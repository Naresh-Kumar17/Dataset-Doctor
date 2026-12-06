"""Local Chrome smoke test. Install Playwright, then run python -m tools.audit_browser."""
from pathlib import Path
import socket
import threading
import time

import uvicorn
from playwright.sync_api import expect, sync_playwright


def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config("app.main:app", log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started and worker.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server.started
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome")
                page = browser.new_page()
                base = f"http://127.0.0.1:{port}"
                page.goto(base)
                sample = Path(__file__).resolve().parents[1] / "data/samples/accident.csv"
                page.locator("#fileInput").set_input_files(sample)
                page.wait_for_url("**/profile")
                page.locator("#target_column").select_option("severe_accident")
                page.get_by_role("button", name="LOCK TARGET").click()
                expect(page.get_by_text("TARGET LOCKED", exact=False).first).to_be_visible()
                page.goto(base + "/module/quality_assessment")
                expect(page.get_by_text("DIAGNOSTIC RISK ASSESSMENT", exact=True)).to_be_visible()
                browser.close()
            print("Browser upload, target selection and diagnostic report passed.")
        finally:
            server.should_exit = True
            worker.join(timeout=15)


if __name__ == "__main__":
    main()
