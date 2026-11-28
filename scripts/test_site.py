"""End-to-end browser test of the static MiniFold site (headless Chrome via Playwright):
demo login, an example result page, and a real in-browser prediction of ubiquitin (76 aa, small650 model).

  .venv/bin/python scripts/test_site.py [URL]      default http://127.0.0.1:8020/ (python -m http.server in site/)
"""
import asyncio
import json
import os
import sys
import time

from playwright.async_api import async_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
U = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8020/"
SHOTS = os.path.join(ROOT, "docs", "screenshots")
UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


async def main():
    async with async_playwright() as p:
        # persistent profile = real browser storage quota (incognito-style contexts get a tiny one)
        ctx = await p.chromium.launch_persistent_context(os.path.join(ROOT, "logs", "chrome-profile"), channel="chrome",
                                                         headless=True, viewport={"width": 1400, "height": 900},
                                                         args=["--enable-unsafe-webgpu"])
        b = ctx
        pg = await ctx.new_page()
        logs = []
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
        await pg.goto(U + "#/signin", wait_until="networkidle")
        await pg.wait_for_selector(".demo-btn", timeout=20000)
        print("demo buttons:", await pg.locator(".demo-btn").count())
        await pg.locator(".demo-btn").first.click()
        await pg.wait_for_function("location.hash === '#/'", timeout=20000)
        await pg.wait_for_timeout(1500)
        await pg.screenshot(path=os.path.join(SHOTS, "static-home.png"))
        await pg.goto(U + "#/jobs", wait_until="networkidle")
        await pg.wait_for_timeout(1500)
        print("jobs listed:", await pg.locator("#jobsTable tbody tr.row").count())
        await pg.locator("#jobsTable tbody tr.row").first.click()
        await pg.wait_for_timeout(9000)
        await pg.screenshot(path=os.path.join(SHOTS, "static-example-result.png"))
        print("example result:", await pg.evaluate("location.hash"), "| title:", await pg.locator("#jobName").inner_text())
        t0 = time.time()
        jid = await pg.evaluate("""async (seq) => {
            const j = await (await fetch('/api/jobs', {method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({name: 'ubiquitin_browser_test', sequence: seq, n_models: 5, recycles: 3})})).json();
            return j.id; }""", UBQ)
        last = ""
        while True:
            j = await pg.evaluate("async (id) => (await (await fetch('/api/jobs/' + id)).json())", jid)
            if j["status"] in ("succeeded", "failed"):
                break
            if j.get("stage") != last:
                last = j.get("stage")
                print(f"  {time.time() - t0:6.1f}s  {last[:120]}", flush=True)
            await asyncio.sleep(2)
        print("status", j["status"], j.get("error"), f"in {time.time() - t0:.0f}s (runtime_s {j.get('runtime_s')})")
        if j["status"] == "succeeded":
            out = {k: j.get(k) for k in ("mean_plddt", "ptm", "comparison", "reference_label", "runtime_s")}
            out["models"] = [(m["mean_plddt"], m["ptm"], m.get("tm_vs_ref")) for m in j["models"]]
            print(json.dumps(out))
            json.dump(j, open(os.path.join(ROOT, "logs", "browser_ubq.json"), "w"))
            await pg.goto(U + f"#/job/{jid}", wait_until="networkidle")
            await pg.wait_for_timeout(9000)
            await pg.screenshot(path=os.path.join(SHOTS, "static-browser-prediction.png"))
        print("console:", logs[:8])
        await b.close()


asyncio.run(main())
