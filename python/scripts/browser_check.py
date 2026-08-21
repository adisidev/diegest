#!/usr/bin/env python3
"""Drive the diegest web UI in a real browser and assert it is not visibly broken.

The pytest suite covers the API; this covers the things only a layout engine can
tell you — whether a control has been pushed outside the panel, whether the
keypoint overlay actually sits on the coin, whether the console is clean. It
exists because a round of "the UI has many glitches" turned out to be four
layout and state bugs that every API test passed straight through.

Playwright is deliberately *not* a project dependency (it would put a browser
download in everyone's way for a check that needs a running server). Install it
yourself when you want to run this:

    pip install playwright && playwright install chromium
    diegest-web --port 8642 --source ../data/mat/nero_reverse_ric55.mat &
    python scripts/browser_check.py --url http://localhost:8642/ --shots /tmp/shots

Exits non-zero and prints every violation if anything regressed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# --- probes, evaluated in the page ----------------------------------------- #

# Anything inside the control panel whose box escapes the panel's box is a
# control the user cannot click. This is what the fieldset min-content bug did
# to Next, the jump box, Go and the group label.
OVERFLOW_PROBE = """
() => {
  const out = [];
  const panel = document.getElementById('panel');
  const pr = panel.getBoundingClientRect();
  if (panel.scrollWidth > panel.clientWidth + 1)
    out.push({what: 'panel scrolls horizontally',
              scrollW: panel.scrollWidth, clientW: panel.clientWidth});
  for (const el of panel.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && (r.right > pr.right + 1 || r.left < pr.left - 1)) {
      out.push({what: 'escapes the panel',
                sel: el.tagName.toLowerCase() + (el.id ? '#' + el.id : ''),
                right: +r.right.toFixed(1), panelRight: +pr.right.toFixed(1)});
    }
  }
  return out;
}
"""

# The overlay is an SVG stretched over the <img>; if their boxes drift apart, or
# the viewBox aspect stops matching the rendered aspect, the keypoints are
# sitting somewhere other than where the pipeline put them.
ALIGN_PROBE = """
() => {
  const img = document.getElementById('frame');
  const svg = document.getElementById('overlay');
  const a = img.getBoundingClientRect(), b = svg.getBoundingClientRect();
  const vb = (svg.getAttribute('viewBox') || '').split(' ');
  return {
    drift: +Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y),
                     Math.abs(a.width - b.width), Math.abs(a.height - b.height)).toFixed(2),
    aspectImg: +(a.width / a.height).toFixed(3),
    aspectViewBox: +(Number(vb[2]) / Number(vb[3])).toFixed(3),
    scale: +(a.width / img.naturalWidth).toFixed(3),
    displayed: [+a.width.toFixed(1), +a.height.toFixed(1)],
  };
}
"""

# Sampled every animation frame so transient states are caught, not just the
# settled one: the frame-sizing bug was only visible between a preview response
# and the PNG finishing its decode.
WATCHER = """
() => {
  window.__bad = []; window.__samples = 0;
  const img = document.getElementById('frame');
  const svg = document.getElementById('overlay');
  const tick = () => {
    window.__samples++;
    const a = img.getBoundingClientRect(), b = svg.getBoundingClientRect();
    if (a.width > 0) {
      const drift = Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y),
                             Math.abs(a.width - b.width), Math.abs(a.height - b.height));
      const vb = (svg.getAttribute('viewBox') || '').split(' ');
      const skew = Math.abs((a.width / a.height) - (Number(vb[2]) / Number(vb[3])));
      if (drift > 1.0 || skew > 0.02)
        window.__bad.push({drift: +drift.toFixed(2), skew: +skew.toFixed(3),
                           viewBox: svg.getAttribute('viewBox'),
                           bitmap: img.naturalWidth + 'x' + img.naturalHeight,
                           at: document.getElementById('counter').textContent});
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8642/")
    parser.add_argument("--shots", type=Path, help="directory to write screenshots into")
    parser.add_argument("--source", help="dataset to load through the UI before checking")
    args = parser.parse_args(argv)

    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        print(
            "playwright is not installed. Run:\n"
            "    pip install playwright && playwright install chromium",
            file=sys.stderr,
        )
        return 2

    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)

    problems: list[str] = []

    def shot(page, name):
        if args.shots:
            page.screenshot(path=args.shots / f"{name}.png", full_page=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        console: list[str] = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))

        page.goto(args.url, wait_until="networkidle")
        page.wait_for_timeout(1200)

        if args.source:
            page.fill("#source", args.source)
            page.click("#load")
            page.wait_for_timeout(2500)

        if not page.locator("#view").is_visible():
            print("No dataset loaded; pass --source to check the loaded state.")
            browser.close()
            return 0

        shot(page, "01-loaded")

        # --- panel layout ---
        for issue in page.evaluate(OVERFLOW_PROBE):
            problems.append("panel overflow: " + json.dumps(issue))

        # --- overlay alignment, settled ---
        align = page.evaluate(ALIGN_PROBE)
        print("alignment:", json.dumps(align))
        if align["drift"] > 1.0:
            problems.append(f"overlay drifts from the bitmap by {align['drift']} px")
        if abs(align["aspectImg"] - align["aspectViewBox"]) > 0.02:
            problems.append(f"overlay aspect {align['aspectViewBox']} != rendered {align['aspectImg']}")

        # --- transient alignment during rapid navigation ---
        page.evaluate(WATCHER)
        for _ in range(20):
            page.click("#next")
            page.wait_for_timeout(70)
        page.wait_for_timeout(2000)
        watch = page.evaluate("() => ({n: window.__bad.length, s: window.__samples, first: window.__bad.slice(0,3)})")
        print(f"rapid navigation: {watch['n']} bad frames out of {watch['s']} sampled")
        if watch["n"]:
            problems.append(f"overlay desynced on {watch['n']} frames: {json.dumps(watch['first'])}")
        shot(page, "02-after-rapid-nav")

        # --- sliders: the overlay must end up agreeing with the slider ---
        page.evaluate("() => { window.__bad = []; }")
        for value in range(40, 400, 12):
            page.eval_on_selector("#nlm", f"(el) => {{ el.value = {value}; el.dispatchEvent(new Event('input')); }}")
            page.wait_for_timeout(20)
        page.wait_for_timeout(2000)
        settled = page.evaluate("""() => ({
          slider: document.getElementById('nlm').value,
          number: document.getElementById('nlm-num').value,
          dots: (document.querySelector('#overlay path')?.getAttribute('d') || '').split('M ').length - 1,
        })""")
        print("after slider sweep:", json.dumps(settled))
        if settled["slider"] != settled["number"]:
            problems.append(f"slider {settled['slider']} and number box {settled['number']} disagree")
        if str(settled["dots"]) != settled["slider"]:
            problems.append(f"overlay shows {settled['dots']} dots for slider {settled['slider']} (stale response won)")
        if page.evaluate("() => window.__bad.length"):
            problems.append("overlay desynced during the slider sweep")
        shot(page, "03-after-slider-sweep")

        # --- fit across viewport sizes ---
        for width, height in [(1600, 1000), (1100, 800), (760, 620)]:
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(700)
            fit = page.evaluate(ALIGN_PROBE)
            print(f"fit {width}x{height}:", json.dumps(fit))
            if fit["drift"] > 1.0:
                problems.append(f"overlay drifts by {fit['drift']} px at {width}x{height}")
            for issue in page.evaluate(OVERFLOW_PROBE):
                problems.append(f"panel overflow at {width}x{height}: " + json.dumps(issue))
            shot(page, f"04-fit-{width}x{height}")
        page.set_viewport_size({"width": 1400, "height": 900})
        page.wait_for_timeout(500)

        if console:
            problems.append(f"browser console was not clean: {console}")

        browser.close()

    if problems:
        print(f"\n{len(problems)} PROBLEM(S):", file=sys.stderr)
        for problem in problems:
            print("  - " + problem, file=sys.stderr)
        return 1
    print("\nNo problems found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
