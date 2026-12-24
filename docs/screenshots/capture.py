"""Re-take the README screenshots. Needs the dashboard running (default :8501),
ideally with budgets configured so the budget panel shows.

python docs/screenshots/capture.py [dashboard URL]
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 3300}, device_scale_factor=2)
    page.goto(URL, timeout=60000)
    page.get_by_text("Most expensive prompts").wait_for(timeout=60000)
    page.wait_for_function("document.querySelectorAll('.js-plotly-plot:has(.bars)').length >= 5", timeout=30000)
    page.wait_for_timeout(2000)  # let the charts finish drawing

    def y(text):
        return page.get_by_role("heading", name=text, exact=True).first.bounding_box()["y"]

    page.screenshot(path=OUT / "overview.png", clip={"x": 0, "y": 90, "width": 1400, "height": y("Waste finder") - 110})
    if page.get_by_text("Budgets", exact=True).count():
        top = y("Budgets") - 20
        page.screenshot(path=OUT / "budgets.png", clip={"x": 0, "y": top, "width": 1400, "height": y("Spend per day") - top - 10})
    top = y("Money saved") - 20
    page.screenshot(path=OUT / "money-saved.png", clip={"x": 0, "y": top, "width": 1400, "height": y("Waste finder") - top - 10})
    top = y("Waste finder") - 20
    page.screenshot(path=OUT / "waste-finder.png", clip={"x": 0, "y": top, "width": 1400, "height": y("Most expensive prompts") - top - 10})
    top = y("Most expensive prompts") - 20
    page.screenshot(path=OUT / "expensive-prompts.png", clip={"x": 0, "y": top, "width": 1400, "height": 460})
    browser.close()
print("saved to", OUT)
