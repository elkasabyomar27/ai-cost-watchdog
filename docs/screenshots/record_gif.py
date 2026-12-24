"""Record the README GIF from a running dashboard (ideally in demo mode).

    python -m streamlit run streamlit_app.py --client.toolbarMode minimal
    python docs/screenshots/record_gif.py [dashboard URL]

Takes screenshots while scrolling and filtering, then stitches them into
docs/screenshots/demo.gif with Pillow.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parent / "demo.gif"
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
VIEW = {"width": 1280, "height": 760}
WIDTH = 960  # GIF width; height scales to match

frames: list[tuple[Image.Image, int]] = []  # (image, milliseconds on screen)


def shot(page: Page, ms: int) -> None:
    img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    frames.append((img, ms))


def scroll_main(page: Page, y: float) -> None:
    page.evaluate("y => (document.querySelector('[data-testid=stMain]') || document.scrollingElement).scrollTo(0, y)", y)


def main_scroll_y(page: Page) -> float:
    return page.evaluate("() => (document.querySelector('[data-testid=stMain]') || document.scrollingElement).scrollTop")


def glide_to(page: Page, text: str, steps: int = 8, hold_ms: int = 1800) -> None:
    """Scroll smoothly so the heading `text` sits near the top, then hold."""
    start = main_scroll_y(page)
    box = page.get_by_role("heading", name=text, exact=True).first.bounding_box()
    target = start + box["y"] - 70
    for i in range(1, steps + 1):
        scroll_main(page, start + (target - start) * (1 - (1 - i / steps) ** 2))  # ease-out
        page.wait_for_timeout(60)
        shot(page, 70)
    page.wait_for_timeout(400)
    shot(page, hold_ms)


def main() -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport=VIEW, device_scale_factor=1)
        page.goto(URL, timeout=90000)
        page.get_by_text("Most expensive prompts").wait_for(timeout=90000)
        page.wait_for_function("document.querySelectorAll('.js-plotly-plot:has(.bars)').length >= 5", timeout=30000)
        page.wait_for_timeout(1500)  # let the charts draw

        shot(page, 2200)  # KPIs and budgets
        glide_to(page, "Spend per day")
        glide_to(page, "Spend per model", hold_ms=1500)
        glide_to(page, "Money saved", hold_ms=2200)
        glide_to(page, "Waste finder", hold_ms=2600)

        # Filter to one feature and show the charts react.
        glide_to(page, "AI cost watchdog", steps=6, hold_ms=500)
        page.locator("[data-testid=stMultiSelect]").first.click()
        page.wait_for_timeout(500)
        shot(page, 900)
        page.get_by_role("option", name="support-chat").click()
        page.keyboard.press("Escape")
        page.mouse.move(5, 5)  # hovering a heading shows its link icon
        page.wait_for_timeout(3000)
        shot(page, 1500)
        glide_to(page, "Spend per day", hold_ms=2200)
        browser.close()

    # One shared palette, built from a sample of all frames, keeps colors stable.
    images = [f for f, _ in frames]
    sample = images[:: max(1, len(images) // 8)]
    sheet = Image.new("RGB", (WIDTH, sum(f.height for f in sample)))
    y = 0
    for f in sample:
        sheet.paste(f, (0, y))
        y += f.height
    palette = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in images]
    quantized[0].save(OUT, save_all=True, append_images=quantized[1:], duration=[ms for _, ms in frames],
                      loop=0, optimize=True, disposal=1)
    print(f"saved {OUT} ({len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
