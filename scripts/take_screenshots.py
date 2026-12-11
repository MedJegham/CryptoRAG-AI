"""Capture real screenshots of the running Streamlit app (development tool).

Prerequisites:
    pip install playwright          # dev only, not needed to run the app
    streamlit run app.py            # in another terminal (port 8501)
    python scripts/take_screenshots.py

The script drives Microsoft Edge (or Chromium) with Playwright, asks real
questions to the app and saves the screenshots in screenshots/.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "screenshots"
URL = "http://localhost:8501"
ANSWER_TIMEOUT = 180_000


def wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished re-running the script."""
    page.wait_for_timeout(800)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=ANSWER_TIMEOUT)
    page.wait_for_timeout(600)


def ask(page: Page, question: str) -> None:
    page.get_by_role("tab", name="💬 Assistant").click()
    box = page.locator("textarea").first
    box.fill(question)
    page.get_by_role("button", name="🚀 Envoyer").click()
    page.wait_for_function(
        "q => [...document.querySelectorAll('[data-testid=\"stChatMessage\"]')]"
        ".some(e => e.innerText.includes(q))", arg=question, timeout=ANSWER_TIMEOUT)
    wait_idle(page)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1.25)
        page.goto(URL)
        page.wait_for_selector("text=CryptoRAG AI", timeout=120_000)
        wait_idle(page)

        # ---- Pipeline tab: steps 1 to 5 ------------------------------------
        page.get_by_role("tab", name="🔬 Pipeline RAG").click()
        page.wait_for_selector("text=Documents chargés", timeout=120_000)
        wait_idle(page)
        # A very tall viewport shows the whole tab without scrolling, so the
        # coordinates of the headings are stable and can be used to clip.
        page.set_viewport_size({"width": 1500, "height": 5200})
        wait_idle(page)
        panel = page.locator('[role="tabpanel"]:visible')

        def section(start: str, end: str | None, name: str) -> None:
            """Screenshot everything between two headings of the pipeline tab."""
            top = panel.get_by_text(start, exact=False).first.bounding_box()
            pb = panel.bounding_box()
            if end:
                bottom = panel.get_by_text(end, exact=False).first.bounding_box()["y"] - 6
            else:
                bottom = pb["y"] + pb["height"]
            page.screenshot(path=str(OUT / name), clip={
                "x": pb["x"] - 8, "y": top["y"] - 10, "width": pb["width"] + 16,
                "height": bottom - top["y"] + 10})
            print("saved", name)

        section("1️⃣ Documents chargés", "2️⃣ Texte extrait", "01_documents_charges.png")
        section("2️⃣ Texte extrait", "3️⃣ Chunks", "02_texte_pretraite.png")
        section("3️⃣ Chunks", "4️⃣ Embeddings", "03_chunks_metadonnees.png")
        section("4️⃣ Embeddings", None, "04_vecteurs_dimension.png")
        page.set_viewport_size({"width": 1500, "height": 1000})

        # ---- Assistant tab: questions --------------------------------------
        # Tall viewport again: the latest exchange is fully visible, no sticky
        # header covers it, and clips can be computed from bounding boxes.
        page.set_viewport_size({"width": 1500, "height": 4200})
        conversation = page.locator('[data-testid="stChatMessage"]')

        def clip_between(top_box: dict, bottom_y: float, name: str) -> None:
            page.screenshot(path=str(OUT / name), clip={
                "x": top_box["x"] - 10, "y": top_box["y"] - 10,
                "width": top_box["width"] + 20, "height": bottom_y - top_box["y"] + 20})
            print("saved", name)

        # T2 with diagnostic mode: question + Top-k chunks, then answer + sources
        ask(page, "Quel est le rôle du Proof of Work dans Bitcoin ?")
        question_box = conversation.nth(0).bounding_box()
        expander = conversation.nth(1).locator('[data-testid="stExpander"]').bounding_box()
        clip_between(question_box, expander["y"] + expander["height"], "05_question_topk_chunks.png")
        # Answer + sources: diagnostic panel hidden
        page.get_by_text("🔬 Mode diagnostic").click()
        wait_idle(page)
        question_box = conversation.nth(0).bounding_box()
        last_source = conversation.nth(1).locator(".src-card").last.bounding_box()
        clip_between(question_box, last_source["y"] + last_source["height"], "06_reponse_sources.png")
        page.get_by_text("🔬 Mode diagnostic").click()
        wait_idle(page)

        # T5 (absent from the corpus) -> refusal, diagnostic panel collapsed
        ask(page, "Quel sera le prix du Bitcoin le 31 décembre 2030 ?")
        page.get_by_text("🔬 Mode diagnostic").click()
        wait_idle(page)
        question_box = conversation.nth(0).bounding_box()
        reply = conversation.nth(1).bounding_box()
        clip_between(question_box, reply["y"] + reply["height"], "08_refus_question_absente.png")

        # Full interface: T4 asked last, diagnostic off, top of the page
        ask(page, "Pourquoi attend-on la finalité d'une transaction sur Solana ?")
        page.set_viewport_size({"width": 1500, "height": 1000})
        page.wait_for_timeout(500)
        last_source = conversation.nth(1).locator(".src-card").last.bounding_box()
        page.set_viewport_size({"width": 1500, "height": int(last_source["y"] + last_source["height"] + 40)})
        page.locator(".hero").scroll_into_view_if_needed()
        page.wait_for_timeout(600)
        page.screenshot(path=str(OUT / "07_interface_complete.png"))
        print("saved 07_interface_complete.png")

        page.set_viewport_size({"width": 1500, "height": 1650})
        page.get_by_role("tab", name="📚 Corpus").click()
        wait_idle(page)
        page.screenshot(path=str(OUT / "09_informations_corpus.png"))
        print("saved 09_informations_corpus.png")
        browser.close()


if __name__ == "__main__":
    sys.exit(main())
