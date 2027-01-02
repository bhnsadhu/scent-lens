"""ScentLens demo: upload a perfume bottle photo, get the fragrance or an honest "not sure".

Runs locally from the repo (artifacts/export) or as a Hugging Face Space
(export/ next to this file). The same function is exposed as an API endpoint,
"identify", returning the JSON of scent_lens.recognize.Result.to_dict().
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr
from gradio.data_classes import FileData
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "src" / "scent_lens").exists() else HERE
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from scent_lens.photos import clean_pil  # noqa: E402
from scent_lens.runtime import RecognitionRuntime  # noqa: E402

EXPORT = Path(os.environ.get("SCENTLENS_EXPORT", HERE / "export" if (HERE / "export").exists() else ROOT / "artifacts" / "export"))
SAMPLES = sorted(Path(os.environ.get("SCENTLENS_SAMPLES", HERE / "samples")).glob("*.jpg"))
MAX_UPLOAD = "10mb"
ADVICE = ("**Tips for a better photo:** show the front label straight on, fill most of the frame with the bottle, "
          "avoid glare from lights or windows, and keep other bottles out of the shot.")
REASONS = {
    "low confidence": "The closest catalog matches are too close to call.",
    "label disagrees": "The text on the label does not match the closest catalog fragrance, so this bottle may not be in the catalog.",
}

def _load_recognizer():
    from scent_lens.recognize import Recognizer

    return Recognizer(EXPORT, reader=os.environ.get("SCENTLENS_READER"))  # RapidOCR off macOS


rec = RecognitionRuntime(_load_recognizer)

# Same look as scentlens.bhanusadhu.com: a soft lavender and peach wash, white cards with diffuse
# shadows, Onest display type over Inter, black pill buttons, mono tag chips, one pink-to-violet accent.
INK, INK_2, LINE, PINK, VIOLET = "#0b0b10", "#454859", "#e7e5ef", "#ee4985", "#7966f8"
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#faf9ff", body_text_color=INK, body_text_color_subdued=INK_2,
    block_background_fill="#ffffff", block_border_color=LINE, block_border_width="0px", block_radius="24px",
    block_shadow="0 0 0 1px #ece9f5, 0 18px 40px -22px rgba(20,16,60,.28)",
    block_label_text_color=INK_2, block_label_background_fill="#f4f2fb", block_label_border_width="0px",
    block_title_text_color=INK, border_color_primary=LINE, color_accent=VIOLET, color_accent_soft="#f1eefe",
    button_primary_background_fill=INK, button_primary_background_fill_hover="#24242e",
    button_primary_text_color="#ffffff", button_primary_border_color=INK,
    button_large_radius="999px", button_medium_radius="999px", button_small_radius="999px",
    link_text_color=INK, link_text_color_hover=VIOLET, link_text_color_visited=INK,
    input_background_fill="#ffffff", background_fill_secondary="#f7f6fc",
)
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@600;700&display=swap');
.gradio-container {
  background:
    radial-gradient(60% 50% at 0% 0%, #ece9ff 0%, transparent 70%),
    radial-gradient(50% 45% at 100% 0%, #ffe6ef 0%, transparent 70%),
    radial-gradient(55% 50% at 90% 100%, #fff0e3 0%, transparent 70%), #faf9ff !important;
}
h1, h2, h3, .sl-head h1 { font-family: 'Onest', 'Inter', sans-serif !important; letter-spacing: -0.03em; }
/* The header sits flush with the blocks below it: Gradio's HTML block padding and card are removed,
   the mark's top lines up with the title's cap height, and every line of text shares one edge. */
.sl-header, .sl-header > div { padding: 0 !important; background: none !important; box-shadow: none !important; }
.sl-head { display: flex; align-items: flex-start; gap: 18px; margin: 12px 0 10px; }
.sl-head svg { width: 56px; height: 56px; flex: none; margin-top: 4px; }
/* The mark turns white for dark systems (it doubles as the favicon); the page is light only. */
.sl-head svg .i { fill: #0b0b10 !important; }
.sl-head svg .s { stroke: #0b0b10 !important; }
.sl-head__text p { margin: 6px 0 0; }
.sl-head h1 { margin: 0; font-size: 40px; line-height: 1.05; font-weight: 700; }
.sl-grad { background: linear-gradient(90deg, #ee4985, #7966f8); -webkit-background-clip: text; background-clip: text; color: transparent; }
.sl-head p { color: #454859; font-size: 16px; text-wrap: pretty; }
.sl-head .sl-links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.sl-links a { display: inline-block; padding: 6px 14px !important; border-radius: 999px !important; background: #ffffff !important;
  box-shadow: 0 0 0 1px #e7e5ef, 0 8px 20px -12px rgba(20,16,60,.3); color: #0b0b10 !important;
  text-decoration: none !important; font: 500 14px/1.4 'Inter', sans-serif; }
.sl-links a:hover { color: #7966f8 !important; }
.sl-pill { display: inline-block; font: 500 12px/1 'IBM Plex Mono', ui-monospace, monospace; letter-spacing: .08em;
  text-transform: uppercase; padding: 8px 12px; border-radius: 999px; background: #0b0b10; color: #ffffff; margin-bottom: 4px; }
.sl-pill--unsure { background: #ffffff; color: #0b0b10; box-shadow: inset 0 0 0 1px #0b0b10; }
/* Gradio puts the class on both the block and the prose inside it; only the block is the card. */
.prose.sl-card { padding: 0 !important; background: none !important; box-shadow: none !important; }
.block.sl-card:has(span.md:empty) { display: none !important; }
.block.sl-card { padding: 22px 26px !important; background: #ffffff !important; border-radius: 24px !important;
  box-shadow: 0 0 0 1px #ece9f5, 0 18px 40px -22px rgba(20,16,60,.28) !important; }
.sl-card table { border-collapse: separate !important; border-spacing: 0; border: 1px solid #e7e5ef !important; border-radius: 14px; overflow: hidden; }
.sl-card th, .sl-card td { border: 0 !important; border-bottom: 1px solid #efedf5 !important; padding: 10px 14px !important; }
.sl-card tr:last-child td { border-bottom: 0 !important; }
.sl-card th { background: #f7f6fc !important; font-weight: 600; }
button.primary { font-weight: 600 !important; letter-spacing: -0.02em; }
/* Gradio draws its image toolbar icons at 20px; WCAG 2.2 asks for 24. */
.icon-button-wrapper .icon-button, .icon-button-wrapper .download-link, button[aria-label="Download"] {
  min-width: 24px !important; min-height: 24px !important; display: inline-flex; align-items: center; justify-content: center; }
/* Tabs as a pill switcher. */
.tab-nav, div[role="tablist"] { border: 0 !important; gap: 6px; }
.tab-nav button, button[role="tab"] { border: 0 !important; border-radius: 999px !important; padding: 8px 16px !important; font-weight: 500; }
.tab-nav button.selected, button[role="tab"][aria-selected="true"] { background: #0b0b10 !important; color: #ffffff !important; }
.tab-nav button.selected::after, button[role="tab"][aria-selected="true"]::after { display: none !important; }
@media (max-width: 600px) {
  .sl-head { gap: 14px; }
  .sl-head svg { width: 40px; height: 40px; margin-top: 2px; }
  .sl-head h1 { font-size: 30px; }
}
"""
# Gradio renders the sample photos as unnamed buttons; name each one for screen readers.
HEAD = """<meta name="color-scheme" content="light">
<style>html, body { background: #faf9ff !important; color: #0b0b10 !important; color-scheme: light; }</style>
<script>
// Light only: Gradio turns dark when the viewer's system is dark (or from its Settings panel),
// and the page is designed for the light wash, so the dark class is taken straight off again.
const slLight = () => document.body && document.body.classList.contains('dark') && document.body.classList.remove('dark');
slLight();
new MutationObserver(slLight).observe(document.documentElement, { attributes: true, attributeFilter: ['class'], subtree: true });
new MutationObserver(() => {
  document.querySelectorAll('.gallery-item:not([aria-label])').forEach((b, i) => b.setAttribute('aria-label', `Try sample photo ${i + 1}`));
  // An empty image slot carries a label but no role; give it one so the label is read.
  document.querySelectorAll('div[aria-label]:not([role])').forEach((d) => d.setAttribute('role', 'img'));
  // Icon-only buttons Gradio draws around images (enlarge, download) get their title as a name.
  document.querySelectorAll('button:not([aria-label])').forEach((x) => {
    if (!x.textContent.trim()) x.setAttribute('aria-label', x.title || 'Enlarge image');
  });
}).observe(document.documentElement, { childList: true, subtree: true });
</script>"""
MARK = (Path(__file__).resolve().parent / "mark.svg")
MARK_SVG = MARK.read_text() if MARK.exists() else ""
HEADER = f"""<div class="sl-head">{MARK_SVG}<div class="sl-head__text"><h1>Scent<span class="sl-grad">Lens</span></h1>
<p>Names a fragrance from one photo of its bottle, across 24,642 catalog fragrances. When it is not sure, it says so.</p>
<p class="sl-links"><a href="https://github.com/bhnsadhu/scent-lens/blob/main/results/recognizer_rapidocr.md">Evaluation</a>
<a href="https://github.com/bhnsadhu/scent-lens">Repository</a></p></div></div>"""
WAITING = '<span class="sl-pill sl-pill--unsure">Waiting for a photo</span>\n\nUpload a bottle photo, or try one of the samples.'


def _details(m) -> str:
    bits = [m.details.get("family", "").title(), m.details.get("accords", "")]
    notes = m.details.get("notes", "")
    line = " · ".join(b for b in bits if b)
    return line + (f"<br><small>Notes: {notes}</small>" if notes else "")


def identify(image: Image.Image | None):
    if image is None:
        return None, "Upload a photo of a perfume bottle.", ""
    r = rec(image)
    shown = clean_pil(image)  # the frame the box was found in
    if r.box:
        ImageDraw.Draw(shown).rectangle(r.box, outline=(238, 73, 133), width=5)
    if r.answered:
        m = r.matches[0]
        how = ("the label names this fragrance clearly" if r.reason == "clear label"
               else f"estimated confidence {r.confidence:.2f} (a calibrated estimate from 101 development photos, not a guarantee)")
        pill = "Match · clear label" if r.reason == "clear label" else f"Match · confidence {r.confidence:.2f}"
        verdict = f'<span class="sl-pill">{pill}</span>\n\n## {m.brand} {m.name}\n\nIdentified: {how}. {_details(m)}'
    else:
        verdict = f'<span class="sl-pill sl-pill--unsure">Not sure</span>\n\n## Not sure\n\n{REASONS[r.reason]} ScentLens would rather say so than guess.\n\n{ADVICE}'
    rows = "\n".join(f"| {i + 1} | {m.brand} | {m.name} | {m.details.get('family', '').title()} | {m.score:.3f} |"
                     for i, m in enumerate(r.matches))
    title = "Top 3 catalog matches" if r.answered else "Closest catalog matches (not an answer)"
    table = (f"### {title}\n\n| | Brand | Fragrance | Family | Match score |\n|---|---|---|---|---|\n{rows}\n\n"
             f"<small>Match score is visual similarity plus a label bonus, not a probability. "
             f"Label text read: {', '.join(dict.fromkeys(r.text)) or 'none'}. Time: {r.seconds:.1f} s.</small>")
    return shown, verdict, table


def identify_api(image: FileData) -> dict:
    """Structured result for other apps (see docs/integration.md)."""
    path = image["path"] if isinstance(image, dict) else image.path
    with Image.open(path) as img:
        return rec(img).to_dict()


with gr.Blocks(title="ScentLens") as demo:
    gr.HTML(HEADER, elem_classes=["sl-header"])
    with gr.Tab("Identify"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Bottle photo", sources=["upload", "webcam", "clipboard"])
                btn = gr.Button("Identify", variant="primary")
                if SAMPLES:
                    gr.Examples([[str(p)] for p in SAMPLES], inputs=inp, label="Sample photos")
            with gr.Column():
                verdict = gr.Markdown(WAITING, elem_classes=["sl-card"])
                # Only enlarge: downloading or sharing the annotated photo is not part of the job.
                crop = gr.Image(label="Bottle found", interactive=False, buttons=["fullscreen"])
        table = gr.Markdown(elem_classes=["sl-card"])
        btn.click(identify, inp, [crop, verdict, table], api_name="ui_identify", api_visibility="private")
        inp.upload(identify, inp, [crop, verdict, table], api_name="ui_upload", api_visibility="private")
    with gr.Tab("Measured results"):
        gr.Markdown((HERE / "results.md").read_text() if (HERE / "results.md").exists() else "Results not bundled.",
                    elem_classes=["sl-card"])
    gr.api(identify_api, api_name="identify")

if __name__ == "__main__":
    demo.launch(max_file_size=MAX_UPLOAD, theme=THEME, css=CSS, head=HEAD, footer_links=["api", "settings"])
