"""Prototype interface: upload a blood smear image, get the digital smear report (runs on CPU).

    python app.py      -> opens http://127.0.0.1:7860
"""
import json
import tempfile
from pathlib import Path

import gradio as gr

from src.config import PROJECT_ROOT, TABLES
from src.pipeline import SmearAnalyzer
from src.report import html_body, html_report

analyzer = SmearAnalyzer()                                                  # loaded once, at start-up
limits = json.loads((TABLES / "pipeline_alert_limits.json").read_text())    # from scripts/20
EXAMPLES = sorted(str(p) for p in (PROJECT_ROOT / "examples").glob("*.jpg"))


def run(image):
    if image is None:
        raise gr.Error("Önce bir yayma görüntüsü yükleyin.")
    result = analyzer.analyze(image)
    path = Path(tempfile.mkdtemp()) / "dijital_yayma_raporu.html"
    path.write_text(html_report(image, result, limits), encoding="utf-8")
    return html_body(image, result, limits), str(path)


with gr.Blocks(title="Kan Yayması Analizi") as demo:
    gr.Markdown("# Kan yayması analizi\nBoyalı periferik kan yaymasının mikroskop görüntüsünü yükleyin; "
                "hücreler sayılır, lökosit alt tipleri ve eritrosit biçimleri değerlendirilir. **Tanı koymaz.**")
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="numpy", image_mode="RGB", label="Yayma görüntüsü", sources=["upload", "clipboard"])
            button = gr.Button("Analiz et", variant="primary")
            file = gr.File(label="Raporu indir (HTML)")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=image, label="Örnek görüntüler")
        with gr.Column(scale=2):
            report = gr.HTML()
    button.click(run, image, [report, file])

if __name__ == "__main__":
    demo.launch(inbrowser=False)
