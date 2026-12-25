import json
import tempfile
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.express as px
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import snapshot_download

ROOT = Path(__file__).parent
HF_REPO_ID = "ksjpr15487/ATTDIAS-DeBERTa"

st.set_page_config(
    page_title="ATTDIAS | AI Text & Data Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
  --ink:#142235; --muted:#64748b; --line:#d9e2ec; --paper:#eef3f8;
  --white:#ffffff; --navy:#101d32; --accent:#0f9f92; --accent-soft:#e0f5f1;
}
.stApp { background:linear-gradient(145deg,#edf2f8 0%,#f7f9fc 55%,#e8f3f1 100%); color:var(--ink); }
.block-container { max-width:1280px; padding-top:2.2rem; padding-bottom:3rem; }
[data-testid="stHeader"] { background:rgba(244,245,243,.96); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101d32 0%,#172c46 100%); border-right:1px solid #263b4f; }
[data-testid="stSidebar"] * { color:#edf2f4 !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:#aebdca !important; }
h1,h2,h3 { color:var(--ink); letter-spacing:-.035em; }
h1 { font-size:2.25rem !important; font-weight:760 !important; line-height:1.12 !important; }
h2 { font-size:1.48rem !important; font-weight:720 !important; }
h3 { font-weight:680 !important; }
p,li { line-height:1.65; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#fff,#f7fbff); border:1px solid var(--line); border-radius:15px; padding:18px 20px; box-shadow:0 7px 24px rgba(24,46,75,.06); }
[data-testid="stMetricLabel"] { color:var(--muted) !important; font-size:.83rem !important; }
[data-testid="stMetricValue"] { color:var(--ink) !important; font-size:1.55rem !important; }
.stButton button,.stDownloadButton button {
  background:var(--accent); color:white; border:1px solid var(--accent);
  border-radius:7px; padding:.62rem 1.05rem; font-weight:650; transition:all .15s ease;
}
.stButton button:hover,.stDownloadButton button:hover { background:#216966; border-color:#216966; color:white; }
[data-testid="stFileUploader"] { background:#fff; border:2px dashed #9eb6c9; border-radius:16px; padding:16px; box-shadow:0 8px 26px rgba(24,46,75,.05); }
[data-testid="stFileUploader"] * { color:#20344b !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] { background:#eef6f7 !important; border:1px solid #c9dfdf !important; border-radius:10px !important; padding:10px !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] { color:#20344b !important; font-weight:700 !important; }
[data-testid="stFileUploader"] button { color:#fff !important; }
[data-testid="stFileUploader"] section { background:transparent !important; }
[data-testid="stFileUploader"] button { background:#287b78 !important; color:white !important; border:1px solid #287b78 !important; border-radius:6px !important; font-weight:650 !important; }
[data-testid="stFileUploader"] button:hover { background:#216966 !important; color:white !important; }
[data-testid="stFileUploader"] small { color:#667486 !important; }
[data-testid="stFileUploader"] label { color:#172536 !important; font-weight:650 !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] { border:0 !important; background:#f8faf9 !important; border-radius:8px !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] { color:#536578 !important; }
[data-testid="stFileUploader"] svg { color:#287b78 !important; }
[data-testid="stAlert"] { border-radius:9px; }
div[data-testid="stPlotlyChart"] { background:white; border:1px solid var(--line); border-radius:12px; padding:8px; }
hr { border-color:var(--line); }
.hero {
  background:var(--navy); color:#f4f7f8; padding:30px 34px 28px;
  border-radius:12px; margin-bottom:25px; box-shadow:none;
  border-left:4px solid var(--accent);
}
.hero .eyebrow { color:#9fc9c4; font-size:.72rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; }
.hero h1 { color:white !important; font-size:2.18rem !important; margin:.48rem 0 .62rem; max-width:850px; }
.hero p { color:#c4d0d9; margin:0; font-size:1rem; }
.hero-tags { display:flex; gap:7px; flex-wrap:wrap; margin-top:17px; }
.hero-tags span { border:1px solid #526577; color:#d8e2e8; border-radius:5px; padding:4px 9px; font-size:.65rem; letter-spacing:.055em; font-weight:700; }
.card { background:white; border:1px solid var(--line); border-radius:16px; padding:23px 24px; height:100%; box-shadow:0 8px 24px rgba(24,46,75,.06); }
.card .icon { width:39px; height:39px; border-radius:8px; display:flex; align-items:center; justify-content:center; background:var(--accent-soft); color:var(--accent); font-size:1.2rem; margin-bottom:13px; }
.card h3 { font-size:1.08rem; margin:.15rem 0 .38rem; }
.card p { color:var(--muted); font-size:.91rem; margin:0; }
.section-eyebrow { color:var(--accent); font-size:.72rem; font-weight:780; letter-spacing:.10em; text-transform:uppercase; margin-bottom:5px; }
.upload-panel { background:white; border:1px solid var(--line); border-radius:16px; padding:22px; box-shadow:0 8px 24px rgba(24,46,75,.05); }
.result-title { padding:5px 0 12px; }
.result-title p { color:var(--muted); margin:0; }
.small-note { color:var(--muted); font-size:.82rem; }
.insight-panel { background:#f8faf9; border:1px solid #dce6e3; border-radius:16px; padding:22px 23px; height:100%; box-shadow:0 8px 24px rgba(24,46,75,.05); }
.insight-kicker { color:var(--accent); font-size:.69rem; font-weight:780; letter-spacing:.11em; }
.insight-panel h3 { color:var(--ink); font-size:1.18rem; margin:.45rem 0 .6rem; }
.insight-panel p { color:var(--muted); font-size:.9rem; margin-bottom:17px; }
.insight-row { display:flex; justify-content:space-between; align-items:center; gap:12px; border-bottom:1px solid #e1e8e5; padding:11px 0; color:#59697a; font-size:.88rem; }
.insight-row strong { color:var(--ink); font-size:1rem; }
.insight-foot { margin-top:16px; color:#718091; font-size:.76rem; line-height:1.5; }
.result-banner { display:flex; gap:13px; align-items:flex-start; background:#f7f9f8; border:1px solid #dce5e2; border-radius:10px; padding:16px 18px; margin:10px 0 18px; }
.result-banner .result-icon { color:var(--accent); font-size:1.2rem; padding-top:1px; }
.result-banner strong { color:var(--ink); font-size:.96rem; }
.result-banner span { display:block; color:var(--muted); font-size:.84rem; margin-top:3px; line-height:1.55; }
</style>
""", unsafe_allow_html=True)


class MeanPoolClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.classifier(self.dropout(pooled))


@st.cache_resource
def load_text_model():
    model_dir = Path(
        snapshot_download(
            repo_id=HF_REPO_ID,
            token=True,
        )
    )

    state_path = model_dir / "deberta_ai_detector_final_state.pt"

    if not state_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found in Hugging Face repo: {state_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = MeanPoolClassifier(AutoModel.from_pretrained(str(model_dir)))

    state = torch.load(
        state_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model.to(device).eval()
    return tokenizer, model, device


def classify_text(text):
    tokenizer, model, device = load_text_model()
    words = str(text).strip().split()
    if not words:
        raise ValueError("No readable text found in this file.")
    chunks = [" ".join(words[i:i + 350]) for i in range(0, len(words), 350)][:12]
    probs = []
    with torch.no_grad():
        for chunk in chunks:
            batch = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512, padding=True)
            batch = {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
            probs.append(torch.softmax(model(**batch), dim=1)[0].cpu().numpy())
    p = sum(probs) / len(probs)
    return {
        "label": "AI-generated leaning" if p[1] >= 0.5 else "Human-written leaning",
        "ai_probability": float(p[1]),
        "human_probability": float(p[0]),
        "chunks": len(chunks),
        "chunk_probs": [float(x[1]) for x in probs],
    }


def extract_pdf_text(upload, use_ocr=True):
    """Extract selectable PDF text; fall back to page-image OCR for scanned PDFs."""
    import fitz
    doc = fitz.open(stream=upload.getvalue(), filetype="pdf")
    text = "\\n".join(page.get_text("text") for page in doc).strip()
    if text or not use_ocr:
        return text

    # Scanned/handwritten pages: OCR fallback. Tesseract works best on clear
    # printed writing; handwritten recognition may be imperfect.
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "This PDF is scanned/image-based and needs OCR. Install dependencies "
            "with `pip install pytesseract pillow` and install the Tesseract engine "
            "on macOS using `brew install tesseract`, then restart ATTDIAS."
        ) from exc

    extracted = []
    progress = st.progress(0, text=f"OCR processing {len(doc)} PDF pages…")
    for index, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        page_text = pytesseract.image_to_string(image, lang="eng", config="--psm 6")
        if page_text.strip():
            extracted.append(f"\\n[Page {index + 1}]\\n{page_text.strip()}")
        progress.progress((index + 1) / max(1, len(doc)), text=f"OCR page {index + 1}/{len(doc)}")
    progress.empty()
    return "\\n".join(extracted).strip()


def parse_json_dataset(upload):
    obj = json.loads(upload.getvalue().decode("utf-8"))
    if isinstance(obj, list):
        try:
            return pd.DataFrame(obj), json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass
    if isinstance(obj, dict):
        for key in ("data", "records", "rows", "results"):
            if isinstance(obj.get(key), list):
                try:
                    return pd.DataFrame(obj[key]), json.dumps(obj, ensure_ascii=False)
                except Exception:
                    pass
    return None, json.dumps(obj, ensure_ascii=False)


def run_tabular_analysis(table):
    """General statistical screening only; legacy trained tabular models are disabled."""
    import numpy as np
    df = table.copy()
    n_rows, n_cols = df.shape
    numeric = df.select_dtypes(include=["number"]).replace([np.inf, -np.inf], np.nan)
    indicators, details = {}, []
    def add(name, rate, explanation):
        rate = float(np.clip(rate, 0, 1))
        indicators[name] = rate
        details.append({"Indicator": name, "Rate": rate, "Explanation": explanation})
    if not n_rows or not n_cols:
        return {"verdict":"Insufficient data", "final_score":0.0, "rows_analysed":n_rows,
                "numeric_columns":numeric.shape[1], "grim_fail_rate":0.0, "sprite_fail_rate":0.0,
                "indicator_rates":indicators, "indicator_details":details,
                "limitations":"Empty dataset; screening unavailable."}
    add("Missing cell rate", df.isna().mean().mean(), "Missing values may be expected in genuine datasets.")
    add("Duplicate row rate", df.duplicated().mean() if n_rows > 1 else 0, "Repeated records may be legitimate.")
    add("Constant column rate", (df.nunique(dropna=True) <= 1).mean(), "Constant columns can be metadata or valid features.")
    rounding, heaping, outliers = [], [], []
    for col in numeric.columns:
        x = numeric[col].dropna().astype(float)
        if len(x) < 8 or x.nunique() < 4: continue
        vals = x.to_numpy()
        int_share = float((np.abs(vals - np.round(vals)) < 1e-8).mean())
        rounding.append(int_share > .95)
        heap_share = max(float((np.abs(vals/m - np.round(vals/m)) < 1e-8).mean()) for m in (5, 10))
        heaping.append(heap_share > .85 and x.nunique() > 8)
        q1, q3 = x.quantile(.25), x.quantile(.75); iqr = q3-q1
        if iqr > 0: outliers.append(float(((x < q1-3*iqr) | (x > q3+3*iqr)).mean()) > .10)
    add("High integer rounding", np.mean(rounding) if rounding else 0, "Integer-like values can be natural for counts or rounded measurements.")
    add("Digit heaping", np.mean(heaping) if heaping else 0, "Clustering at multiples can reflect reporting or measurement practices.")
    add("Outlier-heavy columns", np.mean(outliers) if outliers else 0, "IQR outliers are review signals, not proof of manipulation.")
    if numeric.shape[1] >= 2:
        c = numeric.corr(numeric_only=True).abs().to_numpy(); mask = ~np.eye(c.shape[0], dtype=bool)
        add("Near-perfect numeric correlations", float(((c > .999) & mask).sum()/max(1,mask.sum())), "Highly correlated columns may be genuine derived features.")
    else: add("Near-perfect numeric correlations", 0, "Requires at least two numeric columns.")
    score = float(np.mean(list(indicators.values()))) if indicators else 0.0
    verdict = "Review indicators present" if score >= .20 else "No strong screening signals"
    return {"verdict":verdict, "final_score":score, "rows_analysed":int(n_rows), "numeric_columns":int(numeric.shape[1]),
            "grim_fail_rate":0.0, "sprite_fail_rate":0.0, "xgboost_probability":0.0, "isolation_forest_score":0.0,
            "indicator_rates":indicators, "indicator_details":details,
            "limitations":"Heuristic statistical screening only. Not calibrated and not a fabrication probability. Genuine datasets can trigger indicators; fabricated data can evade them."}


def build_pdf_report(filename, results, table_shape=None):
    """Create a polished, self-contained PDF summary using ReportLab."""
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

    buffer = BytesIO()
    ink = colors.HexColor("#172536")
    navy = colors.HexColor("#172B40")
    teal = colors.HexColor("#287B78")
    muted = colors.HexColor("#667486")
    pale = colors.HexColor("#E6F1EF")
    line = colors.HexColor("#DFE5E9")
    white = colors.white

    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=19*mm, leftMargin=19*mm,
                            topMargin=20*mm, bottomMargin=18*mm, title="ATTDIAS Analysis Report")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=23, leading=28, textColor=white, alignment=TA_LEFT, spaceAfter=7))
    styles.add(ParagraphStyle(name="SubWhite", parent=styles["Normal"], fontSize=10, leading=15,
                              textColor=colors.HexColor("#C9D6DF")))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=14, leading=18,
                              textColor=ink, spaceBefore=14, spaceAfter=8))
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=9, leading=14,
                              textColor=muted, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodyInk", parent=styles["BodyText"], fontSize=9.5, leading=15,
                              textColor=ink, spaceAfter=7))
    styles.add(ParagraphStyle(name="Label", parent=styles["Normal"], fontSize=8, leading=11,
                              textColor=muted))
    story = []
    cover = Table([
        [Paragraph("ATTDIAS", styles["SubWhite"])],
        [Paragraph("AI Text &amp; Tabular Data<br/>Integrity Analysis System", styles["CoverTitle"])],
        [Paragraph("Analysis summary · Generated " + datetime.now().strftime("%d %b %Y, %H:%M"), styles["SubWhite"])],
    ], colWidths=[doc.width], rowHeights=[10*mm, 27*mm, 12*mm])
    cover.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), navy), ("BOX", (0,0), (-1,-1), 0, navy),
        ("LEFTPADDING", (0,0), (-1,-1), 13*mm), ("RIGHTPADDING", (0,0), (-1,-1), 10*mm),
        ("TOPPADDING", (0,0), (-1,-1), 5*mm), ("BOTTOMPADDING", (0,0), (-1,-1), 3*mm),
    ]))
    story += [cover, Spacer(1, 8*mm),
              Paragraph("FILE DETAILS", styles["Section"]),
              Paragraph(f"<b>File:</b> {filename}", styles["BodyInk"]),
              Paragraph(f"<b>Analysis types:</b> {', '.join(results.keys()).title()}", styles["BodyInk"])]

    if "text" in results:
        t = results["text"]
        story.append(Paragraph("Text analysis", styles["Section"]))
        verdict = t.get("label", "Text classification")
        rows = [
            ["Model result", verdict],
            ["AI-generated probability", f'{t.get("ai_probability", 0):.1%}'],
            ["Human-written probability", f'{t.get("human_probability", 0):.1%}'],
            ["Text segments processed", str(t.get("chunks", 0))],
        ]
        tab = Table(rows, colWidths=[doc.width*0.56, doc.width*0.44])
        tab.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F7F9F8")),
            ("TEXTCOLOR", (0,0), (0,-1), muted), ("TEXTCOLOR", (1,0), (1,-1), ink),
            ("FONTNAME", (0,0), (-1,-1), "Helvetica"), ("FONTSIZE", (0,0), (-1,-1), 9),
            ("FONTNAME", (1,0), (1,-1), "Helvetica-Bold"),
            ("GRID", (0,0), (-1,-1), .5, line), ("PADDING", (0,0), (-1,-1), 8),
        ]))
        story += [tab, Spacer(1, 4*mm),
                  Paragraph("<b>What the graph means:</b> The probability comparison shows how the classifier distributed its output between the human-written and AI-generated classes. The donut chart visualizes the same split in a compact form. If the document contains multiple text chunks, the section-by-section chart shows whether the model output varies across the document.", styles["BodyInk"]),
                  Paragraph("Interpretation: the output is a model estimate based on learned text patterns, not a verified authorship finding. Scores may be affected by writing style, subject, length, editing, or training-data overlap.", styles["BodySmall"])]
        chunks = t.get("chunk_probs", [])
        if len(chunks) > 1:
            chunk_rows = [["Chunk", "AI probability", "Reading"]] + [
                [f"Chunk {i+1}", f"{v:.1%}", "Higher AI leaning" if v >= .5 else "Higher human leaning"]
                for i, v in enumerate(chunks)
            ]
            ct = Table(chunk_rows, colWidths=[doc.width*.22, doc.width*.24, doc.width*.54], repeatRows=1)
            ct.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), navy), ("TEXTCOLOR", (0,0), (-1,0), white),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
                ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), .4, line),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [white, colors.HexColor("#F7F9F8")]),
                ("PADDING", (0,0), (-1,-1), 6),
            ]))
            story += [Spacer(1, 3*mm), ct]

    if "tabular" in results:
        t = results["tabular"]
        story.append(Paragraph("Tabular data screening", styles["Section"]))
        rows = [
            ["Screening result", str(t.get("verdict", "N/A"))],
            ["Combined score", f'{float(t.get("final_score", 0)):.1%}'],
            ["Rows analyzed", f'{int(t.get("rows_analysed", 0)):,}'],
            ["Numeric columns", str(t.get("numeric_columns", "N/A"))],
            ["Legacy XGBoost", "Disabled"],
            ["Legacy Isolation Forest", "Disabled"],
            ["GRIM-style check rate", f'{float(t.get("grim_fail_rate", 0)):.1%}'],
            ["SPRITE-style check rate", f'{float(t.get("sprite_fail_rate", 0)):.1%}'],
        ]
        tab = Table(rows, colWidths=[doc.width*.56, doc.width*.44])
        tab.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F7F9F8")),
            ("TEXTCOLOR", (0,0), (0,-1), muted), ("TEXTCOLOR", (1,0), (1,-1), ink),
            ("FONTNAME", (0,0), (-1,-1), "Helvetica"), ("FONTNAME", (1,0), (1,-1), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 9), ("GRID", (0,0), (-1,-1), .5, line),
            ("PADDING", (0,0), (-1,-1), 7),
        ]))
        story += [tab, Spacer(1, 4*mm),
                  Paragraph("<b>What the graphs mean:</b> The screening score summarizes statistical indicators only. It is not calibrated and is not a fabrication probability. GRIM/SPRITE checks are not applied without appropriate metadata.", styles["BodyInk"]),
                  Paragraph("Interpretation: the screening score summarizes statistical patterns that may be consistent with synthetic or manipulated data. Genuine data can also be unusual, and generated data can appear statistically plausible. Inspect the dataset and provenance before drawing conclusions.", styles["BodySmall"])]

    story += [Spacer(1, 6*mm), Paragraph("Limitations & responsible use", styles["Section"]),
              Paragraph("ATTDIAS provides automated screening indicators only. It cannot prove AI authorship, data fabrication, intent, or misconduct. Model outputs can produce false positives and false negatives. Use the results as a starting point for review, not as the sole basis for academic, employment, legal, or other consequential decisions.", styles["BodyInk"]),
              Paragraph("ATTDIAS · AI Text &amp; Tabular Data Integrity Analysis System", styles["Label"])]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(line)
        canvas.line(19*mm, 14*mm, A4[0]-19*mm, 14*mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(19*mm, 9*mm, "ATTDIAS · Analysis report")
        canvas.drawRightString(A4[0]-19*mm, 9*mm, f"Page {doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()



st.markdown(r'''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#0b1220;--panel:#111b2b;--panel2:#162337;--line:#26364a;--text:#e8eef7;--muted:#9aaac0;--teal:#24c6a2;--blue:#5b8def}
.stApp{background:radial-gradient(ellipse at 78% 0%,#172d45 0%,#0b1220 45%,#0b1220 100%);color:var(--text);font-family:'DM Sans',sans-serif}
.block-container{max-width:1400px;padding:2rem 2.4rem 3rem}
[data-testid="stHeader"]{background:rgba(11,18,32,.85)}
[data-testid="stSidebar"]{background:#0c1524;border-right:1px solid #223249}
[data-testid="stSidebar"] *{color:#e1eaf5}
[data-testid="stSidebar"] [data-testid="stRadio"] label{background:#111e30;border:1px solid #26364a;border-radius:10px;padding:10px 12px;margin:3px 0}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{border-color:#24c6a2}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;color:#f0f5ff;letter-spacing:-.035em}
h2{font-size:1.8rem!important;margin:.2rem 0 .45rem!important}h3{font-size:1.2rem!important}
p{color:#a9b8cc;line-height:1.65}
.brand-lockup{display:flex;gap:12px;align-items:center;padding:8px 0 18px}
.brand-mark{height:42px;width:42px;border-radius:13px;background:linear-gradient(135deg,#24c6a2,#5b8def);display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:800;color:#071320}
.brand-mark span{font-size:12px}.brand-name{font-family:'Space Grotesk';font-weight:800;font-size:23px;letter-spacing:.04em;color:#f3f7ff}.brand-sub{font-size:9px;letter-spacing:.13em;color:#7f95af;font-weight:700}
.side-label,.kicker{font-size:.68rem;letter-spacing:.15em;font-weight:800;color:#24c6a2}
.side-divider{height:1px;background:#26364a;margin:18px 0}.engine-item{display:flex;gap:11px;align-items:center;padding:9px 0}.engine-item b{font-size:.88rem}.engine-item small{display:block;color:#7f95af;font-size:.72rem;margin-top:2px}.engine-dot{height:9px;width:9px;border-radius:50%;display:inline-block}.teal{background:#24c6a2}.blue{background:#5b8def}.violet{background:#a78bfa}.side-foot{font-size:.7rem;color:#71849d;line-height:1.8}
.hero{position:relative;overflow:hidden;border:1px solid #29445e;border-radius:24px;padding:34px 40px 30px;background:linear-gradient(115deg,#14253a 0%,#132c43 55%,#153b43 100%);margin-bottom:32px;box-shadow:0 24px 60px #02071155}
.hero:after{content:"";position:absolute;right:-65px;top:-120px;width:370px;height:370px;border-radius:50%;border:1px solid #3e6d7960;box-shadow:0 0 0 35px #2a566322,0 0 0 75px #2a566315}
.hero-top{font-size:.68rem;letter-spacing:.13em;color:#9db5ca;font-weight:800;display:flex;gap:10px;align-items:center}.live-dot{height:8px;width:8px;border-radius:50%;background:#24c6a2;display:inline-block;box-shadow:0 0 10px #24c6a280}.hero-chip{border:1px solid #456278;border-radius:20px;padding:4px 9px;font-size:.6rem;color:#c4d5e4}
.hero-title{font-family:'Space Grotesk';font-size:clamp(2.3rem,4vw,3.7rem);font-weight:700;line-height:1.06;letter-spacing:-.06em;color:#f5f8ff;margin:23px 0 13px;position:relative;z-index:1}.hero-title em{font-style:normal;color:#5ce0bd}.hero p{max-width:600px;margin-bottom:22px;position:relative;z-index:1}.hero-stats{display:flex;gap:30px;border-top:1px solid #355066;padding-top:18px;position:relative;z-index:1}.hero-stats b{display:block;color:#eff7ff;font-size:1.15rem}.hero-stats span{display:block;color:#89a3ba;font-size:.7rem}
.section-head,.results-header,.viz-title{display:flex;justify-content:space-between;gap:18px;align-items:flex-end;margin:24px 0 18px}.section-head p,.results-header p,.viz-title p{margin:0;font-size:.88rem}.step-pill,.result-state,.viz-title>span{font-size:.65rem;font-weight:800;letter-spacing:.1em;color:#7f9ab5;border:1px solid #2b4057;border-radius:9px;padding:8px 11px;white-space:nowrap}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:#111b2b;border:1px solid #26364a;padding:7px;border-radius:13px}.stTabs [data-baseweb="tab"]{border-radius:9px;color:#a9b8cc;padding:10px 18px}.stTabs [aria-selected="true"]{background:#203c50;color:#5ce0bd!important}
.upload-zone{display:flex;gap:18px;align-items:center;background:linear-gradient(135deg,#142439,#122b36);border:1px dashed #3e6377;border-radius:16px;padding:20px;margin:15px 0 10px}.upload-icon{height:48px;width:48px;display:flex;align-items:center;justify-content:center;background:#1a4a4b;border:1px solid #2b7770;color:#5ce0bd;border-radius:13px;font-size:28px}.upload-copy b{display:block;color:#e8f3ff;font-size:.95rem}.upload-copy span{display:block;color:#8fa6bc;font-size:.76rem;margin-top:4px}
[data-testid="stFileUploader"]{background:#101c2d;border:1px solid #2a4058;border-radius:14px;padding:15px;box-shadow:none}
[data-testid="stFileUploader"] *{color:#dce8f6!important}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]{background:#142439!important;border:1px dashed #46627c!important;border-radius:11px!important}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"]{color:#a8bad0!important}
[data-testid="stFileUploader"] button{background:#24c6a2!important;color:#06131b!important;border:0!important;border-radius:8px!important;font-weight:800!important}
[data-testid="stFileUploader"] small{color:#8fa6bc!important}
.file-chip{display:flex;gap:12px;align-items:center;background:#142638;border:1px solid #2a5b60;border-radius:12px;padding:12px 15px;margin:10px 0}.file-chip>span:first-child{color:#5ce0bd;font-size:1.2rem}.file-chip b{color:#eaf5ff}.file-chip small{display:block;color:#8ca7bd;font-size:.72rem}.file-ready{margin-left:auto;color:#5ce0bd;font-size:.65rem;font-weight:800;letter-spacing:.12em}
.input-note{background:#142439;border:1px solid #293e56;border-radius:12px;padding:14px;color:#a8bad0;font-size:.85rem;margin:10px 0}
.demo-card,.feature-card{background:linear-gradient(145deg,#142439,#101b2b);border:1px solid #293e56;border-radius:16px;padding:23px;height:100%}.demo-card{display:flex;gap:15px;margin:12px 0}.demo-icon{height:43px;width:43px;background:#1b4547;border-radius:12px;color:#5ce0bd;display:grid;place-items:center;font-size:22px;flex-shrink:0}.demo-card h3,.feature-card h3{margin:0 0 7px}.demo-card p,.feature-card p{font-size:.84rem;margin:0}.feature-num{font-family:'Space Grotesk';font-size:2rem;color:#5ce0bd;margin-bottom:16px}.feature-tag{display:inline-block;color:#8ba9bf;font-size:.62rem;letter-spacing:.1em;font-weight:800;margin-top:18px}
.stButton button,.stDownloadButton button{background:linear-gradient(100deg,#24c6a2,#3aa6b9);color:#06131b;border:0;border-radius:10px;padding:.72rem 1.15rem;font-weight:800;box-shadow:0 7px 18px #24c6a222}.stButton button:hover,.stDownloadButton button:hover{background:#5ce0bd;color:#06131b;border:0;transform:translateY(-1px)}
[data-testid="stMetric"]{background:linear-gradient(145deg,#15253a,#111b2b);border:1px solid #2a3c52;border-radius:15px;padding:18px 20px;box-shadow:none}[data-testid="stMetricLabel"]{color:#8fa6bc!important;font-size:.78rem}[data-testid="stMetricValue"]{color:#eff6ff!important;font-family:'Space Grotesk';font-size:1.55rem}
.result-band{display:flex;justify-content:space-between;align-items:center;gap:22px;background:linear-gradient(110deg,#142c3d,#183d40);border:1px solid #2b5e61;border-radius:18px;padding:22px 26px;margin:12px 0 20px}.result-band h3{font-size:1.45rem!important;margin:.35rem 0}.result-band p{margin:0;font-size:.82rem}.score-orb{height:90px;width:90px;border-radius:50%;border:7px solid #24c6a2;background:#112d34;display:flex;flex-direction:column;align-items:center;justify-content:center;flex-shrink:0}.score-orb b{font-family:'Space Grotesk';font-size:1.35rem;color:#5ce0bd}.score-orb span{font-size:.62rem;color:#9db9c9}.blue-orb{border-color:#5b8def;background:#17283f}.blue-orb b{color:#8fb2ff}
.viz-title{align-items:center;margin:28px 0 13px}.viz-title h3{margin:0 0 4px!important}.viz-title p{font-size:.8rem}.graph-reading{background:#142438;border:1px solid #2a4057;border-left:3px solid #24c6a2;border-radius:11px;padding:14px 17px;margin:10px 0 22px}.graph-reading b{font-size:.83rem;color:#5ce0bd}.graph-reading p{font-size:.79rem;margin:4px 0 0}
div[data-testid="stPlotlyChart"]{background:#111b2b;border:1px solid #26364a;border-radius:16px;padding:8px}
.responsible-note{background:#2b2630;border:1px solid #51404a;border-radius:13px;padding:17px 20px;margin:25px 0}.responsible-note b{color:#f4c2a3}.responsible-note p{font-size:.8rem;margin:5px 0 0;color:#c3aeb6}
.export-panel{background:#142439;border:1px solid #2b4057;border-radius:15px;padding:20px;margin-top:20px}.export-panel h3{margin:5px 0}.export-panel p{margin:0;font-size:.82rem}
[data-testid="stDataFrame"]{border:1px solid #26364a;border-radius:12px;overflow:hidden}
.app-footer{text-align:center;color:#60758e;font-size:.7rem;margin-top:40px;letter-spacing:.04em}.app-footer span{color:#24c6a2}
hr{border-color:#26364a}
</style>
''', unsafe_allow_html=True)

# ATTDIAS interface — redesigned as an analysis workspace
st.sidebar.markdown("""
<div class="brand-lockup">
  <div class="brand-mark">A<span>+</span></div>
  <div><div class="brand-name">ATTDIAS</div><div class="brand-sub">TEXT & DATA INTELLIGENCE</div></div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("<div class='side-label'>WORKSPACE</div>", unsafe_allow_html=True)
workspace = st.sidebar.radio("Workspace", ["Analyze files", "Batch analysis", "Compare lab", "Results & exports", "How it works"], label_visibility="collapsed")
st.sidebar.markdown("<div class='side-divider'></div><div class='side-label'>ENGINES</div>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="engine-item"><span class="engine-dot teal"></span><div><b>DeBERTa</b><small>Text-origin pattern classifier · Active</small></div></div>
<div class="engine-item"><span class="engine-dot blue"></span><div><b>Tabular screening</b><small>Statistical checks · Active</small></div></div>
<div class="engine-item"><span class="engine-dot violet"></span><div><b>XGBoost / Isolation Forest</b><small>Legacy models · Disabled</small></div></div>
<div class="side-divider"></div>
<div class="side-foot">Local inference · Files stay in your environment<br/>Screening indicators, not proof</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <div class="hero-top"><span class="live-dot"></span> LOCAL ANALYSIS WORKSPACE <span class="hero-chip">TEXT + TABULAR</span></div>
 <div class="hero-title">Find the signals.<br/><em>Understand the result.</em></div>
 <p>Analyze text patterns and statistical irregularities in datasets with a single workspace.</p>
 <div class="hero-stats"><div><b>02</b><span>analysis tracks</span></div><div><b>01</b><span>trained text classifier</span></div><div><b>PDF + JSON</b><span>report exports</span></div></div>
</div>
""", unsafe_allow_html=True)

if workspace == "Analyze files":
    st.markdown("<div class='section-head'><div><div class='kicker'>START AN ANALYSIS</div><h2>Bring your file into the workspace</h2><p>Choose a document, dataset, or paste text directly. ATTDIAS detects which analysis tracks apply.</p></div><div class='step-pill'>01 / INPUT</div></div>", unsafe_allow_html=True)
    tab_file, tab_text, tab_demo = st.tabs(["📁  Upload a file", "✍️  Paste text", "⚡  Try a demo"])
    uploaded = None
    pasted_text = ""
    demo_run = False
    with tab_file:
        st.markdown("<div class='upload-zone'><div class='upload-icon'>↑</div><div class='upload-copy'><b>Drop a file here or browse your device</b><span>TXT, PDF, CSV or JSON · Up to 200 MB</span></div></div>", unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose a document or dataset", type=["txt","pdf","csv","json"], key="attdias_upload")
        if uploaded:
            st.markdown(f"<div class='file-chip'><span>▤</span><div><b>{uploaded.name}</b><small>{uploaded.size/1024:.1f} KB · {Path(uploaded.name).suffix.upper().replace('.','')} file</small></div><span class='file-ready'>READY</span></div>", unsafe_allow_html=True)
    with tab_text:
        st.markdown("<div class='input-note'>Paste a passage to run the DeBERTa text classifier. This is useful for quick checks without creating a file.</div>", unsafe_allow_html=True)
        pasted_text = st.text_area("Text to analyze", height=220, placeholder="Paste text here…", key="attdias_pasted")
    with tab_demo:
        st.markdown("<div class='demo-card'><div class='demo-icon'>✦</div><div><h3>Explore the dashboard with a sample</h3><p>Run a demonstration text through your locally saved classifier. The demo is clearly marked and does not represent a benchmark.</p></div></div>", unsafe_allow_html=True)
        demo_run = st.checkbox("Use a short sample passage", key="attdias_demo_check")
        demo_text = "The rapid development of artificial intelligence has introduced new opportunities for analyzing information. These systems can identify patterns across large collections of text and data, but their predictions require careful interpretation. A responsible workflow combines automated analysis with contextual review and transparent reporting."
    # The uploader's return value is the reliable current selection. Keep the
    # action clickable so Streamlit's disabled-state styling cannot obscure it;
    # validate the input inside the handler and show a specific message.
    input_ready = bool(uploaded is not None or pasted_text.strip() or demo_run)
    run_btn = st.button("▶  Run analysis", type="primary", use_container_width=True)
    if run_btn:
        try:
            ext = Path(uploaded.name).suffix.lower() if uploaded else ""
            table, text_content = None, ""
            filename = uploaded.name if uploaded else "Pasted text"
            if uploaded:
                if ext == ".txt": text_content = uploaded.getvalue().decode("utf-8", errors="replace")
                elif ext == ".pdf":
                    text_content = extract_pdf_text(uploaded)
                    if not text_content.strip():
                        st.warning("This PDF has no selectable text (likely scanned/image-only). Text analysis cannot run until OCR extracts text. You can still analyze CSV/JSON files in the tabular track.")
                elif ext == ".csv":
                    table = pd.read_csv(uploaded, sep=None, engine="python")
                    # CSV is routed to the tabular detector; categorical/text columns
                    # remain features/metadata and are not treated as prose for DeBERTa.
                elif ext == ".json": table, text_content = parse_json_dataset(uploaded)
            elif pasted_text.strip():
                text_content = pasted_text
            elif demo_run:
                text_content = demo_text
                filename = "ATTDIAS demonstration passage"
            if not uploaded and not pasted_text.strip() and not demo_run:
                st.warning("Please upload a TXT, PDF, CSV or JSON file, paste text, or select the demo sample.")
                st.stop()
            output = {}
            if text_content.strip():
                with st.spinner("DeBERTa is analyzing text patterns…"):
                    output["text"] = classify_text(text_content)
            if table is not None:
                if table.empty or len(table.columns) == 0:
                    raise ValueError("The CSV/JSON dataset is empty or has no usable columns.")
                with st.spinner(f"Running tabular screening pipeline on {len(table):,} rows × {len(table.columns)} columns…"):
                    output["tabular"] = run_tabular_analysis(table)
            if not output:
                if uploaded and Path(uploaded.name).suffix.lower() == ".pdf":
                    st.info("File is uploaded, but no text was extractable. This scanned PDF needs OCR before text classification.")
                else:
                    st.warning("The selected input did not contain readable text or a usable table.")
            else:
                st.session_state["attdias_results"] = output
                st.session_state["attdias_filename"] = filename
                st.session_state["attdias_table_shape"] = list(table.shape) if table is not None else None
                st.session_state["attdias_table_preview"] = table.head(100) if table is not None else None
                st.session_state["attdias_demo"] = bool(demo_run and not uploaded and not pasted_text.strip())
                try:
                    import hashlib
                    source_bytes = uploaded.getvalue() if uploaded else text_content.encode("utf-8")
                    st.session_state["attdias_sha256"] = hashlib.sha256(source_bytes).hexdigest()
                except Exception:
                    st.session_state["attdias_sha256"] = "Unavailable"
                history = st.session_state.get("attdias_history", [])
                history.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "file": filename, "result": output})
                st.session_state["attdias_history"] = history[-20:]
                st.success("Analysis finished. Results are ready below.")
        except Exception as err:
            st.error(f"Analysis failed: {err}")
            st.caption("Confirm the model files and required packages are available in this project's virtual environment.")


elif workspace == "Batch analysis":
    st.markdown("<div class='section-head'><div><div class='kicker'>BATCH WORKSPACE</div><h2>Analyze a collection of files</h2><p>Run the existing local text and tabular models across multiple documents and datasets.</p></div><div class='step-pill'>BATCH / 01</div></div>", unsafe_allow_html=True)
    batch_files = st.file_uploader("Select multiple TXT, PDF, CSV or JSON files", type=["txt","pdf","csv","json"], accept_multiple_files=True, key="attdias_batch")
    st.caption("Batch processing runs sequentially on your machine. Model scores are screening indicators and can vary by file type.")
    if st.button("▶ Run batch analysis", type="primary", disabled=not batch_files, use_container_width=True):
        batch_rows = []
        batch_details = []
        for bf in batch_files:
            try:
                ext = Path(bf.name).suffix.lower()
                tx, df, res = "", None, {}
                if ext == ".txt": tx = bf.getvalue().decode("utf-8", errors="replace")
                elif ext == ".pdf": tx = extract_pdf_text(bf)
                elif ext == ".csv":
                    df = pd.read_csv(bf, sep=None, engine="python")
                    # CSV goes to the tabular screening track only.
                elif ext == ".json": df, tx = parse_json_dataset(bf)
                if tx.strip(): res["text"] = classify_text(tx)
                if df is not None and len(df.columns): res["tabular"] = run_tabular_analysis(df)
                row = {"File":bf.name,"Type":ext.upper().replace(".",""),"Status":"Complete"}
                if "text" in res:
                    row["AI text score"] = res["text"]["ai_probability"]
                    row["Text leaning"] = res["text"]["label"]
                if "tabular" in res:
                    row["Data screening score"] = float(res["tabular"].get("final_score",0))
                    row["Data verdict"] = str(res["tabular"].get("verdict","N/A"))
                batch_rows.append(row)
                batch_details.append({"file":bf.name,"results":res})
            except Exception as ex:
                batch_rows.append({"File":bf.name,"Type":Path(bf.name).suffix.upper(),"Status":"Failed","Error":str(ex)})
        st.session_state["attdias_batch_results"] = batch_rows
        st.session_state["attdias_batch_details"] = batch_details
    if st.session_state.get("attdias_batch_results"):
        bdf = pd.DataFrame(st.session_state["attdias_batch_results"])
        st.markdown("<div class='kicker'>BATCH RESULTS</div><h2>Collection overview</h2>",unsafe_allow_html=True)
        st.dataframe(bdf,use_container_width=True)
        numeric = [c for c in ["AI text score","Data screening score"] if c in bdf]
        if numeric:
            melted = bdf[["File"]+numeric].melt("File",var_name="Metric",value_name="Score").dropna()
            if not melted.empty:
                fig=px.bar(melted,x="File",y="Score",color="Metric",barmode="group",hover_data=["Metric"],title="Score comparison across files")
                fig.update_layout(template="plotly_dark",paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font_color="#cbd5e1",yaxis=dict(range=[0,1],tickformat=".0%",gridcolor="#26364a"),height=420)
                st.plotly_chart(fig,use_container_width=True)
                st.markdown("<div class='graph-reading'><b>How to read this</b><p>Each bar represents a model output for one file. Text and tabular scores are different measures; compare within each metric rather than treating them as a single shared risk scale.</p></div>",unsafe_allow_html=True)
        st.download_button("Download batch summary CSV",bdf.to_csv(index=False).encode(),file_name="attdias_batch_summary.csv",mime="text/csv")
        st.download_button("Download batch details JSON",json.dumps(st.session_state.get("attdias_batch_details",[]),indent=2,default=str),file_name="attdias_batch_details.json",mime="application/json")
elif workspace == "Compare lab":
    st.markdown("<div class='section-head'><div><div class='kicker'>COMPARISON LAB</div><h2>Compare two text documents</h2><p>Inspect similarity and classification outputs side by side using your existing local model.</p></div><div class='step-pill'>COMPARE / 01</div></div>", unsafe_allow_html=True)
    ca, cb = st.columns(2)
    with ca: text_a = st.text_area("Document A",height=220,placeholder="Paste first text document…",key="compare_a")
    with cb: text_b = st.text_area("Document B",height=220,placeholder="Paste second text document…",key="compare_b")
    if st.button("⇄ Compare documents",type="primary",use_container_width=True,disabled=not(text_a.strip() and text_b.strip())):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            vect=TfidfVectorizer(ngram_range=(1,2),max_features=20000)
            mat=vect.fit_transform([text_a,text_b])
            sim=float(cosine_similarity(mat[0],mat[1])[0,0])
            ra=classify_text(text_a); rb=classify_text(text_b)
            st.session_state["attdias_compare"]={"similarity":sim,"a":ra,"b":rb}
        except Exception as ex: st.error(f"Comparison failed: {ex}")
    comp=st.session_state.get("attdias_compare")
    if comp:
        c1,c2,c3=st.columns(3)
        c1.metric("TF-IDF text similarity",f'{comp["similarity"]:.1%}')
        c2.metric("Document A AI score",f'{comp["a"]["ai_probability"]:.1%}')
        c3.metric("Document B AI score",f'{comp["b"]["ai_probability"]:.1%}')
        cmpdf=pd.DataFrame({"Document":["A","B"],"AI probability":[comp["a"]["ai_probability"],comp["b"]["ai_probability"]],"Human probability":[comp["a"]["human_probability"],comp["b"]["human_probability"]],"Segments":[comp["a"]["chunks"],comp["b"]["chunks"]]})
        fig=px.bar(cmpdf,x="Document",y=["AI probability","Human probability"],barmode="group",title="Classification outputs by document")
        fig.update_layout(template="plotly_dark",paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font_color="#cbd5e1",yaxis=dict(range=[0,1],tickformat=".0%",gridcolor="#26364a"),height=380)
        st.plotly_chart(fig,use_container_width=True)
        st.markdown(f"<div class='graph-reading'><b>Similarity interpretation</b><p>TF-IDF cosine similarity is {comp['similarity']:.1%}. It measures overlap in weighted terms and phrases, not plagiarism, shared authorship, or semantic equivalence. Classification scores are separate model outputs.</p></div>",unsafe_allow_html=True)
        st.download_button("Download comparison JSON",json.dumps(comp,indent=2),file_name="attdias_document_comparison.json",mime="application/json")

elif workspace == "How it works":
    st.markdown("<div class='section-head'><div><div class='kicker'>MODEL TRANSPARENCY</div><h2>What happens behind the scenes</h2><p>Two analysis tracks, three model components, one interpretable results workspace.</p></div></div>", unsafe_allow_html=True)
    a,b,c = st.columns(3)
    with a: st.markdown("<div class='feature-card'><div class='feature-num'>01</div><h3>Text patterns</h3><p>Fine-tuned DeBERTa scores text in chunks, then averages the class probabilities for a document-level output.</p><span class='feature-tag'>TEXT · CLASSIFICATION</span></div>", unsafe_allow_html=True)
    with b: st.markdown("<div class='feature-card'><div class='feature-num'>02</div><h3>Tabular signals</h3><p>Feature extraction checks statistical characteristics such as numeric distributions, digit patterns, duplicates and correlations.</p><span class='feature-tag'>DATA · FEATURE ANALYSIS</span></div>", unsafe_allow_html=True)
    with c: st.markdown("<div class='feature-card'><div class='feature-num'>03</div><h3>Statistical screening</h3><p>Generic statistical checks review missingness, duplicate rows, constant columns, rounding, digit heaping, outliers and correlations. Legacy trained tabular models are disabled.</p><span class='feature-tag'>ENSEMBLE · SCREENING</span></div>", unsafe_allow_html=True)
    st.info("Scores are indicators, not proof. A model can flag genuine material or miss generated/manipulated content. Human review and provenance remain important.")
elif workspace == "Results & exports":
    st.markdown("<div class='section-head'><div><div class='kicker'>SESSION RESULTS</div><h2>Analysis history & exports</h2><p>View the latest result from this app session and download its report.</p></div></div>", unsafe_allow_html=True)
    if "attdias_results" not in st.session_state:
        st.info("No analysis has been run in this session yet. Open Analyze files to get started.")
    else:
        st.success(f"Latest analysis: {st.session_state.get('attdias_filename','file')}")
        st.json(st.session_state["attdias_results"])

if "attdias_results" in st.session_state and workspace in ["Analyze files", "Results & exports"]:
    results = st.session_state["attdias_results"]
    st.markdown("<div class='results-header'><div><div class='kicker'>ANALYSIS COMPLETE</div><h2>Results overview</h2><p>File: "+str(st.session_state.get("attdias_filename","uploaded file"))+"</p></div><div class='result-state'><span class='live-dot'></span> MODEL OUTPUT READY</div></div>", unsafe_allow_html=True)
    if st.session_state.get("attdias_demo"):
        st.warning("Demo run: sample text only. This result is illustrative, not a model benchmark.")
    if "text" in results:
        t = results["text"]
        ai, human = t["ai_probability"], t["human_probability"]
        st.markdown("<div class='result-band'><div><span class='kicker'>TEXT CLASSIFIER OUTPUT</span><h3>"+t["label"]+"</h3><p>Document-level prediction · "+str(t["chunks"])+" segment(s) evaluated</p></div><div class='score-orb'><b>"+f"{ai:.0%}"+"</b><span>AI score</span></div></div>", unsafe_allow_html=True)
        k1,k2,k3,k4 = st.columns(4)
        k1.metric("AI probability", f"{ai:.1%}")
        k2.metric("Human probability", f"{human:.1%}")
        k3.metric("Segments analyzed", str(t["chunks"]))
        k4.metric("Model leaning", "AI" if ai >= .5 else "Human")
        st.markdown("<div class='viz-title'><div><h3>Class probability profile</h3><p>Side-by-side view of the model's two output classes.</p></div><span>01 / TEXT</span></div>", unsafe_allow_html=True)
        fig = px.bar(pd.DataFrame({"Class":["Human-written","AI-generated"],"Probability":[human,ai],"Class":["Human-written","AI-generated"]}), x="Class",y="Probability",color="Class",text=[f"{human:.1%}",f"{ai:.1%}"],color_discrete_map={"Human-written":"#5b8def","AI-generated":"#24c6a2"})
        fig.update_traces(textposition="outside",marker_line_width=0,hovertemplate="%{x}<br>Model output: %{y:.1%}<extra></extra>")
        fig.update_layout(template="plotly_dark",height=380,showlegend=False,paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font=dict(color="#cbd5e1",family="Inter,Arial"),margin=dict(l=20,r=20,t=25,b=35),yaxis=dict(range=[0,1.12],tickformat=".0%",gridcolor="#26364a",title="Probability"),xaxis=dict(title=None,showgrid=False))
        st.plotly_chart(fig,use_container_width=True)
        st.markdown("<div class='graph-reading'><b>How to read this</b><p>The taller bar is the class the model leans toward for this input. This is a probability output from the classifier—not a calibrated guarantee of authorship or accuracy.</p></div>",unsafe_allow_html=True)
        if len(t.get("chunk_probs",[])) > 1:
            chunks=t["chunk_probs"]
            chunkdf=pd.DataFrame({"Segment":[f"Part {i+1}" for i in range(len(chunks))],"AI probability":chunks})
            line=px.line(chunkdf,x="Segment",y="AI probability",markers=True)
            line.update_traces(line_color="#24c6a2",marker=dict(size=10,color="#5b8def"),hovertemplate="%{x}<br>AI score %{y:.1%}<extra></extra>")
            line.update_layout(template="plotly_dark",height=330,paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font=dict(color="#cbd5e1"),margin=dict(l=20,r=20,t=20,b=25),yaxis=dict(range=[0,1],tickformat=".0%",gridcolor="#26364a",title="AI probability"),xaxis=dict(showgrid=False))
            st.markdown("<div class='viz-title'><div><h3>Probability by text segment</h3><p>See whether the model output shifts across longer documents.</p></div><span>02 / TEXT</span></div>",unsafe_allow_html=True)
            st.plotly_chart(line,use_container_width=True)
            st.markdown("<div class='graph-reading'><b>How to read this</b><p>Segments with higher values lean more AI-like according to the model. A changing curve can indicate variation across a document; it does not identify a specific author or prove that a segment was generated.</p></div>",unsafe_allow_html=True)
    if "tabular" in results:
        t=results["tabular"]
        st.markdown("<div class='result-band'><div><span class='kicker'>TABULAR SCREENING</span><h3>"+str(t.get("verdict","Screening result"))+"</h3><p>Statistical anomaly screening · dataset-level summary</p></div><div class='score-orb blue-orb'><b>"+f"{float(t.get('final_score',0)):.0%}"+"</b><span>Combined score</span></div></div>",unsafe_allow_html=True)
        x1,x2,x3,x4=st.columns(4)
        x1.metric("Combined score",f'{float(t.get("final_score",0)):.1%}')
        x2.metric("Rows analyzed",f'{int(t.get("rows_analysed",0)):,}')
        x3.metric("Numeric columns",str(t.get("numeric_columns","N/A")))
        x4.metric("GRIM-style flags",f'{float(t.get("grim_fail_rate",0)):.1%}')
        indicator_rates=t.get("indicator_rates",{})
        if indicator_rates:
            ind_df=pd.DataFrame({"Indicator":list(indicator_rates.keys()),"Rate":list(indicator_rates.values())})
            fig=px.bar(ind_df,x="Indicator",y="Rate",text=[f"{v:.1%}" for v in ind_df["Rate"]],title="Statistical screening indicators")
            fig.update_traces(textposition="outside",marker_color="#24c6a2",marker_line_width=0)
            fig.update_layout(template="plotly_dark",height=390,paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font=dict(color="#cbd5e1"),margin=dict(l=20,r=20,t=35,b=90),yaxis=dict(range=[0,1.12],tickformat=".0%",gridcolor="#26364a",title="Indicator rate"),xaxis=dict(title=None,showgrid=False),xaxis_tickangle=-25)
            st.markdown("<div class='viz-title'><div><h3>Statistical screening indicators</h3><p>Rates describe patterns found in the file, not fabrication rates.</p></div><span>01 / DATA</span></div>",unsafe_allow_html=True)
            st.plotly_chart(fig,use_container_width=True)
        st.markdown("<div class='graph-reading'><b>How to read this</b><p>The score is a heuristic summary of indicators, not a calibrated probability or percentage of fabricated rows. Genuine data can trigger these checks.</p></div>",unsafe_allow_html=True)
        checks=[float(t.get("grim_fail_rate",0)),float(t.get("sprite_fail_rate",0))]
        fig2=px.bar(pd.DataFrame({"Check":["GRIM-style","SPRITE-style"],"Flag rate":checks}),x="Check",y="Flag rate",color="Check",text=[f"{v:.1%}" for v in checks],color_discrete_map={"GRIM-style":"#f59e0b","SPRITE-style":"#fb7185"})
        fig2.update_traces(textposition="outside",marker_line_width=0,hovertemplate="%{x}<br>Flag rate %{y:.1%}<extra></extra>")
        fig2.update_layout(template="plotly_dark",height=340,showlegend=False,paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font=dict(color="#cbd5e1"),margin=dict(l=20,r=20,t=20,b=30),yaxis=dict(range=[0,1.12],tickformat=".0%",gridcolor="#26364a",title="Flagged fraction"),xaxis=dict(title=None,showgrid=False))
        st.markdown("<div class='viz-title'><div><h3>Statistical check activity</h3><p>Fraction of numeric columns that triggered each check.</p></div><span>02 / DATA</span></div>",unsafe_allow_html=True)
        st.plotly_chart(fig2,use_container_width=True)
        st.markdown("<div class='graph-reading'><b>How to read this</b><p>Higher bars mean more numeric columns triggered the specified consistency check. These rates do not indicate the percentage of fabricated records and can also occur in genuine data.</p></div>",unsafe_allow_html=True)
        preview=st.session_state.get("attdias_table_preview")
        if preview is not None:
            st.markdown("<div class='viz-title'><div><h3>Dataset preview</h3><p>First 100 rows retained in this session for inspection.</p></div><span>DATA EXPLORER</span></div>",unsafe_allow_html=True)
            st.dataframe(preview,use_container_width=True,height=300)
            st.download_button("Download analyzed table as CSV",preview.to_csv(index=False).encode(),file_name="attdias_dataset_preview.csv",mime="text/csv")
            numeric_preview=preview.select_dtypes(include=["number"])
            if numeric_preview.shape[1] >= 2:
                st.markdown("<div class='viz-title'><div><h3>Numeric relationship map</h3><p>Pairwise correlation among numeric columns in the retained preview.</p></div><span>DATA EXPLORER</span></div>",unsafe_allow_html=True)
                corr=numeric_preview.corr(numeric_only=True)
                heat=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
                heat.update_layout(template="plotly_dark",paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font_color="#cbd5e1",height=max(360,min(650,70*corr.shape[0]+160)),coloraxis_colorbar=dict(title="Correlation"))
                st.plotly_chart(heat,use_container_width=True)
                st.markdown("<div class='graph-reading'><b>How to read this</b><p>Correlation ranges from −1 to +1. Values near +1 indicate variables tend to rise together, values near −1 indicate opposite movement, and values near 0 indicate weak linear association. Correlation does not establish causation or data authenticity.</p></div>",unsafe_allow_html=True)
            if numeric_preview.shape[1]:
                chosen_col=st.selectbox("Explore a numeric feature",numeric_preview.columns,key="attdias_feature_select")
                histfig=px.histogram(numeric_preview,x=chosen_col,marginal="box",nbins=30,title=f"Distribution of {chosen_col}")
                histfig.update_layout(template="plotly_dark",paper_bgcolor="#111b2b",plot_bgcolor="#111b2b",font_color="#cbd5e1",height=360)
                st.plotly_chart(histfig,use_container_width=True)
                st.markdown("<div class='graph-reading'><b>How to read this</b><p>The histogram shows the frequency distribution for the selected numeric column; the box plot summarizes spread and potential outliers. Unusual values are review signals, not automatic evidence of fabrication.</p></div>",unsafe_allow_html=True)
    st.markdown("<div class='responsible-note'><b>Keep context in the loop</b><p>Automated screening can produce false positives and false negatives. Review the source, provenance, and surrounding context before making decisions.</p></div>",unsafe_allow_html=True)
    with st.expander("File audit & session history", expanded=False):
        st.markdown("**Source fingerprint (SHA-256)**")
        st.code(st.session_state.get("attdias_sha256", "Hash unavailable"))
        st.caption("This hash identifies the exact bytes analyzed; it does not establish file origin or authenticity.")
        hist = st.session_state.get("attdias_history", [])
        if hist:
            st.dataframe(pd.DataFrame([{"Time":x["time"],"File":x["file"],"Tracks":", ".join(x["result"].keys())} for x in hist]),use_container_width=True)
    report={"project":"ATTDIAS","file":st.session_state.get("attdias_filename"),"sha256":st.session_state.get("attdias_sha256"),"results":results}
    try:
        pdf_bytes=build_pdf_report(st.session_state.get("attdias_filename","uploaded file"),results,st.session_state.get("attdias_table_shape"))
    except Exception as e:
        pdf_bytes=None
        st.warning(f"PDF export unavailable: {e}. Install a compatible ReportLab version.")
    st.markdown("<div class='export-panel'><div><div class='kicker'>TAKE YOUR RESULTS WITH YOU</div><h3>Export analysis report</h3><p>Save a formatted summary for sharing or documentation.</p></div></div>",unsafe_allow_html=True)
    d1,d2=st.columns(2)
    with d1:
        if pdf_bytes: st.download_button("↓  Download designed PDF report",pdf_bytes,file_name="ATTDIAS_Analysis_Report.pdf",mime="application/pdf",use_container_width=True)
    with d2: st.download_button("↓  Download full JSON output",json.dumps(report,indent=2),file_name="attdias_analysis_report.json",mime="application/json",use_container_width=True)

st.markdown("<div class='app-footer'>ATTDIAS <span>·</span> AI Text & Tabular Data Integrity Analysis System <span>·</span> Local model workspace</div>",unsafe_allow_html=True)
