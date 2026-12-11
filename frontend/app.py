"""ClaimHighlight AI – frontend (Streamlit).

Run from the project root:
    streamlit run frontend/app.py

This file only handles the user interface. All detection, database and PDF logic
is reused, unchanged, from the ../src package.
"""
import base64
import html
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

FRONTEND = Path(__file__).resolve().parent
ROOT = FRONTEND.parent
sys.path.insert(0, str(ROOT))

from src.database import connect, init_db, list_inspections, save_inspection  # noqa: E402
from src.detector import load_detector, run_detection  # noqa: E402
from src.reports import create_pdf_report  # noqa: E402

UPLOADS = ROOT / "storage" / "uploads"
RESULTS = ROOT / "storage" / "results"
REPORTS = ROOT / "storage" / "reports"
WEIGHTS = ROOT / "models" / "best.pt"
for p in (UPLOADS, RESULTS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="ClaimHighlight AI", page_icon="🚗", layout="wide",
                   initial_sidebar_state="expanded")
init_db()


# ---------------------------------------------------------------- helpers
def data_uri(path: Path, mime: str = "image/svg+xml") -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


LOGO = data_uri(FRONTEND / "assets" / "logo.svg")
HERO_CAR = data_uri(FRONTEND / "assets" / "hero_car.svg")

st.markdown(f"<style>{(FRONTEND / 'styles.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

st.session_state.setdefault("page", "Dashboard")
st.session_state.setdefault("inspection", None)

NAV = [("Dashboard", "▦  Dashboard"), ("Inspection", "◎  Inspection"),
       ("History", "◷  Inspection History"), ("About", "ⓘ  About")]


def go(page: str):
    st.session_state.page = page


def esc(v) -> str:
    return html.escape(str(v))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="brand"><img src="{LOGO}"/><span>ClaimHighlight AI</span></div>',
                unsafe_allow_html=True)
    for key, label in NAV:
        st.button(label, key=f"nav_{key}", use_container_width=True,
                  type="primary" if st.session_state.page == key else "secondary",
                  on_click=go, args=(key,))
    ok = WEIGHTS.exists()
    st.markdown(
        f'<div class="model-pill"><b>Model status</b>'
        f'<span class="dot {"ok" if ok else "warn"}"></span>'
        f'{"Weights found" if ok else "Weights not installed"}</div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------- pages
def page_dashboard():
    with st.container(key="hero"):
        left, right = st.columns([1, 1.05], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                f'<div class="hero-logo"><img src="{LOGO}"/><span>ClaimHighlight AI</span></div>'
                '<div class="hero-title">AI-Powered Vehicle<br>Damage Detection</div>'
                '<div class="hero-sub">Inspect. Analyze. Claim with Confidence.</div>',
                unsafe_allow_html=True)
            st.button("Start Inspection  →", key="start", type="primary",
                      on_click=go, args=("Inspection",))
        with right:
            st.markdown(f'<img class="hero-car" src="{HERO_CAR}" alt="Vehicle"/>',
                        unsafe_allow_html=True)

    rows = list_inspections()
    total_det = sum(r["Detection count"] for r in rows)
    c1, c2, c3 = st.columns(3)
    for col, label, value, note in [
        (c1, "Inspections saved", len(rows), "Stored in local database"),
        (c2, "Regions flagged", total_det, "Across all saved inspections"),
        (c3, "Detection model", "Ready" if WEIGHTS.exists() else "Not installed",
         "models/best.pt" if WEIGHTS.exists() else "Add best.pt to enable detection"),
    ]:
        col.markdown(f'<div class="card"><div class="stat-label">{label}</div>'
                     f'<div class="stat-value">{esc(value)}</div>'
                     f'<div class="stat-note">{esc(note)}</div></div>', unsafe_allow_html=True)


def run_inspection(image: Image.Image, filename: str, conf: float):
    ident = uuid.uuid4().hex[:10]
    original_path = UPLOADS / f"{ident}_{Path(filename).name}"
    image.save(original_path)
    state = {"id": ident, "image": image, "original_path": original_path,
             "annotated": None, "detections": [], "result_path": None,
             "status": None, "pdf": None, "saved": False}
    model, status = load_detector(WEIGHTS)
    if model is None:
        state["status"] = status
    else:
        with st.spinner("Analysing image..."):
            result = run_detection(model, image, conf)
        result_path = RESULTS / f"{ident}_annotated.jpg"
        result["annotated"].save(result_path)
        state.update(annotated=result["annotated"], detections=result["detections"],
                     result_path=result_path)
    st.session_state.inspection = state


def page_inspection():
    st.markdown('<div class="page-title">New inspection</div>'
                '<div class="page-sub">Upload a vehicle photo, run detection, review the regions and save a report.</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        uploaded = st.file_uploader("Upload a car image", type=["jpg", "jpeg", "png", "webp"])
    with right:
        conf = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25, 0.05)
        st.caption("Lower values flag more regions; higher values flag fewer, more certain ones.")

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        cur = st.session_state.inspection
        if cur is None:
            st.image(image, caption="Original image", use_container_width=True)
        if st.button("Run damage detection", type="primary"):
            run_inspection(image, uploaded.name, conf)
            st.rerun()

    s = st.session_state.inspection
    if not s:
        return

    st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
    if s["annotated"] is None:
        st.warning(s["status"])
        st.info("The image was saved, but no AI detections were generated. Train a damage model "
                "and place its best.pt file in models/.")
        st.image(s["image"], caption="Original image", use_container_width=True)
        return

    n = len(s["detections"])
    st.success(f"Detection complete. {n} candidate region(s) found.")
    a, b = st.columns(2, gap="large")
    a.image(s["image"], caption="Original", use_container_width=True)
    b.image(s["annotated"], caption="AI annotations", use_container_width=True)

    if s["detections"]:
        df = pd.DataFrame(s["detections"])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No regions exceeded the selected confidence threshold.")
    st.caption("Review all predictions. Model confidence is not a guarantee that a region is damage.")

    note = st.text_area("Inspector notes (optional)", key="notes")
    if st.button("Save inspection", type="primary", disabled=s["saved"]):
        save_inspection(s["id"], str(s["original_path"].relative_to(ROOT)),
                        str(s["result_path"].relative_to(ROOT)), s["detections"], note)
        pdf_path = REPORTS / f"{s['id']}_report.pdf"
        create_pdf_report(pdf_path, s["image"], s["annotated"], s["detections"], note, s["id"])
        s["pdf"] = pdf_path
        s["saved"] = True
        st.rerun()
    if s["saved"] and s["pdf"]:
        st.success("Inspection and PDF report saved.")
        st.download_button("Download PDF report", s["pdf"].read_bytes(),
                           file_name=s["pdf"].name, mime="application/pdf")


def get_report(row) -> Path | None:
    """Return the saved PDF for an inspection, regenerating it from the database if missing."""
    pdf = REPORTS / f"{row['ID']}_report.pdf"
    if pdf.exists():
        return pdf
    try:
        with connect() as con:
            rec = con.execute("SELECT original_path, annotated_path, detections_json, notes "
                              "FROM inspections WHERE id=?", (row["ID"],)).fetchone()
        orig, ann = ROOT / rec[0], ROOT / rec[1]
        if not (orig.exists() and ann.exists()):
            return None
        create_pdf_report(pdf, Image.open(orig).convert("RGB"), Image.open(ann).convert("RGB"),
                          json.loads(rec[2] or "[]"), rec[3], row["ID"])
        return pdf
    except Exception:
        return None


def page_history():
    st.markdown('<div class="page-title">Inspection History</div>'
                '<div class="page-sub">All saved inspections, their detected regions, notes and PDF reports.</div>',
                unsafe_allow_html=True)
    rows = list_inspections()
    total_det = sum(r["Detection count"] for r in rows)
    c1, c2 = st.columns(2)
    for col, label, value, note in [
        (c1, "Inspections saved", len(rows), "Stored in local database"),
        (c2, "Candidate regions detected", total_det, "Across all saved inspections"),
    ]:
        col.markdown(f'<div class="card"><div class="stat-label">{label}</div>'
                     f'<div class="stat-value">{esc(value)}</div>'
                     f'<div class="stat-note">{esc(note)}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Saved inspections</div>', unsafe_allow_html=True)
    if not rows:
        st.markdown('<div class="card"><p>No inspections have been saved yet. Click '
                    '<b>Inspection</b> in the sidebar to analyse your first vehicle image.</p></div>',
                    unsafe_allow_html=True)
        return
    for r in rows:
        with st.container(key=f"hist_{r['ID']}"):
            a, b, c, d, e = st.columns([1.1, 1.5, 0.9, 2, 1.9], vertical_alignment="center")
            a.markdown(f'<div class="stat-label">Inspection ID</div><b>{esc(r["ID"])}</b>', unsafe_allow_html=True)
            b.markdown(f'<div class="stat-label">Created</div>{esc(r["Created"].replace("T", " "))}', unsafe_allow_html=True)
            c.markdown(f'<div class="stat-label">Regions</div><span class="badge">{esc(r["Detection count"])}</span>',
                       unsafe_allow_html=True)
            d.markdown(f'<div class="stat-label">Inspector notes</div>{esc(r["Notes"] or "—")}', unsafe_allow_html=True)
            pdf = get_report(r)
            if pdf:
                e.download_button("Download PDF Report", pdf.read_bytes(), file_name=pdf.name,
                                  mime="application/pdf", key=f"dl_{r['ID']}")
            else:
                e.caption("Report unavailable")


def page_about():
    st.markdown('<div class="page-title">About ClaimHighlight AI</div>'
                '<div class="page-sub">AI-assisted visual car-damage inspection and annotation.</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""<div class="card"><h3>Setup</h3>
<div class="step"><div class="n">1</div><div><b>Create a virtual environment</b><span>python -m venv .venv</span></div></div>
<div class="step"><div class="n">2</div><div><b>Install packages</b><span>pip install -r requirements.txt</span></div></div>
<div class="step"><div class="n">3</div><div><b>Add your model</b><span>Place trained YOLO weights at models/best.pt</span></div></div>
<div class="step"><div class="n">4</div><div><b>Run the app</b><span>streamlit run frontend/app.py</span></div></div>
<div class="step"><div class="n">5</div><div><b>Inspect</b><span>Upload an image, review predictions, add notes, save a PDF</span></div></div>
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card"><h3>Responsible use</h3>
<p>This is a visual inspection aid, <b>not</b> an insurance decision system. It does not
determine cause, date, authenticity, liability or repair cost.</p>
<ul><li>A human should review every prediction.</li>
<li>Confidence scores are not guarantees.</li>
<li>Keep the original images; annotated images are extra outputs.</li></ul></div>""",
                    unsafe_allow_html=True)


{"Dashboard": page_dashboard, "Inspection": page_inspection,
 "History": page_history, "About": page_about}[
    st.session_state.page]()