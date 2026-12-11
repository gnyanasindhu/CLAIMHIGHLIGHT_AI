# ClaimHighlight AI – Frontend

Streamlit UI (dark sidebar, hero landing, Dashboard / Inspection / About).
It reuses `../src` (detector, database, reports) unchanged.

Place this `frontend/` folder inside your `ClaimHighlight-AI/` project (next to `src/`, `models/`, `storage/`), then run from the project root:

    pip install -r requirements.txt
    streamlit run frontend/app.py

Requires Streamlit >= 1.39 (container keys, vertical alignment).
Files: `app.py` (pages/logic), `styles.css` (theme), `assets/` (logo + hero SVGs).
