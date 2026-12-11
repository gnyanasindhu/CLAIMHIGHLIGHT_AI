# ClaimHighlight AI – AI-Powered Vehicle Damage Detection

An end-to-end, AI-assisted computer vision application designed to automate vehicular damage detection, bounding-box annotation review, audit trail persistence, and professional PDF inspection reporting.

---

## 1. Project Overview

**ClaimHighlight AI** is an intelligent visual inspection platform developed for automotive insurers, fleet operators, car rental services, and collision repair centers. Powered by a fine-tuned **Ultralytics YOLO11s** deep learning model, the application automatically locates and classifies exterior vehicle damage from photos, providing adjusters and inspectors with an interactive dashboard, tabular confidence telemetry, persistent inspection logs, and downloadable PDF reports.

---

## 2. Problem Statement

Manual vehicle inspection for insurance claims and fleet handovers is traditionally:
- **Subjective & Inconsistent:** Different adjusters estimate damage severity and affected panels differently.
- **Time-Consuming:** Processing physical documentation, manual photo marking, and claim approval backlogs can take days or weeks.
- **Error-Prone:** Small scratches, hairline cracks, or damaged lamp housings can easily be missed in standard photographs, leading to supplemental claims and repair disputes.

---

## 3. Objectives

- **Automated Detection:** Accurately identify and locate vehicle damage across six distinct categories using state-of-the-art object detection.
- **Human-in-the-Loop Review:** Empower adjusters with an interactive confidence threshold filter and inspector notes interface.
- **Standardized Reporting:** Instantly generate clean, audit-ready PDF reports with side-by-side original and annotated imagery.
- **Audit Logging:** Maintain a lightweight, local SQLite database tracking historical inspections, timestamps, and detection summaries.

---

## 4. Technologies Used

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning Framework** | [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [PyTorch](https://pytorch.org/) (CPU/CUDA compatible), Torchvision |
| **Frontend UI** | [Streamlit](https://streamlit.io/) (Custom CSS styling, responsive layout, interactive widgets) |
| **Data Processing & Serialization** | [Pandas](https://pandas.pydata.org/), [PyArrow](https://arrow.apache.org/docs/python/), [NumPy](https://numpy.org/) |
| **Computer Vision & Image Handling** | [OpenCV](https://opencv.org/) (headless), [Pillow (PIL)](https://python-pillow.org/) |
| **Report Generation** | [ReportLab](https://www.reportlab.com/) (Dynamic PDF rendering with tables and image flowables) |
| **Database** | [SQLite3](https://www.sqlite.org/) (Zero-configuration local relational database) |

---

## 5. YOLO11s Model Architecture

The core detector uses **YOLO11s** (YOLO11 Small), the latest generation of real-time object detection models by Ultralytics:

- **Backbone & Neck:** Enhanced C3k2 building blocks and Spatial Pyramid Pooling - Fast (SPPF) providing high feature representational capacity with low computational overhead.
- **Detection Head:** Decoupled anchor-free detection head separating bounding-box regression from class prediction.
- **Input Resolution:** 640 × 640 pixels with automated letterbox resizing.
- **Optimizer:** AdamW (`lr0 = 0.001`, `lrf = 0.01`, `weight_decay = 0.0005`, `momentum = 0.937`).
- **Hardware Acceleration:** Native CPU inference fallback and CUDA GPU acceleration support.

---

## 6. Six Vehicle Damage Categories

The model is trained to recognize six mutually exclusive damage classes:

1. **Dent:** Surface depressions or indentations in sheet metal or exterior body panels.
2. **Scratch:** Linear surface abrasions penetrating clear coat, paint, or primer.
3. **Crack:** Structural fractures and fissures across bumpers, grilles, or composite panels.
4. **Glass Shatter:** Webbing fractures, cracks, or punctures across windshields, windows, and mirrors.
5. **Lamp Broken:** Physical cracks, shattered lenses, or broken assemblies on headlights, taillights, or turn indicators.
6. **Tire Flat:** Deflated, punctured, deformed, or blown-out tires.

---

## 7. Dataset Information

- **Dataset:** Fine-tuned on the **CarDD (Car Damage Dataset)**, a benchmark dataset for automotive visual damage analysis.
- **Annotations:** Bounding boxes normalized in YOLO format (`class_id x_center y_center width height`).
- **Data Augmentations:** Multi-scale jitter, horizontal flip (`p=0.5`), mosaic augmentation (`p=0.5`), and random erasing (`p=0.4`) to ensure robustness across lighting, angles, and vehicle colors.

---

## 8. Model Evaluation Metrics

*Verified evaluation results from 100-epoch training run (`yolo11s_cardd_baseline`):*

| Metric | Score |
| :--- | :--- |
| **Precision (B)** | **78.61%** (`0.78605`) |
| **Recall (B)** | **67.55%** (`0.67549`) |
| **mAP @ 50 (B)** | **71.70%** (`0.71700`) |
| **mAP @ 50–95 (B)** | **54.49%** (`0.54493`) |
| **Validation Box Loss** | `1.3670` |
| **Validation Class Loss** | `1.3187` |
| **Validation DFL Loss** | `1.5543` |
| **Total Checkpoint Size** | `18.28 MB` (`best.pt`) |

---

## 9. Project Folder Structure

```text
ClaimHighlight-AI/
├── .gitignore               # Clean Git exclusions (caches, logs, PII, uploads)
├── README.md                # Project documentation and setup guide
├── requirements.txt         # Pinned dependency definitions
├── test_car.jpeg            # Sample test vehicle image for quick verification
│
├── backend/                 # Backend model wrapper module
│   └── detector.py          # VehicleDamageDetector class
│
├── config/                  # Configuration files
│   └── class_names.json     # Ordered mapping of detection damage classes
│
├── database/                # SQLite database directory
│   ├── .gitkeep             # Git placeholder
│   └── inspections.db       # Local SQLite storage (gitignored)
│
├── frontend/                # Streamlit user interface
│   ├── README.md            # Frontend notes
│   ├── app.py               # Streamlit application entry point
│   ├── styles.css           # Custom CSS stylesheet
│   └── assets/              # Static UI assets
│       ├── hero_car.svg     # Landing page vector graphic
│       └── logo.svg         # Application logo
│
├── models/                  # Trained YOLO checkpoints (<100MB)
│   ├── README.md            # Weights documentation
│   ├── best.pt              # Best validation fitness checkpoint (18.28 MB)
│   └── last.pt              # Final epoch checkpoint (18.28 MB)
│
├── outputs/                 # Evaluation and temporary export outputs (gitignored)
│   └── .gitkeep             # Git placeholder
│
├── src/                     # Core application modules
│   ├── __init__.py          # Package initialization
│   ├── database.py          # SQLite database connection and operations
│   ├── detector.py          # YOLO inference and PIL annotation pipeline
│   └── reports.py           # ReportLab PDF report generation
│
├── storage/                 # Runtime application storage (gitignored)
│   ├── reports/             # Generated PDF inspection reports
│   ├── results/             # Saved annotated prediction images
│   └── uploads/             # Raw user-uploaded vehicle photos
│
└── tests/                   # Test utilities and sample assets
    └── sample_images/
        └── test_car.jpg     # Verification test image
```

---

## 10. Installation Instructions

### Prerequisites
- Python **3.10**, **3.11**, or **3.12** (64-bit)
- Git (optional, for version control)

### Step 1: Clone or Extract the Project
```bash
git clone https://github.com/<your-username>/ClaimHighlight-AI.git
cd ClaimHighlight-AI
```

### Step 2: Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 11. Application Execution Instructions

From the root project directory:

```bash
streamlit run frontend/app.py
```

Once started, open your web browser and navigate to:
👉 **`http://localhost:8501`**

---

## 12. Image Upload and Detection Workflow

```mermaid
flowchart LR
    A["Upload Image (JPG/PNG/WEBP)"] --> B["Configure Confidence (0.10 - 0.90)"]
    B --> C["YOLO11s Inference Engine"]
    C --> D["Bounding Box Annotation"]
    C --> E["Tabular Detections & Coordinates"]
    D --> F["Side-by-Side Review"]
    E --> F
    F --> G["Add Inspector Notes"]
    G --> H["Save to SQLite History"]
    H --> I["Download Audit PDF Report"]
```

1. **Dashboard:** Displays high-level analytics (inspections saved, regions flagged, model health status).
2. **Inspection:** Upload an exterior car photograph. Adjust the confidence threshold slider (default `0.25`).
3. **Detection Review:** The system displays side-by-side original and annotated images, alongside a structured table showing damage category, confidence percentage, and bounding-box coordinates.

---

## 13. Inspection History and Report Generation

- **Persistent Logging:** Each inspection is assigned a unique 10-character identifier (`UUID`) and saved to `database/inspections.db` with timestamps, file paths, JSON-encoded detections, and inspector comments.
- **PDF Report Generation:** Click **"Download inspection report"** to compile a publication-grade PDF containing:
  - Document header with unique Inspection ID and timestamp.
  - Disclaimer noting AI assistance and the necessity of human review.
  - Side-by-side high-resolution original and annotated images.
  - Complete tabular summary of flagged damage regions.
  - Formatted inspector notes and audit metadata.

---

## 14. Current Limitations and Future Enhancements

### Current Limitations
- **2D Visual Inference Only:** Detects visible exterior surface damage; cannot assess internal structural, frame, mechanical, or electrical damage.
- **Lighting & Angle Sensitivity:** Obscured surfaces, extreme reflections, heavy mud/dirt, or low-resolution images may degrade confidence.
- **Non-Financial Tool:** Provides visual evidence and annotation aids; does not estimate repair labor rates or parts replacement costs.

### Future Roadmap
- [ ] **Instance Segmentation:** Upgrade to YOLO11-seg to produce pixel-level damage masks for precise surface area estimation.
- [ ] **Automated Parts Localization:** Integrate multi-task classification to identify the specific vehicle panel (e.g., *Front Bumper*, *Rear Quarter Panel*).
- [ ] **Cost Estimation Engine:** Connect with industry part catalogues and insurance repair cost estimating APIs.
- [ ] **Cloud Deployment:** Streamlit Community Cloud and Docker container packaging with cloud storage (AWS S3 / Google Cloud Storage) support.

---

## 15. License & Responsible Use

This software is developed strictly as an inspection and annotation aid for professional adjusters and qualified personnel. All AI-generated bounding boxes and classifications must be verified by a human expert before making consequential insurance, financial, or repair decisions.
