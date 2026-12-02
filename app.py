"""
DermaSight AI - Explainable Skin-Lesion Decision Support
=========================================================
Run:  python app.py        (opens in your browser)

Pipeline: image + (age, sex, site) -> full ensemble
          (MobileNetV2 + ResNet-50 + InceptionV3 + metadata MLP)
          -> top-3 differential, Grad-CAM per CNN, referral guidance.

DECISION-SUPPORT TOOL ONLY - not a diagnostic device.
"""

import sys
from pathlib import Path

# `python app.py` -> start the Streamlit server. Under `streamlit run`, streamlit is
# already imported, so this block is skipped and the app itself runs.
if __name__ == "__main__" and "streamlit" not in sys.modules:
    import subprocess
    raise SystemExit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
        "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false",
        *sys.argv[1:]]))

import base64
import html
import io
import json
from datetime import datetime

import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

APP_NAME = "DermaSight AI"
APP_TAGLINE = "Explainable decision support for skin-lesion assessment"
APP_VERSION = "1.0"
DISCLAIMER = ("Decision-support tool - not a diagnosis. Results must be interpreted "
              "by a qualified clinician and never replace dermatological examination "
              "or histopathology.")
METRICS_JSON = ROOT / "results" / "full_ensemble_test_metrics.json"

st.set_page_config(page_title=f"{APP_NAME} | Skin Lesion Decision Support",
                   page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root{--navy:#0B2A4A;--teal:#0E9AA7;--ink:#1F2A37;--muted:#64748B;--line:#E2E8F0;}
#MainMenu, footer, header[data-testid="stHeader"]{visibility:hidden;height:0}
.block-container{padding-top:1.2rem;padding-bottom:5.5rem;max-width:1280px}
.brand{background:linear-gradient(120deg,#0B2A4A 0%,#124E78 60%,#0E9AA7 130%);
  border-radius:16px;padding:20px 28px;color:#fff;display:flex;align-items:center;
  justify-content:space-between;margin-bottom:14px}
.brand h1{margin:0;font-size:1.7rem;font-weight:700;letter-spacing:.3px;color:#fff}
.brand p{margin:2px 0 0;opacity:.85;font-size:.92rem}
.pill{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.35);
  border-radius:999px;padding:6px 14px;font-size:.78rem;white-space:nowrap}
.alert{border-radius:14px;padding:16px 20px;margin:6px 0 16px;border-left:8px solid}
.alert h3{margin:0 0 4px;font-size:1.12rem}
.alert ul{margin:6px 0 0 18px;padding:0;font-size:.9rem}
.alert.urgent{background:#FDECEA;border-color:#C62828;color:#7F1D1D}
.alert.refer{background:#FFF4E0;border-color:#E08A00;color:#7A4A00}
.alert.routine{background:#E8F5EE;border-color:#1B7F4B;color:#14532D}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 18px;
  margin-bottom:10px;box-shadow:0 1px 3px rgba(15,23,42,.05)}
.card.first{border:2px solid var(--teal)}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.rank{color:var(--muted);font-size:.75rem;font-weight:600;letter-spacing:.08em}
.dx{font-weight:650;color:var(--ink);font-size:1.02rem}
.pct{font-weight:700;color:var(--navy);font-size:1.25rem}
.bar{height:9px;background:#EEF2F6;border-radius:99px;margin-top:8px;overflow:hidden}
.bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,#0E9AA7,#124E78)}
.bar.mal>div{background:linear-gradient(90deg,#F59E0B,#C62828)}
.tag{display:inline-block;font-size:.68rem;font-weight:700;border-radius:6px;
  padding:2px 8px;margin-left:8px;text-transform:uppercase;letter-spacing:.05em}
.tag.malignant{background:#FDECEA;color:#B42318}.tag.premalignant{background:#FFF4E0;color:#B26A00}
.tag.benign{background:#E8F5EE;color:#1B7F4B}
.section{font-size:1.05rem;font-weight:700;color:var(--navy);margin:20px 0 6px;
  padding-bottom:6px;border-bottom:2px solid var(--line)}
.empty{text-align:center;padding:60px 20px;color:var(--muted);border:2px dashed var(--line);
  border-radius:16px;background:#FAFCFE}
.empty h3{color:var(--navy)}
.cam-cap{text-align:center;font-size:.82rem;color:var(--muted);margin-top:-4px}
.disclaimer{position:fixed;left:0;right:0;bottom:0;z-index:999;background:#0B2A4A;color:#fff;
  padding:9px 24px;font-size:.8rem;text-align:center;border-top:3px solid #E08A00}
.disclaimer b{color:#FFC857}
section[data-testid="stSidebar"]{background:#F4F8FB;border-right:1px solid var(--line)}
.stButton>button[kind="primary"]{background:var(--navy);border:0;border-radius:10px;
  font-weight:600;padding:.6rem 1rem}
.stButton>button[kind="primary"]:hover{background:var(--teal)}

/* Mobile-friendly layout */
@media (max-width: 640px) {
    .block-container {
        padding-left: 0.8rem;
        padding-right: 0.8rem;
        padding-top: 0.7rem;
    }

    .brand {
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
        padding: 16px;
    }

    .brand h1 {
        font-size: 1.35rem;
    }

    .pill {
        white-space: normal;
        font-size: 0.7rem;
    }

    .disclaimer {
        font-size: 0.65rem;
        padding: 7px 8px;
    }

    .section {
        font-size: 0.95rem;
    }
}

</style>
"""


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading models (first run only)...")
def get_engine():
    from src.inference.engine import DermaEngine
    return DermaEngine()


@st.cache_data(show_spinner=False, max_entries=16)
def cached_gradcam(_engine, image_bytes: bytes, class_idx: int):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    return _engine.gradcam_overlays(img, class_idx)


def to_b64(img: Image.Image, size=420) -> str:
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def prob_card(rank, code, name, kind, p):
    cls = "first" if rank == 1 else ""
    bar = "mal" if kind in ("malignant", "premalignant") else ""
    return (f'<div class="card {cls}"><div class="row"><span class="rank">#{rank} DIFFERENTIAL</span>'
            f'<span class="pct">{p:.1%}</span></div>'
            f'<div class="dx">{html.escape(name)}<span class="tag {kind}">{kind}</span></div>'
            f'<div class="bar {bar}"><div style="width:{max(p*100,1.5):.1f}%"></div></div></div>')


def build_report(case, pred, original, overlays, explained, arch_labels) -> str:
    a = pred.assessment
    rows = "".join(
        f"<tr><td>{i}</td><td>{html.escape(n)} ({c})</td><td>{k}</td><td>{p:.1%}</td></tr>"
        for i, (c, n, k, p) in enumerate(pred.top, 1))
    cams = "".join(
        f'<figure><img src="data:image/png;base64,{to_b64(img, 300)}"/>'
        f'<figcaption>{arch_labels[arch]}</figcaption></figure>'
        for arch, img in overlays.items())
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in a.reasons)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{APP_NAME} report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:28px auto;color:#1F2A37}}
h1{{color:#0B2A4A;margin-bottom:0}}.sub{{color:#64748B;margin-top:2px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}td,th{{border:1px solid #E2E8F0;padding:8px;text-align:left}}
th{{background:#F4F8FB}}.box{{background:#FFF4E0;border-left:6px solid #E08A00;padding:12px 16px;margin:14px 0}}
figure{{display:inline-block;margin:6px;text-align:center}}img{{border-radius:8px;max-width:100%}}
.dis{{font-size:.85rem;color:#7F1D1D;border:1px solid #C62828;padding:10px;margin-top:20px}}</style></head><body>
<h1>{APP_NAME} - Case Report</h1><p class="sub">{APP_TAGLINE} | Generated {datetime.now():%Y-%m-%d %H:%M}</p>
<table><tr><th>Case ID</th><th>Age</th><th>Sex</th><th>Location</th></tr>
<tr><td>{html.escape(case['case_id'] or '-')}</td><td>{case['age'] if case['age'] is not None else 'unknown'}</td>
<td>{case['sex']}</td><td>{case['location']}</td></tr></table>
<div class="box"><b>{html.escape(a.headline)}</b> (model confidence: {a.confidence})<ul>{reasons}</ul></div>
<h3>Differential diagnosis (top 3)</h3><table><tr><th>#</th><th>Diagnosis</th><th>Category</th><th>Probability</th></tr>{rows}</table>
<h3>Lesion image &amp; Grad-CAM (explaining: {html.escape(explained)})</h3>
<figure><img src="data:image/png;base64,{to_b64(original, 300)}"/><figcaption>Input</figcaption></figure>{cams}
<p class="dis"><b>Disclaimer:</b> {DISCLAIMER}</p></body></html>"""


# --------------------------------------------------------------- UI pieces

def sidebar_inputs(loc_options, sex_options):
    st.markdown('<div class="section">📤 Upload & Patient Details</div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**1. Upload skin-lesion image**")
        upload = st.file_uploader(
            "Choose an image from your phone or computer",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear, in-focus image. Dermoscopic images are preferred.",
            key="lesion_upload"
        )

        st.markdown("**2. Patient details**")

        case_id = st.text_input(
            "Case ID (optional)",
            placeholder="e.g. CASE-0042",
            help="Do not enter the patient's name.",
            key="case_id"
        )

        c1, c2 = st.columns([3, 2])
        age_val = c1.number_input(
            "Age",
            min_value=0,
            max_value=110,
            value=50,
            key="patient_age"
        )
        age_unknown = c2.checkbox(
            "Age unknown",
            value=False,
            key="age_unknown"
        )

        sex = st.selectbox(
            "Sex",
            sex_options,
            format_func=str.capitalize,
            key="patient_sex"
        )

        loc = st.selectbox(
            "Lesion location",
            sorted(loc_options),
            format_func=str.title,
            key="lesion_location"
        )

        st.caption(
            "Model trained on HAM10000 (dermoscopic images). "
            "Smartphone or non-dermoscopic photos are outside "
            "its training distribution."
        )

        run = st.button(
            "🔬 Analyze Lesion",
            type="primary",
            width="stretch",
            disabled=upload is None,
            key="analyze_lesion"
        )

    case = {
        "case_id": case_id.strip(),
        "age": None if age_unknown else int(age_val),
        "sex": sex,
        "location": loc
    }

    return upload, case, run


def render_alert(a):
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in a.reasons)
    icon = {"urgent": "🚨", "refer": "⚠️", "routine": "✅"}[a.level]
    st.markdown(f'<div class="alert {a.level}"><h3>{icon} {html.escape(a.headline)}</h3>'
                f'<div>Model confidence: <b>{a.confidence}</b></div><ul>{reasons}</ul></div>',
                unsafe_allow_html=True)


def tab_analysis(engine_mod, engine, upload, case, run):
    if run and upload is not None:
        raw = upload.getvalue()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        with st.spinner("Running ensemble inference..."):
            pred = engine.predict(img, case["age"], case["sex"], case["location"])
        st.session_state["result"] = dict(raw=raw, case=case, pred=pred)

    res = st.session_state.get("result")
    if not res:
        st.markdown('<div class="empty"><h3>No case analysed yet</h3>'
                    '<p>Upload a lesion image, enter patient details in the sidebar,<br>'
                    'then click <b>Analyze lesion</b>.</p></div>', unsafe_allow_html=True)
        return

    pred, case, raw = res["pred"], res["case"], res["raw"]
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    render_alert(pred.assessment)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown('<div class="section">Lesion image</div>', unsafe_allow_html=True)
        st.image(img, width="stretch")
        cid = f"{html.escape(case['case_id'])} - " if case["case_id"] else ""
        age_txt = f"{case['age']} y" if case["age"] is not None else "age unknown"
        st.caption(f"{cid}{age_txt}, {case['sex']}, {case['location']}")
        for w in engine_mod.image_quality_warnings(img):
            st.warning(w)
    with right:
        st.markdown('<div class="section">Top-3 differential diagnosis</div>',
                    unsafe_allow_html=True)
        for i, (code, name, kind, p) in enumerate(pred.top, 1):
            st.markdown(prob_card(i, code, name, kind, p), unsafe_allow_html=True)
        st.caption(f"Combined malignant / premalignant probability: "
                   f"**{pred.malignant_mass:.1%}**  |  Image models agree: "
                   f"**{'yes' if pred.models_agree else 'no'}**")

    # ---- Grad-CAM
    st.markdown('<div class="section">Why did the model decide this? (Grad-CAM)</div>',
                unsafe_allow_html=True)
    opts = {f"{n} ({c})": c for c, n, _k, _p in pred.top}
    choice = st.radio("Explain differential", list(opts), horizontal=True,
                      label_visibility="collapsed")
    class_idx = engine_mod.CLASS_NAMES.index(opts[choice])
    with st.spinner("Generating heatmaps..."):
        overlays = cached_gradcam(engine, raw, class_idx)
    cols = st.columns(3)
    for col, arch in zip(cols, engine_mod.CNN_ARCHITECTURES):
        own = engine_mod.CLASS_NAMES[int(pred.member_probs[arch].argmax())]
        own_p = float(pred.member_probs[arch].max())
        col.image(overlays[arch], width="stretch")
        col.markdown(f'<div class="cam-cap"><b>{engine_mod.ARCH_LABELS[arch]}</b><br>'
                     f'own top-1: {own} ({own_p:.0%})</div>', unsafe_allow_html=True)
    st.caption("Warm colours (red/yellow) = regions that pushed the model towards the "
               "selected diagnosis; cool colours (blue) = little influence. Heatmaps show "
               "where the model looked, not proof that it reasoned correctly.")

    # ---- details + export
    with st.expander("Model-by-model probabilities"):
        import pandas as pd
        table = {engine_mod.ARCH_LABELS.get(k, "Metadata (age/sex/site)"):
                 (v * 100).round(1) for k, v in pred.member_probs.items()}
        table["ENSEMBLE"] = (pred.probs * 100).round(1)
        df = pd.DataFrame(table, index=engine_mod.CLASS_NAMES).T
        st.dataframe(df.style.format("{:.1f}%").background_gradient(cmap="Blues", axis=None),
                     width="stretch")
    report = build_report(case, pred, img, overlays, choice, engine_mod.ARCH_LABELS)
    st.download_button("⬇ Download case report (HTML)", report.encode("utf-8"),
                       file_name=f"{APP_NAME.replace(' ', '_')}_{case['case_id'] or 'case'}.html",
                       mime="text/html")


def tab_performance():
    st.markdown('<div class="section">Ensemble performance on held-out test set</div>',
                unsafe_allow_html=True)
    if not METRICS_JSON.exists():
        st.info("Run `python src/evaluation/evaluate_full_ensemble.py` to generate metrics.")
        return
    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    m = data.get("metrics", data)
    c = st.columns(4)
    for col, (label, key) in zip(c, [("Accuracy", "accuracy"),
                                     ("Balanced accuracy", "balanced_accuracy"),
                                     ("Macro F1", "macro_f1"),
                                     ("Malignant avg recall", "malignant_avg_recall")]):
        if key in m:
            col.metric(label, f"{m[key]*100:.1f}%")
    if "per_class" in m:
        import pandas as pd
        df = pd.DataFrame(m["per_class"]).T[["precision", "recall", "f1", "support"]]
        df[["precision", "recall", "f1"]] *= 100
        st.dataframe(df.style.format({"precision": "{:.1f}%", "recall": "{:.1f}%",
                                      "f1": "{:.1f}%", "support": "{:.0f}"}),
                     width="stretch")
    st.caption("HAM10000 is heavily imbalanced (nevus ~67%), so balanced accuracy and "
               "per-class recall are more informative than overall accuracy. Sensitivity "
               "for melanoma / BCC / AKIEC is the clinically critical column.")


def tab_about():
    st.markdown(f"""
<div class="section">How it works</div>

1. **Four-member ensemble** - MobileNetV2, ResNet-50 and InceptionV3 analyse the image;
   a small neural network analyses age, sex and body site. Their class probabilities are averaged (soft voting).
2. **Differential diagnosis** - the three most probable classes are shown, like a clinician's differential.
3. **Grad-CAM** - highlights the image regions that drove each CNN's decision.
4. **Referral guidance** - flags malignant-class signals, low confidence, or disagreement between models.

<div class="section">Limitations - please read</div>

- Trained on **HAM10000** (about 10k dermoscopic images, 7 classes). Other lesion types, skin tones,
  devices or non-dermoscopic photos may perform poorly and are not validated.
- Confidence / referral thresholds are **heuristic and not calibrated**; they err towards referral.
- A "benign" leading class is **never** proof of benignity. Change, bleeding, asymmetry or doctor concern
  override any model output.
- Not a medical device; not cleared or approved by any regulator. Do not enter patient names.
""", unsafe_allow_html=True)


# --------------------------------------------------------------------- main

def main():
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        f'<div class="brand"><div><h1>🔬 {APP_NAME}</h1>'
        f'<p>{APP_TAGLINE}</p></div>'
        f'<span class="pill">Decision-support only | v{APP_VERSION}</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="disclaimer"><b>⚠ Decision-support tool - not a diagnosis.</b> '
        f'Always confirm with clinical examination / dermoscopy / histopathology.</div>',
        unsafe_allow_html=True
    )

    try:
        from src.inference import engine as engine_mod
        engine = get_engine()
    except FileNotFoundError as e:
        st.error(f"Model loading failed:\n\n{e}")
        st.stop()

    # Inputs are now on the main page instead of the sidebar.
    upload, case, run = sidebar_inputs(
        engine_mod.LOCALIZATION_CATEGORIES,
        engine_mod.SEX_CATEGORIES
    )

    st.caption(f"Compute device: {engine.device}")

    t1, t2, t3 = st.tabs([
        "🩺 Analysis",
        "📊 Model performance",
        "ℹ️ About & limitations"
    ])

    with t1:
        tab_analysis(engine_mod, engine, upload, case, run)

    with t2:
        tab_performance()

    with t3:
        tab_about()


main()
