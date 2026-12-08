"""RoseVision AI: the existing local Streamlit application, using frozen models."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import html
import io
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from inference import ModelService, check_assets, validate_image
from project_data import dashboard_data
from performance_pages import render_performance
from research_pages import render_architecture

PINK = "#D63384"
COLORS = {"normal": "#16A34A", "benign": "#F59E0B", "malignant": "#DC2626"}
PAGES = ["Dashboard", "AI Analysis", "Model Performance", "Model Architecture"]
DISCLAIMER = ("This application is an academic research prototype and is not intended "
              "for clinical diagnosis or medical decision-making.")
RIBBON = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="48" height="48" aria-label="Pink awareness ribbon"><path d="M22 8C26 2 38 2 42 8c7 10 0 23-5 31l14 18-11 5-12-19C19 28 14 18 22 8Z" fill="#D63384"/><path d="M42 8C38 2 26 2 22 8c-4 6 1 14 5 20l6 9-12 25-11-5 15-25c7-12 13-19 17-24Z" fill="#EC4899"/><path d="M25 10c3-4 11-4 14 0l-7 12Z" fill="#FFF5F8"/></svg>'''

st.set_page_config(page_title="RoseVision AI · Breast Ultrasound Intelligence",
                   page_icon="🎗️", layout="wide", initial_sidebar_state="expanded")
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [PINK, "#AD1457", "#F9A8D4", "#64748B", "#EC4899"]
st.markdown('''<style>
 html,body,[class*="css"] {font-family:Inter,"Segoe UI",sans-serif;}
 .stApp {background:#FFF5F8;color:#252334;}
 .block-container {max-width:1440px;padding:2rem 2.6rem 2rem;}
 h1 {font-size:2.55rem!important;font-weight:780!important;letter-spacing:-.055em;line-height:1.12!important;}
 h2 {font-size:1.65rem!important;font-weight:730!important;letter-spacing:-.035em;}
 h3 {font-size:1.12rem!important;font-weight:700!important;}
 [data-testid="stSidebar"] {background:white;border-right:1px solid #F4DDE9;}
 [data-testid="stSidebar"]>div:first-child {padding-top:1.7rem;}
 [data-testid="stSidebar"] [role="radiogroup"] {gap:.2rem;}
 [data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.48rem .45rem;border-radius:9px;transition:background .18s;}
 [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#FCE7F3;color:#AD1457;font-weight:650;}
 [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#FFF5F8;}
 .brand {display:flex;align-items:center;gap:.65rem;margin-bottom:1.8rem;}
 .brand strong {font-size:1.45rem;letter-spacing:-.045em;color:#AD1457;}
 .brand small {display:block;color:#64748B;font-size:.65rem;letter-spacing:.1em;}
 .eyebrow {color:#AD1457;font-size:.69rem;letter-spacing:.17em;font-weight:750;margin-bottom:.7rem;}
 .hero {background:linear-gradient(115deg,#fff 15%,#FCE7F3 100%);border:1px solid #F4DDE9;border-radius:22px;padding:2.3rem 2.6rem;margin-bottom:1.4rem;box-shadow:0 6px 25px #AD145707;}
 .hero h1 {max-width:800px;margin:0 0 .7rem;}
 .hero p {color:#64748B;max-width:760px;font-size:1.02rem;margin:0;line-height:1.7;}
 .tag {display:inline-block;font-size:.73rem;font-weight:650;color:#AD1457;background:#fff;border:1px solid #F4DDE9;border-radius:50px;padding:.25rem .7rem;margin:1.1rem .4rem 0 0;}
 .feature {height:148px;background:#fff;border:1px solid #F4DDE9;border-radius:16px;padding:1.3rem;margin:.2rem 0;box-shadow:0 4px 18px #AD145704;transition:transform .18s;}
 .feature:hover {transform:translateY(-2px);}
 .feature b {font-size:1rem;color:#AD1457;}.feature p {font-size:.86rem;color:#64748B;line-height:1.5;margin-top:.5rem;}
 .result-card {background:#fff;border:1px solid #F4DDE9;border-left:5px solid var(--result-color);border-radius:16px;padding:1.2rem 1.5rem;margin:1.2rem 0;}
 .result-card strong {display:block;font-size:2rem;letter-spacing:-.04em;margin:.15rem 0;}
 .result-card small {color:#64748B;}.result-card .eyebrow {margin:0;color:#64748B;}
 [data-testid="stMetric"] {background:#fff;border:1px solid #F4DDE9;border-radius:14px;padding:.95rem 1rem;box-shadow:0 4px 18px #AD145704;}
 [data-testid="stMetricLabel"] {color:#64748B;font-size:.8rem;}
 [data-testid="stMetricValue"] {font-size:1.7rem;font-weight:730;letter-spacing:-.04em;}
 [data-testid="stImage"] img {border-radius:12px;}
 [data-testid="stVerticalBlockBorderWrapper"]>div {border-color:#F4DDE9!important;border-radius:16px!important;}
 .stButton>button[kind="primary"] {background:#D63384;border-color:#D63384;min-height:2.8rem;border-radius:10px;}
 .stButton>button[kind="primary"]:hover {background:#AD1457;border-color:#AD1457;}
 .stDownloadButton>button,.stButton>button {border-radius:9px;transition:all .18s;}
 [data-testid="stPlotlyChart"] {border-radius:14px;overflow:hidden;}
 .footer-note {border-top:1px solid #F4DDE9;margin-top:2rem;padding-top:1rem;color:#64748B;font-size:.74rem;line-height:1.6;}
 hr {border-color:#F4DDE9!important;} footer {visibility:hidden;}
 @media(max-width:760px) {.block-container{padding:1.2rem 1rem;} .hero{padding:1.5rem;} h1{font-size:2rem!important;}.feature{height:auto;min-height:130px;}}
 @media(prefers-reduced-motion:reduce) {*{transition:none!important;}}
</style>''', unsafe_allow_html=True)


def asset_fingerprint() -> tuple:
    paths = [PROJECT_ROOT / relative for relative in (
        "frozen_evaluation/frozen_config.json", "best_classifier.pt", "classifier_epoch_01.pt",
        "classifier_v4_results/best_classifier_v4.pt", "v9_corrected_results/best_eligible_unet_v9.pt", "last_unet_v8.pt")]
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else (str(p), None, None) for p in paths)


@st.cache_data(show_spinner=False)
def verified_assets(fingerprint: tuple) -> dict:
    return check_assets(PROJECT_ROOT, verify_hashes=True)


@st.cache_resource(show_spinner=False)
def get_service(fingerprint: tuple, device: str = "cpu") -> ModelService:
    return ModelService(PROJECT_ROOT, device=device)


@st.cache_data(show_spinner=False)
def cuda_available() -> bool:
    import torch
    return bool(torch.cuda.is_available())


def png(image: Image.Image | np.ndarray) -> bytes:
    buffer = io.BytesIO()
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_image(data: bytes) -> Image.Image:
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("The image exceeds the 16 MB upload limit.")
    with Image.open(io.BytesIO(data)) as source:
        validate_image(source)
        source.load()
        return source.convert("RGB")


def file_stem(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(name).stem).strip("_")[:80] or "ultrasound"


def overlay_image(original: Image.Image, mask: np.ndarray, decision: str, opacity: float) -> np.ndarray:
    base = np.asarray(original.convert("RGB"), dtype=np.float32).copy()
    selected = np.asarray(mask) > 0
    if selected.shape != base.shape[:2]:
        raise ValueError("Overlay mask dimensions differ from the original image.")
    color = COLORS.get(decision, "#F59E0B") if decision != "normal" else "#F59E0B"
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    base[selected] = (1 - opacity) * base[selected] + opacity * rgb
    return np.rint(base).astype(np.uint8)


def summary_dict(result: dict, filename: str) -> dict:
    return {
        "application": "RoseVision AI", "created_utc": datetime.now(timezone.utc).isoformat(),
        "image": Path(filename).name, "original_size": list(result["original_size"]),
        "decision": result["decision"], "raw_presence_score": result["raw_presence_score"],
        "fused_presence_score": result["fused_presence_score"], "malignant_given_lesion_score": result["malignant_given_lesion_score"],
        "scores_clinically_calibrated": False, "mask_removed_by_frozen_rule": result["mask_removed"],
        "raw_foreground_pixels_256": int(np.count_nonzero(result["raw_binary_mask"])),
        "final_foreground_pixels_256": int(np.count_nonzero(result["binary_mask"])),
        "classification_segmentation_disagreement": bool(result["disagreement"]),
        "elapsed_seconds": result["elapsed_seconds"], "device": result.get("device", "cpu"),
        "model_info": result.get("model_info", {}), "reference_grid": [256, 256], "disclaimer": DISCLAIMER,
    }


def report_html(result: dict, filename: str, original: Image.Image, overlay_bytes: bytes) -> bytes:
    escaped_name = html.escape(Path(filename).name)
    report = summary_dict(result, filename)
    rows = [("Final class", result["decision"].title()), ("Raw presence score", f"{result['raw_presence_score']:.6f}"),
            ("Fused presence score", f"{result['fused_presence_score']:.6f}"),
            ("Malignancy score, conditional on a lesion", f"{result['malignant_given_lesion_score']:.6f}"),
            ("Mask removed by frozen rule", str(result["mask_removed"])),
            ("Classification–segmentation disagreement", str(result["disagreement"])),
            ("Inference time", f"{result['elapsed_seconds']:.2f} s"),
            ("Pipeline", "V9 Corrected + V8 · V1 + V3 epoch 1 + V4 epoch 9")]
    table = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows)
    images = "".join(f'<figure><img src="data:image/png;base64,{base64.b64encode(data).decode()}"/><figcaption>{caption}</figcaption></figure>'
                     for data, caption in [(png(original), "Original ultrasound"), (result["mask_png"], "Final binary mask"), (overlay_bytes, "Segmentation overlay")])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>RoseVision AI — {escaped_name}</title>
    <style>body{{font:15px system-ui,sans-serif;color:#252334;max-width:1100px;margin:35px auto;padding:20px}}h1{{color:#AD1457}}.images{{display:flex;gap:15px}}figure{{flex:1;margin:0;min-width:0}}img{{max-width:100%;max-height:350px}}table{{width:100%;border-collapse:collapse;margin:25px 0}}td{{padding:10px;border-bottom:1px solid #F4DDE9}}small{{color:#64748B}}pre{{font-size:10px;white-space:pre-wrap}}@media print{{button{{display:none}}}}</style>
    <h1>RoseVision AI</h1><p>Breast Ultrasound Intelligence · Academic analysis report</p><p><b>Image:</b> {escaped_name}</p>
    <div class="images">{images}</div><table>{table}</table>
    <p>Scores are uncalibrated model outputs. Fusion may set presence to 0 or 1; this does not represent medical certainty. Malignancy is conditional on lesion presence.</p>
    <p>Mask geometry is restored to the original image. Evaluation uses a padded 256 × 256 reference grid. Pixel area is not a measurement in mm².</p>
    <small>{DISCLAIMER}</small><details><summary>Reproducibility information</summary><pre>{html.escape(json.dumps(report, indent=2))}</pre></details>
    <p><button onclick="window.print()">Print / save as PDF</button></p></html>'''.encode("utf-8")


def go_analysis() -> None:
    st.session_state["page"] = "AI Analysis"


def hero(eyebrow: str, title: str, description: str, tags: list[str] | None = None) -> None:
    badges = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in (tags or []))
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div><h1>{html.escape(title)}</h1><p>{html.escape(description)}</p>{badges}</div>', unsafe_allow_html=True)


def plot_style(fig: go.Figure, title: str | None = None, height: int = 320) -> go.Figure:
    fig.update_layout(title=dict(text=title or ""), height=height, margin=dict(l=18, r=18, t=45 if title else 15, b=25), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="#252334", family="Inter, Segoe UI, sans-serif"), legend=dict(orientation="h", y=-.2), colorway=[PINK, "#AD1457", "#F9A8D4"])
    return fig


def pipeline_chart() -> go.Figure:
    positions = [(0, 1), (1, 1), (2, 2), (2, 1), (2, 0), (3, 1), (4, 1)]
    names = ["Ultrasound", "Preprocessing", "Segmentation", "Presence", "Malignancy", "Independent fusion", "Mask + class"]
    details = ["Original grayscale ultrasound, processed locally.", "Aspect-preserving padding; 256 and 384 pixel inputs.",
               "75% V9 Corrected EfficientNet-B3 U-Net++ + 25% V8 ResNet18 multi-task U-Net.",
               "25% V1 + 75% V3 epoch 1; threshold 0.265.", "25% V1 + 75% V4 epoch 9; threshold 0.30.",
               "Both rules independently read original presence, segmentation area and peak. No cascade.",
               "Final 256-grid mask and Normal / Benign / Malignant class. Scores are uncalibrated."]
    fig = go.Figure()
    for left, right in [(0, 1), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5), (5, 6)]:
        x0, y0 = positions[left]; x1, y1 = positions[right]
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color="#F0BDD7", width=3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[p[0] for p in positions], y=[p[1] for p in positions], mode="markers+text", marker=dict(size=31, color=[PINK, "#AD1457", PINK, "#EC4899", "#AD1457", PINK, "#AD1457"]), text=names, textposition="bottom center", customdata=details, hovertemplate="<b>%{text}</b><br>%{customdata}<extra></extra>", showlegend=False))
    fig.update_xaxes(visible=False, range=[-.5, 4.55], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-.5, 2.45], fixedrange=True)
    return plot_style(fig, height=240)


def render_dashboard() -> None:
    data = dashboard_data(PROJECT_ROOT)
    hero("BREAST ULTRASOUND INTELLIGENCE", "A clearer view of your AI research.",
         "Explore the complete journey from ultrasound image to lesion segmentation and classification, powered by your trained models and measured results.",
         ["Frozen five-model pipeline", "Local image processing", "Research prototype"])
    if st.button("Start AI Analysis", type="primary", on_click=go_analysis, icon=":material/arrow_forward:"):
        st.rerun(scope="app")
    cols = st.columns(6)
    values = [("Images represented", f"{data.get('total_images', 0):,}"), ("Datasets", str(data.get("datasets", 3))),
              ("Internal global Dice", data.get("global_dice")), ("Internal 3-class accuracy", data.get("global_accuracy")),
              ("Internal malignancy AUC", data.get("malignancy_auc")), ("Frozen models", str(data.get("model_count", 5)))]
    for col, (label, value) in zip(cols, values):
        col.metric(label, f"{value:.1%}" if isinstance(value, (float, np.floating)) and np.isfinite(value) else ("Pending" if value is None else value))
    st.caption("Internal test metrics come from the saved frozen evaluation. Dice excludes normal images; malignancy AUC is measured on known lesions. Dataset counts describe provenance, not clinical validation.")
    st.subheader("One image. Complementary model branches.")
    st.plotly_chart(pipeline_chart(), width="stretch", config={"displayModeBar": False}, key="dashboard_pipeline")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Segmentation across datasets")
        segmentation = data.get("internal", {}).get("segmentation", pd.DataFrame())
        if not segmentation.empty:
            frame = segmentation[segmentation["Pathology"].eq("all lesions") & ~segmentation["Source"].eq("GLOBAL")].copy()
            frame["Dataset"] = frame["Source"].replace({"BUSBRA": "BUS-BRA"})
            long = frame.melt(id_vars="Dataset", value_vars=["Dice", "IoU", "Recall"], var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Dataset", y="Score", color="Metric", barmode="group", range_y=[0, 1], text_auto=".1%")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(plot_style(fig), width="stretch", key="dashboard_segmentation")
        else:
            st.info("Frozen internal segmentation results are not yet available.")
    with right:
        st.subheader("Development data composition")
        manifest = data.get("manifest", pd.DataFrame())
        if not manifest.empty:
            counts = manifest.groupby("Pathology").size().reset_index(name="Images")
            fig = px.pie(counts, names="Pathology", values="Images", hole=.65, color="Pathology", color_discrete_map=COLORS)
            fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value:,} images<extra></extra>")
            st.plotly_chart(plot_style(fig), width="stretch", key="dashboard_classes")
        st.caption("BUS-BRA + cleaned BUSI, from manifest_v7.csv. BUS-BRA has no normal class.")
    st.subheader("Evaluation at a glance")
    comparisons = []
    for key, title in [("validation", "Validation"), ("internal", "Internal test"),
                       ("external", "External original (683)"), ("external_filtered", "External filtered (679)")]:
        evaluation = data.get(key, {})
        frame = evaluation.get("end_to_end", pd.DataFrame())
        if evaluation.get("available") and not frame.empty:
            rows = frame[frame["Source"].eq("GLOBAL")] if "Source" in frame else pd.DataFrame()
            if not rows.empty:
                row = rows.iloc[0]
                comparisons.append({"Cohort": title, "Images": int(row["Images"]), "Accuracy": row["Accuracy"], "Balanced accuracy": row["BalancedAccuracy"], "Status": "Available"})
        else:
            comparisons.append({"Cohort": title, "Images": None, "Accuracy": None, "Balanced accuracy": None, "Status": "External evaluation pending" if key.startswith("external") else "Not available"})
    if comparisons:
        comparison_frame = pd.DataFrame(comparisons)
        for column in ("Accuracy", "Balanced accuracy"):
            comparison_frame[column] = comparison_frame[column].map(lambda value: f"{value:.2%}" if pd.notna(value) else "—")
        comparison_frame["Images"] = comparison_frame["Images"].astype("Int64")
        st.dataframe(comparison_frame, hide_index=True, width="stretch")
    st.caption("Validation was used for selection. The internal test was consulted during development. The original external cohort contains 683 images; a completed 679-image filtered evaluation is labeled separately in Model Performance.")
    st.subheader("Built for exploration and explanation")
    cards = [("Analyze an ultrasound", "Run the exact frozen models; inspect masks, score maps and reproducible exports."),
             ("Inspect the evidence", "Explore real per-image errors, confusion matrices and ROC curves."),
             ("Explain your research", "Inspect the architectures and settings of the final models.")]
    for col, (title, text) in zip(st.columns(3), cards):
        col.markdown(f'<div class="feature"><b>{title}</b><p>{text}</p></div>', unsafe_allow_html=True)


def evaluate_ground_truth(gt: np.ndarray, result: dict) -> dict:
    """Use the evaluator's padded 256 grid; empty truth has no lesion Dice."""
    truth = np.asarray(ImageOps.pad(Image.fromarray(gt.astype(np.uint8) * 255), (256, 256), method=Image.Resampling.NEAREST, color=0)) >= 128
    if np.any(gt) and not truth.any():
        raise ValueError("The positive annotation disappears on the 256 × 256 reference grid. Review this very small annotation; it cannot be evaluated as a normal image.")
    pred = np.asarray(result["binary_mask"], dtype=bool)
    tp = int((truth & pred).sum()); fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum()); tn = int((~truth & ~pred).sum())
    if not truth.any():
        return {"normal": True, "False detection": bool(pred.any()), "Predicted pixels": int(pred.sum()), "Pixel Accuracy": (tp + tn) / truth.size}
    return {"normal": False, "Dice": 2 * tp / (2 * tp + fp + fn), "IoU": tp / (tp + fp + fn),
            "Precision": tp / (tp + fp) if tp + fp else 0.0, "Recall": tp / (tp + fn), "Pixel Accuracy": (tp + tn) / truth.size}


def decode_ground_truth(mask: Image.Image, encoding: str = "Binary mask") -> np.ndarray:
    """Avoid silently interpreting 0/1 or color annotations as empty masks."""
    validate_image(mask)
    if encoding == "Colored foreground on black":
        return np.any(np.asarray(mask.convert("RGB")) > 0, axis=2)
    gray = np.asarray(mask.convert("L"))
    if not np.isin(gray, [0, 1, 255]).all():
        raise ValueError("A binary mask must contain only 0/1 or 0/255 values. For a colored annotation on a black background, choose the color encoding explicitly.")
    return gray > 0


def ground_truth_panel(original: Image.Image, result: dict) -> None:
    st.subheader("Segmentation accuracy · this image")
    st.caption("Pixel accuracy compares the final predicted mask with the reference annotation for this image.")
    explanation = "Fraction of correctly labelled pixels, lesion and background combined: (TP + TN) / all pixels. This is not classification accuracy or a confidence score."
    accuracy_slot = st.empty()
    accuracy_slot.metric("Pixel accuracy", "Reference required", help=explanation)
    with st.expander("Reference mask for this image", expanded=True):
        st.caption("Use an aligned binary mask for this exact image. Dimensions alone do not prove spatial alignment; inspect the overlay before confirming.")
        truth = None
        try:
            uploaded = st.file_uploader("Ground truth PNG", type=["png"], key="ground_truth_upload")
            encoding = st.selectbox("Mask encoding", ["Binary mask", "Colored foreground on black"], key="gt_encoding", help="Binary accepts 0/1 or 0/255. Color encoding treats every nonblack RGB pixel as foreground; use only for an actual annotation, not an annotated ultrasound photograph.")
            if uploaded:
                with Image.open(io.BytesIO(uploaded.getvalue())) as mask:
                    validate_image(mask)
                    if mask.size != original.size:
                        raise ValueError(f"Ground truth is {mask.width} × {mask.height}; original is {original.width} × {original.height}. Supply the correctly aligned pair. The app does not resize a mismatched annotation.")
                    truth = decode_ground_truth(mask, encoding)
            if truth is None:
                st.info("Add the real reference mask to calculate this image's pixel accuracy.")
                return
            a, b = st.columns(2)
            a.image(truth.astype(np.uint8) * 255, caption="Ground-truth mask · original dimensions", width="stretch")
            b.image(overlay_image(original, truth, "benign", .45), caption="Inspect annotation alignment", width="stretch")
            gt_key = hashlib.sha256(truth.tobytes() + png(original)).hexdigest()[:20]
            if not st.checkbox("I have verified that this annotation is aligned with the image", key="aligned_" + gt_key):
                accuracy_slot.metric("Pixel accuracy", "Confirm alignment", help=explanation)
                return
            metrics = evaluate_ground_truth(truth, result)
            accuracy_slot.metric("Pixel accuracy", f"{metrics['Pixel Accuracy']:.2%}", help=explanation)
            st.caption("Compared on the 256 × 256 reference grid. Pixel accuracy includes background pixels, so a high value alone does not guarantee good lesion overlap.")
        except (OSError, ValueError, KeyError, TypeError, UnidentifiedImageError) as exc:
            st.error(str(exc))


def render_analysis(status: dict, fingerprint: tuple) -> None:
    hero("LOCAL INFERENCE · FROZEN MODELS", "From ultrasound to visual evidence.",
         "Import an anonymized ultrasound image. Inspect the final class alongside the actual segmentation and model outputs.")
    controls, preview = st.columns([1, 1.25], gap="large")
    image_data = None; filename = None
    with controls:
        uploaded = st.file_uploader("Drop an ultrasound image here", type=["png", "jpg", "jpeg"], key="ultrasound_upload", help="PNG/JPG/JPEG, up to 16 MB. Files are processed locally in memory.")
        if uploaded:
            image_data = uploaded.getvalue(); filename = uploaded.name
        device_options = ["CPU", "GPU"] if cuda_available() else ["CPU"]
        device_label = st.selectbox("Compute device", device_options, key="compute_device")
        device = "cuda" if device_label == "GPU" else "cpu"
        st.caption("Five verified checkpoints · horizontal-flip TTA · locked thresholds 0.265 / 0.30 / 0.50")
        if not status.get("ready"):
            st.error("The frozen model assets could not be verified. Analysis is disabled.")
            with st.expander("Verification details"):
                st.write(status.get("errors", []))
    if image_data is None:
        with preview:
            st.markdown('<div class="feature" style="min-height:220px;display:flex;flex-direction:column;justify-content:center;text-align:center"><b>Your ultrasound workspace</b><p>Choose an image to preview it here.<br>Results appear only after running your models.</p></div>', unsafe_allow_html=True)
        return
    try:
        original = load_image(image_data)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        st.error(str(exc)); return
    image_id = hashlib.sha256(image_data).hexdigest()
    with preview:
        st.image(original, caption=f"{Path(filename).name} · {original.width} × {original.height} pixels", width="stretch")
    with controls:
        if st.button("Analyze Ultrasound", type="primary", icon=":material/biotech:", disabled=not status.get("ready"), width="stretch"):
            progress = st.progress(.05, text="Verifying and loading the frozen models…")
            try:
                service = get_service(fingerprint, device)
                progress.progress(.40, text="Running the three branches with horizontal-flip TTA…")
                result = service.predict(original)
                result["device"] = device
                st.session_state["analysis_result"] = {"identity": image_id, "fingerprint": fingerprint, "result": result}
                progress.progress(1.0, text="Analysis complete")
            except (RuntimeError, ValueError, OSError, ImportError) as exc:
                st.session_state.pop("analysis_result", None)
                st.error(f"Analysis could not be completed: {exc}")
            finally:
                progress.empty()
    saved = st.session_state.get("analysis_result")
    if not saved or saved["identity"] != image_id or saved["fingerprint"] != fingerprint:
        return
    result = saved["result"]; decision = result["decision"]
    st.markdown(f'<div class="result-card" style="--result-color:{COLORS[decision]}"><div class="eyebrow">MODEL PREDICTION</div><strong>{decision.title()}</strong><small>Experimental prediction for this image · {result["elapsed_seconds"]:.2f} s · {html.escape(result.get("device", "cpu").upper())}</small></div>', unsafe_allow_html=True)
    if result["disagreement"]:
        st.warning("Classification and segmentation disagree. The actual final mask remains visible for inspection.")
    if result["mask_removed"]:
        st.info("The frozen segmentation rule removed the raw mask. Both the original ensemble mask and final mask are available below; this is part of the evaluated pipeline.")
    ground_truth_panel(original, result)
    st.subheader("Inspect the segmentation")
    opacity = st.slider("Overlay opacity", .0, 1.0, .45, .05, key="overlay_opacity", help="Changes visualization only. Your models are not run again.")
    overlay = overlay_image(original, result["mask_original"], decision, opacity)
    overlay_bytes = png(overlay)
    c1, c2, c3 = st.columns(3)
    c1.image(original, caption="Original Ultrasound", width="stretch")
    c2.image(np.rint(result["input256"] * 255).astype(np.uint8), caption="Preprocessed Image · grayscale + padding · 256²", width="stretch")
    c3.image(np.asarray(result["binary_mask"], dtype=np.uint8) * 255, caption="Predicted Binary Mask · final · 256²", width="stretch")
    c1, c2 = st.columns(2)
    c1.image(overlay, caption="Segmentation Overlay · restored to original dimensions", width="stretch")
    with c2:
        fig = go.Figure(go.Heatmap(z=result["probability_mask"], zmin=0, zmax=1, colorscale=[[0, "#10121D"], [.5, "#D63384"], [1, "#FFF5F8"]], colorbar={"title": "Score", "thickness": 12}, hovertemplate="x=%{x}, y=%{y}<br>Score=%{z:.4f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", scaleanchor="x", visible=False); fig.update_xaxes(visible=False)
        st.plotly_chart(plot_style(fig, height=340), width="stretch", key="analysis_probability")
        st.caption("Segmentation Probability Map · actual TTA ensemble output before fusion · 256²")
    st.caption(f"Final foreground: {int(np.count_nonzero(result['binary_mask'])):,} pixels on the reference grid. Pixel counts are not mm². A nonempty mask on a Normal prediction is shown in warning orange.")
    with st.expander("Raw model output and reproducibility"):
        if not np.isclose(result["raw_presence_score"], result["fused_presence_score"]):
            st.info("The frozen classification rule adjusted presence using the original segmentation. A fused value of 0 or 1 is a rule output, not medical certainty.")
        a, b = st.columns(2)
        a.image(np.asarray(result["raw_binary_mask"], dtype=np.uint8) * 255, caption="Raw ensemble mask before the segmentation fusion rule", width="stretch")
        b.image(np.rint(result["input384"] * 255).astype(np.uint8), caption="384² padded input · V9 Corrected and Classifier V4", width="stretch")
        st.json(summary_dict(result, filename), expanded=False)
    st.subheader("Export this analysis")
    name = file_stem(filename); cols = st.columns(4)
    cols[0].download_button("Original PNG", png(original), name + "_original.png", "image/png", width="stretch")
    cols[1].download_button("Binary mask PNG", result["mask_png"], name + "_mask.png", "image/png", width="stretch")
    cols[2].download_button("Overlay PNG", overlay_bytes, name + "_overlay.png", "image/png", width="stretch")
    cols[3].download_button("Summary JSON", json.dumps(summary_dict(result, filename), indent=2).encode(), name + "_analysis.json", "application/json", width="stretch")
    st.download_button("Printable analysis report", report_html(result, filename, original, overlay_bytes), name + "_report.html", "text/html", help="Open the downloaded HTML report in a browser, then Print / save as PDF.")


fingerprint = asset_fingerprint()
with st.spinner("Checking the frozen model assets…"):
    status = verified_assets(fingerprint)
with st.sidebar:
    st.markdown(f'<div class="brand">{RIBBON}<div><strong>RoseVision AI</strong><small>BREAST ULTRASOUND INTELLIGENCE</small></div></div>', unsafe_allow_html=True)
    page = st.radio("Workspace", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    if status.get("ready"):
        st.success("5 model checkpoints verified", icon=":material/verified:")
    else:
        st.error("Frozen assets need attention")
    st.caption("SEGMENTATION\n\nV9 Corrected 75% · V8 25%\n\nPRESENCE\n\nV1 25% · V3 75%\n\nMALIGNANCY\n\nV1 25% · V4 75%")
    st.divider(); st.caption("Processed locally. No image is sent to an external AI service.")
    with st.expander("Frozen configuration"):
        st.caption("Presence 0.265 · malignancy 0.30 · segmentation 0.50. Independent fusion rules; no threshold tuning in the application.")
        if status.get("errors"):
            st.write(status["errors"])


@st.fragment(run_every="30s")
def live_dashboard() -> None:
    render_dashboard()


@st.fragment(run_every="30s")
def live_performance() -> None:
    render_performance(PROJECT_ROOT)


if page == "Dashboard": live_dashboard()
elif page == "AI Analysis": render_analysis(status, fingerprint)
elif page == "Model Performance": live_performance()
elif page == "Model Architecture": render_architecture(PROJECT_ROOT)
st.markdown(f'<div class="footer-note">{DISCLAIMER}<br>RoseVision AI · Frozen research pipeline · All uploaded images are processed locally.</div>', unsafe_allow_html=True)
