"""Artifact-backed scientific pages. No training or evaluation is launched."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from project_data import LABELS, PINKS, load_evaluation, metric_row


def _source(name: str) -> str:
    return {"BUSBRA": "BUS-BRA", "GLOBAL": "Global"}.get(name, name)


def _percent(value) -> str:
    return f"{float(value) * 100:.2f}%" if value is not None and pd.notna(value) else "Unavailable"


def _chart(fig, key: str, height: int | None = None):
    # Streamlit's Plotly theme formats title.text; an omitted value becomes
    # the visible word "undefined" in the browser. Keep untitled charts empty.
    if fig.layout.title.text is None:
        fig.update_layout(title_text="")
    fig.update_layout(colorway=PINKS, font=dict(family="Inter, Arial, sans-serif", color="#252334"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=15, r=15, t=45, b=20), height=height,
                      legend_title_text="", hovermode="closest")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def _pretty_table(frame: pd.DataFrame, rates=None) -> pd.DataFrame:
    result = frame.copy()
    if "Source" in result:
        result["Source"] = result.Source.map(_source)
    rates = rates or ["Dice", "IoU", "Precision", "Recall", "PixelAccuracy", "Accuracy",
                      "BalancedAccuracy", "Specificity", "F1", "MacroF1", "AUC", "FPR", "MalignantRecall"]
    for name in rates:
        if name in result:
            result[name] = pd.to_numeric(result[name], errors="coerce").map(
                lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "—")
    return result


def _show_confusion(evaluation: dict, key: str):
    matrices = evaluation["confusions"]
    if not matrices:
        st.info("No saved confusion matrix is available for this cohort.")
        return
    st.subheader("Three-class confusion matrix")
    left, right = st.columns([2, 1])
    source = left.selectbox("Confusion matrix dataset", list(matrices), format_func=_source,
                            key=f"{key}_cm_source")
    mode = right.radio("Display", ["Image counts", "Row-normalized (%)"],
                       key=f"{key}_cm_mode")
    frame = matrices[source].apply(pd.to_numeric, errors="coerce").fillna(0)
    if frame.empty:
        st.info("The matrix file is empty.")
        return
    counts = frame.to_numpy(dtype=float)
    denominator = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts * 100, denominator, out=np.zeros_like(counts), where=denominator != 0)
    values = counts if mode == "Image counts" else normalized
    labels = [[str(int(v)) if mode == "Image counts" else f"{v:.1f}%" for v in row] for row in values]
    fig = go.Figure(go.Heatmap(z=values, x=list(frame.columns), y=list(frame.index),
                              colorscale=[[0, "#FFF5F8"], [1, "#AD1457"]],
                              text=labels, texttemplate="%{text}",
                              customdata=counts, hovertemplate="Actual %{y}<br>Predicted %{x}<br>Images %{customdata:.0f}<extra></extra>"))
    fig.update_xaxes(title="Predicted class")
    fig.update_yaxes(title="Actual class", autorange="reversed")
    _chart(fig, f"{key}_confusion", 390)
    good, total = int(np.trace(counts)), int(counts.sum())
    a, b, c = st.columns(3)
    a.metric("Correct predictions", good)
    b.metric("Incorrect predictions", total - good)
    c.metric("Three-class accuracy", _percent(good / total if total else None))
    recall = pd.DataFrame({"Actual class": frame.index, "Images": denominator.ravel().astype(int),
                           "Recall": [f"{counts[i, i] / denominator[i, 0] * 100:.2f}%"
                                      if denominator[i, 0] else "No reference images"
                                      for i in range(len(frame))]})
    st.dataframe(recall, hide_index=True, width="stretch")
    errors = [(int(counts[i, j]), str(frame.index[i]), str(frame.columns[j]))
              for i in range(len(frame)) for j in range(len(frame.columns)) if i != j and counts[i, j] > 0]
    if errors:
        count, actual, prediction = max(errors)
        st.caption(f"Largest error group: {count} {actual} images predicted {prediction}.")
    st.caption("BUS-BRA has no normal reference images. An empty normal row does not estimate normal-class performance.")


def _show_roc(evaluation: dict, key: str):
    curves = evaluation["rocs"]
    available = {source: frame for source, frame in curves.items()
                 if not frame.empty and {"Task", "FPR", "TPR"}.issubset(frame.columns)}
    if not available:
        st.info("ROC curves are unavailable. No curve is synthesized from an AUC value.")
        return
    st.subheader("ROC curves from saved image-level scores")
    names = {"malignancy_known_lesions": "Malignancy · known lesions",
             "presence_raw": "Presence · raw score", "presence_fused": "Presence · after fusion"}
    tasks = sorted(set().union(*(set(frame.Task) for frame in available.values())))
    task = st.selectbox("ROC task", tasks, format_func=lambda x: names.get(x, x), key=f"{key}_roc_task")
    sources = [source for source, frame in available.items() if frame.Task.eq(task).any()]
    selected = st.multiselect("Compare datasets", sources, default=sources,
                              format_func=_source, key=f"{key}_roc_sources")
    compare_presence = task.startswith("presence_") and st.toggle(
        "Compare raw presence with presence after fusion", value=True, key=f"{key}_roc_presence_compare")
    selected_tasks = ["presence_raw", "presence_fused"] if compare_presence else [task]
    fig = go.Figure()
    for source in selected:
        for selected_task in selected_tasks:
            points = available[source][available[source].Task.eq(selected_task)]
            if points.empty:
                continue
            auc = metric_row(evaluation["classification"], source, Task=selected_task).get("AUC")
            label = _source(source) + (" · raw" if selected_task == "presence_raw" else
                                       " · fused" if selected_task == "presence_fused" else "")
            label += f" · AUC {float(auc):.4f}" if auc is not None and pd.notna(auc) else ""
            fig.add_trace(go.Scatter(x=points.FPR, y=points.TPR, mode="lines", name=label,
                                     line=dict(width=2.5, dash="dash" if selected_task == "presence_fused" else "solid"),
                                     hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra>%{fullData.name}</extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Reference", mode="lines",
                             line=dict(color="#94A3B8", dash="dash"), hoverinfo="skip"))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1])
    _chart(fig, f"{key}_roc", 420)
    st.caption("These are empirical ROC points. Presence after rule-based fusion is a score, not a calibrated clinical probability.")


def _render_evaluation(evaluation: dict, key: str):
    st.caption(evaluation["label"] + " · " + evaluation["protocol"])
    if not evaluation["available"]:
        st.info("External evaluation pending" if evaluation["cohort"] == "external" else "Evaluation artifacts are not available.")
        st.caption("This view refreshes automatically when the saved CSV/JSON artifacts appear or change.")
        return
    if not evaluation["matching_frozen"]:
        st.warning("The saved configuration does not match the current frozen recipe. Treat this as a historical cohort result.")
    seg, cls, end = evaluation["segmentation"], evaluation["classification"], evaluation["end_to_end"]
    sg = metric_row(seg, Pathology="all lesions")
    eg = metric_row(end)
    cg = metric_row(cls, Task="malignancy_known_lesions")
    presence = metric_row(cls, Task="presence_fused")
    norm = metric_row(evaluation["normals"])
    cards = st.columns(4)
    for card, title, value in zip(cards,
                                  ["Lesion Dice", "Three-class accuracy", "Malignancy AUC", "Normal classification specificity"],
                                  [sg.get("Dice"), eg.get("Accuracy"), cg.get("AUC"), presence.get("Specificity")]):
        card.metric(title, _percent(value))
    st.subheader("Segmentation")
    if not seg.empty:
        sources = list(seg.Source.unique())
        source = st.selectbox("Segmentation dataset", sources, index=sources.index("GLOBAL") if "GLOBAL" in sources else 0,
                               format_func=_source, key=f"{key}_seg_source")
        sub = seg[seg.Source.eq(source)].copy()
        long = sub.melt(id_vars=["Pathology"], value_vars=[c for c in ["Dice", "IoU", "Precision", "Recall"] if c in sub],
                        var_name="Metric", value_name="Value")
        long["Value (%)"] = long.Value * 100
        _chart(px.bar(long, x="Pathology", y="Value (%)", color="Metric", barmode="group", range_y=[0, 100]),
               f"{key}_seg_bar", 340)
        st.dataframe(_pretty_table(seg), hide_index=True, width="stretch")
        st.caption("Dice and IoU are image-level averages over lesion images only. Miss means zero overlap; Dice below 50% highlights poor masks even when some overlap exists. Pixel accuracy is influenced by background pixels.")
    if not evaluation["normals"].empty:
        st.markdown("**Normal-image segmentation is evaluated separately**")
        st.dataframe(_pretty_table(evaluation["normals"]), hide_index=True, width="stretch")
        st.caption("A nonempty predicted mask on a normal image is a segmentation false detection. This differs from normal classification specificity.")
    st.subheader("Classification tasks")
    if not cls.empty:
        task_labels = {"malignancy_known_lesions": "Benign / malignant · known lesions",
                       "presence_raw": "Lesion presence · raw", "presence_fused": "Lesion presence · fused"}
        task = st.selectbox("Classification task", list(cls.Task.unique()), format_func=lambda v: task_labels.get(v, v),
                             key=f"{key}_cls_task")
        st.dataframe(_pretty_table(cls[cls.Task.eq(task)]), hide_index=True, width="stretch")
        st.caption("The benign/malignant task assumes a lesion is present. Its accuracy and recall are not the complete Normal / Benign / Malignant system results.")
    st.markdown("**Complete three-class system**")
    st.dataframe(_pretty_table(end), hide_index=True, width="stretch")
    _show_confusion(evaluation, key)
    _show_roc(evaluation, key)
    with st.expander("Saved evaluation data and provenance"):
        st.write(evaluation["protocol"])
        st.caption("Values come from the saved artifacts; validation scalar metrics are reconstructed from saved predictions and pixel counts.")
        st.download_button("Download cohort predictions CSV", evaluation["predictions"].to_csv(index=False).encode("utf-8"),
                            f"{evaluation['cohort']}{'_filtered' if evaluation['filtered'] else ''}_predictions.csv",
                            "text/csv", key=f"{key}_download")


def render_performance(root: str | Path):
    st.title("Model Performance")
    st.write("Explore the frozen system's recorded results, with task definitions and evaluation cohorts kept explicit.")
    tabs = st.tabs(["Validation", "Internal Test", "External Test", "Dataset Comparison"])
    evaluations = [load_evaluation(root, "validation"), load_evaluation(root, "internal"),
                   load_evaluation(root, "external"), load_evaluation(root, "external", True)]
    with tabs[0]:
        _render_evaluation(evaluations[0], "perf_validation")
    with tabs[1]:
        _render_evaluation(evaluations[1], "perf_internal")
    with tabs[2]:
        filtered = st.radio("External evaluation cohort", ["Original release · 683 images", "Filtered cohort · 679 images"],
                             key="perf_external_cohort", horizontal=True).startswith("Filtered")
        _render_evaluation(evaluations[3] if filtered else evaluations[2], "perf_external_filtered" if filtered else "perf_external_original")
        st.caption("The filtered cohort excludes four images whose nonempty reference masks have unverified native alignment. It must not be reported as the full 683-image evaluation.")
    with tabs[3]:
        rows = []
        for evaluation in evaluations:
            if not evaluation["available"]:
                continue
            for _, row in evaluation["segmentation"].iterrows():
                if str(row.Pathology).lower() == "all lesions":
                    rows.append({"Cohort": evaluation["label"], "Dataset": _source(row.Source),
                                 "Metric": "Lesion Dice", "Value (%)": float(row.Dice) * 100, "Images": int(row.Images)})
            for _, row in evaluation["end_to_end"].iterrows():
                rows.append({"Cohort": evaluation["label"], "Dataset": _source(row.Source),
                             "Metric": "Three-class accuracy", "Value (%)": float(row.Accuracy) * 100, "Images": int(row.Images)})
        if rows:
            frame = pd.DataFrame(rows)
            metric = st.radio("Comparison metric", list(frame.Metric.unique()), horizontal=True, key="perf_comparison_metric")
            _chart(px.bar(frame[frame.Metric.eq(metric)], x="Dataset", y="Value (%)", color="Cohort", barmode="group",
                          hover_data=["Images"], range_y=[0, 100]), "perf_comparison", 410)
            st.dataframe(frame, hide_index=True, width="stretch")
            st.caption("Cohorts have different sample composition. Validation guided selection; internal testing was previously consulted. External results, when available, are reported independently.")
        else:
            st.info("No comparable saved results are available.")
