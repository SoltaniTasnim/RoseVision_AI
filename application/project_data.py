"""Read-only, signature-cached access to the project's actual saved artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

LABELS = ["normal", "benign", "malignant"]
PINKS = ["#D63384", "#F59E0B", "#AD1457", "#64748B"]


def signature(paths) -> tuple:
    """Invalidate cached reads whenever a source appears, disappears or changes."""
    result = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            result.extend(signature(sorted(p for p in path.iterdir()
                                           if p.is_file() and p.suffix.lower() in {".csv", ".json"})))
        elif path.is_file():
            stat = path.stat()
            result.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        else:
            result.append((str(path.resolve()), None, None))
    return tuple(result)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, stamp: tuple, index_col=None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, index_col=index_col, dtype={"SampleID": str})
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def read_csv(path: Path, index_col=None) -> pd.DataFrame:
    return _read_csv(str(path), signature([path]), index_col).copy()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def load_manifest(root: str | Path) -> pd.DataFrame:
    return read_csv(Path(root) / "v7_preparation/manifest_v7.csv")


def external_catalog(root: str | Path, filtered: bool = False) -> pd.DataFrame:
    root = Path(root)
    folder = root / ("application/filtered_evaluation_results" if filtered
                     else "frozen_test_results/external")
    frame = read_csv(folder / "external_size_audit.csv")
    if frame.empty:
        return frame
    frame["Source"] = "BUS-UCLM"
    frame["Split"] = "external filtered" if filtered else "external"
    frame["Group"] = frame.Image.map(lambda p: "UCLM:" + Path(p).stem.split("_")[0])
    frame["Masks"] = frame.Image.map(lambda p: json.dumps([str(Path(p).parent.parent / "masks" / Path(p).name)]))
    frame["Status"] = "included"
    return frame


def _roc(y, scores, task: str) -> tuple[pd.DataFrame, float]:
    """Empirical ROC from saved per-image scores, never from an AUC scalar."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    y, scores = y[valid], scores[valid]
    if not len(y) or not y.any() or y.all():
        return pd.DataFrame(), float("nan")
    order = np.argsort(-scores, kind="stable")
    values, truth = scores[order], y[order]
    indices = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    tp = np.r_[0, np.cumsum(truth)[indices]]
    fp = np.r_[0, (indices + 1) - np.cumsum(truth)[indices]]
    tpr, fpr = tp / y.sum(), fp / (~y).sum()
    area = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return pd.DataFrame({"Task": task, "FPR": fpr, "TPR": tpr,
                         "Threshold": np.r_[np.inf, values[indices]]}), area


def _binary(y, scores, threshold: float, task: str) -> tuple[dict, pd.DataFrame]:
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    roc, auc = _roc(y, scores, task)
    return dict(Task=task, Images=len(y), Accuracy=float((pred == y).mean()),
                BalancedAccuracy=(rec + spec) / 2, Recall=rec, Specificity=spec,
                Precision=tp / (tp + fp) if tp + fp else 0.,
                F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                AUC=auc, TP=tp, TN=tn, FP=fp, FN=fn), roc


def summarize_predictions(frame: pd.DataFrame, config: dict) -> dict:
    """Reproduce validation summaries from saved counts and decisions only."""
    df = frame.copy()
    if "FinalMaskPixels" in df:
        df["PredPixels"] = df.FinalMaskPixels
        removed = df.MaskRemoved.astype(str).str.lower().eq("true")
        df["TP"] = df.TPBefore.where(~removed, 0)
        df["FP"] = df.PredPixels - df.TP
        df["FN"] = df.TruePixels - df.TP
        positive = df.TruePixels.gt(0)
        df["Dice"] = (2 * df.TP / (df.PredPixels + df.TruePixels)).where(positive)
        df["IoU"] = (df.TP / (df.PredPixels + df.TruePixels - df.TP)).where(positive)
        df["Precision"] = (df.TP / df.PredPixels.replace(0, np.nan)).fillna(0).where(positive)
        df["Recall"] = (df.TP / df.TruePixels.replace(0, np.nan)).where(positive)
        df["PixelAccuracy"] = 1 - (df.FP + df.FN) / (config["reference_size"] ** 2)
        df["Miss"] = positive & df.TP.eq(0)
        df["FalseDetection"] = ~positive & df.PredPixels.gt(0)
    seg, cls, end, normals, confusions, rocs = [], [], [], [], {}, {}
    for source, g in [*list(df.groupby("Source")), ("GLOBAL", df)]:
        lesions = g[g.Pathology.ne("normal")]
        normal = g[g.Pathology.eq("normal")]
        for label, h in [("all lesions", lesions), *list(lesions.groupby("Pathology"))]:
            if h.empty:
                continue
            seg.append(dict(Source=source, Pathology=label, Images=len(h),
                            **h[["Dice", "IoU", "Precision", "Recall", "PixelAccuracy"]].mean().to_dict(),
                            MissCount=int(h.TP.eq(0).sum()), DiceBelow50=int(h.Dice.lt(.5).sum())))
        if not normal.empty:
            fpr = float(normal.PredPixels.gt(0).mean())
            normals.append(dict(Source=source, Images=len(normal),
                                FalseDetections=int(normal.PredPixels.gt(0).sum()),
                                FPR=fpr, Specificity=1 - fpr))
        actual, pred = g.Pathology.to_numpy(), g.Prediction.to_numpy()
        cm = pd.DataFrame([[int(((actual == a) & (pred == p)).sum()) for p in LABELS]
                           for a in LABELS], index=LABELS, columns=LABELS)
        confusions[source] = cm
        present = [label for label in LABELS if (actual == label).any()]
        recalls, f1s = [], []
        for label in present:
            tp = int(((actual == label) & (pred == label)).sum())
            fn = int(((actual == label) & (pred != label)).sum())
            fp = int(((actual != label) & (pred == label)).sum())
            recalls.append(tp / (tp + fn))
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
        mal = actual == "malignant"
        end.append(dict(Source=source, Images=len(g), Correct=int((actual == pred).sum()),
                        Accuracy=float((actual == pred).mean()), BalancedAccuracy=float(np.mean(recalls)),
                        MacroF1=float(np.mean(f1s)), MalignantRecall=float((pred[mal] == "malignant").mean()),
                        Disagreement=int((g.PredPixels.gt(0) != g.Prediction.ne("normal")).sum())))
        tasks = [("malignancy_known_lesions", lesions.Pathology.eq("malignant"),
                  lesions.MalignantGivenLesion, config["malignant_threshold"])]
        if not normal.empty:
            tasks.extend([("presence_raw", g.Pathology.ne("normal"), g.Presence,
                           config["presence_threshold"]),
                          ("presence_fused", g.Pathology.ne("normal"), g.PresenceSelected,
                           config["presence_threshold"])])
        curves = []
        for task, truth, scores, threshold in tasks:
            summary, curve = _binary(truth, scores, threshold, task)
            cls.append(dict(Source=source, **summary))
            if not curve.empty:
                curves.append(curve)
        rocs[source] = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return dict(predictions=df, segmentation=pd.DataFrame(seg), classification=pd.DataFrame(cls),
                end_to_end=pd.DataFrame(end), normals=pd.DataFrame(normals), confusions=confusions, rocs=rocs)


def _recipe_matches(a: dict, b: dict) -> bool:
    keys = ["manifest_sha256", "weights_sha256", "presence_weights", "malignancy_weights", "segmentation_weights",
            "presence_threshold", "malignant_threshold", "segmentation_threshold",
            "classification_rule", "segmentation_rule", "reference_size", "input_sizes", "method", "rule_inputs"]
    return bool(a and b) and all(a.get(key) == b.get(key) for key in keys)


@st.cache_data(show_spinner=False)
def _evaluation_cached(root_text: str, cohort: str, filtered: bool, stamp: tuple) -> dict:
    root = Path(root_text)
    validation = cohort == "validation"
    folder = root / ("v4_integration_validation" if validation else
                     "application/filtered_evaluation_results" if filtered else
                     f"frozen_test_results/{cohort}")
    frozen = read_json(root / "frozen_evaluation/frozen_config.json")
    config = read_json(folder / ("integrated_config.json" if validation else "evaluation_config.json"))
    # The original evaluator and the filtered external evaluator use distinct
    # metadata wrapper keys for the same immutable pipeline recipe.
    recipe = config.get("frozen_config", config.get("original_frozen_config", config))
    frame = read_csv(folder / ("final_validation_per_image.csv" if validation else "predictions.csv"))
    result = dict(cohort=cohort, filtered=filtered, path=str(folder), label=(
        "Validation · 403 images" if validation else "Internal test · 391 images" if cohort == "internal"
        else "External filtered cohort · 679 images" if filtered else "External original cohort · 683 images"),
        available=not frame.empty, predictions=frame, config=config, examples_dir=str(folder / "examples_data"),
        matching_frozen=_recipe_matches(recipe, frozen), protocol=(
            "Model selection cohort; metrics reconstructed from saved final decisions and pixel counts."
            if validation else "Historical internal test; already consulted during development."
            if cohort == "internal" else
            "Filtered BUS-UCLM cohort: 679 images; 4 nonempty masks excluded for unverified alignment. Not the full 683-image release."
            if filtered else "Original BUS-UCLM release: 683 images; separate from the filtered 679-image cohort."))
    if validation and not frame.empty and recipe:
        try:
            result.update(summarize_predictions(frame, recipe))
        except (KeyError, ValueError, TypeError):
            result["available"] = False
    else:
        for key, stem in [("segmentation", "segmentation_metrics"), ("classification", "classification_metrics"),
                          ("end_to_end", "end_to_end_accuracy"), ("normals", "normal_segmentation")]:
            result[key] = read_csv(folder / f"{stem}.csv")
        result["confusions"] = {p.stem.removeprefix("confusion_"): read_csv(p, 0)
                                for p in folder.glob("confusion_*.csv")}
        result["rocs"] = {p.stem.removeprefix("roc_"): read_csv(p) for p in folder.glob("roc_*.csv")}
        # Evaluators write this JSON after all tables/plots are completed. Do not
        # expose partial CSV output as a completed cohort while a run is active.
        result["available"] = bool(config) and all(
            not result[key].empty for key in ("segmentation", "classification", "end_to_end"))
    for key in ("segmentation", "classification", "end_to_end", "normals"):
        result.setdefault(key, pd.DataFrame())
    result.setdefault("confusions", {})
    result.setdefault("rocs", {})
    # Filestem aliases make consumers easy to align with the source artifacts.
    result.update(segmentation_metrics=result["segmentation"], classification_metrics=result["classification"],
                  end_to_end_accuracy=result["end_to_end"], normal_segmentation=result["normals"])
    return result


def load_evaluation(root: str | Path, cohort: str = "internal", filtered: bool = False) -> dict:
    if cohort not in {"validation", "internal", "external"}:
        raise ValueError("Unknown evaluation cohort")
    root = Path(root).resolve()
    folder = root / ("v4_integration_validation" if cohort == "validation" else
                     "application/filtered_evaluation_results" if filtered else f"frozen_test_results/{cohort}")
    return _evaluation_cached(str(root), cohort, filtered,
                              signature([folder, root / "frozen_evaluation/frozen_config.json"]))


def metric_row(frame: pd.DataFrame, source: str = "GLOBAL", **criteria) -> dict:
    if frame.empty or "Source" not in frame:
        return {}
    selected = frame[frame.Source.eq(source)]
    for name, value in criteria.items():
        if name not in selected:
            return {}
        selected = selected[selected[name].astype(str).str.lower().eq(str(value).lower())]
    return selected.iloc[0].to_dict() if len(selected) else {}


def dashboard_data(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    manifest = load_manifest(root)
    external = external_catalog(root)
    cohorts = {name: load_evaluation(root, name) for name in ("validation", "internal", "external")}
    internal = cohorts["internal"]
    seg = metric_row(internal["segmentation"], Pathology="all lesions")
    end = metric_row(internal["end_to_end"])
    cls = metric_row(internal["classification"], Task="malignancy_known_lesions")
    combined = pd.concat([manifest, external], ignore_index=True)
    dataset_counts = combined.groupby("Source").size().rename("Images").reset_index() if len(combined) else pd.DataFrame()
    classes = combined.groupby(["Source", "Pathology"]).size().rename("Images").reset_index() if len(combined) else pd.DataFrame()
    splits = manifest.groupby(["Source", "Split"]).size().rename("Images").reset_index() if len(manifest) else pd.DataFrame()
    config = read_json(root / "frozen_evaluation/frozen_config.json")
    return dict(**cohorts, external_filtered=load_evaluation(root, "external", True), manifest=manifest,
                dataset_counts=dataset_counts, class_counts=classes, split_counts=splits,
                total_images=len(combined), datasets=int(combined.Source.nunique()) if len(combined) else 0,
                model_count=len(config.get("weights_sha256", {})), global_dice=seg.get("Dice"),
                global_accuracy=end.get("Accuracy"), malignancy_auc=cls.get("AUC"),
                global_iou=seg.get("IoU"), config=config)
