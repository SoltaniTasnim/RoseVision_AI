"""Architectures and fixed settings of the five deployed models."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import plotly.graph_objects as go
import streamlit as st
from project_data import read_json
PINK = "#D63384"
TEXT = "#252334"
COLORS = [PINK, "#8B5CF6", "#F59E0B", "#0D9488", "#475569"]

def _layout(fig: go.Figure, height: int = 430, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title or "", font=dict(size=17, color=TEXT)),
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=TEXT, size=12),
        colorway=COLORS, margin=dict(l=35, r=25, t=55 if title else 30, b=45),
        legend=dict(orientation="h", y=-.16, x=0), hoverlabel=dict(bgcolor="white", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor="#F1E5EC", zeroline=False)
    fig.update_yaxes(gridcolor="#F1E5EC", zeroline=False)
    return fig


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "scrollZoom": False})


def _flow(nodes: list[tuple[str, float, float, str, str]],
          edges: list[tuple[str, str, str]], height: int = 510) -> go.Figure:
    """Source-informed architecture schematic, with inspectable node explanations."""
    by_id = {node[0]: node for node in nodes}
    fig = go.Figure()
    for start, end, kind in edges:
        a, b = by_id[start], by_id[end]
        color = "#B581A4" if kind == "skip" else "#C6A8B9"
        fig.add_trace(go.Scatter(x=[a[1], b[1]], y=[a[2], b[2]], mode="lines",
                                 line=dict(color=color, width=2, dash="dot" if kind == "skip" else "solid"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=b[1], y=b[2], ax=a[1], ay=a[2], xref="x", yref="y", axref="x", ayref="y",
                           text="", showarrow=True, arrowhead=2, arrowsize=1,
                           arrowwidth=1.4, arrowcolor=color, standoff=20, startstandoff=20)
    fig.add_trace(go.Scatter(
        x=[n[1] for n in nodes], y=[n[2] for n in nodes], mode="markers+text",
        text=[n[3] for n in nodes], textposition="bottom center",
        textfont=dict(size=12, color=TEXT),
        customdata=[n[4] for n in nodes],
        marker=dict(size=27, color=PINK, line=dict(color="white", width=3)),
        hovertemplate="%{customdata}<extra></extra>", showlegend=False, cliponaxis=False,
    ))
    _layout(fig, height)
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(margin=dict(l=55, r=55, t=30, b=65))
    return fig


def _mix(values: dict[str, Any]) -> str:
    return " + ".join(f"{key.replace('_', ' ')} {float(value):.0%}" for key, value in values.items())


def _frozen(root: Path) -> dict:
    return read_json(root / "frozen_evaluation/frozen_config.json")


def _system_graph(config: dict) -> go.Figure:
    sizes = config.get("input_sizes", {})
    nodes = [
        ("image", 0, 5, "Ultrasound image", "An uploaded image, or an anonymized dataset image. No label enters inference."),
        ("prep", 0, 4, "Grayscale · pad · normalize", "Aspect ratio is preserved. Models receive their own recorded input size, then horizontal-flip TTA."),
        ("s9", -3, 3, f"V9 Corrected<br>{sizes.get('V9', '—')} × {sizes.get('V9', '—')}", "EfficientNet-B3 encoder with a nested U-Net++ decoder. Uses the selected, hash-verified corrected checkpoint."),
        ("s8", -1.7, 3, f"V8<br>{sizes.get('V8', '—')} × {sizes.get('V8', '—')}", "ResNet18 multi-task U-Net. The frozen ensemble uses its segmentation output, not its auxiliary detector as the final classifier."),
        ("c1", .2, 3, "Classifier V1", "One ResNet18 checkpoint is reused in both classification ensembles; it is not loaded as two separate models."),
        ("c3", 1.7, 3, "Classifier V3<br>epoch 1", "The selected epoch-1 ResNet18 checkpoint contributes to lesion presence."),
        ("c4", 3.2, 3, "Classifier V4<br>epoch 9", "The selected EfficientNet-B3 classifier contributes to conditional benign/malignant classification."),
        ("seg", -2.3, 1.9, "Segmentation ensemble", _mix(config.get("segmentation_weights", {})) + ". Probability maps are aligned to the 256 × 256 reference grid before mixing."),
        ("presence", .4, 1.9, "Raw presence score", _mix(config.get("presence_weights", {})) + ". A score for lesion presence, not a clinical probability."),
        ("mal", 2.5, 1.9, "Conditional malignancy", _mix(config.get("malignancy_weights", {})) + ". This score is conditional on a lesion being present."),
        ("rules", 0, .7, "Independent fusion rules", "Both rules consume the ORIGINAL ensemble outputs. Classification fusion and segmentation fusion are not applied in a cascade."),
        ("output", 0, -.4, "Final mask + final class", "The final class uses fused presence and conditional malignancy. Disagreements remain visible in the application."),
    ]
    edges = [("image", "prep", "normal"), *[("prep", n, "normal") for n in ("s9", "s8", "c1", "c3", "c4")],
             ("s9", "seg", "normal"), ("s8", "seg", "normal"), ("c1", "presence", "normal"),
             ("c3", "presence", "normal"), ("c1", "mal", "normal"), ("c4", "mal", "normal"),
             ("seg", "rules", "normal"), ("presence", "rules", "normal"), ("mal", "rules", "normal"),
             ("rules", "output", "normal")]
    return _flow(nodes, edges, 650)


def _unet_graph(kind: str) -> go.Figure:
    channels = [16, 64, 64, 128, 256, 512]
    nodes = [("input", -.7, 6, "Grayscale input", "The same input feeds an independent full-resolution convolution branch and the normalized ResNet18 encoder.")]
    nodes += [(f"e{i}", i, 5-i, f"{'Full-resolution' if i == 0 else 'Encoder'}<br>{ch} channels",
              "Full-resolution convolution branch." if i == 0 else "Features from the actual ResNet18 encoder in training/common.py, shared by the V8 training script.") for i, ch in enumerate(channels)]
    decoder = [("d4", 6, 1, "Decoder · 128 ch"), ("d3", 7, 2, "Decoder · 64 ch"),
               ("d2", 8, 3, "Decoder · 32 ch"), ("d1", 9, 4, "Decoder · 16 ch"), ("d0", 10, 5, "Decoder · 16 ch")]
    nodes += [(a, x, y, label, "Bilinear upsampling to the skip feature size, concatenation, then two Conv–BatchNorm–ReLU layers.") for a, x, y, label in decoder]
    nodes += [("out", 11, 5, "Mask logits", "A 1 × 1 convolution outputs a 256 × 256 foreground logit map.")]
    edges = [("input", "e0", "normal"), ("input", "e1", "normal")]
    edges += [(f"e{i}", f"e{i+1}", "normal") for i in range(1, 5)]
    sequence = ["e5", "d4", "d3", "d2", "d1", "d0", "out"]
    edges += [(a, b, "normal") for a, b in zip(sequence, sequence[1:])]
    edges += [(f"e{i}", f"d{i}", "skip") for i in range(5)]
    if kind == "ResNet18 U-Net · V8":
        nodes += [("det", 6, -.3, "Auxiliary presence head", "V8 training head: adaptive average pooling → Linear(512,128) → ReLU → dropout → Linear(128,1). It is not the deployed presence ensemble.")]
        edges += [("e5", "det", "normal")]
    return _flow(nodes, edges, 490)


def _unetpp_graph() -> go.Figure:
    encoder = (24, 32, 48, 136, 384)
    projected = (24, 32, 48, 80, 128)
    nodes = [(f"encoder{i}", -1.6, 4-i, f"Encoder tap {i}<br>{channels} ch",
              "A raw EfficientNet-B3 encoder feature tap. The next encoder stage consumes the encoder stream, not the projected decoder feature.")
             for i, channels in enumerate(encoder)]
    for j in range(5):
        for i in range(5-j):
            name = f"x{i}{j}"
            detail = (f"EfficientNet-B3 feature tap {i}: {encoder[i]} encoder channels projected to {projected[i]} channels."
                      if j == 0 else f"Nested node x({i},{j}): concatenate all {j} previous nodes at this scale with upsampled x({i+1},{j-1}); output {projected[i]} channels.")
            nodes.append((name, j*1.5, 4-i, f"x({i},{j})<br>{projected[i]} ch", detail))
    edges = [(f"encoder{i}", f"encoder{i+1}", "normal") for i in range(4)]
    edges += [(f"encoder{i}", f"x{i}0", "normal") for i in range(5)]
    for j in range(1, 5):
        for i in range(5-j):
            edges += [(f"x{i}{k}", f"x{i}{j}", "skip") for k in range(j)]
            edges += [(f"x{i+1}{j-1}", f"x{i}{j}", "normal")]
    nodes += [("head", 7.6, 4, "1-channel head", "Dropout2d(0.10) and a 1 × 1 convolution, then bilinear resize to the input resolution. V9 uses one final output, not multiple deep-supervision heads.")]
    edges += [("x04", "head", "normal")]
    return _flow(nodes, edges, 540)


def _classifier_graph(efficient: bool) -> go.Figure:
    encoder = "EfficientNet-B3" if efficient else "ResNet18"
    size = 384 if efficient else 256
    nodes = [("input", 0, 1.5, f"Grayscale · {size} × {size}", "Replicated into three channels, then normalized with the ImageNet mean and standard deviation."),
             ("encoder", 2, 1.5, encoder, "An ImageNet-initialized feature encoder is trained for the project. Residual or mobile inverted bottleneck stages build image-level representations."),
             ("pool", 4, 1.5, "Global feature vector", "The original ImageNet class head is replaced by an identity operation. The project's two heads receive the same image representation."),
             ("presence", 6, 2.5, "Presence logit", "Dropout followed by a Linear layer predicts lesion presence. A sigmoid converts the logit into an uncalibrated score."),
             ("mal", 6, .5, "Malignancy logit", "A separate dropout/Linear head predicts malignancy conditional on a lesion. The pathology loss excludes normal training images.")]
    return _flow(nodes, [("input", "encoder", "normal"), ("encoder", "pool", "normal"),
                         ("pool", "presence", "normal"), ("pool", "mal", "normal")], 360)


def _encoder_graph(efficient: bool) -> go.Figure:
    if not efficient:
        stages = [("stem", "7 × 7 stem · 64 ch", "The ResNet18 stem uses convolution, BatchNorm and ReLU, followed by max pooling."),
                  ("r1", "Stage 1 · 64 ch", "Two BasicBlocks. Each contains two 3 × 3 convolutions and an additive residual shortcut."),
                  ("r2", "Stage 2 · 128 ch", "Two BasicBlocks. The first changes scale/channels with a projected shortcut."),
                  ("r3", "Stage 3 · 256 ch", "Two BasicBlocks with residual additions."),
                  ("r4", "Stage 4 · 512 ch", "Two BasicBlocks; the final feature stage is used by the U-Net bottleneck or pooled classifier.")]
        nodes = [(key, i, 1.4 if i % 2 == 0 else .8, label, detail) for i, (key, label, detail) in enumerate(stages)]
        nodes += [("head", 5, 1, "Project task head", "The ImageNet fully connected class head is removed. Segmentation uses encoder skips; the classifier pools a feature vector and applies two independent heads.")]
        sequence = [row[0] for row in stages] + ["head"]
    else:
        # Verified against the installed TorchVision EfficientNet-B3 configuration:
        # width multiplier 1.2, depth multiplier 1.4; no checkpoint is loaded here.
        channels = (24, 32, 48, 96, 136, 232, 384)
        repeats = (2, 3, 3, 5, 5, 6, 2)
        kernels = (3, 3, 5, 3, 5, 5, 3)
        nodes = [("stem", 0, 1.5, "Stem · 40 ch", "A convolutional stem starts the EfficientNet-B3 encoder.")]
        for i, (ch, count, kernel) in enumerate(zip(channels, repeats, kernels), 1):
            nodes.append((f"m{i}", i, 1.5 if i % 2 == 0 else .7,
                          f"MBConv stage {i}<br>{count} blocks · {ch} ch",
                          f"{count} mobile inverted bottleneck blocks, {kernel} × {kernel} depthwise kernels, and {ch} output channels. Squeeze-and-excitation rescales channel responses. Residual addition is used when input/output shape permits."))
        nodes += [("head", 8, 1.3, "Task-specific continuation", "V9 taps stages 1, 2, 3, 5 and 7 and projects them into its nested decoder. Classifier V4 continues through the classifier encoder's final convolution and pooling.")]
        sequence = ["stem"] + [f"m{i}" for i in range(1, 8)] + ["head"]
    return _flow(nodes, [(a, b, "normal") for a, b in zip(sequence, sequence[1:])], 370)


CONCEPTS = {
    "CNN": ("A convolutional neural network learns local image patterns and progressively combines them into higher-level features.", "Used by all segmentation and classification encoders in this project."),
    "Convolution": ("A learned filter scans a neighborhood of pixels or features. Its outputs indicate where a learned pattern is present.", "The U-Net and U-Net++ decoders use explicit 3 × 3 convolution blocks."),
    "Feature maps": ("A feature map is an intermediate spatial response. Multiple channels represent different learned patterns, not different diagnoses.", "The architecture diagrams show source-verified channel counts; they are schematics, not extracted activations."),
    "Encoder–decoder": ("The encoder compresses spatial detail into useful features. The decoder restores spatial resolution for a pixelwise mask.", "ResNet18 or EfficientNet-B3 supplies the encoder; a U-Net-style decoder generates the segmentation."),
    "Skip connections": ("A U-Net skip concatenates an earlier encoder feature map with a decoder feature map at the same scale, helping preserve localization.", "Dotted links in the diagrams represent the project's actual concatenations."),
    "Residual connections": ("A residual block adds a transformed representation to a shortcut of its input. This differs from a U-Net concatenation skip.", "ResNet18 is the encoder in V6/V7/V8 and classifiers V1/V3."),
    "Loss function": ("Training minimizes a loss that compares predicted outputs with annotations. A low training loss does not establish generalization.", "The history page plots only losses actually recorded in the CSV files."),
    "Binary cross-entropy (BCE)": ("BCE penalizes disagreement with a binary target. BCEWithLogits uses raw logits for numerical stability.", "Used in segmentation and in the separate presence and malignancy classification heads."),
    "Dice loss": ("A differentiable overlap loss encourages the foreground prediction and reference mask to overlap. It is related to, but not identical to, the thresholded evaluation Dice.", "BCE plus Dice is used in the early and ResNet18 segmentation experiments."),
    "Tversky loss": ("Tversky weights false positives and false negatives separately. V9 uses FP weight 0.3 and FN weight 0.7, combined with BCE.", "The selected V9 Corrected training code applies Tversky to positive masks; normals contribute through BCE."),
    "Transfer learning": ("An encoder starts from weights learned on another task, then is adapted using this project's training data. This does not make the output clinically validated.", "V6 starts from an ImageNet ResNet18 encoder; V9 and classifier V4 use ImageNet EfficientNet-B3 initialization."),
    "Hard example mining": ("Training examples that the current model finds difficult receive more attention. Mining must use training data, not validation or test cases.", "V9 Corrected and classifier V3 emphasize difficult training normals; later experiments also target difficult lesions."),
    "Test-time augmentation (TTA)": ("Predict the original image and its horizontal flip. Flip the second segmentation map back, then average sigmoid outputs.", "All five selected checkpoints use horizontal-flip TTA. Classification averages the two scalar scores without spatial flipping."),
    "Ensemble learning": ("Several trained models contribute fixed weighted outputs. Version numbers do not determine inclusion or weight.", "Segmentation: V9/V8. Presence: V1/V3 epoch 1. Malignancy: V1/V4 epoch 9. V1 is shared, so the deployment contains five unique checkpoints."),
    "Independent fusion": ("A classification rule and a segmentation rule separately consume the original ensemble outputs. One rule's edited result is never fed into the other.", "The frozen rules protect reproducibility; fused presence may become 0 or 1 and still is not a clinically calibrated probability."),
}


def _concept_graph(concept: str) -> go.Figure:
    if concept == "Test-time augmentation (TTA)":
        nodes = [("image", 0, 1, "Input image", "The original ultrasound image."),
                 ("original", 2, 2, "Original → model", "First sigmoid prediction."),
                 ("flip", 2, 0, "Flip → model", "Run the same trained model on the horizontally flipped input."),
                 ("undo", 4, 0, "Unflip mask map", "Undo the horizontal flip on segmentation outputs; scalar classification scores do not need this."),
                 ("mean", 6, 1, "Mean prediction", "Average the two sigmoid outputs. No reference annotation is used.")]
        edges = [("image", "original", "normal"), ("image", "flip", "normal"), ("flip", "undo", "normal"),
                 ("original", "mean", "normal"), ("undo", "mean", "normal")]
    elif concept == "Ensemble learning":
        nodes = [("input", 0, 1, "Ultrasound image", "The same image is independently preprocessed for each model's native input size."),
                 ("v9", 2, 2, "V9 Corrected · 75%", "384 × 384 EfficientNet-B3 U-Net++ prediction, restored to the common reference grid."),
                 ("v8", 2, 0, "V8 · 25%", "256 × 256 ResNet18 multi-task U-Net segmentation prediction."),
                 ("mix", 4, 1, "Weighted map", "S = 0.75 × S_V9 + 0.25 × S_V8. Weights are fixed, not chosen per image or true class."),
                 ("out", 6, 1, "Frozen decision rule", "Threshold the ensemble at 0.50, then apply the recorded independent fusion rule.")]
        edges = [("input", "v9", "normal"), ("input", "v8", "normal"), ("v9", "mix", "normal"),
                 ("v8", "mix", "normal"), ("mix", "out", "normal")]
    elif concept == "Transfer learning":
        nodes = [("a", 0, 1, "ImageNet encoder", "Pretrained feature weights initialize the encoder only."),
                 ("b", 2, 1, "Project training data", "BUS-BRA and BUSI training images adapt the feature representation."),
                 ("c", 4, 1, "New task heads", "Segmentation decoder or separate presence and malignancy heads are trained for ultrasound."),
                 ("d", 6, 1, "Frozen evaluation", "Model and thresholds are fixed before evaluating the chosen cohort.")]
        edges = [("a", "b", "normal"), ("b", "c", "normal"), ("c", "d", "normal")]
    elif concept == "Residual connections":
        nodes = [("x", 0, 1, "Input x", "The block input."), ("f", 2, 2, "Learned transform F(x)", "Convolutions learn a residual transformation."),
                 ("add", 4, 1, "Addition · F(x) + shortcut(x)", "The shortcut uses a projection when channel count or spatial size must change."),
                 ("y", 6, 1, "Output features", "A residual connection is an addition, not a U-Net concatenation.")]
        edges = [("x", "f", "normal"), ("f", "add", "normal"), ("x", "add", "skip"), ("add", "y", "normal")]
    elif concept == "Independent fusion":
        nodes = [("p", 0, 2, "Original presence P", "The original 25% V1 + 75% V3 epoch-1 presence ensemble."),
                 ("s", 0, 0, "Original segmentation S", "The original 75% V9 + 25% V8 map, area and peak."),
                 ("cr", 3, 2, "Classification rule", "Consumes original P and original S; outputs fused presence Q."),
                 ("sr", 3, 0, "Segmentation rule", "Consumes original P and original S; outputs the final binary mask."),
                 ("co", 6, 2, "Q + malignancy → class", "Normal if Q is below the frozen presence threshold; otherwise apply conditional malignancy."),
                 ("so", 6, 0, "Final mask", "Independent rule result; a disagreement can legitimately remain visible.")]
        edges = [("p", "cr", "normal"), ("s", "cr", "normal"), ("p", "sr", "normal"), ("s", "sr", "normal"),
                 ("cr", "co", "normal"), ("sr", "so", "normal")]
    else:
        nodes = [("a", 0, 2, "Image / features", "Spatial input to the encoder."),
                 ("b", 2, 1, "Encoder features", "Convolutional stages learn increasingly abstract representations."),
                 ("c", 4, 1, "Decoder / task head", "The head maps features to a mask or an image-level score."),
                 ("d", 6, 2, "Task output", "Mask logits or separate presence/malignancy logits."),
                 ("skip", 3, 2.5, "Spatial detail skip", "In U-Net architectures, an encoder feature is concatenated into the decoder.")]
        edges = [("a", "b", "normal"), ("b", "c", "normal"), ("c", "d", "normal"), ("a", "skip", "skip"), ("skip", "c", "skip")]
    return _flow(nodes, edges, 340)


def render_architecture(root: str | Path) -> None:
    root = Path(root)
    st.markdown('<div class="eyebrow">EXPLAINABLE ENGINEERING</div>', unsafe_allow_html=True)
    st.title("Inside the models")
    st.write("Explore the real networks, the frozen five-checkpoint system, and the learning concepts behind the project.")
    config = _frozen(root)
    if not config:
        st.warning("The frozen configuration is unavailable. Architecture descriptions remain educational; deployment settings cannot be verified.")
    system, networks, concepts = st.tabs(["Frozen system", "Network architectures", "Learning concepts"])
    with system:
        st.caption("Hover over the nodes to inspect their role. The diagrams are source-informed schematics, not extracted activation maps.")
        _plot(_system_graph(config), "research_system_graph")
        a, b, c = st.columns(3)
        a.metric("Unique selected checkpoints", len(config.get("weights_sha256", {})) or "—")
        b.metric("Reference mask grid", f"{config.get('reference_size', '—')} × {config.get('reference_size', '—')}")
        c.metric("Test-time augmentation", "Horizontal flip")
        rows = []
        for role, key, threshold in (("Segmentation", "segmentation_weights", "segmentation_threshold"),
                                     ("Lesion presence", "presence_weights", "presence_threshold"),
                                     ("Conditional malignancy", "malignancy_weights", "malignant_threshold")):
            rows.append({"Task": role, "Frozen ensemble": _mix(config.get(key, {})), "Decision threshold": config.get(threshold)})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.info("V1 is shared between presence and malignancy. V8's auxiliary detector is not the final presence ensemble.")
        with st.expander("Inspect the actual fusion rules"):
            st.write("Both rules use the original presence score, original segmentation area and original probability peak independently.")
            st.json({"classification_rule": config.get("classification_rule", {}),
                     "segmentation_rule": config.get("segmentation_rule", {}),
                     "decision": "Normal if fused presence < presence threshold; otherwise Malignant if conditional malignancy ≥ malignancy threshold, else Benign."})
            st.caption("A fused score of 1 is a rule outcome, not a statement of medical certainty. Area is measured on the 256 × 256 grid in pixels, not mm².")
        st.caption("Sources: frozen_evaluation/frozen_config.json; application/inference.py; training/.")
    with networks:
        options = ["ResNet18 U-Net · V8",
                   "EfficientNet-B3 U-Net++ · V9 Corrected", "ResNet18 classifier · V1/V3", "EfficientNet-B3 classifier · V4",
                   "ResNet18 encoder", "EfficientNet-B3 encoder"]
        chosen = st.selectbox("Inspect a network", options, key="research_network")
        if chosen.endswith("encoder"):
            _plot(_encoder_graph(chosen.startswith("EfficientNet")), "research_encoder")
            st.write("Inspect the real encoder stages used by the selected architectures. Hover over a stage to explain its blocks during the presentation.")
            st.caption("Verified from TorchVision model definitions and the project's encoder calls. Channels and block counts are architectural properties; no fabricated activation images are shown.")
        elif chosen.startswith("EfficientNet-B3 U-Net++"):
            _plot(_unetpp_graph(), "research_unetpp")
            st.write("The V9 implementation taps five EfficientNet feature scales, projects their channels, and uses dense nested decoder connections. Only the last top-level node produces the final mask.")
            st.caption("Verified encoder tap channels: 24, 32, 48, 136, 384. Projected channels: 24, 32, 48, 80, 128. Source: training/train_unet_v9_corrected.py / EfficientUNetPP.")
        elif "classifier" in chosen:
            _plot(_classifier_graph(chosen.startswith("EfficientNet")), "research_classifier")
            st.write("Two heads answer different questions: whether a lesion is present, and whether an existing lesion is malignant. A high conditional malignancy score on a normal image is not a calibrated cancer probability.")
            st.caption("Sources: training/train_classifier.py / BreastClassifier; training/train_classifier_v4.py / BreastClassifierV4.")
        else:
            _plot(_unet_graph(chosen), "research_unet")
            st.write("Solid arrows follow the encoder–decoder path. Dotted arrows are source-verified concatenation skips that reintroduce spatial information.")
            st.caption("Sources: training/common.py / ResNetUNet; training/train_unet_v8.py / MultiTaskUNet.")
        st.caption("Tensor sizes and parameter totals are not inferred from illustrative spacing. Only dimensions explicitly verified in the source are displayed.")
    with concepts:
        concept = st.selectbox("Explore a concept", list(CONCEPTS), key="research_concept")
        meaning, use = CONCEPTS[concept]
        with st.container(border=True):
            st.subheader(concept)
            st.write(meaning)
            st.caption("In this project: " + use)
        _plot(_concept_graph(concept), "research_concept_graph")
        if concept == "Dice loss":
            st.latex(r"\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|}")
            st.caption("Evaluation Dice compares a thresholded predicted mask P with reference mask G. Training uses a differentiable soft variant.")
        elif concept == "Tversky loss":
            st.latex(r"\mathcal{L}_{T}=1-\frac{TP+\epsilon}{TP+0.3FP+0.7FN+\epsilon}")
        elif concept == "Ensemble learning":
            st.latex(r"S=0.75S_{V9}+0.25S_{V8},\quad P=0.25P_{V1}+0.75P_{V3},\quad M=0.25M_{V1}+0.75M_{V4}")
        elif concept == "Binary cross-entropy (BCE)":
            st.latex(r"\mathcal{L}_{BCE}=-\left[y\log(p)+(1-y)\log(1-p)\right]")
