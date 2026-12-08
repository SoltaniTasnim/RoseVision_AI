"""Inference for the project's frozen, evaluated models.

This module never imports training scripts, downloads weights, or writes files.
``check_assets`` can run before PyTorch is installed. ModelService loads the five
verified state dictionaries once; callers can cache the service between uploads.
The final five-model pipeline is pinned to frozen_evaluation/frozen_config.json.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (256, 256)
MAX_INPUT_PIXELS = 16_000_000
MAX_INPUT_SIDE = 8192
SUPPORTED_IMAGE_MODES = frozenset({"1", "L", "LA", "P", "RGB", "RGBA", "CMYK"})
MODEL_FILENAMES = {
    "V1": "best_classifier.pt",
    "V3_epoch1": "classifier_epoch_01.pt",
    "V4": "classifier_v4_results/best_classifier_v4.pt",
    "V9": "v9_corrected_results/best_eligible_unet_v9.pt",
    "V8": "last_unet_v8.pt",
}
FROZEN_CONFIG = "frozen_evaluation/frozen_config.json"
FROZEN_SETTINGS = {
    "presence_weights": {"V1": .25, "V3_epoch1": .75},
    "malignancy_weights": {"V1": .25, "V4": .75},
    "segmentation_weights": {"V9": .75, "V8": .25},
    "presence_threshold": .265,
    "malignant_threshold": .30,
    "segmentation_threshold": .50,
    "classification_rule": {"weak_area": 0, "weak_peak": .55, "presence_cap": .265,
                            "strong_area": 800, "strong_peak": .7, "presence_floor": .05},
    "segmentation_rule": {"presence_cap": .265, "max_area": 800, "max_peak": 1.},
    "input_sizes": {"V1": 256, "V3_epoch1": 256, "V4": 384, "V9": 384, "V8": 256},
    "reference_size": 256,
    "method": "horizontal flip TTA",
    "rule_inputs": "original presence and segmentation, independent not cascading",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_assets(project_root: str | Path, verify_hashes: bool = True) -> dict[str, Any]:
    """Check required configurations and checkpoints without importing PyTorch.

    No dataset images or training dependencies are required. Model versions,
    thresholds, rules and resolutions must match the final validated pipeline.
    """
    root = Path(project_root).resolve()
    errors: list[str] = []
    assets: list[dict[str, Any]] = []
    config: dict[str, Any] = {}
    path = root / FROZEN_CONFIG
    assets.append({"name": "frozen_config", "path": str(path), "exists": path.is_file()})
    expected_hashes: dict[str, str] = {}
    config_sha256 = None
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("JSON object expected")
        for key, expected in FROZEN_SETTINGS.items():
            if config.get(key) != expected:
                raise ValueError(f"Unexpected final frozen configuration: {key}")
        hashes = config["weights_sha256"]
        if not isinstance(hashes, dict) or set(hashes) != set(MODEL_FILENAMES):
            raise ValueError("Expected exactly V1, V3_epoch1, V4, V9 and V8 checkpoint hashes")
        expected_hashes = hashes
        for value in (*expected_hashes.values(), config["manifest_sha256"]):
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Invalid SHA-256 reference")
        config_sha256 = _sha256(path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"Frozen configuration validation: {exc}")

    for name, filename in MODEL_FILENAMES.items():
        path = root / filename
        entry: dict[str, Any] = {
            "name": name, "path": str(path), "exists": path.is_file(),
            "expected_sha256": expected_hashes.get(name), "verified": False,
        }
        if not path.is_file():
            errors.append(f"Missing checkpoint: {filename}")
        elif verify_hashes:
            try:
                entry["sha256"] = _sha256(path)
                if name in expected_hashes:
                    entry["verified"] = entry["sha256"] == expected_hashes[name]
                    if not entry["verified"]:
                        errors.append(f"Checkpoint SHA-256 mismatch: {filename}")
            except OSError as exc:
                errors.append(f"Cannot read checkpoint {filename}: {exc}")
        assets.append(entry)
    return {
        "ready": not errors,
        "errors": errors,
        "assets": assets,
        "hashes_verified": verify_hashes and not errors,
        "frozen_config": config,
        "config_sha256": config_sha256,
        "ensemble_config": {"weights": config.get("segmentation_weights", {}),
                            "threshold": config.get("segmentation_threshold")},
        "classifier_config": {key: config.get(key) for key in ("presence_threshold", "malignant_threshold")},
        "evaluation_config": config,
    }


def validate_image(image: Image.Image) -> None:
    """Validate an opened image before loading/copying its full pixel data.

    Call this on the original Pillow object: copying an animated image discards
    the frame count. Higher-bit-depth images need an explicit intensity window
    and are unsupported by this model's evaluated 8-bit preprocessing.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("predict expects a PIL.Image.Image")
    if image.width < 1 or image.height < 1:
        raise ValueError("The image has invalid dimensions.")
    if image.width * image.height > MAX_INPUT_PIXELS or max(image.size) > MAX_INPUT_SIDE:
        raise ValueError("Image too large: maximum 16 million pixels and 8192 pixels per side.")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Choose one still image, without animation or multiple pages.")
    if image.mode not in SUPPORTED_IMAGE_MODES:
        raise ValueError("Unsupported pixel format. Use an 8-bit PNG or JPEG image.")
    if round(min(image.size) * min(IMAGE_SIZE) / max(image.size)) < 1:
        raise ValueError("The image aspect ratio is too extreme for analysis.")


def preprocess_image(image: Image.Image, size: int = 256) -> tuple[np.ndarray, dict[str, Any]]:
    """Match legacy ImageOps.pad grayscale preprocessing exactly."""
    validate_image(image)
    if size not in (256, 384):
        raise ValueError("The frozen pipeline supports only 256 and 384 pixel inputs")
    target_size = (size, size)
    gray = image.convert("L")
    padded = ImageOps.pad(gray, target_size, method=Image.Resampling.BILINEAR, color=0)
    array = np.asarray(padded, dtype=np.float32) / 255.0
    # Use Pillow's own resize/rounding to locate the content within its padding.
    fitted = ImageOps.contain(gray, target_size, method=Image.Resampling.BILINEAR)
    left = round((size - fitted.width) * 0.5)
    top = round((size - fitted.height) * 0.5)
    geometry = {"original_size": image.size,
                "content_box": (left, top, left + fitted.width, top + fitted.height),
                "padded_size": target_size}
    return np.ascontiguousarray(array), geometry


def _model_classes(torch: Any, nn: Any, resnet18: Any, efficientnet_b3: Any) -> dict[str, type]:
    """State-dict compatible copies of the evaluated model definitions."""
    def conv_block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class DecoderBlock(nn.Module):
        def __init__(self, cin, skip_channels, cout):
            super().__init__()
            self.conv = conv_block(cin + skip_channels, cout)

        def forward(self, x, skip):
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class ResNetUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = resnet18(weights=None)
            self.encoder.fc = nn.Identity()
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
            self.dropout = nn.Dropout2d(.2)
            self.full_res = conv_block(1, 16)
            self.dec4 = DecoderBlock(512, 256, 128)
            self.dec3 = DecoderBlock(128, 128, 64)
            self.dec2 = DecoderBlock(64, 64, 32)
            self.dec1 = DecoderBlock(32, 64, 16)
            self.dec0 = DecoderBlock(16, 16, 16)
            self.output = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            e0 = self.full_res(x)
            rgb = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
            e = self.encoder
            e1 = e.relu(e.bn1(e.conv1(rgb)))
            e2 = e.layer1(e.maxpool(e1))
            e3 = e.layer2(e2)
            e4 = e.layer3(e3)
            x = self.dropout(e.layer4(e4))
            x = self.dec4(x, e4)
            x = self.dec3(x, e3)
            x = self.dec2(x, e2)
            x = self.dec1(x, e1)
            x = self.dec0(x, e0)
            return self.output(x)

    class MultiTaskUNet(ResNetUNet):
        def __init__(self):
            super().__init__()
            self.detection = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                           nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 1))

        def forward(self, x):
            e0 = self.full_res(x)
            rgb = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
            e = self.encoder
            e1 = e.relu(e.bn1(e.conv1(rgb)))
            e2 = e.layer1(e.maxpool(e1))
            e3 = e.layer2(e2)
            e4 = e.layer3(e3)
            features = e.layer4(e4)
            detection = self.detection(features).squeeze(1)
            x = self.dropout(features)
            x = self.dec4(x, e4)
            x = self.dec3(x, e3)
            x = self.dec2(x, e2)
            x = self.dec1(x, e1)
            x = self.dec0(x, e0)
            return self.output(x), detection

    class BreastClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = resnet18(weights=None)
            self.encoder.fc = nn.Identity()
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
            self.presence = nn.Sequential(nn.Dropout(.3), nn.Linear(512, 1))
            self.pathology = nn.Sequential(nn.Dropout(.3), nn.Linear(512, 1))

        def forward(self, x):
            feat = self.encoder((x.repeat(1, 3, 1, 1) - self.mean) / self.std)
            return self.presence(feat).squeeze(1), self.pathology(feat).squeeze(1)

    class BreastClassifierV4(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = efficientnet_b3(weights=None)
            n = self.encoder.classifier[-1].in_features
            self.encoder.classifier = nn.Identity()
            self.presence = nn.Sequential(nn.Dropout(.4), nn.Linear(n, 1))
            self.pathology = nn.Sequential(nn.Dropout(.4), nn.Linear(n, 1))
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        def forward(self, x):
            f = self.encoder((x.expand(-1, 3, -1, -1) - self.mean) / self.std)
            return self.presence(f).squeeze(1), self.pathology(f).squeeze(1)

    class Conv(nn.Sequential):
        def __init__(self, cin, cout):
            super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                             nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                             nn.BatchNorm2d(cout), nn.SiLU(inplace=True))

    class EfficientUNetPP(nn.Module):
        def __init__(self):
            super().__init__()
            base = efficientnet_b3(weights=None)
            self.encoder = base.features[:8]
            self.taps = (1, 2, 3, 5, 7)
            ch = (24, 32, 48, 136, 384)
            d = (24, 32, 48, 80, 128)
            self.project = nn.ModuleList([
                nn.Sequential(nn.Conv2d(c, k, 1, bias=False), nn.BatchNorm2d(k), nn.SiLU(inplace=True))
                for c, k in zip(ch, d)])
            self.nodes = nn.ModuleDict({f"{i}_{j}": Conv(j * d[i] + d[i + 1], d[i])
                                        for j in range(1, 5) for i in range(5 - j)})
            self.head = nn.Sequential(nn.Dropout2d(.10), nn.Conv2d(d[0], 1, 1))
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

        def forward(self, x):
            size = x.shape[-2:]
            z = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
            n = {}
            i = 0
            for k, block in enumerate(self.encoder):
                z = block(z)
                if k in self.taps:
                    n[i, 0] = self.project[i](z)
                    i += 1
            for j in range(1, 5):
                for i in range(5 - j):
                    up = nn.functional.interpolate(n[i + 1, j - 1], size=n[i, 0].shape[-2:],
                                                   mode="bilinear", align_corners=False)
                    n[i, j] = self.nodes[f"{i}_{j}"](torch.cat([n[i, k] for k in range(j)] + [up], 1))
            return nn.functional.interpolate(self.head(n[0, 4]), size=size,
                                             mode="bilinear", align_corners=False)

    return {"V1": BreastClassifier, "V3_epoch1": BreastClassifier,
            "V4": BreastClassifierV4, "V9": EfficientUNetPP, "V8": MultiTaskUNet}


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def apply_frozen_rules(presence: float, probability: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    """Apply both frozen rules to ORIGINAL outputs independently, never in cascade."""
    probability = np.asarray(probability, dtype=np.float32)
    if probability.shape != IMAGE_SIZE or not np.isfinite(probability).all() or not math.isfinite(presence):
        raise ValueError("Invalid original model outputs for frozen fusion")
    original_mask = probability >= config["segmentation_threshold"]
    # Keep NumPy float32 comparison semantics identical to the batch evaluator,
    # including equality at the frozen decision boundaries.
    p = np.asarray([presence], dtype=np.float32)
    area = np.asarray([original_mask.sum()])
    peak = np.asarray([probability.max()], dtype=np.float32)
    q = p.copy()
    r = config["classification_rule"]
    weak = (area <= r["weak_area"]) & (peak <= r["weak_peak"]) & (p < r["presence_cap"])
    strong = (area >= r["strong_area"]) & (peak >= r["strong_peak"]) & (p >= r["presence_floor"])
    q[weak] = 0.
    q[strong] = 1.
    r = config["segmentation_rule"]
    gate = (p < r["presence_cap"]) & (area <= r["max_area"]) & (peak <= r["max_peak"]) & (area > 0)
    final_mask = original_mask.copy()
    if gate[0]:
        final_mask[:] = False
    return {"raw_binary_mask": original_mask, "binary_mask": final_mask,
            "fused_presence_score": float(q[0]), "mask_removed": bool(gate[0]),
            "raw_mask_pixels_256": int(area[0]), "mask_peak": float(peak[0]),
            "presence_rule": "promoted" if strong[0] else "suppressed" if weak[0] else "unchanged"}


class ModelService:
    """Final frozen five-model ensemble, with independently applied fusion rules."""
    def __init__(self, project_root: str | Path, device: str = "cpu", cpu_threads: int | None = 4):
        self.project_root = Path(project_root).resolve()
        self.asset_status = check_assets(self.project_root, verify_hashes=True)
        if not self.asset_status["ready"]:
            raise ValueError("\n".join(self.asset_status["errors"]))
        import torch
        from torch import nn
        from torchvision.models import resnet18, efficientnet_b3

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available. Use device='cpu'.")
        if cpu_threads is not None and (isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1):
            raise ValueError("cpu_threads must be a positive integer or None")
        if self.device.type == "cpu" and cpu_threads is not None:
            # Small 256px batches can become much slower when every convolution
            # starts dozens of CPU threads. This affects this app process only.
            torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
        constructors = _model_classes(torch, nn, resnet18, efficientnet_b3)
        self.models = {}
        for name, constructor in constructors.items():
            model = constructor()
            state = torch.load(self.project_root / MODEL_FILENAMES[name], map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            self.models[name] = model.to(self.device).eval()
        self.config = self.asset_status["frozen_config"]
        self.ensemble_config = self.asset_status["ensemble_config"]
        self.classifier_config = self.asset_status["classifier_config"]
        self.parameter_counts = {name: sum(p.numel() for p in model.parameters())
                                 for name, model in self.models.items()}
        self._lock = threading.Lock()

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Return model outputs plus export bytes, entirely in memory.

        Scores are sigmoid model outputs, not calibrated confidence estimates.
        The malignant score is conditional on a lesion; it is not a three-class
        probability. Original and final masks are both retained so that the
        evaluated fusion's mask-removal rule is explicit and auditable.
        """
        with self._lock:
            return self._predict(image)

    def _predict(self, image: Image.Image) -> dict[str, Any]:
        started = time.perf_counter()
        input256, geometry = preprocess_image(image)
        input384, geometry384 = preprocess_image(image, 384)
        torch = self._torch
        oldx = torch.from_numpy(input256)[None, None].to(self.device)
        newx = torch.from_numpy(input384)[None, None].to(self.device)

        def heads(model, x):
            p, m = model(x)
            pf, mf = model(x.flip(3))
            return ((p.sigmoid() + pf.sigmoid()) / 2).cpu().numpy(), ((m.sigmoid() + mf.sigmoid()) / 2).cpu().numpy()

        with torch.inference_mode():
            p1, m1 = heads(self.models["V1"], oldx)
            p3, _ = heads(self.models["V3_epoch1"], oldx)
            _, m4 = heads(self.models["V4"], newx)
            # Preserve NumPy float32 ensemble arithmetic from evaluate_frozen.
            p = .25 * p1 + .75 * p3
            m = .25 * m1 + .75 * m4
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                a9 = self.models["V9"](newx).float().sigmoid()
                b9 = self.models["V9"](newx.flip(3)).float().sigmoid().flip(3)
            p9 = torch.nn.functional.interpolate((a9 + b9) / 2, size=IMAGE_SIZE,
                                                 mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            a8 = self.models["V8"](oldx)[0].sigmoid()
            b8 = self.models["V8"](oldx.flip(3))[0].sigmoid().flip(3)
            p8 = ((a8 + b8) / 2)[:, 0].cpu().numpy()
            probability = (.75 * p9 + .25 * p8)[0]
            presence = float(p[0])
            malignant = float(m[0])
        if not (np.isfinite(probability).all() and math.isfinite(presence) and math.isfinite(malignant)):
            raise RuntimeError("The models produced invalid numerical outputs")
        fusion = apply_frozen_rules(presence, probability, self.config)
        mask = fusion["binary_mask"]
        raw_mask = fusion["raw_binary_mask"]
        fused_presence = fusion["fused_presence_score"]
        classifier_present = bool(np.asarray([fused_presence], dtype=np.float32)[0] >= np.float32(self.config["presence_threshold"]))
        malignant_decision = bool(m[0] >= np.float32(self.config["malignant_threshold"]))
        decision = "normal" if not classifier_present else (
            "malignant" if malignant_decision else "benign")
        raw_decision = "normal" if p[0] < np.float32(self.config["presence_threshold"]) else (
            "malignant" if malignant_decision else "benign")
        segmentation_present = bool(mask.any())
        disagreement = segmentation_present != classifier_present
        elapsed = time.perf_counter() - started

        padded_mask = Image.fromarray(mask.astype(np.uint8) * 255)
        raw_padded_mask = Image.fromarray(raw_mask.astype(np.uint8) * 255)
        original_mask_image = padded_mask.crop(geometry["content_box"]).resize(
            image.size, resample=Image.Resampling.NEAREST)
        raw_original_mask_image = raw_padded_mask.crop(geometry["content_box"]).resize(
            image.size, resample=Image.Resampling.NEAREST)
        original_mask = np.asarray(original_mask_image, dtype=np.uint8)
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        selected = original_mask > 0
        color = [220, 38, 38] if decision == "malignant" else [245, 158, 11]
        rgb[selected] = .58 * rgb[selected] + .42 * np.array(color, dtype=np.float32)
        overlay = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        model_info = {
            "segmentation": "V9 Corrected (75%) + V8 (25%)",
            "presence": "ResNet18 V1 (25%) + V3 epoch 1 (75%)",
            "malignancy": "ResNet18 V1 (25%) + EfficientNet-B3 V4 epoch 9 (75%)",
            "classifier": "V1 + V3 epoch 1 + V4 epoch 9",
            "ensemble_weights": self.config["segmentation_weights"],
            "presence_weights": self.config["presence_weights"],
            "malignancy_weights": self.config["malignancy_weights"],
            "segmentation_threshold": self.config["segmentation_threshold"],
            "presence_threshold": self.config["presence_threshold"],
            "malignant_threshold": self.config["malignant_threshold"],
            "tta": "horizontal flip; mean of sigmoid outputs",
            "classification_rule": self.config["classification_rule"],
            "segmentation_rule": self.config["segmentation_rule"],
            "rule_inputs": self.config["rule_inputs"],
            "input_size": list(IMAGE_SIZE),
            "input_sizes": self.config["input_sizes"],
            "parameter_counts": self.parameter_counts,
            "device": str(self.device),
            "cpu_threads": torch.get_num_threads() if self.device.type == "cpu" else None,
            "frozen_config_sha256": self.asset_status["config_sha256"],
            "weights_sha256": {entry["name"]: entry["sha256"]
                               for entry in self.asset_status["assets"] if "sha256" in entry},
        }
        per_model_scores = {"V1_presence": float(p1[0]), "V3_epoch1_presence": float(p3[0]),
                            "V1_malignancy": float(m1[0]), "V4_malignancy": float(m4[0])}
        report = {
            "decision": decision,
            "raw_decision": raw_decision,
            "raw_presence_score": presence,
            "fused_presence_score": fused_presence,
            "presence_score": fused_presence,
            "malignant_given_lesion_score": malignant,
            "per_model_scores": per_model_scores,
            "scores_calibrated": False,
            "score_interpretation": "Uncalibrated model scores. Fusion can set presence to 0 or 1; this is not clinical certainty. Malignancy is conditional on a lesion.",
            "segmentation_present": segmentation_present,
            "raw_segmentation_present": bool(raw_mask.any()),
            "classifier_present": classifier_present,
            "agreement": not disagreement,
            "disagreement": disagreement,
            "raw_disagreement": bool(raw_mask.any()) != (raw_decision != "normal"),
            "mask_removed": fusion["mask_removed"],
            "presence_rule": fusion["presence_rule"],
            "raw_mask_pixels_256": fusion["raw_mask_pixels_256"],
            "mask_peak": fusion["mask_peak"],
            "mask_pixels_256": int(mask.sum()),
            "original_size": list(image.size),
            "elapsed_seconds": elapsed,
            "model_info": model_info,
            "use": "Academic demonstration; not a clinical diagnosis.",
        }
        return {
            **report,
            "original_size": image.size,
            "probability_mask": probability.astype(np.float32, copy=False),
            "raw_binary_mask": raw_mask,
            "binary_mask": mask,
            "input256": input256,
            "input384": input384,
            "geometry": geometry,
            "geometry384": geometry384,
            "mask_original": original_mask,
            "raw_mask_original": np.asarray(raw_original_mask_image, dtype=np.uint8),
            "original_png": _png(image.convert("RGB")),
            "mask_png": _png(original_mask_image),
            "mask256_png": _png(padded_mask),
            "raw_mask_png": _png(raw_original_mask_image),
            "raw_mask256_png": _png(raw_padded_mask),
            "overlay_png": _png(overlay),
            "report_json": json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        }
