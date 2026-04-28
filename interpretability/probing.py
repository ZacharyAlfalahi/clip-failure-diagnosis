""" Layer-wise Linear Probing for CLIP Failure Localisation
===========================================================
Trains a lightweight logistic regression probe at each CLIP transformer
layer to predict whether an image will be a failure case. The layer at
which probe accuracy drops most sharply is the failure localisation point.

Usage (standalone, for building the probe bank):
    python -m interpretability.probing --build

Usage (inference, called by pipeline):
    from interpretability.probing import ProbingAnalyser
    analyser = ProbingAnalyser.load()
    result = analyser.analyse(image_path, model)

Design notes:
- CLIP ViT-B/32 (clip-ViT-B-32 via SentenceTransformer) has 12 transformer
  layers. We register forward hooks on each layer's output to capture the
  [CLS] token activation at each depth.
- Probes are logistic regression trained on (activation, is_failure) pairs
  accumulated over the dataset. Labels come from the existing CLIP confidence
  threshold — no new annotation needed.
- The failure layer is the earliest layer where probe accuracy exceeds
  PROBE_CHANCE_THRESHOLD above random chance, indicating the representation
  is already corrupted at that depth.
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass, field
from typing import Optional

import faiss
import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (falls back to defaults if not set in config.py)
# ---------------------------------------------------------------------------
PROBE_LAYERS: list[int] = getattr(config, "PROBE_LAYERS", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
PROBE_TEST_SIZE: float = getattr(config, "PROBE_TEST_SIZE", 0.2)
PROBE_MIN_SAMPLES: int = getattr(config, "PROBE_MIN_SAMPLES", 20)
PROBE_BANK_PATH: str = getattr(config, "PROBE_BANK_PATH", "probe_bank.pkl")
FAILURE_CONFIDENCE_THRESHOLD: float = getattr(config, "FAILURE_CONFIDENCE_THRESHOLD", 0.50)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LayerProbeResult:
    """Result of a single layer's probe evaluation."""
    layer: int
    accuracy: float          # mean balanced accuracy across CV folds
    accuracy_std: float      # std across folds — measures result stability
    train_accuracy: float
    n_train: int
    n_test: int


@dataclass
class ProbingResult:
    """Full probing output for one image."""
    layer_accuracies: dict[int, float]          # layer → probe accuracy on held-out set
    failure_layer: Optional[int]                 # earliest layer where failure is detectable
    failure_layer_accuracy: Optional[float]      # probe accuracy at that layer
    activations: dict[int, np.ndarray]           # layer → [CLS] activation vector
    probe_results: list[LayerProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "layer_accuracies": self.layer_accuracies,
            "failure_layer": self.failure_layer,
            "failure_layer_accuracy": self.failure_layer_accuracy,
            # activations are numpy arrays — omit from serialisable dict
        }


# ---------------------------------------------------------------------------
# Activation extraction via forward hooks
# ---------------------------------------------------------------------------

def _extract_layer_activations(
    image_path: str,
    model,
    layers: list[int],
) -> dict[int, np.ndarray]:
    """Extract [CLS] token activations from specified transformer layers.

    Registers forward hooks on the ViT encoder layers, runs a single
    forward pass, then removes all hooks. Returns a dict mapping
    layer index → activation vector (float32, shape [hidden_dim]).

    Args:
        image_path: Path to input image.
        model: SentenceTransformer wrapping CLIP ViT-B/32.
        layers: List of layer indices to extract (0-indexed).

    Returns:
        Dict of {layer_idx: activation_array}.
    """
    activations: dict[int, np.ndarray] = {}
    hooks = []

    try:
        # SentenceTransformer(clip-ViT-B-32)[0] is the CLIPModel wrapper.
        # The ViT encoder lives at model[0].auto_model.vision_model.encoder.layers
        encoder_layers = model[0].auto_model.vision_model.encoder.layers

        def _make_hook(layer_idx: int):
            def _hook(module, input, output):
                # output is a tuple; first element is the hidden state [batch, seq, hidden]
                hidden = output[0] if isinstance(output, tuple) else output
                # [CLS] token is index 0
                cls_vec = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
                activations[layer_idx] = cls_vec
            return _hook

        for layer_idx in layers:
            if layer_idx < len(encoder_layers):
                h = encoder_layers[layer_idx].register_forward_hook(_make_hook(layer_idx))
                hooks.append(h)
            else:
                logger.warning("Layer %d does not exist in this model (max %d).", layer_idx, len(encoder_layers) - 1)

        # Forward pass
        image = Image.open(image_path).convert("RGB")
        model.encode(image, convert_to_numpy=True)

    except AttributeError as e:
        logger.warning("Could not access ViT encoder layers: %s. Model architecture may differ.", e)
    finally:
        for h in hooks:
            h.remove()

    return activations


# ---------------------------------------------------------------------------
# Probe bank — trained probes per layer
# ---------------------------------------------------------------------------

class ProbeBank:
    """Collection of trained logistic regression probes, one per layer.

    Trained offline over a dataset and persisted to disk. At inference
    time, loaded once and reused across all images.
    """

    def __init__(self):
        self.probes: dict[int, object] = {}       # layer → fitted LogisticRegression
        self.layer_results: dict[int, LayerProbeResult] = {}
        self.is_trained: bool = False

    def train(
        self,
        activation_matrix: dict[int, np.ndarray],
        labels: np.ndarray,
    ) -> dict[int, LayerProbeResult]:
        """Train one logistic regression probe per layer.

        Args:
            activation_matrix: {layer: array of shape [n_samples, hidden_dim]}
            labels: Binary array of shape [n_samples] — 1 = failure, 0 = success.

        Returns:
            Dict of {layer: LayerProbeResult} with train/test accuracies.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils import resample

        results: dict[int, LayerProbeResult] = {}

        for layer, X in activation_matrix.items():
            n_samples = X.shape[0]
            if n_samples < PROBE_MIN_SAMPLES:
                logger.warning("Layer %d: only %d samples, skipping probe training.", layer, n_samples)
                continue

            # Balance classes by undersampling majority to minority size.
            # This prevents probes from learning the base failure rate rather
            # than layer-specific representational signal.
            unique_classes, class_counts = np.unique(labels, return_counts=True)
            if len(unique_classes) > 1:
                n_min = int(class_counts.min())
                balanced_idx = []
                for cls in unique_classes:
                    cls_idx = np.where(labels == cls)[0]
                    sampled = resample(cls_idx, n_samples=n_min, random_state=42, replace=False)
                    balanced_idx.append(sampled)
                balanced_idx = np.concatenate(balanced_idx)
                np.random.seed(42)
                np.random.shuffle(balanced_idx)
                X_bal = X[balanced_idx]
                y_bal = labels[balanced_idx]
            else:
                X_bal, y_bal = X, labels

            if len(X_bal) < PROBE_MIN_SAMPLES:
                logger.warning("Layer %d: only %d balanced samples, skipping.", layer, len(X_bal))
                continue

            # 5-fold cross-validation with PCA + logistic regression pipeline.
            # CV gives mean and std accuracy across folds — more reliable than
            # a single train/test split and produces error bars for the chart.
            from sklearn.decomposition import PCA
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            from sklearn.pipeline import Pipeline

            n_pca = min(50, X_bal.shape[0] // 5 - 1, X_bal.shape[1])
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_pca, random_state=42)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42, C=0.01)),
            ])

            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(
                pipe, X_bal, y_bal,
                cv=cv,
                scoring="balanced_accuracy",
                n_jobs=-1,
            )
            test_acc = float(np.mean(cv_scores))
            test_acc_std = float(np.std(cv_scores))

            # Fit final probe on all balanced data for inference use
            pipe.fit(X_bal, y_bal)
            self.probes[layer] = pipe

            train_acc = float(balanced_accuracy_score(y_bal, pipe.predict(X_bal)))

            # Store probe + scaler together

            result = LayerProbeResult(
                layer=layer,
                accuracy=test_acc,
                accuracy_std=test_acc_std,
                train_accuracy=train_acc,
                n_train=int(len(X_bal) * 0.8),
                n_test=int(len(X_bal) * 0.2),
            )
            results[layer] = result
            self.layer_results[layer] = result

            logger.info(
                "Layer %2d probe — test_acc=%.3f  train_acc=%.3f  (n=%d)",
                layer, test_acc, train_acc, n_samples,
            )

        self.is_trained = bool(self.probes)
        return results

    def predict_layer(self, layer: int, activation: np.ndarray) -> Optional[float]:
        """Return failure probability for one activation vector at a given layer.

        Returns None if no probe exists for that layer.
        Handles both Pipeline (new) and tuple (legacy) probe formats.
        """
        if layer not in self.probes:
            return None
        probe = self.probes[layer]
        try:
            # New format: sklearn Pipeline
            if hasattr(probe, "predict_proba"):
                prob = probe.predict_proba(activation.reshape(1, -1))[0]
            # Legacy format: (clf, scaler) or (clf, scaler, pca)
            elif isinstance(probe, tuple):
                if len(probe) == 3:
                    clf, scaler, pca = probe
                else:
                    clf, scaler = probe
                    pca = None
                x = scaler.transform(activation.reshape(1, -1))
                if pca is not None:
                    x = pca.transform(x)
                prob = clf.predict_proba(x)[0]
            else:
                return None
            return float(prob[1]) if len(prob) > 1 else float(prob[0])
        except Exception as e:
            logger.warning("predict_layer failed for layer %d: %s", layer, e)
            return None

    def save(self, path: str = PROBE_BANK_PATH) -> None:
        # Serialise layer_results as plain dicts to avoid pickle module-path
        # issues when loading from a different __main__ context.
        # probes contain (clf, scaler, pca) — all sklearn objects with stable
        # module paths, so they serialise correctly.
        serialisable_results = {
            layer: {
                "layer": r.layer,
                "accuracy": r.accuracy,
                "accuracy_std": getattr(r, "accuracy_std", 0.0),
                "train_accuracy": r.train_accuracy,
                "n_train": r.n_train,
                "n_test": r.n_test,
            }
            for layer, r in self.layer_results.items()
        }
        with open(path, "wb") as f:
            pickle.dump({
                "probes": self.probes,
                "layer_results": serialisable_results,
                "is_trained": self.is_trained,
                "version": 2,  # marks PCA-enabled format
            }, f)
        logger.info("ProbeBank saved to '%s' (%d probes).", path, len(self.probes))

    @classmethod
    def load(cls, path: str = PROBE_BANK_PATH) -> "ProbeBank":
        bank = cls()
        if not os.path.exists(path):
            logger.info("No probe bank found at '%s'. Will need training first.", path)
            return bank
        with open(path, "rb") as f:
            data = pickle.load(f)
        bank.probes = data["probes"]
        # Reconstruct LayerProbeResult from plain dicts
        bank.layer_results = {
            layer: LayerProbeResult(
                layer=d["layer"],
                accuracy=d["accuracy"],
                accuracy_std=d.get("accuracy_std", 0.0),
                train_accuracy=d["train_accuracy"],
                n_train=d["n_train"],
                n_test=d["n_test"],
            )
            for layer, d in data["layer_results"].items()
        }
        bank.is_trained = data["is_trained"]
        logger.info("ProbeBank loaded from '%s' (%d probes).", path, len(bank.probes))
        return bank


# ---------------------------------------------------------------------------
# Dataset builder — accumulates activations + labels over a batch
# ---------------------------------------------------------------------------

class ActivationDatasetBuilder:
    """Accumulates per-layer activations and failure labels over a dataset.

    Call .add() for each image, then .build() to get arrays ready for
    ProbeBank.train().
    """

    def __init__(self, layers: list[int] | None = None):
        self.layers = layers if layers is not None else getattr(config, "PROBE_LAYERS", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        self._activations: dict[int, list[np.ndarray]] = {l: [] for l in self.layers}
        self._labels: list[int] = []

    def add(
        self,
        image_path: str,
        model,
        is_failure: bool,
    ) -> bool:
        """Extract and store activations for one image.

        Returns True on success, False if extraction failed.
        """
        acts = _extract_layer_activations(image_path, model, self.layers)
        if not acts:
            return False
        for layer, vec in acts.items():
            self._activations[layer].append(vec)
        self._labels.append(int(is_failure))
        return True

    def build(self) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """Return (activation_matrix, labels) ready for ProbeBank.train()."""
        matrix = {
            layer: np.stack(vecs, axis=0)
            for layer, vecs in self._activations.items()
            if vecs
        }
        labels = np.array(self._labels, dtype=int)
        return matrix, labels

    @property
    def n_samples(self) -> int:
        return len(self._labels)


# ---------------------------------------------------------------------------
# Main analyser — combines extraction + probe inference
# ---------------------------------------------------------------------------

class ProbingAnalyser:
    """End-to-end probing: extract activations, run probes, localise failure.

    Typical usage:
        analyser = ProbingAnalyser(probe_bank)
        result = analyser.analyse(image_path, clip_model)
    """

    # Accuracy above this at a given layer is considered meaningful
    DETECTION_THRESHOLD: float = 0.52

    def __init__(self, probe_bank: Optional[ProbeBank] = None):
        self.probe_bank = probe_bank or ProbeBank.load()

    @classmethod
    def load(cls, path: str = PROBE_BANK_PATH) -> "ProbingAnalyser":
        return cls(ProbeBank.load(path))

    def analyse(
        self,
        image_path: str,
        model,
        layers: list[int] | None = None,
    ) -> ProbingResult:
        """Run probing analysis for a single image.

        If the probe bank is not yet trained, returns a ProbingResult with
        empty layer_accuracies and failure_layer=None. This is a graceful
        degradation — the rest of the pipeline continues normally.

        Args:
            image_path: Path to image file.
            model: Loaded SentenceTransformer (CLIP).
            layers: Which layers to probe.

        Returns:
            ProbingResult with layer accuracies and failure localisation.
        """
        if layers is None:
            layers = getattr(config, "PROBE_LAYERS", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        activations = _extract_layer_activations(image_path, model, layers)

        if not self.probe_bank.is_trained or not activations:
            return ProbingResult(
                layer_accuracies={},
                failure_layer=None,
                failure_layer_accuracy=None,
                activations=activations,
            )

        # Get failure probability per layer for this image
        layer_failure_probs: dict[int, float] = {}
        for layer, vec in activations.items():
            prob = self.probe_bank.predict_layer(layer, vec)
            if prob is not None:
                layer_failure_probs[layer] = prob

        # Layer accuracies from the trained probe bank (dataset-level, not per-image)
        layer_accuracies = {
            layer: result.accuracy
            for layer, result in self.probe_bank.layer_results.items()
        }

        # Failure layer: layer with HIGHEST failure probability.
        # Previously used earliest-above-threshold which caused misleading
        # results (layer 0 dominated despite having lowest probe accuracy).
        # Highest-probability layer correctly identifies where failure signal
        # is strongest, aligning with the probe accuracy curve.
        failure_layer = None
        failure_layer_accuracy = None
        if layer_failure_probs:
            failure_layer = max(layer_failure_probs, key=layer_failure_probs.get)
            # Only report if above detection threshold — below = inconclusive
            if layer_failure_probs[failure_layer] < self.DETECTION_THRESHOLD:
                failure_layer = None
            else:
                failure_layer_accuracy = layer_accuracies.get(failure_layer)

        return ProbingResult(
            layer_accuracies=layer_accuracies,
            failure_layer=failure_layer,
            failure_layer_accuracy=failure_layer_accuracy,
            activations=activations,
            probe_results=list(self.probe_bank.layer_results.values()),
        )


# ---------------------------------------------------------------------------
# CLI entry point — build probe bank from existing pipeline output
# ---------------------------------------------------------------------------

def build_probe_bank_from_batch(
    batch_results_path: str,
    model,
    layers: list[int] | None = None,
    output_path: str = PROBE_BANK_PATH,
) -> ProbeBank:
    """Build and save a ProbeBank from batch_results.json.

    Reads the existing pipeline output to get failure labels
    (is_failure_candidate), extracts activations from CLIP for each image,
    trains probes, and saves the bank.

    Args:
        batch_results_path: Path to batch_results.json from the pipeline.
        model: Loaded SentenceTransformer (CLIP).
        layers: Which ViT layers to probe.
        output_path: Where to save the trained probe bank.

    Returns:
        Trained ProbeBank.
    """
    import json

    print(f"[Probing] Building probe bank from '{batch_results_path}'...")

    with open(batch_results_path) as f:
        data = json.load(f)

    records = data.get("results", [])
    builder = ActivationDatasetBuilder(layers=layers)

    n_failures = 0
    n_successes = 0
    n_failed = 0

    for rec in records:
        image_path = rec.get("image_path", "")
        is_failure = bool(rec.get("is_failure_candidate", False))

        if not os.path.exists(image_path):
            n_failed += 1
            continue

        ok = builder.add(image_path, model, is_failure)
        if ok:
            if is_failure:
                n_failures += 1
            else:
                n_successes += 1
        else:
            n_failed += 1

    print(
        f"[Probing] Dataset: {n_failures} failures, {n_successes} successes, "
        f"{n_failed} skipped. Total: {builder.n_samples}."
    )

    if builder.n_samples < PROBE_MIN_SAMPLES:
        print(f"[Probing] Insufficient samples ({builder.n_samples} < {PROBE_MIN_SAMPLES}). "
              "Run the pipeline on more images first.")
        return ProbeBank()

    activation_matrix, labels = builder.build()

    bank = ProbeBank()
    bank.train(activation_matrix, labels)
    bank.save(output_path)

    print(f"[Probing] Probe bank saved to '{output_path}'.")
    return bank


if __name__ == "__main__":
    import argparse
    import json
    from indexing.faiss_clip_indexer import load_clip_model

    parser = argparse.ArgumentParser(description="Build CLIP layer probes from pipeline output.")
    parser.add_argument("--batch", default="batch_results.json", help="Path to batch_results.json")
    parser.add_argument("--output", default=PROBE_BANK_PATH, help="Output probe bank path")
    parser.add_argument("--skip-entanglement", action="store_true",
                        help="Skip entanglement analysis after probing")
    args = parser.parse_args()

    print("[Probing] Loading CLIP model...")
    clip_model = load_clip_model()
    bank = build_probe_bank_from_batch(args.batch, clip_model, output_path=args.output)

    # Automatically run entanglement analysis and correlation after probing
    if not args.skip_entanglement and bank.is_trained:
        print("\n[Probing] Running entanglement analysis (Madasu et al. inspired)...")
        from interpretability.entanglement import EntanglementAnalyser

        with open(args.batch) as f:
            batch_data = json.load(f)
        image_paths = [r["image_path"] for r in batch_data.get("results", [])
                       if r.get("image_path")]

        max_images = getattr(config, "ENTANGLEMENT_MAX_IMAGES", 200)
        analyser = EntanglementAnalyser(clip_model)
        scores = analyser.compute_model_scores(image_paths, max_images=max_images)
        correlation = analyser.correlate_with_probing(scores, bank)

        output_data = {
            "entanglement_scores": scores.to_dict(),
            "probing_correlation": correlation.to_dict() if correlation else None,
        }
        with open("entanglement_scores.json", "w") as f:
            json.dump(output_data, f, indent=2)
        print("[Probing] Entanglement scores saved to 'entanglement_scores.json'.")