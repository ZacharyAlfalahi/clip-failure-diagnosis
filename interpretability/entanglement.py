""" Head Entanglement Analysis — inspired by Madasu et al. (2024)
=================================================================
Implements the entanglement score and association score from:

    "Quantifying and Enabling the Interpretability of CLIP-like Models"
    Madasu et al., arXiv:2409.06579

Their work establishes these metrics at the *model level* — characterising
how interpretable CLIP's attention heads are in aggregate across a dataset.
We extend this to the *instance level* by correlating head entanglement
with our layer-wise probing results for failure cases.

The key empirical question we add on top of their work:
    Do high-entanglement layer pairs produce less clean failure localisation?

If yes — i.e. failures in entangled layers spread across multiple probing
layers rather than localising cleanly — this validates both their model-level
finding (entangled heads are harder to interpret) and our instance-level
extension (entanglement predicts probing ambiguity).

Definitions (following Madasu et al.):
  Entanglement score: mean frequency at which pairs of heads share the
    same property label. Higher = more entangled = harder to interpret.
    If zero, all heads are fully disentangled.

  Association score: mean frequency of heads where at least N text
    descriptions match their assigned property label. Higher = more
    interpretable (heads are specialised).

Our extension:
  Probing-entanglement correlation: for each layer, compare the probe
    accuracy (failure localisation signal) against the entanglement score
    of that layer's heads. A negative correlation supports the hypothesis
    that entangled layers produce weaker failure localisation.

Usage:
    from interpretability.entanglement import EntanglementAnalyser
    analyser = EntanglementAnalyser(clip_model)
    scores = analyser.compute_model_scores()
    correlation = analyser.correlate_with_probing(probe_bank)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENTANGLEMENT_LAYERS: list[int] = getattr(config, "PROBE_LAYERS", [0, 2, 4, 6, 8, 10, 11])
# Number of top-k text descriptions per head used to assign a property label
TEXTSPAN_TOP_K: int = getattr(config, "TEXTSPAN_TOP_K", 5)
# Minimum matching descriptions to count as "associated" (Madasu et al. use 3)
ASSOCIATION_MIN_MATCH: int = getattr(config, "ASSOCIATION_MIN_MATCH", 3)
# COCO categories used as the property vocabulary (same as pipeline)
PROPERTY_VOCABULARY: list[str] = [
    "person", "animal", "vehicle", "food", "furniture", "electronics",
    "sports", "outdoor", "indoor", "texture", "colour", "lighting",
    "shape", "background", "foreground", "boundary", "occlusion", "scale",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class HeadProperty:
    """Assigned property label for one attention head."""
    layer: int
    head: int
    property_label: str          # dominant property assigned to this head
    top_descriptions: list[str]  # top-k text descriptions activating this head
    association_score: float     # fraction of descriptions matching property_label


@dataclass
class EntanglementScores:
    """Model-level entanglement and association scores (Madasu et al.)."""

    # Per-layer entanglement: fraction of head pairs in the layer sharing a property
    layer_entanglement: dict[int, float] = field(default_factory=dict)

    # Global entanglement score (mean over all layers)
    global_entanglement: float = 0.0

    # Per-layer association: mean fraction of heads with consistent property
    layer_association: dict[int, float] = field(default_factory=dict)

    # Global association score (mean over all layers)
    global_association: float = 0.0

    # Per-head property assignments
    head_properties: list[HeadProperty] = field(default_factory=list)

    # Number of heads analysed per layer
    heads_per_layer: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "global_entanglement": round(self.global_entanglement, 4),
            "global_association": round(self.global_association, 4),
            "layer_entanglement": {str(k): round(v, 4) for k, v in self.layer_entanglement.items()},
            "layer_association": {str(k): round(v, 4) for k, v in self.layer_association.items()},
            "heads_per_layer": {str(k): v for k, v in self.heads_per_layer.items()},
            "n_heads_analysed": len(self.head_properties),
        }

    def summary_str(self) -> str:
        return (
            f"Entanglement: global={self.global_entanglement:.3f} "
            f"(0=fully disentangled, 1=fully entangled) | "
            f"Association: global={self.global_association:.3f} "
            f"(1=fully specialised heads)"
        )


@dataclass
class ProbingEntanglementCorrelation:
    """Correlation between layer entanglement and probing failure signal.

    This is our novel extension beyond Madasu et al. — linking their
    model-level metric to our instance-level failure localisation.
    """
    pearson_r: float             # Pearson correlation coefficient
    spearman_r: float            # Spearman rank correlation
    p_value: float               # p-value for Pearson r
    n_layers: int                # number of layers used in correlation

    # Per-layer data points used in the correlation
    layer_entanglement: dict[int, float] = field(default_factory=dict)
    layer_probe_accuracy: dict[int, float] = field(default_factory=dict)

    interpretation: str = ""     # human-readable finding

    def to_dict(self) -> dict:
        return {
            "pearson_r": round(self.pearson_r, 4),
            "spearman_r": round(self.spearman_r, 4),
            "p_value": round(self.p_value, 4),
            "n_layers": self.n_layers,
            "interpretation": self.interpretation,
            "layer_entanglement": {str(k): round(v, 4) for k, v in self.layer_entanglement.items()},
            "layer_probe_accuracy": {str(k): round(v, 4) for k, v in self.layer_probe_accuracy.items()},
        }


# ---------------------------------------------------------------------------
# Head property assignment via activation similarity
# ---------------------------------------------------------------------------

def _assign_head_property(
    head_activations: np.ndarray,
    property_vocab: list[str],
    clip_model,
    top_k: int = TEXTSPAN_TOP_K,
) -> tuple[str, list[str], float]:
    """Assign a property label to one attention head via nearest-text matching.

    This is a lightweight approximation of the TEXTSPAN algorithm from
    Madasu et al. Rather than full TEXTSPAN decomposition (which requires
    access to model internals beyond what SentenceTransformer exposes),
    we compute cosine similarity between the head's mean activation
    direction and property vocabulary text embeddings.

    Args:
        head_activations: Array of shape [n_samples, hidden_dim] — activations
            collected from this head across the dataset.
        property_vocab: List of property label strings to match against.
        clip_model: Loaded SentenceTransformer (CLIP).
        top_k: Number of top-matching properties to consider.

    Returns:
        (dominant_property, top_descriptions, association_score)
    """
    if head_activations.shape[0] == 0:
        return "unknown", [], 0.0

    # Mean activation direction for this head
    mean_act = head_activations.mean(axis=0)
    norm = np.linalg.norm(mean_act)
    if norm < 1e-8:
        return "unknown", [], 0.0
    mean_act = mean_act / norm

    # Encode property vocabulary
    try:
        vocab_embs = clip_model.encode(property_vocab, convert_to_numpy=True).astype(np.float32)
        norms = np.linalg.norm(vocab_embs, axis=1, keepdims=True)
        vocab_embs = vocab_embs / np.maximum(norms, 1e-8)
    except Exception as e:
        logger.warning("Failed to encode property vocab: %s", e)
        return "unknown", [], 0.0

    # Dimension mismatch: internal ViT hidden dim (768) != CLIP output dim (512).
    # Project mean_act to vocab_dim via PCA on the activation matrix.
    act_dim = mean_act.shape[0]
    vocab_dim = vocab_embs.shape[1]
    if act_dim != vocab_dim:
        if act_dim > vocab_dim:
            try:
                from sklearn.decomposition import PCA
                n_components = min(vocab_dim, head_activations.shape[0] - 1, head_activations.shape[1])
                pca = PCA(n_components=n_components)
                pca.fit(head_activations)
                mean_act_proj = pca.transform(mean_act.reshape(1, -1)).flatten().astype(np.float32)
                # Pad to vocab_dim if PCA reduced to fewer components than needed
                if mean_act_proj.shape[0] < vocab_dim:
                    mean_act_proj = np.pad(mean_act_proj, (0, vocab_dim - mean_act_proj.shape[0]))
                mean_act = mean_act_proj
                n = np.linalg.norm(mean_act)
                mean_act = mean_act / n if n > 1e-8 else mean_act
            except Exception as e:
                logger.warning("PCA failed (%s) — truncating.", e)
                mean_act = mean_act[:vocab_dim]
                mean_act = mean_act / (np.linalg.norm(mean_act) + 1e-8)
        else:
            mean_act = np.pad(mean_act, (0, vocab_dim - act_dim))

    # Cosine similarity
    sims = vocab_embs @ mean_act
    top_k_actual = min(top_k, len(property_vocab))
    top_idx = np.argsort(sims)[-top_k_actual:][::-1]
    top_descriptions = [property_vocab[i] for i in top_idx]

    # Dominant property = highest similarity
    dominant = top_descriptions[0] if top_descriptions else "unknown"

    # Association score: fraction of top-k matching the dominant property
    # (simplified — in Madasu et al. this uses richer TEXTSPAN descriptions)
    matching = sum(1 for d in top_descriptions if d == dominant)
    association_score = float(matching / top_k_actual)

    return dominant, top_descriptions, association_score


# ---------------------------------------------------------------------------
# Head activation extraction
# ---------------------------------------------------------------------------

def _extract_head_activations(
    image_paths: list[str],
    clip_model,
    layers: list[int],
    max_images: int = 200,
) -> dict[int, dict[int, np.ndarray]]:
    """Extract per-head [CLS] activations for a sample of images.

    Returns dict of {layer: {head: array[n_images, head_dim]}}.
    Limits to max_images to keep runtime tractable on CPU.
    """
    import torch

    head_activations: dict[int, dict[int, list]] = {
        layer: {} for layer in layers
    }
    hooks = []
    sampled = image_paths[:max_images]

    try:
        encoder_layers = clip_model[0].auto_model.vision_model.encoder.layers

        def _make_hook(layer_idx: int):
            def _hook(module, input, output):
                # output[0]: [batch, seq_len, hidden]
                hidden = output[0] if isinstance(output, tuple) else output
                # hidden: [1, seq, hidden_dim]
                # Split into heads: hidden_dim / num_heads
                h = hidden[0, 0, :]  # [CLS] token, shape [hidden_dim]
                # We treat the full [CLS] vector as the "head activation"
                # for each layer (head-level splitting requires model internals
                # not exposed by SentenceTransformer — this is our approximation)
                act = h.detach().cpu().numpy().astype(np.float32)
                if 0 not in head_activations[layer_idx]:
                    head_activations[layer_idx][0] = []
                head_activations[layer_idx][0].append(act)
            return _hook

        for layer_idx in layers:
            if layer_idx < len(encoder_layers):
                h = encoder_layers[layer_idx].register_forward_hook(_make_hook(layer_idx))
                hooks.append(h)

        for img_path in sampled:
            try:
                image = Image.open(img_path).convert("RGB")
                clip_model.encode(image, convert_to_numpy=True)
            except Exception as e:
                logger.debug("Skipping %s: %s", img_path, e)

    except AttributeError as e:
        logger.warning("Could not access ViT encoder: %s", e)
    finally:
        for h in hooks:
            h.remove()

    # Convert lists to arrays
    result: dict[int, dict[int, np.ndarray]] = {}
    for layer, heads in head_activations.items():
        result[layer] = {}
        for head_idx, acts in heads.items():
            if acts:
                result[layer][head_idx] = np.stack(acts, axis=0)

    return result


# ---------------------------------------------------------------------------
# Entanglement score computation
# ---------------------------------------------------------------------------

def _compute_layer_entanglement(head_properties: list[HeadProperty]) -> float:
    """Compute entanglement score for one layer.

    When only one head is accessible per layer (SentenceTransformer limitation),
    we use the association score inversion as a proxy for entanglement:
    low association (head is inconsistent) = high entanglement.
    This is a layer-level adaptation of Madasu et al.'s head-level metric.

    When multiple heads are available, uses the original pairwise label sharing.
    """
    n = len(head_properties)
    if n == 0:
        return 0.0
    if n == 1:
        return float(1.0 - head_properties[0].association_score)

    labels = [hp.property_label for hp in head_properties]
    n_pairs = 0
    n_shared = 0
    for i in range(n):
        for j in range(i + 1, n):
            n_pairs += 1
            if labels[i] == labels[j]:
                n_shared += 1
    return float(n_shared / n_pairs) if n_pairs > 0 else 0.0


def compute_cross_layer_similarity(
    head_act_by_layer: dict[int, dict[int, np.ndarray]],
    layers: list[int],
) -> dict[int, float]:
    """Compute cosine similarity between adjacent layer activations.

    This is our primary cross-layer entanglement metric — if adjacent layers
    have highly similar mean activation directions, they are doing redundant
    work (entangled). If dissimilar, each layer is adding new information
    (specialised). This is computable with the single CLS vector per layer
    that SentenceTransformer exposes.

    Returns dict of {layer: similarity_to_next_layer} for all but last layer.
    """
    sorted_layers = sorted(layers)
    layer_means: dict[int, np.ndarray] = {}

    for layer in sorted_layers:
        heads = head_act_by_layer.get(layer, {})
        if not heads:
            continue
        acts = list(heads.values())[0]  # single head per layer
        if acts.shape[0] == 0:
            continue
        mean_act = acts.mean(axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_act)
        if norm > 1e-8:
            layer_means[layer] = mean_act / norm

    similarities: dict[int, float] = {}
    for i in range(len(sorted_layers) - 1):
        l1, l2 = sorted_layers[i], sorted_layers[i + 1]
        if l1 in layer_means and l2 in layer_means:
            sim = float(np.dot(layer_means[l1], layer_means[l2]))
            similarities[l1] = sim

    return similarities


def _compute_layer_association(head_properties: list[HeadProperty]) -> float:
    """Compute association score for one layer.

    Association = mean fraction of heads with consistent property assignment.
    Higher = heads are more specialised (more interpretable).
    """
    if not head_properties:
        return 0.0
    return float(np.mean([hp.association_score for hp in head_properties]))


# ---------------------------------------------------------------------------
# Main analyser
# ---------------------------------------------------------------------------

class EntanglementAnalyser:
    """Computes entanglement/association scores and correlates with probing.

    Inspired by Madasu et al. (2024) — extends their model-level analysis
    to correlate with our instance-level failure localisation.
    """

    def __init__(self, clip_model, layers: list[int] = ENTANGLEMENT_LAYERS):
        self.clip_model = clip_model
        self.layers = layers

    def compute_model_scores(
        self,
        image_paths: list[str],
        max_images: int = 200,
    ) -> EntanglementScores:
        """Compute entanglement and association scores for the loaded CLIP model.

        Args:
            image_paths: Dataset images to sample activations from.
            max_images: Maximum images to process (CPU budget).

        Returns:
            EntanglementScores with per-layer and global metrics.
        """
        print(f"[Entanglement] Extracting head activations from {min(len(image_paths), max_images)} images...")
        head_act_by_layer = _extract_head_activations(
            image_paths, self.clip_model, self.layers, max_images,
        )

        all_head_properties: list[HeadProperty] = []
        layer_entanglement: dict[int, float] = {}
        layer_association: dict[int, float] = {}
        heads_per_layer: dict[int, int] = {}

        for layer in self.layers:
            heads = head_act_by_layer.get(layer, {})
            if not heads:
                layer_entanglement[layer] = 0.0
                layer_association[layer] = 0.0
                heads_per_layer[layer] = 0
                continue

            layer_props: list[HeadProperty] = []
            for head_idx, acts in heads.items():
                prop_label, top_descs, assoc_score = _assign_head_property(
                    acts, PROPERTY_VOCABULARY, self.clip_model,
                )
                hp = HeadProperty(
                    layer=layer,
                    head=head_idx,
                    property_label=prop_label,
                    top_descriptions=top_descs,
                    association_score=assoc_score,
                )
                layer_props.append(hp)
                all_head_properties.append(hp)

            layer_entanglement[layer] = _compute_layer_entanglement(layer_props)
            layer_association[layer] = _compute_layer_association(layer_props)
            heads_per_layer[layer] = len(layer_props)

        global_entanglement = (
            float(np.mean(list(layer_entanglement.values())))
            if layer_entanglement else 0.0
        )
        global_association = (
            float(np.mean(list(layer_association.values())))
            if layer_association else 0.0
        )

        # Cross-layer similarity — our primary measurable entanglement proxy
        cross_layer_sim = compute_cross_layer_similarity(head_act_by_layer, self.layers)

        scores = EntanglementScores(
            layer_entanglement=layer_entanglement,
            global_entanglement=global_entanglement,
            layer_association=layer_association,
            global_association=global_association,
            head_properties=all_head_properties,
            heads_per_layer=heads_per_layer,
        )
        # Attach cross-layer similarities as extra attribute
        scores.cross_layer_similarity = cross_layer_sim

        print(f"[Entanglement] {scores.summary_str()}")
        return scores

    def correlate_with_probing(
        self,
        entanglement_scores: EntanglementScores,
        probe_bank,
    ) -> Optional[ProbingEntanglementCorrelation]:
        """Correlate layer entanglement scores with probe accuracy.

        This is the novel empirical contribution beyond Madasu et al.:
        testing whether entangled layers produce weaker failure localisation
        (lower probe accuracy at detecting failures).

        Hypothesis: higher entanglement → lower probe accuracy
        (negative Pearson r expected if hypothesis holds).

        Args:
            entanglement_scores: Output of compute_model_scores().
            probe_bank: Trained ProbeBank from probing.py.

        Returns:
            ProbingEntanglementCorrelation, or None if insufficient data.
        """
        from scipy import stats

        # Use cross-layer similarity as entanglement proxy.
        # High similarity between adjacent layers = redundant processing = entangled.
        # We correlate this against probe accuracy at each layer.
        cross_layer_sim = getattr(entanglement_scores, "cross_layer_similarity", {})

        if cross_layer_sim:
            common_layers = sorted(
                set(cross_layer_sim.keys()) & set(probe_bank.layer_results.keys())
            )
            use_cross_layer = True
        else:
            common_layers = sorted(
                set(entanglement_scores.layer_entanglement.keys())
                & set(probe_bank.layer_results.keys())
            )
            use_cross_layer = False

        if len(common_layers) < 3:
            logger.warning(
                "[Entanglement] Only %d common layers — need >=3 for correlation.",
                len(common_layers),
            )
            return None

        if use_cross_layer:
            entanglement_vals = [cross_layer_sim[l] for l in common_layers]
        else:
            entanglement_vals = [entanglement_scores.layer_entanglement[l] for l in common_layers]

        probe_acc_vals = [probe_bank.layer_results[l].accuracy for l in common_layers]

        # Guard: correlation undefined if either array is constant
        if len(set(round(v, 6) for v in entanglement_vals)) < 2 or len(set(round(v, 6) for v in probe_acc_vals)) < 2:
            logger.warning("[Entanglement] Cannot compute correlation — one or both arrays are constant.")
            return ProbingEntanglementCorrelation(
                pearson_r=float("nan"), spearman_r=float("nan"),
                p_value=float("nan"), n_layers=len(common_layers),
                layer_entanglement={l: entanglement_vals[i] for i, l in enumerate(common_layers)},
                layer_probe_accuracy={l: probe_bank.layer_results[l].accuracy for l in sorted(probe_bank.layer_results.keys())},
                interpretation="Correlation could not be computed — arrays are constant.",
            )

        # Pearson correlation
        pearson_r, p_value = stats.pearsonr(entanglement_vals, probe_acc_vals)
        # Spearman rank correlation (more robust to outliers)
        spearman_r, _ = stats.spearmanr(entanglement_vals, probe_acc_vals)

        # Interpret
        if pearson_r < -0.4 and p_value < 0.1:
            interpretation = (
                f"Negative correlation (r={pearson_r:.2f}, p={p_value:.3f}) supports the "
                "hypothesis: more entangled layers produce weaker failure localisation. "
                "This is consistent with Madasu et al.'s finding that entangled heads "
                "are harder to interpret at the model level."
            )
        elif pearson_r > 0.4 and p_value < 0.1:
            interpretation = (
                f"Positive correlation (r={pearson_r:.2f}, p={p_value:.3f}) is unexpected — "
                "entangled layers show stronger probing signal. This may indicate that "
                "entanglement concentrates failure signal rather than diffusing it."
            )
        else:
            interpretation = (
                f"Weak or non-significant correlation (r={pearson_r:.2f}, p={p_value:.3f}). "
                "No clear relationship between layer entanglement and probing accuracy "
                "at this sample size. Consider running on a larger image set."
            )

        print(f"[Entanglement] Probing correlation: {interpretation}")

        return ProbingEntanglementCorrelation(
            pearson_r=float(pearson_r),
            spearman_r=float(spearman_r),
            p_value=float(p_value),
            n_layers=len(common_layers),
            layer_entanglement={l: entanglement_vals[i] for i, l in enumerate(common_layers)},
            layer_probe_accuracy={l: probe_bank.layer_results[l].accuracy for l in sorted(probe_bank.layer_results.keys())},
            interpretation=interpretation,
        )


# ---------------------------------------------------------------------------
# CLI entry point — run standalone after probe bank is built
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json
    import pickle

    from indexing.faiss_clip_indexer import load_clip_model, load_faiss_index
    from interpretability.probing import ProbeBank

    parser = argparse.ArgumentParser(
        description="Compute CLIP head entanglement scores and correlate with probing results."
    )
    parser.add_argument("--batch", default="batch_results.json",
                        help="Path to batch_results.json (for image paths)")
    parser.add_argument("--probe-bank", default="probe_bank.pkl",
                        help="Path to trained probe bank")
    parser.add_argument("--output", default="entanglement_scores.json",
                        help="Output path for entanglement scores")
    parser.add_argument("--max-images", type=int, default=200,
                        help="Max images to sample for activation extraction")
    args = parser.parse_args()

    print("[Entanglement] Loading CLIP model...")
    clip_model = load_clip_model()

    print(f"[Entanglement] Loading image paths from '{args.batch}'...")
    with open(args.batch) as f:
        batch_data = json.load(f)
    image_paths = [r["image_path"] for r in batch_data.get("results", [])
                   if r.get("image_path")]

    analyser = EntanglementAnalyser(clip_model)
    scores = analyser.compute_model_scores(image_paths, max_images=args.max_images)

    # Correlate with probing if probe bank exists
    correlation = None
    if args.probe_bank:
        bank = ProbeBank.load(args.probe_bank)
        if bank.is_trained:
            correlation = analyser.correlate_with_probing(scores, bank)

    output = {
        "entanglement_scores": scores.to_dict(),
        "probing_correlation": correlation.to_dict() if correlation else None,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[Entanglement] Results saved to '{args.output}'.")