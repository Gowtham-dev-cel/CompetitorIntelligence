import logging
import os

import numpy as np
import pandas as pd
import hdbscan
import gc
import psutil
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

PCA_COMPONENTS = 50
RANDOM_SEED = 42
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Memory budget: fraction of available RAM to use (0.0 - 1.0)
MEMORY_FRACTION = float(os.getenv("CLUSTERING_MEMORY_FRACTION", "0.5"))
# Hard cap — never cluster more than this directly, no matter how much RAM
MAX_ADS_HARD_CAP = int(os.getenv("CLUSTERING_MAX_ADS_CAP", "20000"))
# Rough multiplier: HDBSCAN + PCA memory overhead vs raw embedding size
MEMORY_OVERHEAD_FACTOR = 10

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def generate_embeddings(texts: list[str], prompt: str | None = None) -> np.ndarray:
    """Generate embeddings from text using sentence-transformers.

    Args:
        texts: List of strings to embed.
        prompt: Optional instruction prefix for the model.
                For BGE models, use:
                "Represent this sentence for searching relevant passages: "
                for query inputs to improve retrieval quality.
    """
    model = _get_embedder()
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        prompt=prompt,
    )
    return embeddings.astype(np.float32)


def parse_embedding(vector):
    if isinstance(vector, str):
        vector = vector.strip("[]")
        vector = [float(x) for x in vector.split(",")]
    return np.array(vector, dtype=np.float32)


def _min_cluster_size(n_ads):
    if n_ads < 20:
        return 2
    if n_ads < 100:
        return 3
    if n_ads < 500:
        return 5
    return 8


def _compute_max_direct_ads(n_dims: int) -> int:
    """Calculate how many ads can be clustered directly based on available RAM.

    Estimates memory as: n_ads * n_dims * 4 bytes * overhead_factor.
    Caps at MAX_ADS_HARD_CAP regardless of available memory.
    """
    available_ram = psutil.virtual_memory().available
    budget = available_ram * MEMORY_FRACTION
    bytes_per_ad = n_dims * 4 * MEMORY_OVERHEAD_FACTOR

    max_ads = int(budget / bytes_per_ad)
    effective_max = min(max_ads, MAX_ADS_HARD_CAP)

    logger.info(
        "RAM: %.1f GB available, budget %.1f GB, dims=%d → max_direct_ads=%d (cap=%d)",
        available_ram / 1e9,
        budget / 1e9,
        n_dims,
        effective_max,
        MAX_ADS_HARD_CAP,
    )
    return max(3, effective_max)  # never below 3


def _cluster_direct(embeddings_normalized, n_ads):
    n_components = min(PCA_COMPONENTS, embeddings_normalized.shape[1], embeddings_normalized.shape[0])
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    embeddings_pca = pca.fit_transform(embeddings_normalized)

    logger.info(
        "PCA: %dD -> %dD (%.1f%% variance)",
        embeddings_normalized.shape[1],
        n_components,
        pca.explained_variance_ratio_.sum() * 100,
    )

    min_size = _min_cluster_size(n_ads)
    min_samples = max(2, min_size - 1)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    labels = clusterer.fit_predict(embeddings_pca)
    probabilities = clusterer.probabilities_

    n_clusters = len(set(labels) - {-1})
    n_noise = int(np.sum(labels == -1))
    logger.info("HDBSCAN: %d themes, %d noise", n_clusters, n_noise)

    del clusterer
    gc.collect()

    return labels, probabilities


def _cluster_via_sampling(embeddings_normalized, n_ads, max_direct_ads):
    logger.info("Sampling %d from %d ads...", max_direct_ads, n_ads)

    rng = np.random.RandomState(RANDOM_SEED)
    sample_idx = rng.choice(n_ads, max_direct_ads, replace=False)
    sample_emb = embeddings_normalized[sample_idx]

    n_components = min(PCA_COMPONENTS, sample_emb.shape[1], max_direct_ads)
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    sample_pca = pca.fit_transform(sample_emb)

    min_size = _min_cluster_size(max_direct_ads)
    min_samples = max(2, min_size - 1)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    sample_labels = clusterer.fit_predict(sample_pca)
    sample_probs = clusterer.probabilities_

    n_clusters = len(set(sample_labels) - {-1})
    logger.info("Sample: %d themes", n_clusters)

    non_sample_idx = np.setdiff1d(np.arange(n_ads), sample_idx)
    remaining_emb = embeddings_normalized[non_sample_idx]
    remaining_pca = pca.transform(remaining_emb)

    remaining_labels, remaining_probs = hdbscan.approximate_predict(clusterer, remaining_pca)

    labels = np.full(n_ads, -1, dtype=int)
    probabilities = np.zeros(n_ads, dtype=float)

    labels[sample_idx] = sample_labels
    probabilities[sample_idx] = sample_probs
    labels[non_sample_idx] = remaining_labels
    probabilities[non_sample_idx] = remaining_probs

    n_noise = int(np.sum(labels == -1))
    logger.info("All %d ads: %d themes, %d noise", n_ads, n_clusters, n_noise)

    del clusterer, sample_pca, remaining_pca
    gc.collect()

    return labels, probabilities


def cluster_embeddings(embeddings, n_ads):
    """Run HDBSCAN clustering on normalized embeddings.

    Direct clustering if memory allows, otherwise sample down dynamically.
    """
    embeddings_normalized = normalize(embeddings, norm="l2")
    n_dims = embeddings_normalized.shape[1]
    max_direct = _compute_max_direct_ads(n_dims)

    if n_ads <= max_direct:
        logger.info("Direct clustering: %d ads <= %d max_direct", n_ads, max_direct)
        return _cluster_direct(embeddings_normalized, n_ads)
    else:
        logger.info("Sampling required: %d ads > %d max_direct", n_ads, max_direct)
        return _cluster_via_sampling(embeddings_normalized, n_ads, max_direct)


def build_metadata(rows, labels, probabilities):
    """Aggregate structured metadata per cluster."""
    df = pd.DataFrame(rows)
    df["cluster"] = labels
    df["probability"] = probabilities

    clusters = []

    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:
            noise_rows = df[df["cluster"] == -1]
            clusters.append({
                "theme": "noise",
                "total_ads": len(noise_rows),
                "note": "These ads did not fit any distinct creative theme",
                "sample_headlines": noise_rows["headline"].dropna().head(3).tolist(),
            })
            continue

        cluster_rows = df[df["cluster"] == cluster_id]
        rep_idx = cluster_rows["probability"].idxmax()
        rep = cluster_rows.loc[rep_idx]

        cluster_meta = {
            "theme_id": int(cluster_id),
            "total_ads": len(cluster_rows),
            "avg_probability": round(float(cluster_rows["probability"].mean()), 3),
            "representative_ad": {
                "adId": rep.get("adId"),
                "headline": rep.get("headline"),
                "body": str(rep.get("body", ""))[:200] if rep.get("body") else None,
                "clickUrl": rep.get("clickUrl"),
                "paidBy": rep.get("paidBy"),
                "format": rep.get("format"),
            },
            "top_headlines": cluster_rows["headline"].dropna().value_counts().head(5).to_dict(),
            "format_breakdown": cluster_rows["format"].dropna().value_counts().head(3).to_dict(),
            "paid_by": cluster_rows["paidBy"].dropna().value_counts().head(3).to_dict(),
            "sample_ads": [],
        }

        top_ads = cluster_rows.nlargest(3, "probability")
        for _, ad in top_ads.iterrows():
            cluster_meta["sample_ads"].append({
                "headline": ad.get("headline"),
                "body": str(ad.get("body", ""))[:200] if ad.get("body") else None,
                "clickUrl": ad.get("clickUrl"),
                "format": ad.get("format"),
                "probability": round(float(ad["probability"]), 3),
            })

        clusters.append(cluster_meta)

    return clusters


def build_intelligence(competitor_name, rows, labels, probabilities):
    """Build final intelligence structure for one competitor."""
    df = pd.DataFrame(rows)
    df["cluster"] = labels

    total_ads = len(df)
    n_clusters = len(set(labels) - {-1})
    n_noise = int(np.sum(labels == -1))

    clusters = build_metadata(rows, labels, probabilities)

    return {
        "competitor": competitor_name,
        "total_ads_analyzed": total_ads,
        "distinct_creative_themes": n_clusters,
        "noise_ads": n_noise,
        "overall_format_distribution": df["format"].dropna().value_counts().head(5).to_dict(),
        "overall_paid_by": df["paidBy"].dropna().value_counts().head(3).to_dict(),
        "themes": [c for c in clusters if c.get("theme") != "noise"],
        "noise_summary": next((c for c in clusters if c.get("theme") == "noise"), None),
    }
