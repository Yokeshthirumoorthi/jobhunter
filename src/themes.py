"""Cluster JD sentences into themes (KMeans) and rank them by leverage."""

import numpy as np

from models import JobPosting, Theme
from sentences import JdSentenceSet

# The Theme fields written to themes.csv (its `members` list is excluded).
THEME_FIELDS = ["theme_id", "label", "representative", "n_sentences",
                "n_jobs", "max_resume_similarity"]


def choose_cluster_count(embeddings: np.ndarray, k_range: list[int]) -> int:
    """Pick the KMeans cluster count: sweep k_min..k_max and keep whichever k
    scores the best silhouette. Small inputs fall back to n // 2."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(embeddings)
    k_min, k_max_cfg = k_range[0], k_range[1]
    k_max = min(k_max_cfg, max(k_min, n // 3))
    if n < 2 * k_min:
        chosen_k = max(2, n // 2)
    else:
        chosen_k, best_score = k_min, -1.0
        for k in range(k_min, min(k_max, n - 1) + 1):
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(embeddings)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(embeddings, labels)
            if score > best_score:
                chosen_k, best_score = k, score
    return max(2, min(chosen_k, n - 1))


def compute_themes(jd: JdSentenceSet, jobs: list[JobPosting],
                   k_range: list[int]) -> list[Theme]:
    """Cluster the JD sentences into themes. Each Theme carries `members`
    (indices into jd.texts); themes are sorted by job count, most jobs first."""
    from sklearn.cluster import KMeans

    n = len(jd.texts)
    if n < 2:
        return []
    chosen_k = choose_cluster_count(jd.embeddings, k_range)

    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(jd.embeddings)
    labels = km.labels_
    best_resume = jd.similarity.max(axis=1) if jd.similarity.size else np.zeros(n)

    rows: list[Theme] = []
    for cid in range(chosen_k):
        members = np.where(labels == cid)[0]
        if len(members) == 0:
            continue
        centroid = km.cluster_centers_[cid]
        rep_local = members[np.argmax(jd.embeddings[members] @ centroid)]
        n_jobs = len({jobs[jd.job_index[m]].job_url for m in members})
        rows.append(Theme(
            theme_id=int(cid),
            representative=jd.texts[rep_local],
            n_sentences=len(members),
            n_jobs=n_jobs,
            max_resume_similarity=round(float(best_resume[members].max()), 4),
            members=members.tolist(),
        ))
    rows.sort(key=lambda r: r.n_jobs, reverse=True)
    return rows


def rank_themes(theme_rows: list[Theme], top_n: int) -> list[Theme]:
    """Highest-leverage first: many jobs mention it, resume covers it poorly."""
    ranked = sorted(
        theme_rows,
        key=lambda r: r.n_jobs * (1.0 - r.max_resume_similarity),
        reverse=True,
    )
    return ranked[:top_n]
