"""NDCG@10, разрешение равных скоров и парный бутстрэп."""

import numpy as np
import pandas as pd

DISCOUNT = 1 / np.log2(np.arange(2, 12))


class RankingMetric:
    """NDCG по выдачам, включая лексикографическое разрешение равных скоров."""

    def __init__(self, frame):
        groups, search_ids = pd.factorize(frame["search_id"], sort=False)
        assert (groups >= 0).all() and frame["item_id"].notna().all()
        tie_order = np.lexsort((frame["item_id"].to_numpy(), groups))
        self.tie_rank = np.empty_like(tie_order)
        self.tie_rank[tie_order] = np.arange(len(tie_order))
        self.groups = groups
        self.search_ids = search_ids
        self.targets = frame["target"].to_numpy(dtype=np.float64)
        self.starts = np.r_[0, np.cumsum(np.bincount(groups))[:-1]]
        self.idcg = self.dcg(self.targets)
        self.eligible = self.idcg > 0

    def dcg(self, scores):
        order = np.lexsort((self.tie_rank, -scores, self.groups))
        ordered_groups = self.groups[order]
        ranks = np.arange(len(order)) - self.starts[ordered_groups]
        top = ranks < len(DISCOUNT)
        return np.bincount(
            ordered_groups[top],
            weights=self.targets[order[top]] * DISCOUNT[ranks[top]],
            minlength=len(self.search_ids),
        )

    def per_search(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != self.targets.shape or not np.isfinite(scores).all():
            raise ValueError("Для каждого показа требуется один конечный скор")
        values = self.dcg(scores)[self.eligible] / self.idcg[self.eligible]
        return pd.Series(
            values, index=self.search_ids[self.eligible], name="ndcg@10"
        )

    def __call__(self, scores):
        return self.per_search(scores).mean()


def grouped_ci(difference, cohorts, samples=1200):
    codes, _ = pd.factorize(cohorts)
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=difference)
    rng = np.random.default_rng(96)
    estimates = []
    for chunk in range(0, samples, 100):
        indexes = rng.integers(
            len(counts), size=(min(100, samples - chunk), len(counts))
        )
        estimates.extend(
            sums[indexes].sum(axis=1) / counts[indexes].sum(axis=1)
        )
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])]
