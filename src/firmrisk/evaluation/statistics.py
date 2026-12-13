from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def _arr(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a[np.isfinite(a)]


@dataclass(frozen=True)
class Descriptive:
    n: int
    mean: float
    sd: float
    se: float
    median: float
    iqr: float
    minimum: float
    maximum: float
    skewness: float
    cv_pct: float
    ci_low: float
    ci_high: float


def describe(x: ArrayLike, level: float = 0.95) -> Descriptive:
    a = _arr(x)
    n = a.size
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n else float("nan")
    q1, q3 = np.percentile(a, [25, 75])
    z = stats.norm.ppf(0.5 + level / 2)
    return Descriptive(
        n=n,
        mean=mean,
        sd=sd,
        se=float(se),
        median=float(np.median(a)),
        iqr=float(q3 - q1),
        minimum=float(a.min()),
        maximum=float(a.max()),
        skewness=float(stats.skew(a, bias=False)) if n > 2 else float("nan"),
        cv_pct=100.0 * sd / mean if mean else float("nan"),
        ci_low=float(mean - z * se),
        ci_high=float(mean + z * se),
    )


def welch(a: ArrayLike, b: ArrayLike) -> dict[str, float]:
    x, y = _arr(a), _arr(b)
    res = stats.ttest_ind(x, y, equal_var=False)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    dof = (vx + vy) ** 2 / (vx**2 / (x.size - 1) + vy**2 / (y.size - 1))
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {
        "t": float(res.statistic),
        "p": float(res.pvalue),
        "df": float(dof),
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "cohen_d": float((x.mean() - y.mean()) / pooled) if pooled > 0 else float("nan"),
    }


def exposure_effect(medium: ArrayLike, high: ArrayLike) -> dict[str, float]:
    m, h = _arr(medium), _arr(high)
    mu_m, mu_h = m.mean(), h.mean()
    return {
        "mu_medium": float(mu_m),
        "mu_high": float(mu_h),
        "delta_mu": float(mu_h - mu_m),
        "increase_pct": float(100.0 * (mu_h - mu_m) / mu_m) if mu_m else float("nan"),
        "delta_sd": float(h.std(ddof=1) - m.std(ddof=1)),
        **{f"welch_{k}": v for k, v in welch(h, m).items() if k in ("t", "p", "df")},
    }


def correlation(x: ArrayLike, y: ArrayLike) -> dict[str, float]:
    a = np.asarray(x, np.float64)
    b = np.asarray(y, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    pr = stats.pearsonr(a[ok], b[ok])
    sr = stats.spearmanr(a[ok], b[ok])
    return {
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "r2": float(pr.statistic**2),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "n": int(ok.sum()),
    }


@dataclass(frozen=True)
class AnovaResult:
    f: float
    p: float
    df_between: int
    df_within: int
    ss_between: float
    ss_within: float
    eta2: float
    omega2: float

    def as_dict(self) -> dict:
        return asdict(self)


def one_way_anova(groups: Mapping[str, ArrayLike]) -> AnovaResult:
    arrays = [_arr(v) for v in groups.values()]
    allv = np.concatenate(arrays)
    grand = allv.mean()
    ssb = float(sum(a.size * (a.mean() - grand) ** 2 for a in arrays))
    ssw = float(sum(((a - a.mean()) ** 2).sum() for a in arrays))
    k, n = len(arrays), allv.size
    dfb, dfw = k - 1, n - k
    msb, msw = ssb / dfb, ssw / dfw
    f = msb / msw if msw > 0 else float("inf")
    p = float(stats.f.sf(f, dfb, dfw))
    sst = ssb + ssw
    return AnovaResult(
        f=float(f),
        p=p,
        df_between=dfb,
        df_within=dfw,
        ss_between=ssb,
        ss_within=ssw,
        eta2=ssb / sst if sst > 0 else float("nan"),
        omega2=(ssb - dfb * msw) / (sst + msw) if sst + msw > 0 else float("nan"),
    )


def tukey_hsd(groups: Mapping[str, ArrayLike]) -> list[dict[str, float | str]]:
    names = list(groups)
    arrays = [_arr(groups[n]) for n in names]
    res = stats.tukey_hsd(*arrays)
    ci = res.confidence_interval()
    out = []
    for i, j in combinations(range(len(names)), 2):
        hi, lo = (i, j) if arrays[i].mean() >= arrays[j].mean() else (j, i)
        out.append(
            {
                "comparison": f"{names[hi]} vs {names[lo]}",
                "mean_difference": float(arrays[hi].mean() - arrays[lo].mean()),
                "p": float(res.pvalue[hi, lo]),
                "ci_low": float(ci.low[hi, lo]),
                "ci_high": float(ci.high[hi, lo]),
            }
        )
    return sorted(out, key=lambda r: -r["mean_difference"])


def normality(groups: Mapping[str, ArrayLike], alpha: float = 0.05) -> list[dict[str, float | str]]:
    out = []
    for name, v in groups.items():
        a = _arr(v)
        w, p = stats.shapiro(a) if 3 <= a.size <= 5000 else (float("nan"), float("nan"))
        out.append({"group": name, "W": float(w), "p": float(p), "decision": "Rejected" if p < alpha else "Not Rejected"})
    return out


def levene(groups: Mapping[str, ArrayLike]) -> dict[str, float]:
    res = stats.levene(*[_arr(v) for v in groups.values()], center="median")
    return {"W": float(res.statistic), "p": float(res.pvalue)}


def holm(pvalues: Sequence[float]) -> list[float]:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()
