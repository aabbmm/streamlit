import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
import math

st.set_page_config(page_title="Probability Distributions Workbench", layout="wide")

# ---------- Utilities ----------
def discrete_exponential_pmf(k, nu):
    # User-preferred parameterization: alpha = nu / (nu + 1)
    # pmf(k) = (1 - alpha) * alpha^k, k = 0,1,2,...
    alpha = nu / (nu + 1.0)
    return (1 - alpha) * (alpha ** k)

def kl_divergence(p_vals, q_vals):
    # Safe KL: sum p * log(p/q), zero where p==0; avoid log(0)
    mask = (p_vals > 0) & (q_vals > 0)
    return np.sum(p_vals[mask] * (np.log(p_vals[mask]) - np.log(q_vals[mask])))

def safe_pdf(dist, x):
    try:
        return dist.pdf(x)
    except Exception:
        return np.zeros_like(x)

def safe_cdf(dist, x):
    try:
        return dist.cdf(x)
    except Exception:
        return np.zeros_like(x)

# ---------- Sidebar: distribution selection ----------
st.sidebar.title("Distribution & Parameters")

families = {
    # Continuous
    "Normal": {
        "kind": "continuous",
        "params": {
            "mu": {"min": -5.0, "max": 5.0, "step": 0.1, "default": 0.0},
            "sigma": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0},
        },
        "make": lambda p: stats.norm(loc=p["mu"], scale=p["sigma"]),
        "support": lambda p: (p["mu"] - 6*p["sigma"], p["mu"] + 6*p["sigma"]),
    },
    "Exponential (rate λ)": {
        "kind": "continuous",
        "params": {"lam": {"min": 0.05, "max": 5.0, "step": 0.05, "default": 1.0}},
        "make": lambda p: stats.expon(scale=1.0/p["lam"]),
        "support": lambda p: (0.0, stats.expon(scale=1.0/p["lam"]).ppf(0.999)),
    },
    "Gamma (k, θ)": {
        "kind": "continuous",
        "params": {
            "k": {"min": 0.2, "max": 10.0, "step": 0.1, "default": 2.0},
            "theta": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0},
        },
        "make": lambda p: stats.gamma(a=p["k"], scale=p["theta"]),
        "support": lambda p: (0.0, stats.gamma(a=p["k"], scale=p["theta"]).ppf(0.999)),
    },
    "Beta (α, β)": {
        "kind": "continuous",
        "params": {
            "a": {"min": 0.2, "max": 10.0, "step": 0.1, "default": 2.0},
            "b": {"min": 0.2, "max": 10.0, "step": 0.1, "default": 5.0},
        },
        "make": lambda p: stats.beta(a=p["a"], b=p["b"]),
        "support": lambda p: (0.0, 1.0),
    },
    "Student t (ν)": {
        "kind": "continuous",
        "params": {"nu": {"min": 1.0, "max": 30.0, "step": 1.0, "default": 5.0}},
        "make": lambda p: stats.t(df=p["nu"]),
        "support": lambda p: (-10, 10),
    },
    "Cauchy": {
        "kind": "continuous",
        "params": {
            "x0": {"min": -5.0, "max": 5.0, "step": 0.1, "default": 0.0},
            "gamma": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0},
        },
        "make": lambda p: stats.cauchy(loc=p["x0"], scale=p["gamma"]),
        "support": lambda p: (p["x0"] - 25*p["gamma"], p["x0"] + 25*p["gamma"]),
    },
    "Weibull (k, λ)": {
        "kind": "continuous",
        "params": {
            "k": {"min": 0.2, "max": 5.0, "step": 0.1, "default": 1.5},
            "lam": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0},
        },
        "make": lambda p: stats.weibull_min(c=p["k"], scale=p["lam"]),
        "support": lambda p: (0.0, stats.weibull_min(c=p["k"], scale=p["lam"]).ppf(0.999)),
    },
    "Uniform (a, b)": {
        "kind": "continuous",
        "params": {
            "a": {"min": -5.0, "max": 5.0, "step": 0.1, "default": 0.0},
            "b": {"min": -5.0, "max": 10.0, "step": 0.1, "default": 1.0},
        },
        "make": lambda p: stats.uniform(loc=min(p["a"], p["b"]),
                                        scale=abs(p["b"] - p["a"])),
        "support": lambda p: (min(p["a"], p["b"]), max(p["a"], p["b"])),
    },
    "Lognormal": {
        "kind": "continuous",
        "params": {
            "mu": {"min": -1.0, "max": 2.0, "step": 0.1, "default": 0.0},
            "sigma": {"min": 0.1, "max": 1.5, "step": 0.1, "default": 0.5},
        },
        "make": lambda p: stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"])),
        "support": lambda p: (0.0, stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"])).ppf(0.999)),
    },

    # Discrete
    "Poisson": {
        "kind": "discrete",
        "params": {"lam": {"min": 0.1, "max": 20.0, "step": 0.1, "default": 4.0}},
        "make": lambda p: stats.poisson(mu=p["lam"]),
        "support": lambda p: np.arange(0, int(stats.poisson(mu=p["lam"]).ppf(0.999)) + 1),
    },
    "Binomial": {
        "kind": "discrete",
        "params": {
            "n": {"min": 1.0, "max": 200.0, "step": 1.0, "default": 20.0},
            "p": {"min": 0.01, "max": 0.99, "step": 0.01, "default": 0.5},
        },
        "make": lambda p: stats.binom(n=int(p["n"]), p=p["p"]),
        "support": lambda p: np.arange(0, int(p["n"]) + 1),
    },
    "Geometric (p)": {
        "kind": "discrete",
        "params": {"p": {"min": 0.01, "max": 0.99, "step": 0.01, "default": 0.3}},
        "make": lambda p: stats.geom(p=p["p"]),
        "support": lambda p: np.arange(1, int(stats.geom(p=p["p"]).ppf(0.999)) + 1),
    },
    "Negative Binomial": {
        "kind": "discrete",
        "params": {
            "r": {"min": 1.0, "max": 50.0, "step": 1.0, "default": 5.0},
            "p": {"min": 0.01, "max": 0.99, "step": 0.01, "default": 0.5},
        },
        "make": lambda p: stats.nbinom(n=int(p["r"]), p=p["p"]),
        "support": lambda p: np.arange(0, int(stats.nbinom(n=int(p["r"]), p=p["p"]).ppf(0.999)) + 1),
    },
    "Discrete Exponential (mean ν)": {
        "kind": "discrete",
        "params": {"nu": {"min": 0.2, "max": 20.0, "step": 0.2, "default": 3.0}},
        "make": lambda p: None,  # handled manually
        "support": lambda p: np.arange(0, 80),
    },
}

family_name = st.sidebar.selectbox("Family", list(families.keys()), index=0)
spec = families[family_name]

params = {}
for key, meta in spec["params"].items():
    val = st.sidebar.slider(meta.get("label", key), meta["min"], meta["max"], meta["default"], step=meta["step"])
    # Cast integers explicitly
    if key in ("n", "r"):
        val = int(val)
    params[key] = val

st.sidebar.caption("Tip: hover labels to see parameterization notes in the code.")

# ---------- Build distribution & grid ----------
if spec["kind"] == "continuous":
    dist = spec["make"](params)
    x_min, x_max = spec["support"](params)
    xs = np.linspace(x_min, x_max, 800)
    pdf = safe_pdf(dist, xs)
    cdf = safe_cdf(dist, xs)
else:
    dist = spec["make"](params)
    xs = spec["support"](params)
    if family_name.startswith("Discrete Exponential"):
        pmf = discrete_exponential_pmf(xs, params["nu"])
        pmf = pmf / pmf.sum()  # truncate-normalized
        cdf = np.cumsum(pmf)
    else:
        pmf = dist.pmf(xs)
        cdf = dist.cdf(xs)

# ---------- Layout ----------
left, right = st.columns([2, 1])

with left:
    st.subheader(f"{family_name}")

    if spec["kind"] == "continuous":
        tab_pdf, tab_cdf, tab_sample = st.tabs(["PDF", "CDF", "Sampling & Fit"])
        with tab_pdf:
            st.line_chart(pd.DataFrame({"x": xs, "pdf": pdf}).set_index("x"))
            # Tail probability calculator
            st.markdown("**Tail Probability**")
            x0 = st.slider("x (for P(X ≤ x))", float(xs[0]), float(xs[-1]), float(np.median(xs)))
            st.write(f"P(X ≤ {x0:.3f}) = {float(dist.cdf(x0)):.6f}")
        with tab_cdf:
            st.line_chart(pd.DataFrame({"x": xs, "cdf": cdf}).set_index("x"))
            p0 = st.slider("p (for quantile x such that F(x)=p)", 0.0, 1.0, 0.95)
            st.write(f"Quantile at p={p0:.3f}: x = {float(dist.ppf(p0)):.6f}")
        with tab_sample:
            n = st.slider("Sample size", 50, 50000, 2000, step=50)
            rng = np.random.default_rng(123)
            samples = dist.rvs(size=n, random_state=rng)
            # Histogram
            st.write("Histogram vs. theoretical PDF")
            # Use 50 bins heuristic; scale theoretical pdf to histogram area
            counts, edges = np.histogram(samples, bins=50, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            hist_df = pd.DataFrame({"x": centers, "hist": counts})
            pdf_df = pd.DataFrame({"x": xs, "pdf": pdf})
            st.line_chart(pdf_df.set_index("x"))
            st.bar_chart(hist_df.set_index("x"))
            # Fit (where supported)
            if hasattr(dist, "fit"):
                st.write("**MLE fit (distribution family fixed; parameters estimated from sample)**")
                try:
                    fit_params = type(dist).fit(dist, samples)  # not portable
                except Exception:
                    try:
                        fit_params = dist.fit(samples)
                    except Exception:
                        fit_params = None
                if fit_params is not None:
                    st.code(f"fit params: {fit_params}")
                else:
                    st.caption("Fit not available for this family in SciPy.")
    else:
        tab_pmf, tab_cdf, tab_sample = st.tabs(["PMF", "CDF", "Sampling"])
        with tab_pmf:
            st.bar_chart(pd.DataFrame({"x": xs, "pmf": pmf}).set_index("x"))
            k0 = st.slider("k (for P(X ≤ k))", int(xs[0]), int(xs[-1]), int(xs[len(xs)//2]))
            if family_name.startswith("Discrete Exponential"):
                cdf_k = np.sum(discrete_exponential_pmf(np.arange(0, k0+1), params["nu"]))
            else:
                cdf_k = dist.cdf(k0)
            st.write(f"P(X ≤ {k0}) = {float(cdf_k):.6f}")
        with tab_cdf:
            st.line_chart(pd.DataFrame({"x": xs, "cdf": cdf}).set_index("x"))
        with tab_sample:
            n = st.slider("Sample size", 50, 100000, 2000, step=50)
            rng = np.random.default_rng(123)
            if family_name.startswith("Discrete Exponential"):
                # inverse CDF sampling
                alpha = params["nu"] / (params["nu"] + 1.0)
                u = rng.random(n)
                samples = np.floor(np.log(1 - u) / np.log(alpha)).astype(int)
            else:
                samples = dist.rvs(size=n, random_state=rng)
            counts = np.bincount(samples, minlength=int(xs[-1])+1)
            support = np.arange(len(counts))
            df_hist = pd.DataFrame({"x": support, "count": counts})
            st.bar_chart(df_hist.set_index("x"))

with right:
    st.subheader("Summary & Moments")

    if spec["kind"] == "continuous":
        mean = dist.mean()
        var = dist.var()
        skew = dist.stats(moments="s")[()]
        kurt = dist.stats(moments="k")[()]
        st.markdown(f"**Mean**: {float(mean):.6f}\n\n**Variance**: {float(var):.6f}\n\n**Skewness**: {float(skew):.6f}\n\n**Excess Kurtosis**: {float(kurt):.6f}")
    else:
        if family_name.startswith("Discrete Exponential"):
            nu = params["nu"]
            alpha = nu / (nu + 1.0)
            mean = alpha / (1 - alpha)
            var = alpha / ((1 - alpha) ** 2)
        else:
            mean = dist.mean()
            var = dist.var()
        st.markdown(f"**Mean**: {float(mean):.6f}\n\n**Variance**: {float(var):.6f}")

    st.divider()
    st.subheader("Compare Two Distributions (KL)")
    famA = st.selectbox("P (reference)", list(families.keys()), index=0, key="A")
    famB = st.selectbox("Q (approximation)", list(families.keys()), index=1, key="B")

    def make_dist(name):
        sp = families[name]
        ps = {}
        for k, meta in sp["params"].items():
            ps[k] = meta["default"]
        if sp["kind"] == "continuous":
            return sp, sp["make"](ps)
        else:
            return sp, sp["make"](ps)

    specA, distA = make_dist(famA)
    specB, distB = make_dist(famB)

    # Compute KL on a common grid or support (discretize continuous)
    if specA["kind"] == "continuous" and specB["kind"] == "continuous":
        xa = np.linspace(-8, 8, 2001)
        p = safe_pdf(distA, xa); q = safe_pdf(distB, xa)
        p = np.maximum(p, 1e-300); q = np.maximum(q, 1e-300)
        p /= np.trapezoid(p, xa); q /= np.trapezoid(q, xa)
        kl = np.trapezoid(p * (np.log(p) - np.log(q)), xa)
    else:
        # Map to discrete supports
        if specA["kind"] == "discrete":
            supA = families[famA]["support"]({k: v["default"] for k, v in families[famA]["params"].items()})
            p = distA.pmf(supA) if distA is not None else discrete_exponential_pmf(supA, families[famA]["params"]["nu"]["default"])
        else:
            xa = np.linspace(-8, 8, 2001)
            p = safe_pdf(distA, xa); p /= np.trapezoid(p, xa)
            supA = xa
        if specB["kind"] == "discrete":
            supB = families[famB]["support"]({k: v["default"] for k, v in families[famB]["params"].items()})
            q = distB.pmf(supB) if distB is not None else discrete_exponential_pmf(supB, families[famB]["params"]["nu"]["default"])
        else:
            xb = np.linspace(-8, 8, 2001)
            q = safe_pdf(distB, xb); q /= np.trapezoid(q, xb)
            supB = xb
        # Coerce onto common grid via interpolation
        common = np.linspace(min(np.min(supA), np.min(supB)), max(np.max(supA), np.max(supB)), 2001)
        p = np.interp(common, supA, p) if len(supA) > 1 else np.zeros_like(common)
        q = np.interp(common, supB, q) if len(supB) > 1 else np.zeros_like(common)
        p = np.maximum(p, 1e-300); q = np.maximum(q, 1e-300)
        p /= np.trapezoid(p, common); q /= np.trapezoid(q, common)
        kl = np.trapezoid(p * (np.log(p) - np.log(q)), common)

    st.write(f"**KL(P‖Q)** ≈ {float(kl):.6f}")
    st.caption("Defaults used for comparison; adjust in the main panel to study shapes first, then compare here.")