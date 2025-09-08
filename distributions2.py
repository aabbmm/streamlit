# app.py — Probability Distributions Workbench (with overlays, symbology, constraints)
import streamlit as st
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Probability Distributions Workbench", layout="wide")

# --------------------------- Utilities & Custom Dists ---------------------------

def discrete_exponential_pmf(k, nu):
    # Parameterization by mean ν : alpha = ν/(ν+1), pmf(k) = (1-α) α^k, k=0,1,...
    alpha = nu / (nu + 1.0)
    return (1 - alpha) * (alpha ** k)

def sample_discrete_exponential(size, nu, rng):
    alpha = nu / (nu + 1.0)
    u = rng.random(size)
    # Geometric with support {0,1,2,...} via inverse CDF
    return np.floor(np.log(1 - u) / np.log(alpha)).astype(int)

def safe_pdf(dist, x):
    try:
        y = dist.pdf(x)
        y = np.where(np.isfinite(y), y, 0.0)
        y = np.maximum(y, 0.0)
        return y
    except Exception:
        return np.zeros_like(x)

def safe_cdf(dist, x):
    try:
        y = dist.cdf(x)
        y = np.clip(y, 0.0, 1.0)
        return y
    except Exception:
        return np.zeros_like(x)

def kl_divergence(p, q, x):
    # KL(P||Q) for continuous via discretization on grid x (trapz)
    eps = 1e-300
    p = np.maximum(p, eps); q = np.maximum(q, eps)
    p /= np.trapz(p, x); q /= np.trapz(q, x)
    return float(np.trapz(p * (np.log(p) - np.log(q)), x))

def js_divergence(p, q, x):
    eps = 1e-300
    p = np.maximum(p, eps); q = np.maximum(q, eps)
    p /= np.trapz(p, x); q /= np.trapz(q, x)
    m = 0.5*(p+q)
    return 0.5*kl_divergence(p, m, x) + 0.5*kl_divergence(q, m, x)

# --------------------------- Families & Parameter Specs ---------------------------

families = {
    # Continuous
    "Normal": {
        "kind": "continuous",
        "params": {"mu": (-5.0, 5.0, 0.1, 0.0), "sigma": (0.1, 5.0, 0.1, 1.0)},
        "make": lambda p: stats.norm(loc=p["mu"], scale=p["sigma"]),
        "support": lambda p: (p["mu"] - 6*p["sigma"], p["mu"] + 6*p["sigma"]),
    },
    "Exponential (rate λ)": {
        "kind": "continuous",
        "params": {"lam": (0.05, 5.0, 0.05, 1.0)},
        "make": lambda p: stats.expon(scale=1.0/p["lam"]),
        "support": lambda p: (0.0, stats.expon(scale=1.0/p["lam"]).ppf(0.999)),
    },
    "Gamma (k, θ)": {
        "kind": "continuous",
        "params": {"k": (0.2, 10.0, 0.1, 2.0), "theta": (0.1, 5.0, 0.1, 1.0)},
        "make": lambda p: stats.gamma(a=p["k"], scale=p["theta"]),
        "support": lambda p: (0.0, stats.gamma(a=p["k"], scale=p["theta"]).ppf(0.999)),
    },
    "Beta (α, β)": {
        "kind": "continuous",
        "params": {"a": (0.2, 10.0, 0.1, 2.0), "b": (0.2, 10.0, 0.1, 5.0)},
        "make": lambda p: stats.beta(a=p["a"], b=p["b"]),
        "support": lambda p: (0.0, 1.0),
    },
    "Student t (ν)": {
        "kind": "continuous",
        "params": {"nu": (1.0, 40.0, 1.0, 5.0)},
        "make": lambda p: stats.t(df=p["nu"]),
        "support": lambda p: (-10, 10),
    },
    "Cauchy": {
        "kind": "continuous",
        "params": {"x0": (-5.0, 5.0, 0.1, 0.0), "gamma": (0.1, 5.0, 0.1, 1.0)},
        "make": lambda p: stats.cauchy(loc=p["x0"], scale=p["gamma"]),
        "support": lambda p: (p["x0"] - 25*p["gamma"], p["x0"] + 25*p["gamma"]),
    },
    "Weibull (k, λ)": {
        "kind": "continuous",
        "params": {"k": (0.2, 5.0, 0.1, 1.5), "lam": (0.1, 5.0, 0.1, 1.0)},
        "make": lambda p: stats.weibull_min(c=p["k"], scale=p["lam"]),
        "support": lambda p: (0.0, stats.weibull_min(c=p["k"], scale=p["lam"]).ppf(0.999)),
    },
    "Uniform (a, b)": {
        "kind": "continuous",
        "params": {"a": (-5.0, 5.0, 0.1, 0.0), "b": (-5.0, 10.0, 0.1, 1.0)},
        "make": lambda p: stats.uniform(loc=min(p["a"], p["b"]), scale=abs(p["b"] - p["a"])),
        "support": lambda p: (min(p["a"], p["b"]), max(p["a"], p["b"])),
    },
    "Lognormal": {
        "kind": "continuous",
        "params": {"mu": (-1.0, 2.0, 0.1, 0.0), "sigma": (0.1, 1.5, 0.1, 0.5)},
        "make": lambda p: stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"])),
        "support": lambda p: (0.0, stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"])).ppf(0.999)),
    },

    # Discrete
    "Poisson": {
        "kind": "discrete",
        "params": {"lam": (0.1, 25.0, 0.1, 4.0)},
        "make": lambda p: stats.poisson(mu=p["lam"]),
        "support": lambda p: np.arange(0, int(stats.poisson(mu=p["lam"]).ppf(0.999)) + 1),
    },
    "Binomial": {
        "kind": "discrete",
        "params": {"n": (1.0, 300.0, 1.0, 20.0), "p": (0.01, 0.99, 0.01, 0.5)},
        "make": lambda p: stats.binom(n=int(round(p["n"])), p=p["p"]),
        "support": lambda p: np.arange(0, int(round(p["n"])) + 1),
    },
    "Geometric (p)": {
        "kind": "discrete",
        "params": {"p": (0.01, 0.99, 0.01, 0.3)},
        "make": lambda p: stats.geom(p=p["p"]),
        "support": lambda p: np.arange(1, int(stats.geom(p=p["p"]).ppf(0.999)) + 1),
    },
    "Negative Binomial": {
        "kind": "discrete",
        "params": {"r": (1.0, 100.0, 1.0, 5.0), "p": (0.01, 0.99, 0.01, 0.5)},
        "make": lambda p: stats.nbinom(n=int(round(p["r"])), p=p["p"]),
        "support": lambda p: np.arange(0, int(stats.nbinom(n=int(round(p["r"])), p=p["p"]).ppf(0.999)) + 1),
    },
    "Discrete Exponential (mean ν)": {
        "kind": "discrete",
        "params": {"nu": (0.2, 30.0, 0.2, 3.0)},
        "make": lambda p: None,  # handled manually
        "support": lambda p: np.arange(0, 80),
    },
}

# Symbology (LaTeX) for each family
latex = {
    "Normal": {
        "pdf": r"f(x)=\frac{1}{\sigma\sqrt{2\pi}}\,\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)",
        "cdf": r"F(x)=\Phi\!\left(\frac{x-\mu}{\sigma}\right)",
        "mean": r"\mathbb{E}[X]=\mu,\quad \mathrm{Var}(X)=\sigma^2"
    },
    "Exponential (rate λ)": {
        "pdf": r"f(x)=\lambda\,e^{-\lambda x}\ \ \text{for }x\ge 0",
        "cdf": r"F(x)=1-e^{-\lambda x}",
        "mean": r"\mathbb{E}[X]=\frac{1}{\lambda},\quad \mathrm{Var}(X)=\frac{1}{\lambda^2}"
    },
    "Gamma (k, θ)": {
        "pdf": r"f(x)=\frac{1}{\Gamma(k)\,\theta^k}\,x^{k-1}e^{-x/\theta}\ \ \text{for }x>0",
        "cdf": r"F(x)=\frac{\gamma(k,\,x/\theta)}{\Gamma(k)}",
        "mean": r"\mathbb{E}[X]=k\theta,\quad \mathrm{Var}(X)=k\theta^2"
    },
    "Beta (α, β)": {
        "pdf": r"f(x)=\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\,x^{\alpha-1}(1-x)^{\beta-1},\ \ 0<x<1",
        "cdf": r"F(x)=I_x(\alpha,\beta)",
        "mean": r"\mathbb{E}[X]=\frac{\alpha}{\alpha+\beta},\quad \mathrm{Var}(X)=\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}"
    },
    "Student t (ν)": {
        "pdf": r"f(x)=\frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\ \Gamma\!\left(\frac{\nu}{2}\right)}\left(1+\frac{x^2}{\nu}\right)^{-(\nu+1)/2}",
        "cdf": r"F(x)=\text{StudentT}_{\nu}(x)",
        "mean": r"\mathbb{E}[X]=0\ (\nu>1),\ \mathrm{Var}(X)=\frac{\nu}{\nu-2}\ (\nu>2)"
    },
    "Cauchy": {
        "pdf": r"f(x)=\frac{1}{\pi\gamma}\ \frac{1}{1+\left(\frac{x-x_0}{\gamma}\right)^2}",
        "cdf": r"F(x)=\frac{1}{\pi}\arctan\!\left(\frac{x-x_0}{\gamma}\right)+\frac{1}{2}",
        "mean": r"\text{Mean/variance undefined}"
    },
    "Weibull (k, λ)": {
        "pdf": r"f(x)=\frac{k}{\lambda}\left(\frac{x}{\lambda}\right)^{k-1}\exp\!\left[-\left(\frac{x}{\lambda}\right)^k\right],\ x\ge 0",
        "cdf": r"F(x)=1-\exp\!\left[-\left(\frac{x}{\lambda}\right)^k\right]",
        "mean": r"\mathbb{E}[X]=\lambda\,\Gamma\!\left(1+\frac{1}{k}\right),\ \mathrm{Var}(X)=\lambda^2\!\left[\Gamma\!\left(1+\frac{2}{k}\right)-\Gamma\!\left(1+\frac{1}{k}\right)^2\right]"
    },
    "Uniform (a, b)": {
        "pdf": r"f(x)=\frac{1}{b-a}\ \ \text{for }a\le x\le b",
        "cdf": r"F(x)=\frac{x-a}{b-a}\ \ \text{for }a\le x\le b",
        "mean": r"\mathbb{E}[X]=\frac{a+b}{2},\quad \mathrm{Var}(X)=\frac{(b-a)^2}{12}"
    },
    "Lognormal": {
        "pdf": r"f(x)=\frac{1}{x\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(\ln x-\mu)^2}{2\sigma^2}\right),\ x>0",
        "cdf": r"F(x)=\Phi\!\left(\frac{\ln x-\mu}{\sigma}\right)",
        "mean": r"\mathbb{E}[X]=e^{\mu+\sigma^2/2},\ \mathrm{Var}(X)=\left(e^{\sigma^2}-1\right)e^{2\mu+\sigma^2}"
    },
    "Poisson": {
        "pmf": r"P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!},\ k=0,1,\dots",
        "cdf": r"F(k)=e^{-\lambda}\sum_{i=0}^{k}\frac{\lambda^i}{i!}",
        "mean": r"\mathbb{E}[X]=\lambda,\quad \mathrm{Var}(X)=\lambda"
    },
    "Binomial": {
        "pmf": r"P(X=k)=\binom{n}{k}p^k(1-p)^{n-k},\ k=0,\dots,n",
        "cdf": r"F(k)=\sum_{i=0}^{k}\binom{n}{i}p^i(1-p)^{n-i}",
        "mean": r"\mathbb{E}[X]=np,\quad \mathrm{Var}(X)=np(1-p)"
    },
    "Geometric (p)": {
        "pmf": r"P(X=k)=p(1-p)^{k-1},\ k=1,2,\dots",
        "cdf": r"F(k)=1-(1-p)^{k}",
        "mean": r"\mathbb{E}[X]=\frac{1}{p},\quad \mathrm{Var}(X)=\frac{1-p}{p^2}"
    },
    "Negative Binomial": {
        "pmf": r"P(X=k)=\binom{k+r-1}{k}(1-p)^k p^{\,r},\ k=0,1,\dots",
        "cdf": r"F(k)=I_{1-p}(k+1,r)",
        "mean": r"\mathbb{E}[X]=r\frac{1-p}{p},\ \mathrm{Var}(X)=r\frac{1-p}{p^2}"
    },
    "Discrete Exponential (mean ν)": {
        "pmf": r"P(X=k)=(1-\alpha)\alpha^k,\ \alpha=\frac{\nu}{\nu+1},\ k=0,1,\dots",
        "cdf": r"F(k)=1-\alpha^{k+1}",
        "mean": r"\mathbb{E}[X]=\frac{\alpha}{1-\alpha}=\nu,\ \mathrm{Var}(X)=\frac{\alpha}{(1-\alpha)^2}"
    },
}

# --------------------------- Parameter Controls / Constraints ---------------------------

def param_sliders(sidebar, label_prefix, family_name):
    spec = families[family_name]["params"]
    params = {}
    for key, (minv, maxv, step, default) in spec.items():
        label = f"{label_prefix} {key}"
        val = sidebar.slider(label, min_value=float(minv), max_value=float(maxv),
                             value=float(default), step=float(step))
        # Integers
        if key in ("n", "r"):
            val = int(round(val))
        params[key] = val
    return params

def validate_params(family_name, params, where="A"):
    """Apply cross-parameter constraints and return possibly adjusted params with messages."""
    msgs = []
    p = dict(params)

    if family_name == "Uniform (a, b)":
        if p["a"] == p["b"]:
            p["b"] = p["a"] + 1e-6
            msgs.append(f"[{where}] Uniform requires a < b; adjusted b slightly.")
        if p["a"] > p["b"]:
            p["a"], p["b"] = p["b"], p["a"]
            msgs.append(f"[{where}] Swapped a and b so that a < b.")

    if family_name == "Binomial":
        if p["n"] < 1:
            p["n"] = 1
            msgs.append(f"[{where}] Binomial needs n ≥ 1; set n=1.")
        p["n"] = int(round(p["n"]))
        if not (0.0 < p["p"] < 1.0):
            p["p"] = min(max(p["p"], 1e-6), 1-1e-6)
            msgs.append(f"[{where}] Binomial needs 0<p<1; clipped p.")

    if family_name == "Negative Binomial":
        if p["r"] < 1:
            p["r"] = 1
            msgs.append(f"[{where}] Negative Binomial needs r ≥ 1; set r=1.")
        p["r"] = int(round(p["r"]))
        if not (0.0 < p["p"] < 1.0):
            p["p"] = min(max(p["p"], 1e-6), 1-1e-6)
            msgs.append(f"[{where}] Negative Binomial needs 0<p<1; clipped p.")

    if family_name in ("Normal", "Lognormal", "Cauchy"):
        # already enforced by slider mins, but keep guard
        pass

    if family_name == "Student t (ν)":
        if p["nu"] < 1.0:
            p["nu"] = 1.0
            msgs.append(f"[{where}] Student-t needs ν ≥ 1; set ν=1.")

    if family_name == "Weibull (k, λ)":
        if p["k"] <= 0:
            p["k"] = 0.2
            msgs.append(f"[{where}] Weibull shape k>0; set k=0.2.")
        if p["lam"] <= 0:
            p["lam"] = 0.1
            msgs.append(f"[{where}] Weibull scale λ>0; set λ=0.1.")

    if family_name == "Gamma (k, θ)":
        if p["k"] <= 0:
            p["k"] = 0.2
            msgs.append(f"[{where}] Gamma needs k>0; set k=0.2.")
        if p["theta"] <= 0:
            p["theta"] = 0.1
            msgs.append(f"[{where}] Gamma needs θ>0; set θ=0.1.")

    if family_name == "Exponential (rate λ)":
        if p["lam"] <= 0:
            p["lam"] = 0.05
            msgs.append(f"[{where}] Exponential needs λ>0; set λ=0.05.")

    if family_name == "Beta (α, β)":
        if p["a"] <= 0:
            p["a"] = 0.2; msgs.append(f"[{where}] Beta needs α>0; set α=0.2.")
        if p["b"] <= 0:
            p["b"] = 0.2; msgs.append(f"[{where}] Beta needs β>0; set β=0.2.")

    if family_name == "Poisson":
        if p["lam"] <= 0:
            p["lam"] = 0.1; msgs.append(f"[{where}] Poisson needs λ>0; set λ=0.1.")

    if family_name == "Geometric (p)":
        if not (0.0 < p["p"] < 1.0):
            p["p"] = min(max(p["p"], 1e-6), 1-1e-6)
            msgs.append(f"[{where}] Geometric needs 0<p<1; clipped p.")

    if family_name == "Discrete Exponential (mean ν)":
        if p["nu"] <= 0:
            p["nu"] = 0.2; msgs.append(f"[{where}] Discrete Exp needs ν>0; set ν=0.2.")

    return p, msgs

def make_dist(family_name, params):
    spec = families[family_name]
    if spec["kind"] == "continuous":
        return spec["make"](params)
    else:
        if family_name == "Discrete Exponential (mean ν)":
            return None
        return spec["make"](params)

def dist_support(family_name, params):
    return families[family_name]["support"](params)

# --------------------------- Sidebar Controls ---------------------------

st.sidebar.title("Distribution A")
famA = st.sidebar.selectbox("Family A", list(families.keys()), index=0, key="famA")
paramsA_raw = param_sliders(st.sidebar, "A:", famA)
paramsA, msgsA = validate_params(famA, paramsA_raw, "A")
for msg in msgsA:
    st.sidebar.warning(msg)

st.sidebar.title("Overlay Distribution B")
enableB = st.sidebar.checkbox("Enable overlay (B)", value=True)
famB = st.sidebar.selectbox("Family B", list(families.keys()), index=1, key="famB")
paramsB_raw = param_sliders(st.sidebar, "B:", famB)
paramsB, msgsB = validate_params(famB, paramsB_raw, "B")
for msg in msgsB:
    st.sidebar.warning(msg)

# Sampling controls
st.sidebar.header("Sampling")
n_sample = st.sidebar.slider("Sample size (A)", 50, 50000, 2000, step=50)
nbins = st.sidebar.slider("Histogram bins", 10, 200, 50, step=5)
rng = np.random.default_rng(123)

# --------------------------- Build Distributions/Girds ---------------------------

specA = families[famA]; distA = make_dist(famA, paramsA)
specB = families[famB]; distB = make_dist(famB, paramsB) if enableB else None

if specA["kind"] == "continuous":
    xAmin, xAmax = dist_support(famA, paramsA)
    xs = np.linspace(xAmin, xAmax, 1200)
    pA = safe_pdf(distA, xs)
    FA = safe_cdf(distA, xs)
else:
    xs = dist_support(famA, paramsA)
    if famA.startswith("Discrete Exponential"):
        pA = discrete_exponential_pmf(xs, paramsA["nu"]); pA = pA / pA.sum()
        FA = np.cumsum(pA)
    else:
        pA = distA.pmf(xs); FA = distA.cdf(xs)

# Prepare B on A's grid (for fair overlay)
haveB = enableB and famB is not None
if haveB:
    if families[famB]["kind"] == "continuous" and specA["kind"] == "continuous":
        xBmin, xBmax = dist_support(famB, paramsB)
        # Common grid covering both supports
        xmin = min(xs[0], xBmin); xmax = max(xs[-1], xBmax)
        xs = np.linspace(xmin, xmax, 1400)
        # recompute A on new grid
        pA = safe_pdf(make_dist(famA, paramsA), xs)
        FA = safe_cdf(make_dist(famA, paramsA), xs)
        # compute B
        pB = safe_pdf(make_dist(famB, paramsB), xs)
        FB = safe_cdf(make_dist(famB, paramsB), xs)
    elif families[famB]["kind"] == "discrete" and specA["kind"] == "discrete":
        # union of supports
        supA = xs
        supB = dist_support(famB, paramsB)
        xs = np.arange(min(supA[0], supB[0]), max(supA[-1], supB[-1]) + 1)
        # recompute A on union grid
        if famA.startswith("Discrete Exponential"):
            pA = discrete_exponential_pmf(xs, paramsA["nu"]); pA = pA / pA.sum()
            FA = np.cumsum(pA)
        else:
            pA = make_dist(famA, paramsA).pmf(xs)
            FA = make_dist(famA, paramsA).cdf(xs)
        # B
        if famB.startswith("Discrete Exponential"):
            pB = discrete_exponential_pmf(xs, paramsB["nu"]); pB = pB / pB.sum()
            FB = np.cumsum(pB)
        else:
            distB_tmp = make_dist(famB, paramsB)
            pB = distB_tmp.pmf(xs); FB = distB_tmp.cdf(xs)
    else:
        # Mixed kinds: discretize continuous and interp discrete to grid
        if specA["kind"] == "continuous":
            xBsup = dist_support(famB, paramsB)
            xmin = min(xs[0], xBsup[0]); xmax = max(xs[-1], xBsup[-1] if isinstance(xBsup, tuple) else xBsup[-1])
            xs = np.linspace(xmin, xmax, 1400)
            pA = safe_pdf(make_dist(famA, paramsA), xs); FA = safe_cdf(make_dist(famA, paramsA), xs)
            # B is discrete -> pmf at integer points projected onto xs via step interpolation
            suppB = dist_support(famB, paramsB)
            if famB.startswith("Discrete Exponential"):
                pB_disc = discrete_exponential_pmf(suppB, paramsB["nu"]); pB_disc = pB_disc / pB_disc.sum()
                FB_disc = np.cumsum(pB_disc)
            else:
                distB_tmp = make_dist(famB, paramsB)
                pB_disc = distB_tmp.pmf(suppB); FB_disc = distB_tmp.cdf(suppB)
            pB = np.interp(xs, suppB, pB_disc, left=0.0, right=0.0)
            FB = np.interp(xs, suppB, FB_disc, left=0.0, right=1.0)
        else:
            # A is discrete; build union grid and interpolate continuous B
            suppA = xs
            xmin, xmax = suppA[0], suppA[-1]
            xs = np.linspace(xmin, xmax, 1400)
            if famA.startswith("Discrete Exponential"):
                pA = discrete_exponential_pmf(np.round(xs).astype(int), paramsA["nu"])
                # Normalization on rounded support
                pA = pA / np.trapz(pA, xs)
                FA = np.cumsum(pA) / np.sum(pA)
            else:
                pA_disc = make_dist(famA, paramsA).pmf(np.round(xs).astype(int))
                pA = pA_disc / np.trapz(pA_disc + 1e-12, xs)
                FA = np.cumsum(pA) / np.sum(pA)
            pB = safe_pdf(make_dist(famB, paramsB), xs); FB = safe_cdf(make_dist(famB, paramsB), xs)
else:
    pB, FB = None, None

# --------------------------- Layout ---------------------------

left, right = st.columns([2, 1])

with left:
    st.subheader("PDF / PMF Overlay")
    fig, ax = plt.subplots()
    if families[famA]["kind"] == "continuous":
        ax.plot(xs, pA, label=f"A: {famA}")
    else:
        ax.stem(xs, pA, linefmt='-', markerfmt='o', basefmt=' ', use_line_collection=True, label=f"A: {famA}")
    if haveB:
        if families[famB]["kind"] == "continuous":
            ax.plot(xs, pB, label=f"B: {famB}")
        else:
            ax.stem(xs, pB, linefmt='--', markerfmt='x', basefmt=' ', use_line_collection=True, label=f"B: {famB}")
    ax.set_xlabel("x / k"); ax.set_ylabel("pdf / pmf"); ax.legend(); ax.grid(alpha=0.25)
    st.pyplot(fig, clear_figure=True)

    st.subheader("CDF Overlay")
    fig2, ax2 = plt.subplots()
    ax2.plot(xs, FA, label=f"A: {famA}")
    if haveB: ax2.plot(xs, FB, label=f"B: {famB}")
    ax2.set_xlabel("x / k"); ax2.set_ylabel("CDF")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.25)
    st.pyplot(fig2, clear_figure=True)

    st.subheader("Sampling (Distribution A)")
    if families[famA]["kind"] == "continuous":
        samples = make_dist(famA, paramsA).rvs(size=n_sample, random_state=rng)
        fig3, ax3 = plt.subplots()
        ax3.hist(samples, bins=nbins, density=True, alpha=0.4, label="Histogram (A)")
        ax3.plot(xs, pA, linewidth=2, label=f"Theory A: {famA}")
        if haveB and families[famB]["kind"] == "continuous":
            ax3.plot(xs, pB, linewidth=1.5, linestyle='--', label=f"Theory B: {famB}")
        ax3.set_xlabel("x"); ax3.set_ylabel("density"); ax3.legend(); ax3.grid(alpha=0.25)
        st.pyplot(fig3, clear_figure=True)
    else:
        if famA.startswith("Discrete Exponential"):
            samples = sample_discrete_exponential(n_sample, paramsA["nu"], rng)
        else:
            samples = make_dist(famA, paramsA).rvs(size=n_sample, random_state=rng)
        counts = np.bincount(samples)
        support = np.arange(len(counts))
        df_hist = pd.DataFrame({"k": support, "count": counts})
        st.bar_chart(df_hist.set_index("k"))

with right:
    st.subheader("Summary & Divergences")
    # Moments for A
    if families[famA]["kind"] == "continuous":
        meanA, varA = make_dist(famA, paramsA).mean(), make_dist(famA, paramsA).var()
    else:
        if famA.startswith("Discrete Exponential"):
            alpha = paramsA["nu"] / (paramsA["nu"] + 1.0)
            meanA = alpha/(1-alpha); varA = alpha/((1-alpha)**2)
        else:
            meanA, varA = make_dist(famA, paramsA).mean(), make_dist(famA, paramsA).var()
    st.markdown(f"**A: {famA}**  \nMean: `{meanA:.6f}`  \nVariance: `{varA:.6f}`")

    if haveB:
        if families[famB]["kind"] == "continuous":
            meanB, varB = make_dist(famB, paramsB).mean(), make_dist(famB, paramsB).var()
        else:
            if famB.startswith("Discrete Exponential"):
                alphaB = paramsB["nu"]/(paramsB["nu"]+1.0)
                meanB = alphaB/(1-alphaB); varB = alphaB/((1-alphaB)**2)
            else:
                meanB, varB = make_dist(famB, paramsB).mean(), make_dist(famB, paramsB).var()
        st.markdown(f"**B: {famB}**  \nMean: `{meanB:.6f}`  \nVariance: `{varB:.6f}`")

        # KL/JS only meaningful on common continuous grid
        if (families[famA]["kind"] == "continuous") and (families[famB]["kind"] == "continuous"):
            try:
                KL_A_Q = kl_divergence(pA, pB, xs)
                KL_B_P = kl_divergence(pB, pA, xs)
                JS = js_divergence(pA, pB, xs)
                st.markdown(f"**Divergences (continuous approx)**  \nKL(A‖B): `{KL_A_Q:.6f}`  \nKL(B‖A): `{KL_B_P:.6f}`  \nJS(A,B): `{JS:.6f}`")
            except Exception:
                st.caption("Divergences not available for current settings.")

    st.divider()
    st.subheader("Symbology (LaTeX)")
    fam_sym = st.selectbox("Choose family for formulas", list(latex.keys()),
                           index=list(latex.keys()).index("Normal") if "Normal" in latex else 0)

    sym = latex[fam_sym]
    if families.get(fam_sym, {}).get("kind", "continuous") == "continuous":
        st.latex(sym["pdf"])
    else:
        st.latex(sym.get("pmf", r""))
    st.latex(sym["cdf"])
    st.latex(sym["mean"])

# Footer notes on constraints
st.caption("Notes: Parameter constraints are enforced (e.g., Uniform a<b; integer rounding for n,r; 0<p<1). "
           "Overlays work across continuous/discrete families by aligning supports or interpolating as needed.")
