"""Reproduce the archived exoplanet TSM analysis without network access.

Numerical stages adapted from the project notebook, with fixed snapshot input
and repository-relative output paths. See README.md for assumptions and citations.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy
import gc

# Run this from the repository root in Jupyter or Google Colab.
ROOT = Path(__file__).resolve().parent
output_dir = ROOT / "reproduced"
output_dir.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(ROOT / "data" / "NASA_raw_data.csv")
assert len(raw) == 4833 and raw["pl_name"].nunique() == 4833
print("Frozen archive snapshot:", len(raw), "records")
print("NumPy:", np.__version__, "pandas:", pd.__version__, "SciPy:", scipy.__version__)

# Display tabular results in a simple command-line format.
def display(obj):
    print(obj.to_string(index=False) if isinstance(obj, pd.DataFrame) else obj)


# ==========================================
# Stage 2: Data quality assessment
# ==========================================

parameters = {
    "pl_bmasse": "Planet mass",
    "pl_rade": "Planet radius",
    "pl_eqt": "Equilibrium temperature",
    "st_rad": "Stellar radius",
    "sy_jmag": "J-band magnitude",
    "pl_tsm": "NASA TSM"
}

summary = []

for column, name in parameters.items():
    available = raw[column].notna().sum()

    summary.append({
        "Parameter": name,
        "Available": available,
        "Missing": len(raw) - available,
        "Completeness (%)": round(
            100 * available / len(raw), 2
        )
    })

quality = pd.DataFrame(summary)

display(quality)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    quality["Parameter"],
    quality["Completeness (%)"],
    color="steelblue"
)

ax.set_xlim(0, 110)
ax.set_xlabel("Data completeness (%)")
ax.set_title("NASA Exoplanet Archive: Data Availability")
ax.invert_yaxis()

for i, value in enumerate(quality["Completeness (%)"]):
    ax.text(value + 1, i, f"{value:.1f}%", va="center")

plt.tight_layout()

plt.savefig(
    output_dir / "data_completeness.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

quality.to_csv(
    output_dir / "data_quality.csv",
    index=False
)

print("\nMass measurement provenance:")
print(raw["pl_bmassprov"].value_counts(dropna=False))


# ==========================================
# Stage 3: Scientific sample selection
# ==========================================

df = raw.copy()
audit = []

def apply_filter(data, mask, description):
    before = len(data)
    result = data.loc[mask].copy()

    audit.append({
        "Selection criterion": description,
        "Before": before,
        "Excluded": before - len(result),
        "Remaining": len(result)
    })

    return result

# 1. Unique planetary records
df = apply_filter(
    df,
    ~df["pl_name"].duplicated(),
    "Unique planets"
)

# 2. Mass provenance
df = apply_filter(
    df,
    df["pl_bmassprov"].eq("Mass"),
    "Mass provenance labeled Mass"
)

# 3. Complete physical parameters
physical = [
    "pl_bmasse",
    "pl_rade",
    "pl_eqt",
    "st_rad",
    "sy_jmag"
]

df = apply_filter(
    df,
    np.isfinite(df[physical]).all(axis=1),
    "Complete physical parameters"
)

# 4. Physically valid positive values
positive = [
    "pl_bmasse",
    "pl_rade",
    "pl_eqt",
    "st_rad"
]

df = apply_filter(
    df,
    (df[positive] > 0).all(axis=1),
    "Positive physical parameters"
)

# 5. Exclude limits and unknown limit flags
limit_columns = [
    "pl_bmasselim",
    "pl_radelim",
    "pl_eqtlim",
    "st_radlim"
]

df = apply_filter(
    df,
    df[limit_columns].eq(0).all(axis=1),
    "No reported parameter limits"
)

# 6. Original TSM calibration range
df = apply_filter(
    df,
    df["pl_rade"] < 10,
    "Planet radius below 10 Earth radii"
)

# Preserve nominal sample before uncertainty filtering
nominal_sample = df.copy()

# 7. Require reported uncertainty values
error_columns = [
    p + suffix
    for p in physical
    for suffix in ["err1", "err2"]
]

df = apply_filter(
    df,
    np.isfinite(df[error_columns]).all(axis=1),
    "Complete reported uncertainties"
)

# 8. Verify uncertainty signs
valid_errors = np.ones(len(df), dtype=bool)

for p in physical:
    valid_errors &= (
        (df[p + "err1"] > 0) &
        (df[p + "err2"] < 0)
    ).to_numpy()

df = apply_filter(
    df,
    valid_errors,
    "Valid nonzero uncertainty bounds"
)

sample = df.reset_index(drop=True)
selection_audit = pd.DataFrame(audit)

display(selection_audit)

print("\nFINAL SAMPLE SUMMARY")
print("=" * 50)
print("Original dataset:", len(raw))
print("Nominal sample:", len(nominal_sample))
print("Uncertainty sample:", len(sample))
print("Unique host stars:", sample["hostname"].nunique())
print("Retention rate:",
      round(100 * len(sample) / len(raw), 2), "%")

selection_audit.to_csv(
    output_dir / "sample_selection.csv",
    index=False
)

sample.to_csv(
    output_dir / "analysis_sample.csv",
    index=False
)

assert len(sample) > 0, "No eligible planets"


# ==========================================
# Stage 4: TSM implementation and validation
# ==========================================

from scipy.stats import spearmanr

def tsm_scale(radius):
    radius = np.asarray(radius)

    return np.select(
        [
            radius < 1.5,
            radius < 2.75,
            radius < 4.0
        ],
        [0.190, 1.26, 1.28],
        default=1.15
    )

def calculate_tsm(mass, radius, temp, star_rad, jmag):
    return (
        tsm_scale(radius)
        * radius**3
        * temp
        / (mass * star_rad**2)
        * 10**(-jmag / 5)
    )

sample["tsm_calculated"] = calculate_tsm(
    sample["pl_bmasse"],
    sample["pl_rade"],
    sample["pl_eqt"],
    sample["st_rad"],
    sample["sy_jmag"]
)

sample["size_class"] = pd.cut(
    sample["pl_rade"],
    bins=[0, 1.5, 2.75, 4, 10],
    labels=[
        "Terrestrial",
        "Small sub-Neptune",
        "Large sub-Neptune",
        "Sub-Jovian"
    ],
    right=False
)

# Validate against archived TSM
validation = sample.loc[
    (sample["pl_tsm"] > 0) &
    np.isfinite(sample["pl_tsm"])
].copy()

assert len(validation) > 1

validation["relative_error_pct"] = (
    100 *
    (
        validation["tsm_calculated"]
        - validation["pl_tsm"]
    ).abs()
    / validation["pl_tsm"]
)

rho, pvalue = spearmanr(
    validation["pl_tsm"],
    validation["tsm_calculated"]
)

print("TSM VALIDATION")
print("=" * 50)
print("Validation sample:", len(validation))
print("Spearman correlation:", round(rho, 6))

print("Median absolute relative error (%):",
      round(validation["relative_error_pct"].median(), 4))

print("95th percentile relative error (%):",
      round(validation["relative_error_pct"].quantile(0.95), 4))

print("Maximum relative error (%):",
      round(validation["relative_error_pct"].max(), 4))

print("\nPLANET SIZE CLASSES")
print(sample["size_class"].value_counts())

print("\nTOP 15 NOMINAL TSM TARGETS")

display(
    sample.nlargest(15, "tsm_calculated")[
        [
            "pl_name",
            "pl_rade",
            "pl_bmasse",
            "size_class",
            "tsm_calculated",
            "pl_tsm"
        ]
    ].round(3)
)

print("\nLARGEST VALIDATION DISCREPANCIES")

display(
    validation.nlargest(10, "relative_error_pct")[
        [
            "pl_name",
            "pl_rade",
            "tsm_calculated",
            "pl_tsm",
            "relative_error_pct"
        ]
    ].round(3)
)

sample.to_csv(
    output_dir / "tsm_nominal_results.csv",
    index=False
)


# ==========================================
# Stage 5: Validation figure
# ==========================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

fig, ax = plt.subplots(figsize=(7, 6))

ax.scatter(
    validation["pl_tsm"],
    validation["tsm_calculated"],
    s=18,
    alpha=0.5,
    color="#285780",
    edgecolors="none"
)

lower = min(
    validation["pl_tsm"].min(),
    validation["tsm_calculated"].min()
)

upper = max(
    validation["pl_tsm"].max(),
    validation["tsm_calculated"].max()
)

ax.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="black",
    linewidth=1,
    label="1:1 agreement"
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Archived TSM")
ax.set_ylabel("Calculated TSM")
ax.set_title("Validation of TSM Implementation")

median_error = validation[
    "relative_error_pct"
].median()

annotation = (
    f"N = {len(validation)}\n"
    f"Spearman rho = {rho:.6f}\n"
    f"Median relative error = {median_error:.3f}%"
)

ax.text(
    0.05, 0.95,
    annotation,
    transform=ax.transAxes,
    verticalalignment="top",
    fontsize=10
)

ax.legend(loc="lower right")
ax.grid(alpha=0.15, which="major")

plt.tight_layout()

fig.savefig(
    output_dir / "Fig_01_validation.png",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "Fig_01_validation.pdf",
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 6: Uncertainty diagnostics
# ==========================================

uncertainty_parameters = {
    "pl_bmasse": "Planet mass",
    "pl_rade": "Planet radius",
    "pl_eqt": "Equilibrium temperature",
    "st_rad": "Stellar radius"
}

diagnostics = []

for p, label in uncertainty_parameters.items():

    upper = sample[p + "err1"].abs()
    lower = sample[p + "err2"].abs()

    fractional = (upper + lower) / (2 * sample[p])

    sample[p + "_fractional_error"] = fractional

    diagnostics.append({
        "Parameter": label,
        "Median uncertainty (%)":
            100 * fractional.median(),
        "90th percentile (%)":
            100 * fractional.quantile(0.90),
        "Maximum (%)":
            100 * fractional.max(),
        "Lower bound <= 0":
            int((sample[p] - lower <= 0).sum())
    })

uncertainty_summary = pd.DataFrame(diagnostics)

display(uncertainty_summary.round(3))

print("\nPLANETS NEAR TSM SIZE BOUNDARIES")

for boundary in [1.5, 2.75, 4.0, 10.0]:

    crosses = (
        (sample["pl_rade"] + sample["pl_radeerr2"]
         < boundary)
        &
        (sample["pl_rade"] + sample["pl_radeerr1"]
         >= boundary)
    )

    print(f"{boundary} Earth radii: {crosses.sum()} planets")

print("\nMULTIPLANET SYSTEMS")

host_counts = sample["hostname"].value_counts()

print("Hosts with multiple sampled planets:",
      (host_counts > 1).sum())

display(host_counts.head(10))

uncertainty_summary.to_csv(
    output_dir / "uncertainty_diagnostics.csv",
    index=False
)


# ==========================================
# Stage 7: Monte Carlo simulation
# ==========================================

N_SIM = 10000
SEED = 42

def simulate_population(
    n_sim=N_SIM,
    seed=SEED,
    shared_stars=True,
    dynamic_scale=False
):

    rng = np.random.default_rng(seed)

    n = len(sample)

    host_codes, hosts = pd.factorize(
        sample["hostname"]
    )

    def draw_parameter(
        column,
        positive=True,
        shared=False
    ):

        value = sample[column].to_numpy()
        upper = sample[column + "err1"].abs().to_numpy()
        lower = sample[column + "err2"].abs().to_numpy()

        if shared and shared_stars:

            z = rng.standard_normal(
                (n_sim, len(hosts))
            )[:, host_codes]

        else:

            z = rng.standard_normal((n_sim, n))

        if positive:

            # Match the reported upper and lower
            # bounds in logarithmic space where possible.

            sigma_upper = np.log1p(upper / value)

            # For nonpositive reported lower bounds,
            # use a finite fallback log-space width.
            valid_lower = lower < value

            sigma_lower = np.empty_like(value)

            sigma_lower[valid_lower] = -np.log1p(
                -lower[valid_lower] / value[valid_lower]
            )

            sigma_lower[~valid_lower] = (
                sigma_upper[~valid_lower]
            )

            sigma = np.where(
                z >= 0,
                sigma_upper,
                sigma_lower
            )

            return value * np.exp(z * sigma)

        else:

            sigma = np.where(
                z >= 0,
                upper,
                lower
            )

            return value + z * sigma

    mass = draw_parameter("pl_bmasse")
    radius = draw_parameter("pl_rade")
    temp = draw_parameter("pl_eqt")

    star_rad = draw_parameter(
        "st_rad",
        shared=True
    )

    jmag = draw_parameter(
        "sy_jmag",
        positive=False,
        shared=True
    )

    if dynamic_scale:
        scale = tsm_scale(radius)
    else:
        scale = tsm_scale(
            sample["pl_rade"].to_numpy()
        )

    scores = (
        scale
        * radius**3
        * temp
        / (mass * star_rad**2)
        * 10**(-jmag / 5)
    )

    assert np.isfinite(scores).all()
    assert (scores > 0).all()

    outside_calibration = (
        radius >= 10
    ).mean(axis=0)

    return scores, outside_calibration


tsm_simulations, outside_calibration = (
    simulate_population()
)

print("MONTE CARLO SIMULATION COMPLETE")
print("=" * 50)
print("Simulations:", N_SIM)
print("Planets:", len(sample))
print("TSM evaluations:", tsm_simulations.size)
print("Random seed:", SEED)
print("All simulated scores finite:",
      np.isfinite(tsm_simulations).all())

sample["p_outside_calibration"] = outside_calibration

print("\nHighest probability of exceeding")
print("the original calibration range:")

display(
    sample.nlargest(10, "p_outside_calibration")[
        ["pl_name", "pl_rade",
         "p_outside_calibration"]
    ].round(4)
)


# ==========================================
# Stage 8: Ranking stability analysis
# ==========================================

n = len(sample)

nominal = sample["tsm_calculated"].to_numpy()

nominal_order = np.argsort(-nominal)

nominal_ranks = np.empty(n, dtype=int)

nominal_ranks[nominal_order] = np.arange(1, n + 1)

# Rank every simulated population
orders = np.argsort(-tsm_simulations, axis=1)

ranks = np.empty_like(orders, dtype=np.int32)

np.put_along_axis(
    ranks,
    orders,
    np.broadcast_to(
        np.arange(1, n + 1),
        orders.shape
    ),
    axis=1
)

results = sample.copy()

results["nominal_rank"] = nominal_ranks

results["tsm_p16"] = np.percentile(
    tsm_simulations, 16, axis=0
)

results["tsm_median"] = np.percentile(
    tsm_simulations, 50, axis=0
)

results["tsm_p84"] = np.percentile(
    tsm_simulations, 84, axis=0
)

results["median_rank"] = np.median(
    ranks, axis=0
)

results["rank_p05"] = np.percentile(
    ranks, 5, axis=0
)

results["rank_p95"] = np.percentile(
    ranks, 95, axis=0
)

results["rank_interval_width"] = (
    results["rank_p95"] -
    results["rank_p05"]
)

results["mean_absolute_rank_change"] = (
    np.abs(ranks - nominal_ranks).mean(axis=0)
)

for k in [10, 20, 50]:

    results[f"p_top{k}"] = (
        ranks <= k
    ).mean(axis=0)

    # Fraction of the original top-k list retained
    nominal_top = nominal_ranks <= k

    overlap = (
        (ranks[:, nominal_top] <= k)
        .sum(axis=1)
    )

    print(f"\nTOP {k} STABILITY")

    print("Mean fraction retained:",
          round(overlap.mean() / k, 4))

    print("Mean number replaced:",
          round(k - overlap.mean(), 3))

    print("Probability of unchanged membership:",
          round((overlap == k).mean(), 4))

    assert np.isclose(
        results[f"p_top{k}"].sum(), k
    )

print("\nTOP 20 NOMINAL TARGETS")

display(
    results.sort_values("nominal_rank").head(20)[
        [
            "pl_name",
            "nominal_rank",
            "median_rank",
            "rank_p05",
            "rank_p95",
            "p_top10",
            "p_top20",
            "tsm_median"
        ]
    ].round(3)
)

print("\nHIGHEST PROBABILITY OF TOP-20 MEMBERSHIP")

display(
    results.nlargest(20, "p_top20")[
        [
            "pl_name",
            "nominal_rank",
            "median_rank",
            "p_top20"
        ]
    ].round(3)
)

results.to_csv(
    output_dir / "monte_carlo_results.csv",
    index=False
)


# ==========================================
# Stage 9: Target ranking stability figure
# ==========================================

top = (
    results
    .sort_values("nominal_rank")
    .head(25)
    .iloc[::-1]
    .reset_index(drop=True)
)

y = np.arange(len(top))

fig, ax = plt.subplots(figsize=(9, 10))

ax.axvspan(
    0.5, 20.5,
    color="#dceee3",
    alpha=0.7,
    label="Top-20 ranking region"
)

ax.hlines(
    y,
    top["rank_p05"],
    top["rank_p95"],
    color="#285780",
    linewidth=1.6,
    label="90% simulated rank interval"
)

ax.scatter(
    top["median_rank"],
    y,
    color="#285780",
    s=32,
    zorder=3,
    label="Median simulated rank"
)

ax.scatter(
    top["nominal_rank"],
    y,
    marker="D",
    facecolors="white",
    edgecolors="#b45f35",
    s=38,
    zorder=4,
    label="Nominal rank"
)

ax.axvline(
    20.5,
    color="gray",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(y)
ax.set_yticklabels(top["pl_name"])

ax.set_xlabel("Target rank (lower is better)")
ax.set_title("Uncertainty in Exoplanet Target Rankings")

ax.set_xlim(
    0,
    max(30, top["rank_p95"].max() * 1.08)
)

ax.grid(axis="x", alpha=0.15)
ax.legend(loc="upper right", fontsize=9)

plt.tight_layout()

fig.savefig(
    output_dir / "Fig_02_rank_stability.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "Fig_02_rank_stability.pdf",
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 10: Shortlist reliability figure
# ==========================================

top = (
    results
    .sort_values("nominal_rank")
    .head(30)
    .iloc[::-1]
)

fig, ax = plt.subplots(figsize=(9, 10))

ax.barh(
    top["pl_name"],
    100 * top["p_top20"],
    color=np.where(
        top["nominal_rank"] <= 20,
        "#285780",
        "#b45f35"
    )
)

ax.axvline(
    50,
    linestyle="--",
    color="gray",
    linewidth=1
)

ax.set_xlim(0, 105)

ax.set_xlabel(
    "Probability of top-20 membership (%)"
)

ax.set_title(
    "Exoplanet Observation Shortlist Reliability"
)

ax.grid(axis="x", alpha=0.15)

plt.tight_layout()

fig.savefig(
    output_dir / "Fig_03_shortlist_reliability.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "Fig_03_shortlist_reliability.pdf",
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 11: Robustness testing
# ==========================================

def evaluate_stability(scores, nominal, label):

    n = len(nominal)

    nominal_order = np.argsort(-nominal)
    simulated_order = np.argsort(-scores, axis=1)

    records = []

    for k in [10, 20, 50]:

        if n < k:
            continue

        original_top = nominal_order[:k]

        overlap = np.isin(
            simulated_order[:, :k],
            original_top
        ).sum(axis=1)

        records.append({
            "Scenario": label,
            "Planets": n,
            "Shortlist": k,
            "Retention (%)":
                100 * overlap.mean() / k,
            "Mean replaced":
                k - overlap.mean(),
            "Unchanged (%)":
                100 * (overlap == k).mean(),
            "Retention MCSE (%)":
                100 * overlap.std(ddof=1)
                / (k * np.sqrt(len(scores)))
        })

    return records


nominal = sample["tsm_calculated"].to_numpy()

robustness_records = evaluate_stability(
    tsm_simulations,
    nominal,
    "Baseline"
)

scenarios = [
    ("Dynamic scaling", True, True, 42),
    ("Independent stellar errors", False, False, 42),
    ("Alternate seed", True, False, 123)
]

for label, shared, dynamic, seed in scenarios:

    print("Running:", label)

    sim, _ = simulate_population(
        n_sim=10000,
        seed=seed,
        shared_stars=shared,
        dynamic_scale=dynamic
    )

    robustness_records.extend(
        evaluate_stability(
            sim,
            nominal,
            label
        )
    )

    del sim


# Conservative sample:
# Positive reported lower bounds
# Mass uncertainty below 50%
# Radius upper bound below 10 Earth radii

mask = (
    (sample["pl_bmasse"] +
     sample["pl_bmasseerr2"] > 0)
    &
    (sample["pl_bmasse_fractional_error"] < 0.5)
    &
    (sample["pl_rade"] +
     sample["pl_radeerr1"] < 10)
).to_numpy()

robustness_records.extend(
    evaluate_stability(
        tsm_simulations[:, mask],
        nominal[mask],
        "Conservative sample"
    )
)

robustness = pd.DataFrame(
    robustness_records
)

display(robustness.round(4))

robustness.to_csv(
    output_dir / "robustness_results.csv",
    index=False
)

print("\nConservative sample size:", mask.sum())


# ==========================================
# Stage 12: Robustness comparison figure
# ==========================================

pivot = robustness.pivot(
    index="Scenario",
    columns="Shortlist",
    values="Retention (%)"
)

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    ax=ax,
    color=["#285780", "#699eaa", "#b45f35"],
    width=0.75
)

ax.set_ylim(0, 105)

ax.set_ylabel("Mean shortlist retention (%)")
ax.set_xlabel("")
ax.set_title("Sensitivity of Target Ranking Stability")

ax.legend(
    title="Shortlist size",
    loc="lower right"
)

ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.15)

plt.tight_layout()

fig.savefig(
    output_dir / "figure_4_robustness.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "figure_4_robustness.pdf",
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 13: Analytical uncertainty budget
# ==========================================

def symmetric_error(column):

    return (
        sample[column + "err1"].abs()
        + sample[column + "err2"].abs()
    ) / 2


contributions = pd.DataFrame({

    "Planet mass": (
        symmetric_error("pl_bmasse")
        / sample["pl_bmasse"]
    )**2,

    "Planet radius": 9 * (
        symmetric_error("pl_rade")
        / sample["pl_rade"]
    )**2,

    "Equilibrium temperature": (
        symmetric_error("pl_eqt")
        / sample["pl_eqt"]
    )**2,

    "Stellar radius": 4 * (
        symmetric_error("st_rad")
        / sample["st_rad"]
    )**2,

    "J-band magnitude": (
        np.log(10) / 5
        * symmetric_error("sy_jmag")
    )**2

})

total_variance = contributions.sum(axis=1)

fractional_contributions = contributions.div(
    total_variance,
    axis=0
)

dominant_parameter = contributions.idxmax(axis=1)

budget = pd.DataFrame({
    "Mean variance share (%)":
        100 * fractional_contributions.mean(),

    "Median variance share (%)":
        100 * fractional_contributions.median(),

    "Dominant parameter count":
        dominant_parameter.value_counts()
}).fillna(0)

print("ANALYTICAL UNCERTAINTY BUDGET")

display(budget.round(3))

results["dominant_uncertainty"] = dominant_parameter

results["analytical_fractional_uncertainty"] = (
    np.sqrt(total_variance)
)

print("\nCONTRIBUTIONS BY SIZE CLASS")

class_budget = (
    fractional_contributions
    .assign(size_class=sample["size_class"])
    .groupby("size_class", observed=True)
    .mean() * 100
)

display(class_budget.round(2))

budget.to_csv(
    output_dir / "uncertainty_budget.csv"
)

class_budget.to_csv(
    output_dir / "uncertainty_by_size_class.csv"
)

fig, ax = plt.subplots(figsize=(10, 6))

class_budget.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    colormap="viridis"
)

ax.set_ylim(0, 100)
ax.set_ylabel("Mean variance contribution (%)")
ax.set_xlabel("Planetary size class")
ax.set_title("Sources of TSM Measurement Uncertainty")

ax.tick_params(axis="x", rotation=15)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=9
)

plt.tight_layout()

fig.savefig(
    output_dir / "Fig_04_uncertainty_budget.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "Fig_04_uncertainty_budget.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 14: Size-class ranking stability
# ==========================================

class_records = []

for size_class in sample["size_class"].unique():

    class_mask = (
        sample["size_class"] == size_class
    ).to_numpy()

    class_records.extend(
        evaluate_stability(
            tsm_simulations[:, class_mask],
            nominal[class_mask],
            str(size_class)
        )
    )

class_stability = pd.DataFrame(class_records)

display(class_stability.round(4))

class_stability.to_csv(
    output_dir / "class_stability.csv",
    index=False
)

pivot = class_stability.pivot(
    index="Scenario",
    columns="Shortlist",
    values="Retention (%)"
)

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    ax=ax,
    color=["#285780", "#699eaa", "#b45f35"]
)

ax.set_ylim(0, 105)
ax.set_xlabel("")
ax.set_ylabel("Mean shortlist retention (%)")
ax.set_title("Ranking Stability Across Planetary Size Classes")

ax.tick_params(axis="x", rotation=15)
ax.legend(title="Shortlist size")
ax.grid(axis="y", alpha=0.15)

plt.tight_layout()

fig.savefig(
    output_dir / "figure_6_class_stability.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "figure_6_class_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 15: Probabilistic target selection
# ==========================================

# Existing simulations: method development
train_scores = tsm_simulations

# Independent random draws: evaluation
test_scores, _ = simulate_population(
    n_sim=10000,
    seed=2027,
    shared_stars=True,
    dynamic_scale=False
)

nominal = sample["tsm_calculated"].to_numpy()

assert train_scores.shape[1] == len(nominal)
assert test_scores.shape[1] == len(nominal)
assert np.isfinite(train_scores).all()
assert np.isfinite(test_scores).all()

train_order = np.argsort(-train_scores, axis=1)
test_order = np.argsort(-test_scores, axis=1)

median_scores = np.median(
    train_scores, axis=0
)

conservative_scores = np.percentile(
    train_scores, 10, axis=0
)

selection_records = []
selected_targets = []

for k in [10, 20, 50]:

    membership_probability = (
        np.bincount(
            train_order[:, :k].ravel(),
            minlength=len(sample)
        ) / len(train_scores)
    )

    methods = {
        "Nominal TSM": nominal,
        "Median TSM": median_scores,
        "Conservative TSM": conservative_scores,
        "Probabilistic selection":
            membership_probability
    }

    baseline_selected = np.argsort(-nominal)[:k]

    baseline_overlap = np.isin(
        test_order[:, :k],
        baseline_selected
    ).sum(axis=1)

    for method, scores in methods.items():

        selected = np.argsort(
            -scores,
            kind="stable"
        )[:k]

        overlap = np.isin(
            test_order[:, :k],
            selected
        ).sum(axis=1)

        difference = (
            100 * (overlap - baseline_overlap) / k
        )

        gain = difference.mean()

        gain_se = (
            difference.std(ddof=1)
            / np.sqrt(len(difference))
        )

        selection_records.append({
            "Method": method,
            "Shortlist": k,
            "Retention (%)":
                100 * overlap.mean() / k,
            "Mean replaced":
                k - overlap.mean(),
            "Gain vs nominal (pp)": gain,
            "Gain MCSE (pp)": gain_se,
            "Gain lower 95% MC bound":
                gain - 1.96 * gain_se,
            "Gain upper 95% MC bound":
                gain + 1.96 * gain_se,
            "Exact match (%)":
                100 * (overlap == k).mean()
        })

        for rank, idx in enumerate(selected, 1):

            selected_targets.append({
                "Method": method,
                "Shortlist": k,
                "Selection rank": rank,
                "Planet": sample.iloc[idx]["pl_name"],
                "Nominal TSM": nominal[idx],
                "Median TSM": median_scores[idx],
                "P(top-K)": membership_probability[idx]
            })

selection_comparison = pd.DataFrame(
    selection_records
)

selection_catalog = pd.DataFrame(
    selected_targets
)

print("TARGET SELECTION COMPARISON")
display(selection_comparison.round(4))

print("\nPROBABILISTIC TOP-20 SHORTLIST")

display(
    selection_catalog[
        (selection_catalog["Method"] ==
         "Probabilistic selection")
        &
        (selection_catalog["Shortlist"] == 20)
    ].round(4)
)

selection_comparison.to_csv(
    output_dir / "selection_comparison.csv",
    index=False
)

selection_catalog.to_csv(
    output_dir / "selection_catalog.csv",
    index=False
)


# ==========================================
# Stage 16: Selection framework comparison
# ==========================================

pivot = selection_comparison.pivot(
    index="Shortlist",
    columns="Method",
    values="Retention (%)"
)

method_order = [
    "Nominal TSM",
    "Median TSM",
    "Conservative TSM",
    "Probabilistic selection"
]

pivot = pivot[method_order]

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    ax=ax,
    color=[
        "#8795a1",
        "#699eaa",
        "#b45f35",
        "#285780"
    ],
    width=0.78
)

ax.set_ylim(0, 100)
ax.set_xlabel("Shortlist size")
ax.set_ylabel("Expected shortlist overlap (%)")

ax.set_title(
    "Comparison of Exoplanet Target Selection Methods"
)

ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.15)

ax.legend(
    title="Selection method",
    loc="lower right",
    fontsize=9
)

plt.tight_layout()

fig.savefig(
    output_dir / "figure_7_selection_framework.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "figure_7_selection_framework.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")


# ==========================================
# Stage 17: Fraction-matched class comparison
# ==========================================

fraction_records = []

for size_class in sample["size_class"].unique():

    class_mask = (
        sample["size_class"] == size_class
    ).to_numpy()

    class_scores = tsm_simulations[:, class_mask]
    class_nominal = nominal[class_mask]

    n_class = class_mask.sum()

    nominal_order = np.argsort(-class_nominal)
    simulated_order = np.argsort(
        -class_scores, axis=1
    )

    for fraction in [0.05, 0.10, 0.20]:

        k = max(1, round(fraction * n_class))

        overlap = np.isin(
            simulated_order[:, :k],
            nominal_order[:k]
        ).sum(axis=1)

        retention = overlap.mean() / k
        random_retention = k / n_class

        adjusted_retention = (
            (retention - random_retention)
            / (1 - random_retention)
        )

        fraction_records.append({
            "Size class": str(size_class),
            "Population": n_class,
            "Target fraction (%)": fraction * 100,
            "Shortlist": k,
            "Retention (%)": retention * 100,
            "Random retention (%)":
                random_retention * 100,
            "Chance-adjusted retention":
                adjusted_retention
        })

fraction_stability = pd.DataFrame(
    fraction_records
)

display(fraction_stability.round(4))

fraction_stability.to_csv(
    output_dir / "fraction_matched_stability.csv",
    index=False
)

pivot = fraction_stability.pivot(
    index="Size class",
    columns="Target fraction (%)",
    values="Chance-adjusted retention"
)

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    ax=ax,
    color=["#285780", "#699eaa", "#b45f35"]
)

ax.set_ylim(min(0, pivot.min().min()), 1.05)
ax.set_xlabel("")
ax.set_ylabel("Chance-adjusted retention")
ax.set_title("Fraction-Matched Ranking Stability")
ax.tick_params(axis="x", rotation=15)
ax.legend(title="Selected fraction (%)")
ax.grid(axis="y", alpha=0.15)

plt.tight_layout()

fig.savefig(
    output_dir / "Fig_05_fraction_stability.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "Fig_05_fraction_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")


# ==================================================
# Stage 19: Measurement precision sensitivity analysis
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gc

def simulate_precision(
    mass_factor=1.0,
    radius_factor=1.0,
    n_sim=10000,
    seed=42
):
    rng = np.random.default_rng(seed)
    n = len(sample)

    host_codes, hosts = pd.factorize(
        sample["hostname"]
    )

    def draw_parameter(
        column,
        factor=1.0,
        positive=True,
        shared=False
    ):
        value = sample[column].to_numpy(dtype=float)
        upper = sample[column + "err1"].abs().to_numpy()
        lower = sample[column + "err2"].abs().to_numpy()

        if shared:
            z = rng.standard_normal(
                (n_sim, len(hosts))
            )[:, host_codes]
        else:
            z = rng.standard_normal((n_sim, n))

        if positive:
            sigma_upper = np.log1p(upper / value)

            valid_lower = lower < value
            sigma_lower = np.empty_like(value)

            sigma_lower[valid_lower] = -np.log1p(
                -lower[valid_lower] / value[valid_lower]
            )

            sigma_lower[~valid_lower] = (
                sigma_upper[~valid_lower]
            )

            sigma = np.where(
                z >= 0,
                sigma_upper,
                sigma_lower
            )

            return value * np.exp(z * sigma * factor)

        sigma = np.where(z >= 0, upper, lower)

        return value + z * sigma * factor

    mass = draw_parameter(
        "pl_bmasse", factor=mass_factor
    )

    radius = draw_parameter(
        "pl_rade", factor=radius_factor
    )

    temp = draw_parameter("pl_eqt")

    star_rad = draw_parameter(
        "st_rad", shared=True
    )

    jmag = draw_parameter(
        "sy_jmag", positive=False, shared=True
    )

    scale = tsm_scale(
        sample["pl_rade"].to_numpy()
    )

    scores = (
        scale
        * radius**3
        * temp
        / (mass * star_rad**2)
        * 10**(-jmag / 5)
    )

    assert np.isfinite(scores).all()
    assert (scores > 0).all()

    return scores


# Fixed nominal reference ranking

nominal_scores = (
    tsm_scale(sample["pl_rade"].to_numpy())
    * sample["pl_rade"].to_numpy()**3
    * sample["pl_eqt"].to_numpy()
    / (
        sample["pl_bmasse"].to_numpy()
        * sample["st_rad"].to_numpy()**2
    )
    * 10**(-sample["sy_jmag"].to_numpy() / 5)
)

nominal_order = np.argsort(-nominal_scores)

scenarios = [
    ("Baseline", 1.00, 1.00),
    ("Mass -25%", 0.75, 1.00),
    ("Mass -50%", 0.50, 1.00),
    ("Mass -75%", 0.25, 1.00),
    ("Radius -25%", 1.00, 0.75),
    ("Radius -50%", 1.00, 0.50),
    ("Radius -75%", 1.00, 0.25),
    ("Combined -50%", 0.50, 0.50)
]

precision_rows = []
baseline_retention = {}

for scenario, mf, rf in scenarios:

    print("Running:", scenario)

    scores = simulate_precision(
        mass_factor=mf,
        radius_factor=rf,
        n_sim=10000,
        seed=42
    )

    for k in [10, 20, 50]:

        reference = nominal_order[:k]

        simulated_top = np.argpartition(
            -scores, k - 1, axis=1
        )[:, :k]

        overlap = np.isin(
            simulated_top, reference
        ).sum(axis=1)

        retention = overlap / k * 100

        if scenario == "Baseline":
            baseline_retention[k] = retention.copy()

        gain = retention - baseline_retention[k]

        gain_mcse = (
            gain.std(ddof=1) / np.sqrt(len(gain))
        )

        precision_rows.append({
            "Scenario": scenario,
            "Mass factor": mf,
            "Radius factor": rf,
            "Shortlist": k,
            "Retention (%)": retention.mean(),
            "Mean replaced": (k - overlap).mean(),
            "Gain (pp)": gain.mean(),
            "Gain MCSE (pp)": gain_mcse,
            "Gain lower 95% MC bound":
                gain.mean() - 1.96 * gain_mcse,
            "Gain upper 95% MC bound":
                gain.mean() + 1.96 * gain_mcse,
            "Exact match (%)":
                100 * np.mean(overlap == k)
        })

    del scores, simulated_top
    gc.collect()

precision_results = pd.DataFrame(precision_rows)

print("\nMEASUREMENT PRECISION RESULTS")
print("=" * 70)

display(precision_results.round(4))

precision_results.to_csv(
    output_dir / "measurement_precision_results.csv",
    index=False
)

print("\nResults saved successfully.")


# ==================================================
# Stage 20: Measurement precision sensitivity figure
# ==================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})

fig, ax = plt.subplots(figsize=(10, 6))

reductions = np.array([0, 25, 50, 75])

for k, color in zip(
    [10, 20, 50],
    ["#285780", "#639CA8", "#B25D35"]
):
    subset = precision_results[
        precision_results["Shortlist"] == k
    ]

    baseline = subset.loc[
        subset["Scenario"] == "Baseline",
        "Retention (%)"
    ].iloc[0]

    for parameter, linestyle, marker in [
        ("Mass", "-", "o"),
        ("Radius", "--", "s")
    ]:

        values = [baseline]
        errors = [0]

        for reduction in [25, 50, 75]:

            row = subset[
                subset["Scenario"]
                == f"{parameter} -{reduction}%"
            ].iloc[0]

            values.append(row["Retention (%)"])
            errors.append(
                1.96 * row["Gain MCSE (pp)"]
            )

        ax.plot(
            reductions,
            values,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=2,
            markersize=6,
            label=f"Top {k}: {parameter}"
        )

ax.set_xlabel("Reduction in log-space uncertainty width (%)")
ax.set_ylabel("Mean shortlist retention (%)")
ax.set_title(
    "Effect of Measurement Precision on Target Stability"
)

ax.set_xticks(reductions)
ax.set_ylim(0, 100)
ax.grid(alpha=0.2)
ax.legend(ncol=2, fontsize=10)

plt.tight_layout()

plt.savefig(
    output_dir / "Fig_06_precision_sensitivity.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    output_dir / "Fig_06_precision_sensitivity.pdf",
    bbox_inches="tight"
)

plt.close("all")


# ==================================================
# Stage 21: Measurement priority comparison
# ==================================================

comparison_rows = []

for k in [10, 20, 50]:

    subset = precision_results[
        precision_results["Shortlist"] == k
    ].set_index("Scenario")

    mass_gain = subset.loc[
        "Mass -50%", "Gain (pp)"
    ]

    radius_gain = subset.loc[
        "Radius -50%", "Gain (pp)"
    ]

    combined_gain = subset.loc[
        "Combined -50%", "Gain (pp)"
    ]

    comparison_rows.append({
        "Shortlist": k,
        "Baseline retention (%)":
            subset.loc["Baseline", "Retention (%)"],
        "Mass improvement (pp)": mass_gain,
        "Radius improvement (pp)": radius_gain,
        "Combined improvement (pp)": combined_gain,
        "Mass minus radius gain (pp)":
            mass_gain - radius_gain,
        "Higher modeled benefit":
            "Mass" if mass_gain > radius_gain
            else "Radius" if radius_gain > mass_gain
            else "Equal"
    })

measurement_comparison = pd.DataFrame(
    comparison_rows
)

display(measurement_comparison.round(4))

measurement_comparison.to_csv(
    output_dir / "measurement_priority_comparison.csv",
    index=False
)

print("Outputs saved to", output_dir)
