"""
AI usage vs. predicted automation risk across U.S. occupations.

Research question
-----------------
Pre-LLM automation models (e.g. Frey & Osborne-style "probability of
computerisation") predicted which jobs were most at risk. Now that we can
observe where a frontier LLM is *actually* used, do the two line up?

Data
----
Anthropic Economic Index public release ("Which Economic Tasks are Performed
with AI?"), joined to O*NET task statements and an occupation file containing
median wage, Job Zone (required preparation, 1-5) and a prior automation-risk
score (ChanceAuto, 0-99).

Outputs
-------
figures/*.png and results/occupation_scores.csv plus printed findings.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DATA = Path("data")
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RES = Path("results"); RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

norm = lambda x: re.sub(r"\s+", " ", str(x).strip().lower().rstrip("."))

# ---- load & link -----------------------------------------------------------
usage = pd.read_csv(DATA / "onet_task_mappings.csv")          # task_name, pct
stmts = pd.read_csv(DATA / "onet_task_statements.csv")        # task -> O*NET-SOC
wage = pd.read_csv(DATA / "wage_data.csv")                    # SOCcode, wage, zone...
usage["k"] = usage["task_name"].map(norm)
stmts["k"] = stmts["Task"].map(norm)

# task usage -> occupation (a task can belong to several occupations)
linked = usage.merge(stmts[["k", "O*NET-SOC Code", "Title"]], on="k", how="inner")
occ_usage = (linked.groupby(["O*NET-SOC Code", "Title"])["pct"].sum()
             .reset_index().rename(columns={"pct": "ai_usage", "O*NET-SOC Code": "soc"}))
# normalise to a share of total observed usage (interpretable units)
occ_usage["ai_usage_share"] = 100 * occ_usage["ai_usage"] / occ_usage["ai_usage"].sum()

# join wage / skill / prior automation-risk
wage = wage.rename(columns={"SOCcode": "soc", "MedianSalary": "wage",
                            "JobZone": "zone", "ChanceAuto": "auto_risk"})
df = occ_usage.merge(wage[["soc", "wage", "zone", "auto_risk", "JobName"]], on="soc", how="inner")
df = df[df["wage"] > 0].copy()
df["auto_risk"] = df["auto_risk"].where(df["auto_risk"] >= 0, np.nan)  # -1 = missing
df["zone"] = df["zone"].where(df["zone"] >= 1, np.nan)
df.to_csv(RES / "occupation_scores.csv", index=False)
print(f"Occupations analysed: {len(df)}")

# ---- 1. AI usage vs wage ---------------------------------------------------
rho_w, p_w = stats.spearmanr(df["wage"], df["ai_usage_share"])
print(f"\n[1] AI usage vs median wage:  Spearman rho = {rho_w:+.3f}  (p={p_w:.1e})")

# wage-decile usage curve (the concentration story)
df["wage_decile"] = pd.qcut(df["wage"], 10, labels=False) + 1
curve = df.groupby("wage_decile").agg(usage=("ai_usage_share", "sum"),
                                      med_wage=("wage", "median")).reset_index()
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(curve["wage_decile"], curve["usage"], color="#4C6EF5", width=.7)
ax.set_xlabel("Occupation wage decile (1 = lowest paid)")
ax.set_ylabel("Share of observed AI usage (%)")
ax.set_title("AI usage concentrates in higher-paid occupations")
ax.set_xticks(range(1, 11))
fig.tight_layout(); fig.savefig(FIG / "01_usage_by_wage_decile.png"); plt.close(fig)

# ---- 2. AI usage vs Job Zone (skill / preparation) -------------------------
zone = df.dropna(subset=["zone"]).groupby("zone").agg(
    usage=("ai_usage_share", "sum"), n=("soc", "size")).reset_index()
zlabels = {1: "1\nLittle", 2: "2\nSome", 3: "3\nMedium", 4: "4\nHigh", 5: "5\nExtensive"}
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(zone["zone"], zone["usage"], color="#0CA678", width=.7)
ax.set_xticks(list(zlabels)); ax.set_xticklabels(zlabels.values())
ax.set_xlabel("Job Zone (required preparation)")
ax.set_ylabel("Share of observed AI usage (%)")
ax.set_title("AI usage rises with required education/training")
fig.tight_layout(); fig.savefig(FIG / "02_usage_by_jobzone.png"); plt.close(fig)

# ---- 3. THE KEY TEST: AI usage vs prior automation-risk score --------------
d3 = df.dropna(subset=["auto_risk"]).copy()
rho_a, p_a = stats.spearmanr(d3["auto_risk"], d3["ai_usage_share"])
print(f"[2] AI usage vs prior automation-risk score: Spearman rho = {rho_a:+.3f}  (p={p_a:.1e})")
print(f"    -> n={len(d3)} occupations with a risk score")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(d3["auto_risk"], d3["ai_usage_share"], s=18, alpha=.5, color="#E8590C")
xmed, ymed = d3["auto_risk"].median(), d3["ai_usage_share"].median()
ax.axvline(xmed, color="gray", lw=.8, ls="--"); ax.axhline(ymed, color="gray", lw=.8, ls="--")
# label notable "surprise" occupations: low predicted risk but high observed AI usage
surprises = d3[(d3["auto_risk"] < xmed) & (d3["ai_usage_share"] > ymed)].nlargest(6, "ai_usage_share")
for _, r in surprises.iterrows():
    ax.annotate(r["Title"][:28], (r["auto_risk"], r["ai_usage_share"]),
                fontsize=7.5, alpha=.9, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Prior automation-risk score (pre-LLM estimate, 0-99)")
ax.set_ylabel("Share of observed AI usage (%)")
ax.set_title("Where AI is used vs. where automation was predicted")
fig.tight_layout(); fig.savefig(FIG / "03_aiusage_vs_autorisk.png"); plt.close(fig)

print("\nTop 'surprises' (low predicted automation risk, high observed AI usage):")
for _, r in surprises.iterrows():
    print(f"   {r['Title'][:42]:42s} risk={r['auto_risk']:4.0f}  usage={r['ai_usage_share']:.2f}%  wage=${r['wage']:,.0f}")

print("\nFindings written to results/ and figures/.")
