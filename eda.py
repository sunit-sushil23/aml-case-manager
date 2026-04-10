import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
os.makedirs("Data/EDA_Plots", exist_ok=True)

sns.set_theme(style="darkgrid", palette="muted")
PLOT_DIR = "Data/EDA_Plots"


# ──────────────────────────────────────────────
# 1. LOAD
# ──────────────────────────────────────────────
df = pd.read_csv("Data/black_money_transactions.csv")
cp = pd.read_csv("Data/customer_profiles.csv")

df["Date of Transaction"] = pd.to_datetime(df["Date of Transaction"], errors="coerce")
df["Reported by Authority"] = df["Reported by Authority"].astype(bool)

print("=" * 60)
print("1. DATA PROFILING")
print("=" * 60)

print("\n--- Missing Values (Transactions) ---")
print(df.isnull().sum())

print("\n--- Missing Values (Profiles) ---")
print(cp.isnull().sum())

print("\n--- Distribution: Amount (USD) ---")
print(df["Amount (USD)"].describe())

print("\n--- Distribution: Money Laundering Risk Score ---")
print(df["Money Laundering Risk Score"].describe())
print(df["Money Laundering Risk Score"].value_counts().sort_index())

print("\n--- Distribution: Shell Companies Involved ---")
print(df["Shell Companies Involved"].describe())
print(df["Shell Companies Involved"].value_counts().sort_index())


# ──────────────────────────────────────────────
# 2. RISK CORRELATION HEATMAP
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. RISK CORRELATION")
print("=" * 60)

corr_df = df[["Amount (USD)", "Money Laundering Risk Score", "Shell Companies Involved"]].corr()
print("\n--- Correlation Matrix ---")
print(corr_df.round(3))

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    corr_df,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    linewidths=0.5,
    ax=ax,
    square=True,
)
ax.set_title("Correlation: Amount vs Risk Score vs Shell Cos", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/heatmap_correlation.png", dpi=150)
plt.close(fig)
print("  → Saved heatmap_correlation.png")

print("\n--- Avg Risk Score by Transaction Type ---")
type_risk = (
    df.groupby("Transaction Type")["Money Laundering Risk Score"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "Avg Risk Score", "count": "Count"})
    .sort_values("Avg Risk Score", ascending=False)
)
print(type_risk.round(2))

fig, ax = plt.subplots(figsize=(8, 5))
type_risk["Avg Risk Score"].sort_values().plot.barh(ax=ax, color="steelblue", edgecolor="white")
ax.set_xlabel("Average Money Laundering Risk Score")
ax.set_title("Avg Risk Score by Transaction Type", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/bar_risk_by_txn_type.png", dpi=150)
plt.close(fig)
print("  → Saved bar_risk_by_txn_type.png")


# ──────────────────────────────────────────────
# 3. GEOGRAPHIC RISK
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. GEOGRAPHIC RISK")
print("=" * 60)

print("\n--- Top 5 Tax Haven Countries (Volume) ---")
haven_vol = (
    df.groupby("Tax Haven Country")["Amount (USD)"]
    .agg(Total_Volume="sum", Txn_Count="count")
    .sort_values("Total_Volume", ascending=False)
    .head(5)
)
print(haven_vol.to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
haven_vol["Total_Volume"].sort_values().plot.barh(
    ax=axes[0], color="darkorange", edgecolor="white"
)
axes[0].set_xlabel("Total Volume (USD)")
axes[0].set_title("Top 5 Tax Haven Countries\n(Total Volume)", fontweight="bold")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))

haven_vol["Txn_Count"].sort_values().plot.barh(
    ax=axes[1], color="firebrick", edgecolor="white"
)
axes[1].set_xlabel("Transaction Count")
axes[1].set_title("Top 5 Tax Haven Countries\n(Count)", fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/bar_tax_haven_countries.png", dpi=150)
plt.close(fig)
print("  → Saved bar_tax_haven_countries.png")

print("\n--- Cross-Border High-Risk Transactions (Risk Score > 7, Country ≠ Destination) ---")
cross_border = df[
    (df["Country"] != df["Destination Country"])
    & (df["Money Laundering Risk Score"] > 7)
]
print(f"  Count: {len(cross_border)}")
print(cross_border[["Transaction ID", "Country", "Destination Country",
                     "Amount (USD)", "Money Laundering Risk Score",
                     "Transaction Type"]].head(10).to_string(index=False))


# ──────────────────────────────────────────────
# 4. BEHAVIORAL ANOMALIES
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. BEHAVIORAL ANOMALIES")
print("=" * 60)

merged = df.merge(
    cp,
    left_on="Transaction ID",
    right_on="Customer_ID",
    how="inner",
)
print(f"\nMerged dataset: {len(merged)} rows")

merged["Income_Threshold"] = merged["Expected_Monthly_Income"] * 3
merged["Exceeds_300pct"] = merged["Amount (USD)"] > merged["Income_Threshold"]

anomalies = merged[merged["Exceeds_300pct"]].copy()
print(f"\n--- Transactions > 300% of Expected Monthly Income ---")
print(f"  Count: {len(anomalies)} / {len(merged)} ({100*len(anomalies)/len(merged):.1f}%)")
print(anomalies[["Transaction ID", "Occupation", "Base_Risk_Rating",
                  "Amount (USD)", "Expected_Monthly_Income",
                  "Money Laundering Risk Score"]].head(10).to_string(index=False))

print("\n--- Avg Risk Score by Occupation ---")
occ_risk = (
    merged.groupby("Occupation")["Money Laundering Risk Score"]
    .agg(Avg_Risk="mean", Count="count")
    .sort_values("Avg_Risk", ascending=False)
)
print(occ_risk.round(2))

fig, ax = plt.subplots(figsize=(9, 5))
occ_risk["Avg_Risk"].sort_values().plot.barh(ax=ax, color="purple", edgecolor="white")
ax.set_xlabel("Average Money Laundering Risk Score")
ax.set_title("Risk Score by Occupation", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/bar_risk_by_occupation.png", dpi=150)
plt.close(fig)
print("  → Saved bar_risk_by_occupation.png")


# ──────────────────────────────────────────────
# 5. VISUALIZATIONS
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. VISUALIZATIONS")
print("=" * 60)

# Histogram of Transaction Amounts (log scale)
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(
    df["Amount (USD)"].dropna(),
    bins=80,
    color="steelblue",
    edgecolor="white",
    alpha=0.85,
)
ax.set_xscale("log")
ax.set_xlabel("Amount (USD) — log scale")
ax.set_ylabel("Count")
ax.set_title("Distribution of Transaction Amounts", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/hist_transaction_amounts.png", dpi=150)
plt.close(fig)
print("  → Saved hist_transaction_amounts.png")

# Bar chart: Industry vs Reported by Authority
industry_reported = (
    df.groupby(["Industry", "Reported by Authority"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={True: "Reported", False: "Not Reported"})
)
industry_reported["Pct_Reported"] = (
    industry_reported["Reported"]
    / (industry_reported["Reported"] + industry_reported["Not Reported"])
    * 100
)
print("\n--- Industry vs Reported by Authority ---")
print(industry_reported.sort_values("Pct_Reported", ascending=False).round(1))

fig, ax = plt.subplots(figsize=(10, 6))
industry_reported[["Reported", "Not Reported"]].sort_values("Reported").plot.barh(
    ax=ax,
    stacked=True,
    color=["firebrick", "lightgray"],
    edgecolor="white",
)
ax.set_xlabel("Transaction Count")
ax.set_title("Industry vs Reported by Authority", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{PLOT_DIR}/bar_industry_reported.png", dpi=150)
plt.close(fig)
print("  → Saved bar_industry_reported.png")


# ──────────────────────────────────────────────
# SUMMARY: TOP 3 FINDINGS
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("TOP 3 SUSPICIOUS FINDINGS")
print("=" * 60)

top_txn_type = type_risk["Avg Risk Score"].idxmax()
top_haven = haven_vol.index[0]
top_occ = occ_risk["Avg_Risk"].idxmax()
anomaly_pct = 100 * len(anomalies) / len(merged)
cross_border_count = len(cross_border)
total_cross_vol = cross_border["Amount (USD)"].sum()

print(f"""
FINDING 1 — High-Risk Transaction Channel
  '{top_txn_type}' transactions carry the HIGHEST average risk score
  ({type_risk.loc[top_txn_type, 'Avg Risk Score']:.2f}/10).
  These should be the primary focus of the SAR pipeline.

FINDING 2 — Tax Haven Concentration Risk
  '{top_haven}' is the #1 tax haven destination by volume
  (${haven_vol.loc[top_haven, 'Total_Volume']/1e6:.1f}M across {haven_vol.loc[top_haven, 'Txn_Count']} transactions).
  {cross_border_count} cross-border transactions with Risk Score > 7
  totaling ${total_cross_vol/1e6:.1f}M require immediate escalation.

FINDING 3 — Customer Behavioral Inconsistency
  {len(anomalies):,} transactions ({anomaly_pct:.1f}%) exceed 300%% of the
  customer's expected monthly income — a classic structuring/smurfing signal.
  Occupation '{top_occ}' has the highest average risk score
  ({occ_risk.loc[top_occ, 'Avg_Risk']:.2f}/10) in the merged dataset.
""")

print(f"All plots saved to: {PLOT_DIR}/")
