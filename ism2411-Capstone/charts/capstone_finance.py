"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: [Daniel Tikasingh]
Date:   [12/6/2026]

Business Questions:
1. Which industry sectors have the highest default rates, and how does that impact portfolio risk?
2. Is there a relationship between borrower credit scores and loan interest rates?
3. How do loan amounts differ across regions, and which region carries the highest total exposure?
4. What percentage of loans are currently in default versus fully paid off, and what is the financial impact?

AI Disclosure: Used to structure cleaning logic and chart formatting.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set style for professional charts
sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a business rationale.

# Standardize column names (lowercase, replace spaces with underscores)
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers (loan_id or application_date)
df = df.dropna(subset=["loan_id", "application_date"])

# Parse application_date — coerce bad dates / junk like "TBD" or blanks to NaT
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Fix loan_amount: strip "$", ",", whitespace, and convert to numeric float
df["loan_amount"] = (
    df["loan_amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)
df["loan_amount"] = pd.to_numeric(df["loan_amount"], errors="coerce")

# Fix profit: strip "$", ",", whitespace, and convert to numeric float
df["profit"] = (
    df["profit"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)
df["profit"] = pd.to_numeric(df["profit"], errors="coerce")

# Handle negative loan amounts if present (filter out data errors)
df = df[df["loan_amount"] >= 0]

# Remove impossible values revealed by describe()
df = df[df["credit_score"] <= 850]
df = df[df["interest_rate"] <= 30.0]  # Max realistic commercial loan rate

# Fill missing numerical values with medians
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())
df["loan_amount"] = df["loan_amount"].fillna(df["loan_amount"].median())

# Fix industry category typos: case and spaces first, then specific misspellings
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Techology": "Technology", "Construcion": "Construction"}
)

# Remove exact duplicate rows
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["risk_tier"] = pd.cut(
    df["credit_score"],
    bins=[0, 620, 680, 740, 850],
    labels=["High Risk", "Medium Risk", "Low Risk", "Prime"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal Loan Volume by Industry:")
print(df.groupby("industry")["loan_amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industry sectors have the highest default rates?
plt.figure(figsize=(10, 6))
default_by_ind = (
    df.groupby("industry")["loan_status"]
    .apply(lambda x: (x == "Default").mean() * 100)
    .sort_values(ascending=False)
)
sns.barplot(
    x=default_by_ind.values, y=default_by_ind.index, palette="Reds_r"
)
plt.title(
    "Default Rate by Industry Sector (%)", fontsize=14, fontweight="bold"
)
plt.xlabel("Default Rate (%)", fontsize=12)
plt.ylabel("Industry Sector", fontsize=12)
plt.tight_layout()
plt.savefig("charts/default_rate_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Is there a relationship between borrower credit scores and loan interest rates?
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="credit_score",
    y="interest_rate",
    hue="risk_tier",
    alpha=0.6,
    palette="viridis",
)
plt.title(
    "Credit Score vs. Loan Interest Rate by Risk Tier",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Borrower Credit Score", fontsize=12)
plt.ylabel("Interest Rate (%)", fontsize=12)
plt.legend(title="Risk Tier")
plt.tight_layout()
plt.savefig(
    "charts/credit_score_vs_interest_rate.png", dpi=150, bbox_inches="tight"
)
plt.show()

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# How do loan amounts differ across regions, and which region carries highest exposure?
plt.figure(figsize=(10, 6))
region_exposure = (
    df.groupby("region")["loan_amount"].sum().sort_values(ascending=False)
)
sns.barplot(
    x=region_exposure.index,
    y=region_exposure.values / 1e6,
    palette="Blues_r",
)
plt.title(
    "Total Loan Portfolio Exposure by Region (in Millions $)",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Region", fontsize=12)
plt.ylabel("Total Loan Volume ($ Millions)", fontsize=12)
plt.tight_layout()
plt.savefig("charts/portfolio_exposure_by_region.png", dpi=150, bbox_inches="tight")
plt.show()

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# What percentage of loans are in default vs fully paid off?
plt.figure(figsize=(8, 6))
status_counts = df["loan_status"].value_counts(normalize=True) * 100
sns.barplot(
    x=status_counts.index, y=status_counts.values, palette="Set2"
)
plt.title(
    "Portfolio Breakdown by Loan Status (% of Total Loans)",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Loan Status", fontsize=12)
plt.ylabel("Percentage (%)", fontsize=12)
plt.tight_layout()
plt.savefig("charts/loan_status_breakdown.png", dpi=150, bbox_inches="tight")
plt.show()

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")