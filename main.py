import pandas as pd
from scorer import UniverseScorer


# Load stock universe
df = pd.read_csv("data/AI_Portfolio.csv")

# Remove weird spaces from Tickertape exports
df.columns = (
    df.columns
      .str.replace("\xa0", " ", regex=False)
      .str.strip()
)

# Run Universe Selection Agent
scorer = UniverseScorer(df)

result = scorer.calculate_scores()

# Rank stocks
result = result.sort_values(
    by="final_score",
    ascending=False
).reset_index(drop=True)

# Rank numbering
result.insert(
    0,
    "Rank",
    range(1, len(result) + 1)
)

result["Investment_Style"] = "Balanced"

for idx, row in result.iterrows():

    if row["quality_score"] > 70:

        result.loc[idx, "Investment_Style"] = "Quality Compounder"

    elif row["growth_score"] > 70:

        result.loc[idx, "Investment_Style"] = "Growth Leader"

    elif row["momentum_score"] > 70:

        result.loc[idx, "Investment_Style"] = "Momentum Leader"

    elif row["valuation_score"] > 70:

        result.loc[idx, "Investment_Style"] = "Value Opportunity"


# Display output
cols = [

    "Rank",
    "Name",
    "Ticker",

    "final_score",

    "quality_score",
    "growth_score",
    "cashflow_score",
    "debt_score",

    "ownership_score",
    "ownership_change_score",

    "relative_strength_score",
    "valuation_score",

    "Investment_Style"
]
print("\n")
print("=" * 120)
print("TOP STOCKS FROM UNIVERSE SELECTION AGENT")
print("=" * 120)
print(result[cols].head(20))
print("=" * 120)

# Save output
result.to_csv(
    "ranked_stocks.csv",
    index=False
)

print("\nRanked stocks saved to ranked_stocks.csv")

print("\nTOP 5 QUALITY STOCKS")
print(
    result.sort_values(
        "quality_score",
        ascending=False
    )[["Ticker","quality_score"]].head()
)

print("\nTOP 5 GROWTH STOCKS")
print(
    result.sort_values(
        "growth_score",
        ascending=False
    )[["Ticker","growth_score"]].head()
)

print("\nTOP 5 OWNERSHIP CHANGE")
print(
    result.sort_values(
        "ownership_change_score",
        ascending=False
    )[["Ticker","ownership_change_score"]].head()
)

print("\nTOP 5 RELATIVE STRENGTH")

print(
    result.sort_values(
        "relative_strength_score",
        ascending=False
    )[
        [
            "Ticker",
            "relative_strength_score"
        ]
    ].head()
)
