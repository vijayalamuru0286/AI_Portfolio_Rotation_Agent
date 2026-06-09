import pandas as pd
from sklearn.preprocessing import MinMaxScaler

"""
Objective:
-----------
Rank stocks using multiple independent agents and
combine their signals into a final composite score.
"""

class UniverseScorer:

    def __init__(self, df):
        self.df = df.copy()

    def normalize(self, column):
        """
        Feature Engineering Layer

        MinMaxScaler normalizes all features
        into a common range [0,1].

        Example:

        ROCE               : 25
        Revenue Growth     : 18
        Free Cash Flow     : 1200 Cr

        Without normalization:

            FCF dominates
            because of large magnitude.

        After normalization:

            All features become comparable.

        Commonly used in:
        - Quantitative Investing
        - Recommender Systems
        - ML Pipelines
        - Ranking Engines
        """

        scaler = MinMaxScaler()

        return scaler.fit_transform(
            self.df[[column]].fillna(0)
        ).flatten()

    def opportunity_score(self):

        distance = self.df["% Away From 52W High"].fillna(0)

        score = []

        for d in distance:

            if d <= 5:
                score.append(90)

            elif d <= 15:
                score.append(100)

            elif d <= 25:
                score.append(85)

            elif d <= 35:
                score.append(60)

            else:
                score.append(30)

        return score


    def calculate_scores(self):

        # ==================================================
        # QUALITY AGENT
        # ==================================================
        """
        Measures business quality.

        High score indicates:
        - Strong margins
        - Efficient capital allocation
        - Durable business model
        """

        self.df["quality_score"] = (
            self.normalize("ROCE") * 0.25 +
            self.normalize("Return on Equity") * 0.20 +
            self.normalize("EBITDA Margin") * 0.30 +
            self.normalize("Net Profit Margin") * 0.25
        ) * 100

        # ==================================================
        # GROWTH AGENT
        # ==================================================
        """
        Measures future growth potential.

        Growth businesses generally command
        higher valuation multiples.
        """
        self.df["growth_score"] = (
            self.normalize("1Y Historical Revenue Growth") * 0.40 +
            self.normalize("1Y Forward Revenue Growth") * 0.40 +
            self.normalize("1Y Fwd Op. Cash Flow Growth") * 0.20
        ) * 100

        # ==================================================
        # CASHFLOW AGENT
        # ==================================================
        """
        Measures real cash generation.

        Profit is opinion.
        Cash is reality.

        Positive FCF indicates:
        - Business sustainability
        - Self-funded growth
        - Lower dependency on debt
        """

        self.df["cashflow_score"] = (
            self.normalize("Free Cash Flow") * 0.40 +
            self.normalize("Operating Cash Flow") * 0.40 +
            self.normalize("Cash Flow Margin") * 0.20
        ) * 100

        # ==================================================
        # DEBT AGENT
        # ==================================================
        """
        Lower debt receives higher score.

        Companies with lower leverage
        generally have lower financial risk.
        """

        self.df["debt_score"] = (
            1 - self.normalize("Debt to Equity")
        ) * 100

        # ==================================================
        # OWNERSHIP AGENT
        # ==================================================
        """
        Measures institutional confidence.

        Higher promoter holding
        and increasing institutional ownership
        are generally positive signals.
        """
        self.df["ownership_score"] = (
            self.normalize("Promoter Holding") * 0.25 +
            self.normalize("Foreign Institutional Holding") * 0.20 +
            self.normalize("Domestic Institutional Holding") * 0.20 +
            self.normalize("FII Holding Change – 3M") * 0.15 +
            self.normalize("DII Holding Change – 3M") * 0.10 +
            self.normalize("MF Holding Change – 3M") * 0.10
        ) * 100
        self.df["ownership_change_score"] = (
            self.normalize("FII Holding Change – 3M") * 0.40 +
            self.normalize("DII Holding Change – 3M") * 0.30 +
            self.normalize("MF Holding Change – 3M") * 0.30
        ) * 100
        self.df["valuation_score"] = (
            1 - self.normalize("PE Ratio")
        ) * 100
        # ==================================================
        # MOMENTUM AGENT
        # ==================================================
        """
        Captures market participation.

        Strong momentum often indicates:
        - Institutional accumulation
        - Positive sentiment
        - Strong trend
        """

        self.df["momentum_score"] = (
            self.normalize("1M Return") * 0.70 +
            self.normalize("1W Return") * 0.30
        ) * 100


        self.df["opportunity_score"] = self.opportunity_score()


        self.df["relative_strength_score"] = (

            self.normalize("1M Return") * 0.40 +

            self.normalize("1W Return") * 0.20 +

            self.normalize("1D Return") * 0.10 +

            (
                1 - self.normalize("% Away From 52W High")
            ) * 0.30

        ) * 100


        # ==================================================
        # FINAL DECISION FUSION AGENT
        # ==================================================
        """
        Combines signals from all agents.

        Ensemble approach reduces
        dependence on any single metric.
        """

        self.df["final_score"] = (

            self.df["quality_score"] * 0.30 +

            self.df["growth_score"] * 0.15 +

            self.df["cashflow_score"] * 0.15 +

            self.df["debt_score"] * 0.10 +

            self.df["ownership_score"] * 0.10 +

            self.df["ownership_change_score"] * 0.10 +

            self.df["relative_strength_score"] * 0.05 +

            self.df["valuation_score"] * 0.05
        )
        return self.df
