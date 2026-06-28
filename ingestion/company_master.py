from __future__ import annotations

import csv


class CompanyMaster:

    def __init__(
        self,
        csv_path: str = "data/company_master.csv",
    ):

        self.company_data = {}

        with open(
            csv_path,
            newline="",
            encoding="utf-8",
        ) as csvfile:

            reader = csv.DictReader(csvfile)

            for row in reader:

                self.company_data[
                    row["ticker"]
                ] = row

    def get_company(
        self,
        ticker: str,
    ):

        return self.company_data.get(
            ticker.upper()
        )

    def get_sector(
        self,
        ticker: str,
    ):

        company = self.get_company(ticker)

        if company:

            return company["sector"]

        return None

    def get_industry(
        self,
        ticker: str,
    ):

        company = self.get_company(ticker)

        if company:

            return company["industry"]

        return None