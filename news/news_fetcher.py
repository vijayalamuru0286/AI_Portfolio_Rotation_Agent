from __future__ import annotations

from news.news_models import NewsArticle
from news.news_sources import NewsProvider


class NewsFetcher:

    def __init__(
        self,
        providers: list[NewsProvider],
    ) -> None:

        self.providers = providers

    def fetch_company_news(
        self,
        ticker: str,
        company_name: str,
    ) -> list[NewsArticle]:

        articles = []

        for provider in self.providers:

            articles.extend(

                provider.fetch(
                    ticker=ticker,
                    company_name=company_name,
                )

            )

        return articles