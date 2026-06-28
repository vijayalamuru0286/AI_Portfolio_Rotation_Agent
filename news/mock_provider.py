from datetime import datetime

from news.news_models import NewsArticle
from news.news_sources import NewsProvider


class MockNewsProvider(NewsProvider):

    def fetch(
        self,
        ticker: str,
        company_name: str,
    ):

        return [

            NewsArticle(

                title=f"{company_name} wins ₹500 crore order",

                summary="The company secured a defence order.",

                source="Mock",

                url="https://example.com",

                published_at=datetime.now(),

                ticker=ticker,

                company_name=company_name,

            )

        ]