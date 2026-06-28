from __future__ import annotations

from abc import ABC, abstractmethod

from news.news_models import NewsArticle


class NewsProvider(ABC):

    @abstractmethod
    def fetch(
        self,
        ticker: str,
        company_name: str,
    ) -> list[NewsArticle]:
        """
        Fetch latest news for a company.
        """
        raise NotImplementedError