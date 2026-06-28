from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class NewsArticle:

    title: str

    summary: str

    source: str

    url: str

    published_at: datetime

    ticker: str

    company_name: str