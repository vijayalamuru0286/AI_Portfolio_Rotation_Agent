from news.news_chunker import NewsChunker
from news.mock_provider import MockNewsProvider

provider = MockNewsProvider()

article = provider.fetch(
    ticker="DATAPATTERNS",
    company_name="Data Patterns",
)[0]

chunker = NewsChunker()

chunk = chunker.chunk(article)

print(chunk)