from news.news_registry import NewsRegistry

registry = NewsRegistry()

news_hash = registry.generate_hash(
    title="ABB wins order",
    summary="ABB receives railway order.",
    source="Business Standard",
)

print(news_hash)

print(
    registry.exists(news_hash)
)

registry.add(
    news_hash,
    {
        "ticker": "ABB",
        "title": "ABB wins order",
    },
)

registry.save()

print(
    registry.exists(news_hash)
)