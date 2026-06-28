from __future__ import annotations

import hashlib
import json
from pathlib import Path


class NewsRegistry:

    def __init__(
        self,
        registry_path: str = "news/news_registry.json",
    ) -> None:

        self.registry_path = Path(registry_path)

        if self.registry_path.exists():

            with open(
                self.registry_path,
                "r",
                encoding="utf-8",
            ) as f:

                self.registry = json.load(f)

        else:

            self.registry = {}

    @staticmethod
    def generate_hash(
        title: str,
        summary: str,
        source: str,
    ) -> str:

        content = (
            title
            + summary
            + source
        )

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    def exists(
        self,
        news_hash: str,
    ) -> bool:

        return news_hash in self.registry

    def add(
        self,
        news_hash: str,
        metadata: dict,
    ) -> None:

        self.registry[news_hash] = metadata

    def save(self) -> None:

        with open(
            self.registry_path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                self.registry,
                f,
                indent=4,
            )