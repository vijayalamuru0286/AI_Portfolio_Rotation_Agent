from __future__ import annotations

import json
from pathlib import Path


class DocumentRegistry:

    def __init__(
        self,
        registry_file: str = "data/document_registry.json",
    ):

        self.registry_file = Path(registry_file)

        self.registry_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.registry_file.exists():

            self.registry_file.write_text(
                "{}",
                encoding="utf-8",
            )

        with open(
            self.registry_file,
            "r",
            encoding="utf-8",
        ) as f:

            self.registry = json.load(f)

    def exists(
        self,
        file_hash: str,
    ) -> bool:

        return file_hash in self.registry

    def add(
        self,
        file_hash: str,
        metadata: dict,
    ):

        self.registry[file_hash] = metadata

        self.save()

    def save(self):

        with open(
            self.registry_file,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                self.registry,
                f,
                indent=2,
            )