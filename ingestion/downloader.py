from pathlib import Path
import shutil


class DocumentDownloader:

    def __init__(self):

        self.downloads_root = Path("downloads")
        self.docs_root = Path("docs")

    def download_latest_documents(
        self,
        ticker: str,
    ) -> list[Path]:

        source = self.downloads_root / ticker

        destination = self.docs_root / ticker

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        downloaded = []

        if not source.exists():

            return downloaded

        for pdf in source.glob("*.pdf"):

            target = destination / pdf.name

            if target.exists():

                print(f"Already exists : {target.name}")

                continue

            shutil.copy2(
                pdf,
                target,
            )

            print(f"Copied : {pdf.name}")

            downloaded.append(target)

        return downloaded