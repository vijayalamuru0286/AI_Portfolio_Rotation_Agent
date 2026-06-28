class DocumentDownloader:

    def download_latest_documents(
        self,
        ticker,
    ):

        source = Path(
            "downloads"
        ) / ticker

        destination = Path(
            "docs"
        ) / ticker

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        downloaded = []

        for pdf in source.glob("*.pdf"):

            target = destination / pdf.name

            if not target.exists():

                shutil.copy2(
                    pdf,
                    target,
                )

                downloaded.append(target)

        return downloaded