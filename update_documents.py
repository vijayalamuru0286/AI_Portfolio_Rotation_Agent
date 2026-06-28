from ingestion.company_master import CompanyMaster
from ingestion.downloader import DocumentDownloader
from rag.indexing_pipeline import IndexingPipeline


master = CompanyMaster()

downloader = DocumentDownloader()

pipeline = IndexingPipeline()


for ticker in master.company_data:

    pdfs = downloader.download_latest_documents(
        ticker
    )

    for pdf in pdfs:

        pipeline.index_single_pdf(pdf)