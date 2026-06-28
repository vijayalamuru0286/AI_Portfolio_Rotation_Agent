from ingestion.company_master import CompanyMaster

master = CompanyMaster()

print(master.get_company("WOCKHARDT"))

print(master.get_sector("DATAPATTERNS"))

print(master.get_industry("ABB"))