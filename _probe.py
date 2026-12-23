import logging, os, time
logging.basicConfig(level=logging.INFO)
os.environ.setdefault("STOCK_ASSISTANT_NO_PRELOAD", "1")
from stock_assistant.config import load_settings
from stock_assistant.data_source import AkShareDataSource
from stock_assistant.industry_metrics import IndustryDataSource
from stock_assistant.report_service import ReportService

s = load_settings()
src = AkShareDataSource(s)
r = ReportService(src, s, industry_provider=IndustryDataSource(src.cache))

t = time.time(); rep = r.build_industry_base("600519")
print("stage1", round(time.time() - t, 2), rep.industry, rep.industry_code, rep.comparison_error)
t = time.time(); rep2 = r.with_annual_sections(rep)
print("stage2", round(time.time() - t, 2), len(rep2.indicators), rep2.annual_error)
t = time.time(); rep3 = r.with_comparison(rep2)
print("stage3", round(time.time() - t, 2), rep3.comparison_error, rep3.comparison is not None,
      len(rep3.comparison.peers) if rep3.comparison else None,
      rep3.comparison.note if rep3.comparison else None)
