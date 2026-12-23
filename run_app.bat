@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv was not found. Create it and install requirements first.
  exit /b 1
)
rem warmup.py 会先检查/更新股票名称列表缓存（缺失或超过 24 小时才下载），
rem 然后自己启动 Streamlit。失败时由它自行兜底启动，这里不再重复启动。
".venv\Scripts\python.exe" warmup.py
if errorlevel 1 (
  echo warmup failed, starting Streamlit anyway...
  ".venv\Scripts\python.exe" -m streamlit run app.py
)