@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
set TOKENIZERS_PARALLELISM=false
cd /d "%~dp0"
streamlit run app.py --server.headless true
