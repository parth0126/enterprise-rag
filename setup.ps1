$ErrorActionPreference = "Stop"
Set-Location "D:\enterprise-rag"
py -3.12 --version
py -3.12 -m venv .venv
$env:HF_HOME = "D:\enterprise-rag\model_cache"
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Write-Host "Environment ready. Run: python -m src.rag_pipeline"
