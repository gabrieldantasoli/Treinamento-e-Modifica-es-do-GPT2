# Variáveis de ambiente usadas nesta máquina (Windows, RTX 2050). Uso:  source scripts/ambiente_local.sh
# Caches do torch.compile/Triton e arquivos temporários ficam no disco D: (o C: está quase cheio).
export PY=/d/trabalho_LLM_artefatos/venv/Scripts/python.exe
export TMP=D:/trabalho_LLM_artefatos/tmp TEMP=D:/trabalho_LLM_artefatos/tmp
export TORCHINDUCTOR_CACHE_DIR=D:/trabalho_LLM_artefatos/inductor_cache
export TRITON_CACHE_DIR=D:/trabalho_LLM_artefatos/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
