# Source this file before running experiment commands.
export PROFILE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TMPDIR="$PROFILE_ROOT/tmp" XDG_CACHE_HOME="$PROFILE_ROOT/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" MODELSCOPE_CACHE="$XDG_CACHE_HOME/modelscope"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch-extensions"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pyc"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export VLLM_USE_MODELSCOPE=0
nvidia_lib=/usr/local/lib/python3.12/site-packages/nvidia
export CUDNN_HOME="$nvidia_lib/cudnn" NVRTC_HOME="$nvidia_lib/cu13"
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:$NVRTC_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
