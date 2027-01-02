#!/usr/bin/env bash
# engine_env.sh COMMAND...: run a command with the engine's switches (config/engine.env) and the paths of the built libraries.
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || die "which command?"
# The engine brings its own CUDA libraries; a system CUDA in this variable would be loaded before them.
unset LD_LIBRARY_PATH
for name in ${!VLLM_*}; do unset "$name"; done
set -a
source "$ROOT/config/engine.env"
VLLM_V41_CARD_LIMIT_MIB=$CARD_LIMIT_MIB
VLLM_V41_RAM_DIR=$RAM_DIR
VLLM_V41_RAM_DRAFT_EXPERTS=$ROOT/config/draft-experts.json  # which of the drafter's 384 experts the cards keep; chosen from public texts
VLLM_V41_DENSE8=$MODEL_DIR/DeepSeek-V4.1-Flash-1214-dense8.safetensors
if [ -f "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-vision.safetensors" ]; then
  VLLM_V41_VISION=$MODEL_DIR/DeepSeek-V4.1-Flash-1214-vision.safetensors
fi
VLLM_V41K_LIB=$BUILD_DIR/bench/v41k/build/v41k.so
VLLM_V41_INDEX_TILED_LIB=$BUILD_DIR/bench/v41idx/build/v41idx.so
VLLM_V41_INDEX_FUSE_LIB=$BUILD_DIR/bench/v41pidx/build/v41pidx.so
VLLM_V41_PREFILL_FUSED_SO=$VENV/lib/python3.12/site-packages/vllm/models/deepseek_v41/ds41_sparse_prefill.so
set +a
exec "$@"
