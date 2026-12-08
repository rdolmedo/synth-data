#!/usr/bin/env bash
set -euo pipefail

image=$1
model_dir=$2
shift 2
test -s "$image" && test -s "$image.sha256"
cache_root=${VLLM_CACHE_ROOT:?}
mkdir -p "$cache_root/hf"
export APPTAINERENV_HF_HOME="$cache_root/hf"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-1}
for key in CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER OMP_NUM_THREADS VLLM_CACHE_ROOT TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR FLASHINFER_WORKSPACE_BASE XDG_CACHE_HOME; do
    if [[ -v "$key" ]]; then
        export "APPTAINERENV_$key=${!key}"
    fi
done
exec /usr/bin/apptainer exec --nv --cleanenv --no-home \
    --bind "${_CONDOR_SCRATCH_DIR:?}" --bind "$model_dir:$model_dir:ro" --bind "$cache_root" \
    "$image" vllm serve "$model_dir" "$@"
