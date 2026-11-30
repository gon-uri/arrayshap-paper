#!/bin/bash
# Item F: GPU environment and the downloads for F1-image and the vision-language model.
# Submit from ~/arrayshap-paper/F_media_gpu:   mkdir -p logs && sbatch --parsable proj/experiments/rev/F_media/slurm/setup_gpu_env.sh
#SBATCH --job-name=f-setup
#SBATCH --account=<your-account>
#SBATCH --partition=gpu_rtx_2000
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [ ! -x env/bin/python ]; then
  python3 -m venv --system-site-packages env       # reuses the node's PyTorch (not reinstalled)
fi
source proj/experiments/rev/F_media/slurm/common_env.sh
pip install --no-cache-dir -r "$F/slurm/requirements_gpu.txt"
# torchvision (BSD-3) matching the system torch 2.10.0: Qwen3-VL's AutoProcessor needs it; --no-deps so
# the system torch is never replaced (torchvision 0.25.0 requires torch==2.10.0, which 2.10.0+cu128 satisfies)
pip install --no-cache-dir --no-deps torchvision==0.25.0
python3 -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__); assert torch.__version__.startswith('2.10.0')"
python3 -c "import sys, torch, numpy, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__, '| transformers', transformers.__version__)"
pip list --format=freeze > logs/f_pip_freeze_gpu.txt
python3 - > logs/f_licences_gpu.txt <<'PY'
import importlib.metadata as md
for d in sorted(md.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
    m = d.metadata
    lic = m.get("License-Expression") or m.get("License") or ""
    cls = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License")]
    print(f"{m['Name']}=={d.version}\t{lic.splitlines()[0][:60] if lic else ''}\t{'; '.join(cls)}\t{d._path}")
PY
mkdir -p "$F/data" "$F/results"
python3 "$F/select_f1.py" image --fetch
python3 "$F/slurm/fetch.py" ensure vit_b32_384 qwen3vl_2b
python3 "$F/slurm/fetch.py" status
du -sh env hf proj 2>/dev/null || true
quota -s | tail -2 || true
