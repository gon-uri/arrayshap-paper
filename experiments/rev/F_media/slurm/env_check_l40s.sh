# Sourced by job_calib_l40s.sh and job_gpu_f2.sh after common_env.sh. The venv env/ was
# built on the RTX 2000 node (same Python 3.11.2 and system torch 2.10.0+cu128 as the L40S node): check it
# on this node. If it does not work here, a separate venv env_l40s/ is built from the same requirements
# (env/ is never modified: the RTX 2000 job uses it), and is used by every later job on partition gpu.
f_env_ok() {
  python3 - <<'PY'
import sys, torch, numpy, transformers, torchvision, scipy, skimage, PIL, pandas, huggingface_hub
assert sys.version.startswith("3.11"), sys.version
assert torch.__version__.startswith("2.10.0"), torch.__version__
assert torch.cuda.is_available(), "no CUDA device"
x = torch.ones(4, device="cuda") * 2
assert float(x.sum()) == 8.0
print("env ok:", sys.executable.replace(__import__("os").path.expanduser("~"), "~"), "| python", sys.version.split()[0],
      "| torch", torch.__version__, "| torchvision", torchvision.__version__, "| numpy", numpy.__version__,
      "| transformers", transformers.__version__, "|", torch.cuda.get_device_name(0))
PY
}
if [ -x env_l40s/bin/python ]; then
  deactivate || true
  source env_l40s/bin/activate
fi
if ! f_env_ok; then
  if [ -x env_l40s/bin/python ]; then
    echo "env_l40s exists but does not work on this node: stopping"; exit 2
  fi
  echo "env/ does not work on this node: building env_l40s/ (same requirements, --system-site-packages)"
  deactivate || true
  python3 -m venv --system-site-packages env_l40s
  source env_l40s/bin/activate
  pip install --no-cache-dir -r "$F/slurm/requirements_gpu.txt"
  pip install --no-cache-dir --no-deps torchvision==0.25.0
  pip list --format=freeze > logs/f_pip_freeze_gpu_l40s.txt
  f_env_ok || { echo "env_l40s does not work either: stopping"; exit 2; }
fi
