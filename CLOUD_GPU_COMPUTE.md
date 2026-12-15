# Run quadruped training on Google Cloud

Use the existing Google Cloud account and project below for [MuJoCo Warp + PyTorch PPO](train_warp_ppo.py). The trainer supports walking (`walk`) and getting up (`getup`). Both tasks run headlessly on one CUDA GPU. The robot physics and control use float32. Compare GPUs by measured environment steps per second and cost per run.

**This guide is for a future run.** Only provision resources when the user asks to launch a job. For a first test, use the [README's 2M-step walking example](README.md#gpu-parallel-training-mujoco-warp) and choose a time limit before starting.

## 1. Existing account and capacity

The following checks were read-only on 2026-12-12. No quadruped training has been verified on GCP yet.

| Resource | Observed configuration |
|---|---|
| Project | `project-bda0724d-4c18-4e2b-b43` in `us-central1` |
| Billing | Enabled on the existing billing account. Remaining credits and expiry are unknown. Check [Billing → Credits](https://console.cloud.google.com/billing/0182E3-CF58B8-2CDA70/credits) before budgeting. |
| Project-wide quota | 1 GPU and 32 vCPUs, none in use at the check |
| Preferred VM | [`a2-highgpu-1g`](https://cloud.google.com/compute/docs/gpus) with one A100 40 GB, 12 vCPUs and 85 GiB RAM |
| Regional A100 quota | 40 GB — 1 Spot, 0 on-demand. 80 GB — 0 for both. [Quota does not guarantee capacity](https://cloud.google.com/compute/resource-usage). |
| Other regional quotas | L4, T4 and V100 each showed 1 Spot and 1 on-demand. The project-wide one-GPU limit still applies. |
| Network | `default` VPC and subnet. Use a private VM, IAP for SSH and file transfers, and Cloud NAT for package downloads. Compute Engine and IAP are enabled. |
| Cleanup baseline | No instances, persistent disks or routers in the project at the check |
| Local reference | RTX 3060, 12,288 MiB. The [README](README.md#gpu-parallel-training-mujoco-warp) reports about 20–24k steps/s for walking with 4,096 environments. |

Google Colab has a separate compute-unit balance. The historical 200 CU figure could not be verified on 2026-12-12 because the Colab CLI returned `Unauthorized`. Compute Engine uses the existing `gcloud` login and Cloud Billing. Colab authentication is unnecessary.

Check [current Spot prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized), [disk charges](https://cloud.google.com/compute/disks-image-pricing) and [Cloud NAT costs](https://cloud.google.com/nat/pricing). Budget for setup, kernel compilation, training and download. A VM time limit bounds compute time. Disks and NAT can still incur charges after a stop. [Google's trial terms](https://cloud.google.com/free/docs/free-cloud-features) require a paid billing account for GPU VMs. Unused eligible credits may still apply after an upgrade.

## 2. Check the account and prepare the source locally

Use Bash from the repository root. Keep the same local shell open for the commands marked **local**. Verify the active account and billing link before using them. These checks leave your default project unchanged.

```bash
G=$(command -v gcloud || echo "$HOME/Downloads/google-cloud-sdk/bin/gcloud")
P=project-bda0724d-4c18-4e2b-b43
REGION=us-central1
ACCOUNT=$("$G" auth list --filter=status:ACTIVE --format='value(account)')
printf 'Active account %s, project %s\n' "$ACCOUNT" "$P"
"$G" billing projects describe "$P" --account="$ACCOUNT"
quad_compute() { "$G" compute "$@" --project="$P" --account="$ACCOUNT"; }
quad_compute project-info describe --flatten=quotas \
  --format='table(quotas.metric,quotas.limit,quotas.usage)' | grep -E 'METRIC|GPUS_ALL_REGIONS|CPUS_ALL_REGIONS'
quad_compute regions describe "$REGION" --flatten=quotas \
  --format='table(quotas.metric,quotas.limit,quotas.usage)' | grep -E 'METRIC|A100'
quad_compute instances list
quad_compute disks list
quad_compute routers list
```

**Local, before renting the GPU.** Some GPU files may be untracked. A clone or `git archive HEAD` can omit them. Build a small archive of the working files needed for training. Keep the source and checksum with the results. This excludes credentials, Git history, other runs, caches and CAD files.

```bash
VM="quad-$(date -u +%Y%m%d-%H%M%S)"
ROUTER="$VM-router"
OUT="$PWD/runs/$VM"
mkdir -p "$OUT"
tar -czf "$OUT/source.tgz" \
  train_warp_ppo.py ik.py utils/{__init__,control_utils}.py \
  envs/{__init__,getup_common,omni_common,warp_gait_env,warp_getup_env,warp_hfield_fix}.py \
  model/{robot,world,world_train}.xml model/assets/*.stl model/assets/hfield.png &&
  (cd "$OUT" && sha256sum source.tgz > source.sha256 && tar -tzf source.tgz)
```

Stop here if any file is missing. The CPU evaluation tools stay on the workstation. Record the run name and location so you can recover them if the local shell closes.

## 3. Create a bounded Spot VM for an approved run

**Local.** Set `LIMIT_MINUTES` to a positive whole number of minutes for this job. Allow time for downloading the results. The [absolute stop time](https://cloud.google.com/compute/docs/instances/limit-vm-runtime) stays fixed across Spot restarts.

```bash
# Example for a 30-minute budget only: LIMIT_MINUTES=30
ZONE=us-central1-b
STOP_AT=$(date -u -d "+${LIMIT_MINUTES:?Set the time limit in minutes} minutes" +%Y-%m-%dT%H:%M:%SZ)
printf 'VM %s in %s, stop %s, router %s, files %s\n' "$VM" "$ZONE" "$STOP_AT" "$ROUTER" "$OUT"
```

**Local, billable from here onward.** The project restricts public VM addresses. Use `--no-address` and `--tunnel-through-iap`. The following NAT example assumes the default subnet has no existing NAT coverage. If it already has working egress, skip both router creation and router deletion. Never remove a shared router.

```bash
quad_compute routers create "$ROUTER" --region="$REGION" --network=default &&
  quad_compute routers nats create quad-nat --router="$ROUTER" --region="$REGION" \
    --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips
```

Create the VM once egress is ready. The Ubuntu 24.04 image family was available at the account check. The example uses a 100 GB boot disk and attaches no service account. Training needs no Google Cloud API credentials inside the VM.

```bash
quad_compute instances create "$VM" --zone="$ZONE" --machine-type=a2-highgpu-1g \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --termination-time="${STOP_AT:?Set the stop time first}" --no-address --no-service-account --no-scopes \
  --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2404-nvidia-580 \
  --metadata=install-nvidia-driver=True --boot-disk-size=100GB --boot-disk-type=pd-balanced \
  --boot-disk-auto-delete
```

If a zone lacks capacity, check `quad_compute instances list` first. Change `ZONE` to `us-central1-a`, `us-central1-c` or `us-central1-f` and retry only the instance creation command. Keep the same deadline and record the successful zone. If no VM starts, follow section 6 to remove any dedicated router you created.

**Local.** Allow a few minutes for SSH and the driver to become ready. Confirm an A100 is visible before continuing. The last command opens a shell on the VM.

```bash
quad_ssh() { quad_compute ssh "$VM" --zone="$ZONE" --tunnel-through-iap "$@"; }
quad_scp() { quad_compute scp --zone="$ZONE" --tunnel-through-iap "$@"; }
quad_ssh --command='nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'
quad_scp "$OUT/source.tgz" "$OUT/source.sha256" "$VM:."
quad_ssh
```

## 4. Set up the trainer and choose one task

**On the VM.** Verify the archive first. Use a dedicated Python 3.12 environment. If `venv` is missing, install `python3.12-venv` on the VM. The pins match the local training stack. [The terrain contact fix](envs/warp_hfield_fix.py) depends on the MuJoCo Warp 3.8.1 kernel source.

```bash
cd "$HOME" && sha256sum -c source.sha256 &&
  mkdir -p quad && tar -xzf source.tgz -C quad && cd quad &&
  python3.12 -m venv .venv
```

Continue from `~/quad` only if the checksum passed and the environment was created.

```bash
.venv/bin/python -m pip install --only-binary=:all: \
  mujoco==3.8.1 mujoco-warp==3.8.1 warp-lang==1.13.0 torch==2.9.0 \
  numpy==1.26.4 gymnasium==1.2.1 stable-baselines3==2.7.0 tensorboard==2.20.0
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > packages.txt
.venv/bin/python - <<'PY'
import torch
from envs import warp_gait_env, warp_getup_env, warp_hfield_fix
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.cuda.get_device_name(0), torch.version.cuda)
warp_hfield_fix.apply()
PY
```

**On the VM, only after setup passes.** Choose one argument list. The first checks the pipeline. The longer examples train fresh policies. The [recommended walking policy](README.md#walking-with-a-realistic-servo-model) used three stages and different rewards, so a single 100M-step run will not reproduce it.

```bash
cd ~/quad
args=(--task walk --servo motor --timesteps 2000000 --num-envs 1024 --checkpoint-every 500000)
# args=(--task walk --servo motor --timesteps 100000000 --num-envs 4096 --checkpoint-every 5000000)
# Steerable walking (README, "driving it"), from scratch
# args=(--task walk --servo motor --omni --push-vel 0.2 --timesteps 300000000 --num-envs 8192 --checkpoint-every 20000000)
# args=(--task getup --obs-mode full --timesteps 40000000 --num-envs 4096 --checkpoint-every 5000000)

printf '%s\n' "${args[@]}" > train.args
nohup .venv/bin/python -u train_warp_ppo.py "${args[@]}" > train.log 2>&1 < /dev/null &
echo $! > train.pid
tail -f train.log
```

The first launch compiles GPU kernels. Watch for `Env ready`, training progress in steps/s, buffer warnings and the final `Done in ... Artifacts in runs/...` line. Ctrl+C stops `tail`. The detached trainer continues. Use `exit` to return to the workstation. Check progress locally with `quad_ssh --command='tail -n 20 ~/quad/train.log'`. When training finishes, skip to section 6. The VM keeps billing until it stops or is deleted.

## 5. Recover from a Spot interruption

A stopped Spot VM keeps its boot disk. **Locally**, check `quad_compute instances describe "$VM" --zone="$ZONE" --format='value(status)'`. If it is `TERMINATED` and the original deadline still permits a restart, use `quad_compute instances start "$VM" --zone="$ZONE"`. Reconnect with `quad_ssh` and check `nvidia-smi`. If SSH alone disconnected, first check the log and running process to avoid launching a duplicate.

**On the VM**, use the newest complete `warp_ppo_<steps>.pt` from this job. The trainer writes checkpoints at rollout boundaries, so use the actual filename. If the last write was interrupted, use the previous complete checkpoint. If none exists, progress must start over.

```bash
cd ~/quad
find runs -name 'warp_ppo_*.pt' -print | sort -V
# Set CKPT to the chosen path from the listing above.
if test -s train.args && mapfile -t args < train.args &&
  .venv/bin/python -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip())' "${CKPT:?Choose a checkpoint}"
then
  nohup .venv/bin/python -u train_warp_ppo.py "${args[@]}" --resume "$CKPT" \
    >> train.log 2>&1 < /dev/null &
  echo $! > train.pid
fi
```

`--timesteps` is the cumulative target. [Resume](train_warp_ppo.py) restores weights, optimizer, normalization, step count and learning rate. It creates a new timestamped run and resets simulated worlds. Reuse the same arguments because the saved configuration is not applied automatically. Drop `--reset-std` if it is in `train.args`, or the policy's exploration noise is reset again. Load only trusted checkpoints.

## 6. Download, verify and clean up

**Local.** Each run contains `config.txt`, TensorBoard events, `checkpoints/` and, on success, `final_model.zip` with its matching `vec_normalize.pkl`. Preserve both files for playback and the `.pt` files for continued training. Copy completed checkpoints home periodically during longer jobs.

```bash
quad_ssh --command='cd ~/quad && tar -czf results.tgz runs train.args train.log packages.txt && sha256sum results.tgz > results.sha256' &&
  quad_scp "$VM:quad/results.tgz" "$VM:quad/results.sha256" "$OUT/" &&
  (cd "$OUT" && sha256sum -c results.sha256 && tar -xzf results.tgz)
tail -n 5 "$OUT/train.log"
find "$OUT/runs" -type f \( -name final_model.zip -o -name vec_normalize.pkl -o -name 'warp_ppo_*.pt' \)
```

Confirm the transfer succeeded and the expected files are present before deleting the VM. If recovery is needed, stop the VM with `quad_compute instances stop "$VM" --zone="$ZONE"` to end GPU charges while preserving its billable disk. On setup failure or cancellation, collect any useful logs and remove unused resources promptly.

**Local, destructive.** Delete only the VM and dedicated router created for this job. Deleting the VM also deletes its boot disk. Skip any resource that was never created. Compare the final lists with section 2.

```bash
quad_compute instances delete "$VM" --zone="$ZONE"
# Only if this job created the router and its NAT:
quad_compute routers delete "$ROUTER" --region="$REGION"
quad_compute instances list
quad_compute disks list
quad_compute routers list
```

**Local CPU evaluation.** From the repository root, set `RUN` to the downloaded directory containing the matching policy and normalization files, then use the command for the trained task. For example, if the trainer printed `Artifacts in runs/warp_gait_20261212_120000`, set `RUN="$OUT/runs/warp_gait_20261212_120000"` using your actual timestamp.

```bash
# Walking, realistic motor model
python3 tests/eval_policy_cpu.py --model "$RUN/final_model.zip" \
  --normalize "$RUN/vec_normalize.pkl" --servo motor --episodes 64
```

```bash
# Getting up
python3 play_getup_policy.py --model "$RUN/final_model.zip" \
  --normalize "$RUN/vec_normalize.pkl" --episodes 250
```
