# Troubleshooting

## /dev/dri or /dev/kfd Missing

**Symptoms:** Play fails with "Required device /dev/kfd does not exist"

**Causes:**
- `amdgpu` kernel driver not loaded
- Wrong kernel version (too old for Strix Halo)
- Running in a VM without GPU passthrough

**Solutions:**
```bash
# Check if amdgpu is loaded
lsmod | grep amdgpu

# Load it manually
sudo modprobe amdgpu

# Check dmesg for errors
dmesg | grep -i amdgpu

# Verify devices appeared
ls -la /dev/kfd /dev/dri/
```

## Permission Denied on GPU Devices

**Symptoms:** ROCm operations fail with permission errors inside containers

**Solutions:**
```bash
# Add user to required groups
sudo usermod -aG video,render $USER

# IMPORTANT: log out and back in for group changes to take effect
# Or use newgrp to activate in current shell
newgrp video
newgrp render

# Verify group membership
id -nG | grep -E 'video|render'

# Check device permissions
ls -la /dev/kfd /dev/dri/render*
```

## gfx1151 Not Detected

**Symptoms:** Play fails with "Strix Halo gfx1151 hardware not detected. Found: ..."

**Causes:**
- Not running on Strix Halo hardware
- Kernel too old for gfx1151 support
- amdgpu firmware missing

**Solutions:**
```bash
# Check what GPU is detected
cat /sys/class/kfd/kfd/topology/nodes/*/properties | grep gfx_target_version

# Update kernel and firmware
sudo dnf upgrade --refresh
sudo dnf install linux-firmware

# Reboot after kernel update
sudo reboot
```

## Toolbox Creation Failures

**Symptoms:** `toolbox create` fails

**Solutions:**
```bash
# Check if image was pulled successfully
podman images | grep vllm-therock-gfx1151

# Try pulling manually
podman pull docker.io/kyuz0/vllm-therock-gfx1151:latest

# Remove failed toolbox and retry
toolbox rm -f vllm
mise run deploy:toolbox

# Check podman storage
podman system info
```

## llama.cpp Service Won't Start

**Symptoms:** Service fails or exits immediately after deploy

**Solutions:**
```bash
# Check if systemd is in "restart too quickly" state
systemctl --user status llamacpp-server

# Reset failed state and restart
systemctl --user reset-failed llamacpp-server
systemctl --user daemon-reload
systemctl --user start llamacpp-server

# Check logs (--log-disable is on by default, check journal)
journalctl --user -u llamacpp-server --no-pager -n 50

# Verify model file exists at expected path
ls -lh ~/models/*/UD-Q4_K_XL/

# Check the Quadlet unit file
cat ~/.config/containers/systemd/llamacpp-server.container

# Test manually with logging enabled
podman run --rm --device /dev/dri -v ~/models:/models:Z \
  docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv \
  llama-server -m /models/<repo_dir>/UD-Q4_K_XL/<model>.gguf \
  -ngl 999 -fa 1 --no-mmap --ctx-size 16384 --host 0.0.0.0 --port 8080
```

## Qwen 3.5 Hangs on ROCm

**Symptoms:** Qwen 3.5 models hang during tensor loading with ROCm/HIP backend

**Cause:** Known bug with Qwen 3.5 hybrid architecture (SSM/DeltaNet + MoE) on gfx1151. Tracked at [ROCm#6027](https://github.com/ROCm/ROCm/issues/6027).

**Solution:** Use the Vulkan backend instead (`strix_halo_mode: "llamacpp"`). This is what the `llamacpp_service` role does.

## vLLM Service Won't Start

**Symptoms:** Service fails to start or crashes immediately

**Solutions:**
```bash
# Check service status
systemctl --user status vllm-server

# View full logs
journalctl --user -u vllm-server --no-pager -n 100

# Or via podman
podman logs vllm-server

# Check if GPU is accessible inside the container
podman exec vllm-server rocm-smi

# Check if port is already in use
ss -tlnp | grep 8000

# Verify the Quadlet file
cat ~/.config/containers/systemd/vllm-server.container

# Restart after fixes
systemctl --user daemon-reload
systemctl --user restart vllm-server
```

## Model Download Failures

**Symptoms:** `model_cache` role fails during download

**Causes:**
- Network connectivity issues
- Missing HuggingFace token for gated models
- Insufficient disk space
- `huggingface-cli` renamed to `hf` in newer versions

**Solutions:**
```bash
# Check disk space
df -h ~/.cache/huggingface

# Test HuggingFace connectivity
huggingface-cli whoami
# If "command not found", try:
hf whoami

# Set token for gated models
# In inventory/group_vars/all.yml:
# hf_token: "hf_your_token_here"

# Retry with strict mode off (default)
# model_prefetch_strict: false  # warns but continues
```

## Open WebUI Can't Connect to Backend

**Symptoms:** Open WebUI shows "connection refused", 500 errors, or no models available

**Causes:**
- Backend not running or not yet ready
- Wrong API URL or key
- Container networking issue
- Container needs restart after switching models/backends

**Solutions:**
```bash
# Verify backend is responding (use correct port)
curl http://127.0.0.1:8080/v1/models    # llama.cpp
curl http://127.0.0.1:8000/v1/models    # vLLM

# IMPORTANT: Use 127.0.0.1, not localhost (IPv6 issue on Fedora)

# Check Open WebUI container env
podman inspect open-webui | grep -A2 OPENAI

# The container uses host.containers.internal to reach the host
podman exec open-webui curl -s http://host.containers.internal:8080/v1/models

# Restart Open WebUI (required after switching backends)
podman restart open-webui
```

**The saved connection beats the environment variable.** Open WebUI copies `OPENAI_API_BASE_URL` into its database on first start and reads the database from then on. Reusing the data volume after a backend switch leaves the old URL in effect, even in a new container whose environment is right. The role checks only the environment, so it reports success. On one host the environment said 13305 (Lemonade) while the database still said 8080 (llama.cpp). Check and fix it under **Admin Settings > Connections**, or read it directly:

```bash
podman exec -i open-webui python - <<'EOF'
import sqlite3
c = sqlite3.connect("file:/app/backend/data/webui.db?mode=ro", uri=True)
print(c.execute("select value from config where key='openai.api_base_urls'").fetchone())
EOF
```

## Letting a Model Read Web Pages

Lemonade's built-in search returns snippets only. Open WebUI can also load the full page. Under **Admin Settings > Web Search**, turn web search on and choose `duckduckgo`, which needs no key. A model using native function calling then gets the `search_web` and `fetch_url` tools whenever web search is switched on in the chat. Set a fetch length limit (50,000 characters works well) so one page cannot fill the context.

Measured on Open WebUI 0.14.3 with `qwen4` through Lemonade: search, a full page load and a tool-call round trip all work. Private and loopback addresses are refused by default. Leave `ENABLE_RAG_LOCAL_WEB_FETCH` off, or a web page could steer the model into reading services on the LAN.

## `toolbox` Stops Every Running Container

The first `toolbox` command after a podman upgrade, even `toolbox list`, runs `podman system migrate`, which stops all of the user's containers. Lemonade exits cleanly, so systemd does not restart it. Use `podman ps -a` to look around, and recover with:

```bash
systemctl --user start lemonade-server
podman start open-webui
```

## Open WebUI Health Check Fails (IPv6)

**Symptoms:** Ansible health check times out even though the container is running. Curl to `localhost` gives "Connection reset by peer".

**Cause:** On Fedora 43+, `localhost` resolves to `::1` (IPv6), but Podman's pasta network driver binds only on `0.0.0.0` (IPv4).

**Solutions:**
```bash
# Test IPv4 explicitly
curl http://127.0.0.1:3000

# If that works but localhost doesn't, the issue is IPv6
# The Ansible role already uses 127.0.0.1 for health checks
# For manual testing, always use 127.0.0.1 instead of localhost
```

## Slow Inference (Low tok/s)

**Symptoms:** Getting much lower tok/s than expected (e.g. 6 tok/s instead of 12+ on Qwen3-14B-AWQ)

**Causes:**
- TunableOp not enabled (most common)
- Using a dense model instead of MoE
- Missing kernel parameters
- HIP graph capture overhead

**Solutions:**

1. **Enable TunableOp** (biggest impact -- ~2x speedup):
```bash
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 \
vllm serve <model> --enforce-eager --api-key local-dev-key
```

2. **Use MoE models** instead of dense models -- see [Performance Guide](PERFORMANCE.md)

3. **Verify kernel parameters** are applied:
```bash
cat /proc/cmdline | tr ' ' '\n' | grep -E 'iommu|gttsize|pages_limit'
# Should show: amdgpu.gttsize=126976, ttm.pages_limit=32505856, and no iommu setting
```

4. **Use --enforce-eager** to disable HIP graph capture overhead

## XCCL Warning on Startup

**Symptoms:** vLLM logs show "XCCL is not enabled" or XCCL-related warnings

**Impact:** None. XCCL is for multi-GPU communication. Strix Halo has a single iGPU, so XCCL is irrelevant. The warning is harmless and can be ignored.

## SSH Connection Issues

**Symptoms:** Ansible can't reach the target host

**Solutions:**
```bash
# Test SSH manually
ssh user@target-host

# Check SSH key
ssh-add -l

# Pull key from 1Password (if configured)
mise run ssh-key

# Test Ansible connectivity
ansible -i inventory -m ping all

# Check inventory file
cat inventory/hosts.yml
```

## Kernel Parameter Issues

**Symptoms:** Unified memory not working optimally

**Solutions:**
```bash
# Check current kernel parameters
cat /proc/cmdline

# Verify grubby applied changes
grubby --info=ALL | grep args

# After adding kernel args, REBOOT is required
# The role won't auto-reboot unless strix_halo_kernel_reboot_allowed: true
sudo reboot
```

## SELinux Denials

**Symptoms:** Container operations fail with AVC denials

**Solutions:**
```bash
# Check for SELinux denials
sudo ausearch -m AVC -ts recent

# The :Z volume mount flag should handle most SELinux contexts
# If issues persist, check audit log
sudo sealert -a /var/log/audit/audit.log

# As a last resort (not recommended for production):
# sudo setenforce 0
```

## Collecting Logs

```bash
# llama.cpp service logs
mise run logs:llamacpp

# vLLM service logs
mise run logs:vllm

# Open WebUI logs
mise run logs:ui

# System journal for GPU issues
journalctl -k | grep -i amdgpu

# Full diagnostic bundle
podman ps -a
podman images
systemctl --user list-units | grep vllm
cat /proc/cmdline
rocm-smi 2>/dev/null || echo "rocm-smi not available on host"
```

## OOM Triage — llama.cpp Service Killed (exit 137)

**Symptoms:** `systemctl --user status llamacpp-server` shows `status=137/n/a` and "A process of this unit has been killed by the OOM killer" in the journal. Service auto-restarts (`NRestarts` increments) but there's a 30-60s outage while the model reloads.

**Find the actual cause in dmesg:**

```bash
# Look for the process that triggered OOM (not necessarily llama-server)
sudo dmesg -T --level=err,warn | grep -iE "invoked oom-killer|Killed process" | tail -5
```

The triggering process is often not `llama-server` itself — common culprits on Fedora include `sssd_kcm` (Kerberos cache manager), `podman cleanup`, or heavy log rotation. The kernel picks llama-server as the victim because it's the largest user process (`oom_score_adj=200`).

**Immediate recovery:**

```bash
# If systemd got stuck on restart backoff:
systemctl --user reset-failed llamacpp-server
systemctl --user restart llamacpp-server

# Watch model reload (can take 30-60s with --no-mmap + 100 GB weights):
journalctl --user -u llamacpp-server -f
```

**Root-cause fixes (in rough order of impact):**

| Cause | Fix |
|---|---|
| **Tight model + unbounded prompt cache** (e.g. MiniMax 108 GB + `--cache-reuse` at default 8 GB) | Add `--cache-ram 2048` to the profile's `extra_args` to cap the in-memory prompt cache pool. q8_0 KV doubles snapshot size vs q4_0 — prefer q4_0 on oversized models. |
| **Oversized `ctx_size`** | Drop to the smallest value that matches your working context. Summary-resetting around 40-50K with `ctx_size: 49152` gives ~5 GB headroom on 128 GB systems |
| **Other processes grabbing RAM mid-inference** | Disable unused services (e.g. `systemctl disable sssd_kcm` if you don't use Kerberos). Inspect `ps auxf --sort=-rss | head` to find transient allocators |
| **Cache-reuse snapshot write fails mid-allocation** | Journal will show `srv prompt_save: saving prompt with length N, total state size = X MiB` right before the OOM. Lower `--cache-ram` or drop `--cache-reuse` to eliminate the snapshot path |

**Verify free memory is comfortable:**

```bash
ansible -i inventory all -m shell -a 'free -h | head -2'
# Target: >5 GB available on 128 GB systems for MiniMax-class models
```

## llama-server Refuses to Start ("invalid argument")

**Symptoms:** Service fails within 1s of start, journal shows `error: invalid argument: --<flag>`.

**Cause:** A model card or recipe specified flags that are specific to another inference engine (vLLM / TGI). llama.cpp has its own CLI surface.

**Common offenders:**

| Model-card flag | llama.cpp equivalent |
|---|---|
| `--tool-call-parser minimax_m2` | `--jinja` + the GGUF's embedded chat template |
| `--reasoning-parser minimax_m2_append_think` | `--reasoning-format auto` |
| `--enforce-eager` | (vLLM-only; no equivalent needed on llama.cpp) |
| `--max-model-len N` | `--ctx-size N` |
| `--gpu-memory-utilization` | (vLLM-only) |

**Flags also differ between BUILDS, not just between engines.** This collection pins several images, and their CLI surfaces are not the same:

| Image | Build | Note |
|---|---|---|
| `vulkan-radv` (default) | 13441 | has `--reasoning-preserve`, `--load-mode`, `--lazy-mode`; **rejects `--no-mmap` and `-dio`** |
| `rocm-7.2.4-rocmfpx` (`qwen38-fp4`) | 211 | **rejects `--reasoning-preserve` and `--load-mode`** — cut from a much older base |

A flag that works on one profile can hard-fail another into a systemd restart loop. Note also that build numbers do **not** order across images — 211 is a fork, so it is not "older" than a mainline number.

**`--no-mmap` / `-dio` vs `--load-mode`.** Upstream b10875 (ggml-org/llama.cpp#28334) removed `--no-mmap` and `-dio` outright and replaced them with `-lm/--load-mode none|mmap|mlock|dio|auto`. A build past it exits `invalid argument: --no-mmap`; a build before it exits `invalid argument: --load-mode`. The template therefore renders whichever one the profile's image takes: `legacy_mmap_flags: true` on a profile (or `llamacpp_legacy_mmap_flags` globally) means "this image predates b10875". If you repoint a profile at a different image, set or clear that key with it, and move any `-dio` in its `extra_args` to `load_mode: dio`.

When in doubt, verify against the image you are actually deploying:

```bash
podman run --rm <image> llama-server --help 2>&1 | grep -i <flag_stem>
```

After a failed start, clear the restart-loop state before retrying, or systemd refuses:

```bash
systemctl --user reset-failed llamacpp-server
```

## GPU Perf Level Reverted After Reboot

**Symptoms:** `cat /sys/class/drm/card1/device/power_dpm_force_performance_level` returns `auto` after a reboot, decode tok/s is lower than expected.

**Cause:** The `amdgpu-performance.service` systemd unit (installed by the `gpu_tuning` role) isn't enabled or failed at boot.

**Fix:**

```bash
sudo systemctl status amdgpu-performance.service
# if disabled:
sudo systemctl enable --now amdgpu-performance.service
```

Re-run `mise run deploy:llamacpp` to reinstall/re-enable the unit idempotently.

## ROCm profile dies at load: "Memory critical error ... Reason: Memory in use"

Applies to the ROCm/HIP profile (`qwen38-fp4`; `deepseek-v4` too, before it moved to Vulkan). Symptom:

```
Memory critical error by agent node-0 (Agent handle: 0x...) on address 0x... Reason: Memory in use.
Module /opt/rocm-7.2.4/lib/librocroller.so.1.0.0
Module /usr/local/lib64/libggml-hip.so.0.11.1
```

**Cause: the container has a private IPC namespace.** ROCm's HSA runtime allocates through shared-memory segments, and rootless Podman isolates IPC by default. Fix is one flag, carried by the profile as `podman_args: ["--ipc=host"]`.

Isolated on hardware, one variable at a time:

| Container flags | Result |
|---|---|
| none | HSA critical error |
| `--security-opt seccomp=unconfined` | HSA critical error |
| **`--ipc=host`** | **loads cleanly** |

**The message sends you the wrong way.** "Memory in use" reads like OOM or a locked-memory cap, and these boxes *do* have `RLIMIT_MEMLOCK` at 8 MB soft and hard (`DefaultLimitMEMLOCK`), which neither rootless Podman nor a systemd user unit can raise. That limit is **not** the cause and no root change is needed. Do not go chasing it.

---

## Model loaded but throughput is 3-4x too low (it is silently on CPU)

The single most expensive class of failure on this hardware, because **nothing errors**. The server starts, answers correctly, and is merely slow.

**Diagnose with GTT, not `free`:**

```bash
cat /sys/class/drm/card*/device/mem_info_gtt_used
cat /sys/class/drm/card*/device/mem_info_gtt_total
```

If `used` is near zero while a multi-GB model is loaded, the weights are not on the GPU. Three known causes:

1. **`GGML_HIP_ENABLE_UNIFIED_MEMORY=1` on a large model.** Managed allocations never enter GTT and migrate on demand. Correct for `qwen38-fp4` (~14 GB); measured catastrophic for `deepseek-v4` (~97 GB) when it ran on ROCm — GTT sat at **0 of 124 GiB** and decode fell to ~3.4 tok/s. It is a per-profile setting; do not promote it to a global.
2. **llama.cpp autofit.** `-fit` reads `MemAvailable`, which is at its lowest immediately after unloading the previous model — i.e. exactly during a profile switch. It then silently places tensors on CPU. Pass `-fit off` on the large profiles.
3. **`n_parallel` left on auto.** It picked 4 slots on a 128 GB box, reserving KV for four full-context slots, pinning 120 of 125 GB and collapsing `buff/cache` to ~1 GB. Pin `parallel_slots: 1` for anything large.

**Always wait for GTT release between profile switches.** The driver frees buffers *after* the process exits, so poll rather than sleep:

```bash
systemctl --user stop llamacpp-server
until [ "$(cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1)" -lt 2000000000 ]; do sleep 4; done
```

Starting a large load against stale GTT is what triggers cause 2 above.

---

## Server aborts when sent an image

```
srv process_chun: image processed in 26 ms
server-context.cpp:3192: fatal error ... ggml_abort
```

**Multimodal and MTP speculative decoding cannot be combined** on the current builds. The image decodes fine; the pairing aborts. Verified by running the same quant and projector with the speculative flags removed, which answers image questions correctly.

`qwen38-fp4` therefore ships with no `mmproj_file`. **Use the `qwen38` profile for vision** — Vulkan, no speculation, full 262K context.

---

## Empty `content` in the response, with a populated `reasoning_content`

Qwen3.8 defaults to thinking at `reasoning_effort: "xhigh"`. With a modest `max_tokens` the entire budget is spent reasoning and `content` comes back empty. **The model is not broken.**

The chat template accepts **only** `xhigh`, `medium`, `low` — `"none"` raises. Options:

```json
{"chat_template_kwargs": {"reasoning_effort": "low"}}
{"chat_template_kwargs": {"enable_thinking": false}}
```

`qwen38-fp4` ships with **thinking off by default** — it is the speed tier, and reasoning tokens count against `max_tokens`, so leaving it on truncates answers (`finish_reason: length`) instead of completing them (`stop`).

**Re-enabling it per request has a trap.** Per-request `chat_template_kwargs` *merge over* the server-side ones rather than replacing them, so a pinned `enable_thinking: false` keeps winning unless overridden by name:

| Per-request kwargs | reasoning_content |
|---|---:|
| none | 0 |
| `{"reasoning_effort": "low"}` | **0 — silently inert** |
| `{"enable_thinking": true}` | 210 chars |
| `{"enable_thinking": true, "reasoning_effort": "low"}` | 441 chars |

Always pass `enable_thinking: true` to turn it back on. The sibling `qwen38` profile leaves thinking enabled, so the capability tier and speed tier differ deliberately.

---

## Speculative decoding made it *slower*

Expected, for some pairings, and it is arithmetic rather than a bug. Speculation wins only when a drafted token costs less than a target token. Compare **drafter size** against **target bytes read per token**:

| Profile | Target reads/token | Drafter | Result |
|---|---:|---:|---|
| `qwen38-fp4` | ~13.7 GB | small MTP head | **2.4x faster** |
| `deepseek-v4` | ~4.7 GB (13B active) | 10.15 GB DSpark | **2.5x slower** |

Draft acceptance is not the tell — DeepSeek's was healthy at 0.82-0.84. The drafter simply could not pay for its own weight. `deepseek-v4` therefore ships with speculation off.

Also: **never pair `draft-dspark` with `ngram-*` spec types** (destroys DSpark), and **never use a 2-bit drafter** (acceptance collapses and speculation loses ~40% against no drafter at all).

---

## Host OS Updates (`host:update`, `host:release-upgrade`)

Every reboot of this box stops at the LUKS passphrase prompt, so run either playbook when someone can reach the console.

### The host stops answering partway through `host:update`

Seen once, 2026-12-17, on the final F43 update: the play went UNREACHABLE during its post-checks. The journal showed systemd-logind failing with `Resource deadlock avoided`, then a forced reboot (`Ctrl-Alt-Del was pressed more than 7 times`), and the box then waited at the LUKS prompt. The GPU stack was not involved. Unlock it at the console and re-run `mise run host:update`: it finds nothing left to install and re-runs the post-checks.

### Ansible fails on its first task after a release upgrade

Two different errors, both caused by the new release's Python:

- **`interpreter /usr/bin/python3.14 not found`**: facts gathered before the reboot still name the old release's interpreter. The playbook clears facts after the reboot. If a run failed here anyway, re-run it: once the host is on the target release it skips the download and reboot and goes straight to the re-converge.
- **`module 'dataclasses' has no attribute '_is_type'`**: an ansible-core older than 2.22 against a Python 3.15 target (Fedora 45). No 2.21.x release fixes it. `mise run bootstrap` installs `ansible-core>=2.22`.

### `dnf system-upgrade download` fails on a package with no successor

F43 to F45: `gpgme2pp` requires `gpgme2`, which F45 drops. `--allowerasing` resolves it by removing `gpgme2pp`, `low-memory-monitor` and an old kernel, none of which this stack uses. Check what it would remove on your host first, then re-run with `-e host_release_upgrade_allowerasing=true`.

### Rolling back a release upgrade

`host:release-upgrade` takes a read-only snapshot of the root subvolume before it downloads anything (`/.snapshots/pre-f<release>-<date>`). The steps are in the playbook header. They have not been exercised, because the F45 upgrade validated and its snapshot was deleted. Delete the snapshot once the new release validates: it keeps every old package on disk.

## Complete Reset

```bash
# Remove everything
mise run uninstall

# With cache purge
ansible-playbook ansible_collections/nerdsrun/strix_halo_vllm/playbooks/uninstall.yml \
  -i inventory -e strix_halo_uninstall_purge_cache=true
```

---

## Lemonade Server

### A model is missing from `lemonade list` and there is no error anywhere

**Symptom.** `lemonade list` shows the llama.cpp models but not `DeepSeek-V4-Flash-IQ2XXS-DS4`. `GET /api/v1/models` does not list it either. `lemonade pull DeepSeek-V4-Flash-IQ2XXS-DS4` fails as if the name were wrong. Nothing appears in `journalctl --user -u lemonade-server`. The `ds4:rocm` backend reports `installed`, and the entry is present in `/opt/lemonade/resources/server_models.json`.

**Cause.** Lemonade sizes a device's memory pool from the JSON key it enumerated the GPU under. Only `amd_igpu` gets `MemoryAllocBehavior::Largest` (`max(vram_gb, virtual_mem_gb)`); this APU enumerates as `amd_gpu`, so it falls to `::Hardware`, which returns `vram_gb` — **0.5 GB**, the BIOS carveout. The 124 GB of GTT the fleet actually uses is reported as `virtual_mem_gb` and never consulted. Streaming backends (`ds4`) are then checked with `min_resident_gb` (16 GB for this model) against a 0.5 GB pool and filtered out.

Confirm what the server detected:

```bash
curl -s http://127.0.0.1:13305/api/v1/system-info | grep -E "vram_gb|virtual_mem_gb"
#   "virtual_mem_gb": 124.0,
#   "vram_gb": 0.5          <-- this is what the filter uses
```

**Fix.**

```bash
podman exec lemonade-server lemonade config set enable_dgpu_gtt=true
systemctl --user restart lemonade-server     # filtering is evaluated at startup only
```

The restart is not optional — the model list is built once when the server comes up, so the config change is invisible until it restarts. `lemonade_service` does this automatically and only when `config.json` actually changed.

Do **not** reach for `disable_model_filtering: true`. It also makes the model appear, but by disabling every size check rather than fixing the arithmetic.

### `lemonade-server-11.8.0-fc43.x86_64.rpm` returns 404

The v11.8.0 release notes link to Fedora, Debian and macOS packages that **are not attached to the release**. v11.7.0 published 13 assets; v11.8.0 published 6 — only the Windows MSIs and the embeddable tarballs. The Linux packages were evidently withdrawn after the configuration-data-loss report that opens those release notes.

Use the container image instead, which is published and is what `lemonade_service` deploys:

```bash
podman pull ghcr.io/lemonade-sdk/lemonade-server@sha256:12a81cc210afc282aea5c23bc3af5674d991239d9620d46cdd4ccafd16f7375f
```

The data-loss warning concerns migrating pre-existing state from `.cache` to `.config` on Ubuntu and Arch; a fresh container install has nothing to migrate. Note also that 11.8.0 is the first release with `ds4`, so downgrading to 11.7.0 to get an RPM would cost you DeepSeek-V4-Flash entirely.

### A model under `~/models` does not show up in `lemonade list`

Models on disk reach Lemonade through `extra_models_dir`, which requires the bind mount to be present and populated *inside* the container:

```bash
podman exec lemonade-server ls /models | head
podman exec lemonade-server sh -c 'cat /opt/lemonade/.config/lemonade/config.json'   # extra_models_dir must be "/models"
```

If `/models` is empty the Quadlet lost its `Volume=` line; re-run `mise run deploy:lemonade`. If it is populated but the model is still absent, the memory-pool filter is the other cause — see the `enable_dgpu_gtt` entry above.

Discovered names are derived from the **directory**, not the file, so `~/models/Kevletesteur_DeepSeek-V4-Flash-0731-StrixHalo-Verified-GGUF/` registers under that whole string. Use `lemonade_aliases` to bind something usable. Precedence is registered > imported > built-in, so a downloaded model with the same bare name shadows a mounted one; `extra.NAME` addresses the mounted copy explicitly.

### `lemonade pull DeepSeek-V4-Flash-DS4` fails with an unknown model

Two separate problems. The name in [PR #3047](https://github.com/lemonade-sdk/lemonade/pull/3047) is not the name that shipped — the 11.8.0 catalog registers `DeepSeek-V4-Flash-IQ2XXS-DS4`. But **this deployment no longer installs `ds4` at all**: measured head-to-head it lost to `llamacpp:rocm` on the same model (12.8 vs 17.08 tok/s, on a coarser quant, with broken telemetry), so the backend was uninstalled and the 81 GB download deleted. Use `deepseek-v4`, which serves the better quant already on disk. See [PERFORMANCE](PERFORMANCE.md#lemonade-server-1180).

### Throughput collapses after deploying Lemonade, or a model OOMs on load

Two inference stacks are holding the iGPU. `llamacpp-server` and `lemonade-server` are separate user units with no `Conflicts=` between them — systemd will happily run both, and the second one to allocate either OOMs or silently falls back to host memory at roughly a third of the expected rate.

```bash
systemctl --user status llamacpp-server lemonade-server
cat /sys/class/drm/card*/device/mem_info_gtt_used     # the real diagnostic, not `free`
```

This should no longer be reachable: the Lemonade Quadlet declares `Conflicts=` against `llamacpp-server.service` and `vllm-server.service`, so systemd stops one when the other starts, in both directions and across reboots. If you do see both active, the Quadlet is stale — re-run `mise run deploy:lemonade` and check the unit:

```bash
systemctl --user show lemonade-server -p Conflicts
```

To switch stacks by hand:

```bash
systemctl --user stop lemonade-server
```

### Every request pays a full prefill, even repeats of the same prompt

The prompt cache is almost certainly working; the pool is almost certainly too small. On this hardware a cache entry costs about **167 KiB per prompt token** — roughly 2.6x the raw f16 KV, because a hybrid model must snapshot the recurrent state of its 49 linear-attention layers alongside the KV. A ~9.5K-token prompt is therefore a ~1.4 GiB entry, and llama.cpp's default `--cache-ram 8192` holds fewer than six of them.

The failure is a **cliff, not a slope**. Below the working set nothing survives to be revisited, so the hit rate is zero rather than merely poor.

Diagnose in this order:

1. **TTFT spread.** Send the same long prompt twice. If the first and second are equal, the cache is doing nothing. A working cache shows a large first value and a small second (measured here: 24.8s → 2.12s).
2. **Per-request gauge**, not the totals:
   ```bash
   curl -s http://<host>:13305/api/v1/stats | jq '{cache_tokens, prompt_tokens}'
   ```
   `cache_tokens` near zero against a large `prompt_tokens` is the cliff.
3. **Eviction count** over a window that contains real traffic:
   ```bash
   journalctl --user -u "lemonade*" --no-pager -o cat --since "-7d" \
     | grep -ac "making room for prompt cache entry"
   ```
   A count approaching the request count means the pool cannot hold the working set.

Fix by raising `lemonade_cache_ram_mib`. 24576 was the measured winner here; 49152 bought nothing further.

**Two traps.** The lifetime counters (`cache_tokens_total / prompt_tokens_total`) read 94.3% on this box while the live workload was at 0.5%, because long multi-turn sessions reuse within themselves and dominate the cumulative figure. And a prompt that varies at its **start** — a timestamp or session id in a system prompt — defeats the cache no matter how large the pool: appending to a prompt keeps the cache (2.25s), prepending six characters destroys it (25.23s).

### Responses come back truncated, or stop after one or two tokens

Read the server's own decode timing before concluding anything about output quality:

```bash
podman logs --since 10m lemonade-server 2>&1 | grep -a "eval time" | grep -av "prompt eval"
```

A collapsed decode and a correctness bug are **indistinguishable from the client**, because a server producing almost nothing looks like a server producing garbage. On this box the truncation seen at `--parallel 2` was decode running at **0.17–0.56 tok/s against ~20 normal**, with prefill perfectly healthy at 200–500 tok/s. It was a throughput collapse, not corrupted output, and it was chased through five wrong hypotheses before the timings were read.

If decode is slow rather than the output being wrong:

- **Check the slot count.** A second slot is a 2.5x aggregate throughput loss on this hardware (21.9 → 8.8 tok/s) at twice the memory, because 49 of 65 layers are recurrent and each sequence carries its own state. Return to `mise run lemonade:slots:1`.
- **Check free memory.** `free -m` during load. The two-slot config reached 83.8 GB used with 2.9 GB free; one slot sits at 42.3 GB.
- **It is not MTP.** `--spec-type none` measured the same 4.5 tok/s at two slots. MTP does cost ~20 GB of draft context at two slots, but it is not the throughput problem.

### The server looks hung — connections time out and nothing responds

Check whether it is *busy* rather than hung. Lemonade runs `max_loaded_models: 1`, so a single long generation serializes everything behind it, and on `ds4` at ~12 tok/s a genuinely long answer (a page of code, say) takes **tens of minutes**. Meanwhile every other client — including `lemonade load` — sits in the queue and eventually times out.

```bash
podman logs --tail 5 lemonade-server     # a rising `gen=N ... t/s` means it is generating
curl -s http://127.0.0.1:13305/api/v1/health | grep -o '"is_busy":[a-z]*'
```

A rising `gen=` counter means the server is working normally; restarting discards real work. Only restart if `gen=` is static and `is_busy` stays `true`.

This also invalidates client-side timing: never benchmark against a server that is serving someone else, because a queued request inherits the wait of whatever is ahead of it.

### Streaming responses arrive all at once, and the token counters read zero

Both are symptoms of the experimental `ds4` backend, which this deployment no longer installs. Its deltas arrive in one burst when generation completes rather than incrementally, so Lemonade never observes a first token and logs `ttft=0.00s, tps=0.00` — the UI's rate counters follow. The API `usage` block stays correct throughout.

On `llamacpp:rocm` both work normally (`ttft=0.32-0.50s` measured). If you see this, check whether something reinstalled `ds4:rocm`:

```bash
podman exec lemonade-server lemonade backends --all | grep ds4
```

### Saving per-model options returns 403 `admin_required`

From 2026.49, `llamacpp_args` and `merge_args` in `POST /api/v1/models/{id}/options` need admin authorization, but only when `LEMONADE_ADMIN_API_KEY` is set. Measured on v2026.50.10: with no key, or with `lemonade_api_key` alone, the POST returns 200. Once an admin key exists, the API-key bearer gets 403 `admin_required` and only the admin bearer works. This role sets no admin key. If you add one, the options POST in the deploy and `lemonade_slots.yml` must send it.

## libosmos (`deploy:osmos`)

```bash
systemctl --user status osmos-nemochonk        # or osmos-deepseek, osmos-muse
journalctl --user -u osmos-nemochonk -n 50
systemctl --user reset-failed osmos-nemochonk  # after repeated failures
```

### 401 `missing or invalid API key`

Every path except `/health` needs the key: `Authorization: Bearer <key>`, from `~/osmos/api.env` on the host. To change it, delete that file, deploy again, then restart the unit so the engine reads the new one.

### The model is missing from Open WebUI

Open WebUI keeps its connections in its database, which wins over its environment variables. `deploy:osmos` edits that database, but only if the container is running and has an admin account. Create the account and deploy again. Only the model that is on the GPU is listed.

### An answer stops in the middle, or is empty

The client limited it. The engine has no answer limit of its own, but a request's `max_tokens` covers thinking and answer together. In Open WebUI, clear Max Tokens in the chat controls, or set Reasoning Effort to `low`.

### A model calls the same tool over and over

The engine logs `loop stuck` and counts it in `osmos_loop_stuck_total`, but does not stop it. Stop the reply in Open WebUI. DeepSeek with thinking off called Open WebUI's `write_todos` 305 times in one chat, so `osmos_webui_tools` leaves only web search, code, files and time on. If you chose the tools by hand under Workspace > Models, that choice is kept: turn Todos off there.

### The token line is missing from a reply

Every reply shows `1,240 tokens (360 thinking) · 57 tok/s · 12,419 in context`. A stopped reply reports no counts, so it has no line. If none has one, check that Token line is on under Admin Panel > Functions; the role does not switch it back on. For totals since the engine started, run `mise run model:stats`.

### DeepSeek exits with `no weights, or layers, a context or a step it cannot run`

`max_tokens` in its `config` is above 8192. That is the engine's step size, not the answer length.

### Two units fight over the GPU at login

Every GPU stack asks to start at login. With `osmos_start_on_boot: true` the role writes `10-osmos-boot.conf` drop-ins that stop the others. Quadlet units cannot be disabled with `systemctl disable`.
