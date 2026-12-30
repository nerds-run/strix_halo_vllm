#!/usr/bin/env python3
"""What the osmos model on the GPU is doing: tokens, speed, chats, memory, heat.

    mise run model:stats

Reads the engine's /metrics on the host over ssh. Totals count from the
engine's last start.
"""

import argparse
import pathlib
import re
import subprocess
import sys

REMOTE = r"""
. ~/osmos/api.env 2>/dev/null
curl -sf -m 5 -H @- 127.0.0.1:8080/metrics <<< "Authorization: Bearer $OSMOS_API_KEY" || echo NO_ENGINE
awk '/^MemAvailable/ {print "host_ram_free_gib " $2/1048576}' /proc/meminfo
for h in /sys/class/hwmon/hwmon*; do
  case $(cat $h/name) in
    amdgpu) echo "host_gpu_c $(($(cat $h/temp1_input)/1000))"; echo "host_gpu_w $(($(cat $h/power1_average)/1000000))";;
    k10temp) echo "host_cpu_c $(($(cat $h/temp1_input)/1000))";;
  esac
done
"""


def parse(text):
    """{metric: value} with labels dropped (finish reasons are added up), and the model's name."""
    values, model = {}, None
    for m in re.finditer(r"^([a-zA-Z_:]\w*(?::\w+)*)(\{[^}]*\})? (\S+)$", text, re.M):
        name, labels, value = m.groups()
        if name.endswith("_bucket"):
            continue
        try:
            values[name] = values.get(name, 0) + float(value)
        except ValueError:
            continue
        found = re.search(r'model_name="([^"]+)"', labels or "")
        model = found[1] if found else model
    return values, model


def report(values, model):
    v = lambda name: values.get(name, 0)
    rate = lambda tokens, seconds: f"{tokens / seconds:,.0f} tok/s" if seconds else "-"
    rows = []
    if model:
        wrote, read = v("vllm:request_generation_tokens_sum"), v("vllm:request_prefill_kv_computed_tokens_sum")
        cached = v("vllm:prompt_tokens_cached_total")
        rows += [
            ("model", model),
            ("busy with", f"{v('vllm:num_requests_running'):.0f} chats, {v('vllm:num_requests_waiting'):.0f} waiting"),
            ("requests", f"{v('vllm:request_success_total'):,.0f}"),
            ("written", f"{wrote:,.0f} tokens at {rate(wrote, v('vllm:request_decode_time_seconds_sum'))}"),
            ("read", f"{read:,.0f} tokens at {rate(read, v('vllm:request_prefill_time_seconds_sum'))}"),
            ("from cache", f"{cached:,.0f} tokens ({100 * cached / (cached + read):.0f}%)" if cached + read else "-"),
            ("stuck loops", f"{v('osmos_loop_stuck_total'):.0f}"),
        ]
    else:
        rows.append(("model", "no osmos model is running (Lemonade shows its own under Admin > Stats)"))
    rows += [
        ("free memory", f"{v('host_ram_free_gib'):.0f} GiB"),
        ("heat", f"GPU {v('host_gpu_c'):.0f} °C at {v('host_gpu_w'):.0f} W, CPU {v('host_cpu_c'):.0f} °C"),
    ]
    return "\n".join(f"{name:<12} {value}" for name, value in rows)


def inventory():
    """The first host's address and user, or None."""
    path = pathlib.Path(__file__).parent.parent / "inventory" / "hosts.yml"
    text = path.read_text() if path.exists() else ""
    return [m[1] if (m := re.search(rf"^\s*{key}:\s*[\"']?([^\s\"'#]+)", text, re.M)) else None
            for key in ("ansible_host", "ansible_user")]


def main():
    host, user = inventory()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=host or "127.0.0.1")
    p.add_argument("--ssh-user", default=user)
    p.add_argument("--ssh-key", default=".ssh/framework_fedora")
    a = p.parse_args()
    r = subprocess.run(["ssh", "-i", a.ssh_key, "-o", "BatchMode=yes", *(["-l", a.ssh_user] if a.ssh_user else []), a.host, "bash -s"],
                       input=REMOTE, capture_output=True, text=True, timeout=60)
    if r.returncode:
        sys.exit(r.stderr.strip() or "ssh failed")
    print(report(*parse(r.stdout)))


if __name__ == "__main__":
    main()
