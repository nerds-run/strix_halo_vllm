#!/bin/bash
# fetch.sh URL DEST SIZE SHA256 : resumable, hash-checked download.
# A file of the right size is taken as good: only fetch.sh writes DEST, and
# only after the hash matched. Re-hashing 336 GB on every deploy would not be.
set -euo pipefail
url=$1 dest=$2 size=$3 sha=$4
[ "$(stat -Lc %s "$dest" 2>/dev/null || echo 0)" = "$size" ] && { echo present; exit 0; }
mkdir -p "$(dirname "$dest")"
have=$(stat -c %s "$dest.part" 2>/dev/null || echo 0)
free=$(df --output=avail -B1 "$(dirname "$dest")" | tail -1)
[ "$free" -gt $((size - have + 10737418240)) ] || { echo "not enough disk for $(basename "$dest"): needs $((size >> 30)) GiB plus 10 spare, $((free >> 30)) free" >&2; exit 1; }
for try in 1 2 3 4 5; do
  curl -sSfL -C - --retry 5 -o "$dest.part" "$url" && break
  [ "$try" = 5 ] && { echo "download failed: $url" >&2; exit 1; }
  sleep 5
done
echo "$sha  $dest.part" | sha256sum -c --status || { rm -f "$dest.part"; echo "hash mismatch: $url" >&2; exit 1; }
mv "$dest.part" "$dest"
echo downloaded
