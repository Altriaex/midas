#!/usr/bin/env bash
set -euo pipefail

# Assemble the PPU asset tree from the published archive and pinned source.
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
data_root=/data2/jev_learning
preparation=$data_root/preparation/midas
archives=$preparation/archives/dc14c02
external=$data_root/datasets/RoboCasa365-Assets
runtime=$preparation/runtime-assets/dc14c02
revision=dc14c02719b5133a75912b8586592da1464c7a1c

mkdir -p -- "${external%/*}" "${runtime%/*}"
exec 9>"$preparation/assets.lock"
flock -n 9
if [[ -e $runtime ]]; then
    printf 'Runtime assets already exist at %s\n' "$runtime" >&2
    exit 1
fi
if [[ $(git -C "$repo_root/robocasa" rev-parse HEAD) != "$revision" ]]; then
    printf 'Expected RoboCasa revision %s\n' "$revision" >&2
    exit 1
fi

# Keep incomplete trees separate and remove only staging created by this run.
external_stage=
runtime_stage=
trap 'if [[ -n $runtime_stage ]]; then rm -rf -- "$runtime_stage"; fi
      if [[ -n $external_stage ]]; then rm -rf -- "$external_stage"; fi' EXIT
if [[ ! -e $external ]]; then
    external_stage=$(mktemp -d --tmpdir="${external%/*}" .robocasa-assets.XXXXXX)
    for number in {001..023}; do
        archive="$archives/robocasa-assets-$number-of-023.tar.zst"
        printf 'Extracting %s\n' "$archive"
        zstd -dc -- "$archive" | tar --no-same-owner -xf - -C "$external_stage"
    done
fi
external_source=${external_stage:-$external}
external_stats=$(find "$external_source" -type f -printf '%s\n' |
    awk '{bytes += $1} END {printf "%d %.0f", NR, bytes}')
if [[ $external_stats != "123223 24063133764" ]]; then
    printf 'External assets have %s files/bytes, expected 123223 24063133764\n' "$external_stats" >&2
    exit 1
fi
if [[ -n $external_stage ]]; then
    chmod 0755 "$external_stage"
    mv -T -- "$external_stage" "$external"
    external_stage=
fi

# Merge the tracked files and the external files without sharing writable inodes.
runtime_stage=$(mktemp -d --tmpdir="${runtime%/*}" .robocasa-runtime.XXXXXX)
git -C "$repo_root/robocasa" archive HEAD:robocasa/models/assets | tar -xf - -C "$runtime_stage"
find "$runtime_stage" -type f -printf '%P\0' | while IFS= read -r -d '' path; do
    if [[ -e $external/$path || -L $external/$path ]]; then
        printf 'RoboCasa asset path appears in both sources: %s\n' "$path" >&2
        exit 1
    fi
done
cp -a --reflink=auto -- "$external/." "$runtime_stage/"
runtime_count=$(find "$runtime_stage" -type f -printf . | wc -c)
if [[ $runtime_count -ne 123434 ]]; then
    printf 'Runtime assets have %s files, expected 123434\n' "$runtime_count" >&2
    exit 1
fi
chmod 0755 "$runtime_stage"
mv -T -- "$runtime_stage" "$runtime"
runtime_stage=
printf 'Prepared %s external files/bytes and %s runtime files at %s\n' \
    "$external_stats" "$runtime_count" "$runtime"
