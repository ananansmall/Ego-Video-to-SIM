#!/usr/bin/env bash
# Materialize one pinned source tree. Optional local Git mirror avoids a network refetch.
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Usage: fetch_source.sh NAME [LOCAL_GIT_MIRROR]}
read -r key url revision entry < <(awk -v name="$name" '$1 == name { print; exit }' sources.tsv) || {
    echo "Unknown component: $name" >&2
    exit 2
}
source_dir="${R1_EXTERNAL_DIR:-$PWD/../../third_party}"
mkdir -p "$source_dir"
destination="$source_dir/$key"
patch="$PWD/${key,,}-local.patch"
if [[ -e "$destination" ]]; then
    if [[ -f "$destination/.r1-upstream-revision" && -f "$destination/.r1-source-files.sha256" ]]; then
        [[ $(cat "$destination/.r1-upstream-revision") == "$revision" && -f "$destination/$entry" ]] || {
            echo "Bundled source revision or entry mismatch: $destination" >&2
            exit 1
        }
        (cd "$destination" && sha256sum --quiet -c .r1-source-files.sha256)
        printf '%s %s (verified source snapshot)\n' "$revision" "$(realpath "$destination")"
        exit 0
    fi
    if [[ $(git -C "$destination" rev-parse HEAD) != "$revision" || ! -f "$destination/$entry" ]]; then
        echo "Existing source differs from the pinned checkout: $destination" >&2
        exit 1
    fi
    if [[ -f "$patch" ]] && ! git -C "$destination" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$destination" apply "$patch"
    fi
else
    checkout=$(mktemp -d "$source_dir/.$key.XXXXXXXX")
    trap 'rm -rf -- "$checkout"' EXIT
    git -C "$checkout" init -q
    git -C "$checkout" remote add origin "$url"
    git -C "$checkout" fetch --depth=1 "${2:-origin}" "$revision"
    git -C "$checkout" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
    test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
    test -f "$checkout/$entry"
    if [[ -f "$patch" ]]; then
        git -C "$checkout" apply "$patch"
    fi
    mv -T --no-clobber "$checkout" "$destination"
    test "$(git -C "$destination" rev-parse HEAD)" = "$revision"
fi
printf '%s %s\n' "$revision" "$(realpath "$destination")"
