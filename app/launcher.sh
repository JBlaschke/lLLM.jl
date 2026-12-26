#!/bin/sh
# lllm: starts the compiled executable beside it. May be reached through
# symbolic links. LLLM_THREADS sets the number of Julia threads; the extra
# interactive thread keeps `status` and `cancel` answered during a generation.
self=$0
while [ -h "$self" ]; do
    dir=$(cd "$(dirname "$self")" && pwd)
    link=$(readlink "$self")
    case $link in
        /*) self=$link ;;
        *)  self=$dir/$link ;;
    esac
done
here=$(cd "$(dirname "$self")" && pwd)
export JULIA_NUM_THREADS="${LLLM_THREADS:-2},1"
exec "$here/lllm-bin" "$@"
