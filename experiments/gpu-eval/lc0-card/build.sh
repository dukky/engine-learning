#!/bin/bash
# build.sh: both engines, profile-guided, for this CPU -> $L/bin and pins.sha. Waits until the machine has memory to spare: a trainer must not lose its own. Builds are killed before anything else if memory ends.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$L"
[ -s pins.sha ] && { echo "built already"; exit 0; }
n=0; while [ $n -lt 4 ]; do if [ "$(memory)" -ge ${NEED:-5000} ]; then n=$((n + 1)); else n=0; fi; sleep 15; done
say "build starts, $(memory) MB of memory available"; export PATH=$HOME/.cargo/bin:$PATH CARGO_BUILD_JOBS=2
run() { systemd-run --user --scope -q -p MemoryMax=3500M -p MemorySwapMax=500M nice -n 19 choom -n 1000 -- "$@"; }
mkdir -p bin games
[ -s bin/rustduck ] || { (cd rd && git checkout -q $RDSHA && RUSTFLAGS="-C target-cpu=native" run scripts/build-pgo.sh "$L/bin/rustduck") > build-rd.log 2>&1; say "Rustduck built: $(grep 'PGO bench' build-rd.log | head -1)"; }
[ -d ours ] || git clone -q --no-checkout el ours
[ -s bin/mcts ] || { (cd ours && git checkout -q $ELSHA && run bash experiments/t80-bootstrap/ci-build.sh) > build-ours.log 2>&1; cp ours/mcts ours/policy.mcn ours/own-K186.bin bin/; say "ours built: $(tail -1 build-ours.log | cut -c1-150)"; }
echo "ac3cc4b982a00d286c135a70d4ffc96976a2df48023c2d5546af418ab9b1fce6  bin/policy.mcn" | sha256sum -c
cp ours/experiments/t80-bootstrap/played-settings.txt bin/
sha256sum bin/rustduck bin/mcts bin/policy.mcn bin/own-K186.bin bin/played-settings.txt "$C/b-cuda/lc0" "$C/nets/791556.pb.gz" "$C/nets/744204.pb.gz" > pins.tmp; mv pins.tmp pins.sha
say "pinned: $(wc -l < pins.sha) files"
