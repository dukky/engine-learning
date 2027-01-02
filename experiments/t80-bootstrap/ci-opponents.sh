#!/bin/bash
# ci-opponents.sh jackal|lc0...: other engines from their official GitHub releases, as black boxes -> opp/
# Jackal 2.0.0 (GPL-3.0), the published binary for this CPU. Lc0 v0.32.1 (GPL-3.0) publishes no Linux binary: built from the
# release tag; its nets are those inside official CPU releases, 791556 (v0.32.1) and the
# smaller 744204 (v0.28.2). Nothing of theirs is stored in this repository.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"; mkdir -p opp; cd opp; G=https://github.com
[ $# = 0 ] && exit 0
for w in "$@"; do case $w in
jackal)
  if grep -q avx512vl /proc/cpuinfo; then v=v4 h=9870e83ac911fa7673d9f0b87170ce2ce7fab4a002599aea64e7f4ed45916261; else v=v3 h=2b706718b0f5be7f815182b9bcb73cc6b0295d5e01aaeca7a84d84901cfec106; fi
  curl -sSfL -o jackal $G/TomaszJaworski777/Jackal/releases/download/2.0.0/jackal-2.0.0-x86-64-$v
  echo "$h  jackal" | sha256sum -c; chmod +x jackal; echo "Jackal build: $v" ;;
monty)
  # Monty (AGPL-3.0), the newest public release (a "prerelease-latest" tag that moves, so the sums pin it): dev-20260512-0950aff1,
  # the published binary for this CPU with its own nets inside. A benchmark opponent only: nothing of it is read or used.
  if grep -q avx512vl /proc/cpuinfo; then v=v4 h=ed731aa9fbe854f256e37b7e16a2c452319568748cbf5dbcbb96650fbcd4b655; else v=v3 h=8a02f22dd6132c2fc15406ea031dcb2642de500821b6590a4ca4cf90543ec2fb; fi
  curl -sSfL -o monty $G/official-monty/Monty/releases/download/prerelease-latest/Monty-ubuntu-x86-64-$v-dev-20260512-0950aff1
  echo "$h  monty" | sha256sum -c; chmod +x monty; echo "Monty build: $v"; printf 'uci\nquit\n' | ./monty ;;
lc0-openblas|lc0-dnnl)
  if [ ! -f 791556.pb.gz ]; then
    curl -sSfL -o rel.zip $G/LeelaChessZero/lc0/releases/download/v0.32.1/lc0-v0.32.1-windows-cpu-dnnl.zip
    echo "b9cfcfbd3dabffbfd452f6e8e087c22273721bef48eba19640b6d92006c142f5  rel.zip" | sha256sum -c
    python3 -I -c "import zipfile; zipfile.ZipFile('rel.zip').extract('791556.pb.gz')"; rm rel.zip
    curl -sSfL -o rel.zip $G/LeelaChessZero/lc0/releases/download/v0.28.2/lc0-v0.28.2-windows-cpu-dnnl.zip
    echo "baef229340db801f17106471c876aeacf7bae56035bb1c69eb5936e663898616  rel.zip" | sha256sum -c
    python3 -I -c "import zipfile; zipfile.ZipFile('rel.zip').extract('744204.pb.gz')"; rm rel.zip
    sudo apt-get -qq update; sudo apt-get -qq install -y meson ninja-build libopenblas-dev libdnnl-dev zlib1g-dev > /dev/null
    sudo apt-get -qq install -y ispc > /dev/null || echo "no ispc"
    git clone -q --depth 1 -b v0.32.1 --recurse-submodules --shallow-submodules $G/LeelaChessZero/lc0.git lc0-src
  fi
  o="-Dopenblas=true"; [ $w = lc0-dnnl ] && o="-Dopenblas=false -Ddnnl=true"
  command -v ispc > /dev/null || o="$o -Dispc=false"
  (cd lc0-src && meson setup ../b-$w --buildtype release -Dgtest=false $o > ../$w.log 2>&1 && ninja -C ../b-$w lc0 >> ../$w.log 2>&1) || { tail -40 $w.log; exit 1; }
  grep -iE "blas|dnnl|ispc|eigen" $w.log | head -12 || true
  cp b-$w/lc0 $w ;;
ours:*)  # our own engine at an older commit (its full name) -> opp/ours-old, built as ci-build.sh builds (profile of its own searches, the nets of today)
  git fetch -q --depth 1 origin "${w#ours:}"; git worktree add -q --detach ours-src "${w#ours:}"
  cp ../experiments/chesscore-nnue/net/*.bin ours-src/experiments/chesscore-nnue/net/
  RUSTFLAGS="-C target-cpu=native" MCTS_NET=$PWD/../policy.mcn MCTS_VNET=$PWD/../vnet.bin MCTS_BIGNET=$PWD/../bignet.mcn env $(cat ../experiments/t80-bootstrap/played-settings.txt) ours-src/experiments/gumbel-search/pgo.sh "$PWD/ours-old"
  git -C ours-src log -1 --oneline; printf 'uci\nisready\nposition startpos\ngo nodes 2000\nquit\n' | env MCTS_NET=$PWD/../policy.mcn MCTS_VNET=$PWD/../vnet.bin MCTS_BIGNET=$PWD/../bignet.mcn $(cat ../experiments/t80-bootstrap/played-settings.txt) ./ours-old | grep '^bestmove' ;;
rustduck:*)  # Rustduck at a commit, profile-guided -> opp/rustduck
  git clone -q --filter=blob:none $G/dukky/rustduck rd-src; git -C rd-src checkout -q "${w#rustduck:}"; rustup component add llvm-tools
  (cd rd-src && bash scripts/build-pgo.sh > ../rd.log 2>&1) || { tail -40 rd.log; exit 1; }
  cp rd-src/target/release-pgo/rustduck rustduck; git -C rd-src log -1 --oneline; printf 'bench\nquit\n' | ./rustduck | grep -i 'nodes searched' ;;
anchor:*)  # a rated engine of anchors-tc.json -> opp/anchor
  python3 - "${w#anchor:}" <<'PY' > anchor.env
import json, sys
a = next(x for x in json.load(open("../experiments/t80-bootstrap/anchors-tc.json"))["anchors"] if x["name"] == sys.argv[1])
print("\n".join(f"{k.upper()}={a.get(k, '')}" for k in ("repo", "ref", "kind", "pkg", "bin")))
PY
  . ./anchor.env; export RUSTFLAGS="-C target-cpu=native"
  git clone --quiet --depth 1 --branch "$REF" "$G/$REPO.git" anchor-src
  if [ "$KIND" = stash ]; then CFLAGS=-Wno-discarded-qualifiers make -s -C anchor-src/src -j4 EXE=anchor > /dev/null && cp anchor-src/src/anchor anchor
  else cargo build -q --release --manifest-path anchor-src/Cargo.toml -p "$PKG" && cp "anchor-src/target/release/$BIN" anchor; fi
  (printf 'uci\nisready\nposition startpos\ngo depth 4\n'; sleep 2; echo quit) | ./anchor | grep bestmove ;;
esac; done
