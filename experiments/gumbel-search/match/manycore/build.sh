# builds the two static engines, one job at a time at the lowest priority
set -e; export PATH=$HOME/.cargo/bin:$PATH; cd ~/scale0102; mkdir -p pack; git -C new rev-parse --short HEAD; ls new/experiments/chesscore-nnue/net
N=https://raw.githubusercontent.com/dukky/engine-learning/nets-own
curl -sSfL -o pack/policy.mcn $N/rows-full-1024.mcn; curl -sSfL -o pack/vnet.bin $N/own-K186n.bin
echo "78a0406d8b59bc136eb6a3d3e03d32df09684e550b26c8acd25c0844a1965511  pack/vnet.bin
ac3cc4b982a00d286c135a70d4ffc96976a2df48023c2d5546af418ab9b1fce6  pack/policy.mcn" | sha256sum -c
git -C new fetch -q https://github.com/dukky/engine-learning mcts-memory-0102
for x in "605c841 ours" "e614388 ours-mem"; do set -- $x; git -C new checkout -q --detach $1
  echo "4a2e74e1b887d795867b33e03d899ce1  new/experiments/chesscore-nnue/net/nnue.bin
e886f2ddc33f34d12023a3bf7c4244d8  new/experiments/chesscore-nnue/net/rel.bin" | md5sum -c --quiet || { C=2bfc4f3d8e3228ca7b48bc26876e02886c5b2fd8; for f in nnue rel; do curl -sSfL -o new/experiments/chesscore-nnue/net/$f.bin https://raw.githubusercontent.com/dukky/rustduck/$C/net/$f.bin; done; }
  CARGO_BUILD_JOBS=1 RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+crt-static" MCTS_NET=$PWD/pack/policy.mcn MCTS_VNET=$PWD/pack/vnet.bin env $(cat new/experiments/t80-bootstrap/played-settings.txt) bash new/experiments/gumbel-search/pgo.sh $PWD/pack/$2
  file pack/$2 | cut -c1-160; ls -la pack/$2
done
cp new/experiments/t80-bootstrap/played-settings.txt pack/; echo BUILT
