# the two engines of questions 80 on; W: the folder with el (this repository, built with ci-build.sh), rd (Rustduck) and venv
W=${W:-$HOME/scale0101}; EL=${EL:-$W/el}; T80=$EL/experiments/t80-bootstrap; OP=$W/openings-n.txt
export PATH=$W/venv/bin:$HOME/.cargo/bin:$PATH
OURS() { echo "env MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt) MCTS_THREADS=${1:-1} ${2:-$EL/mcts}"; }
RD="$W/rd/target/release-pgo/rustduck"
