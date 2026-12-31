# the two engines of questions 74 and 75; W: the folder with el (this repository, built with ci-build.sh) and rd (Rustduck)
W=${W:-$HOME/cores1231}; EL=$W/el; T80=$EL/experiments/t80-bootstrap
export PATH=$W/venv/bin:$PATH
OURS() { echo "env MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/own-K186.bin $(cat $T80/played-settings.txt) MCTS_THREADS=$1 $EL/mcts"; }
RD="$W/rd/target/release-pgo/rustduck"
