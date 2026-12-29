#!/bin/bash
# check_engine.sh RUSTDUCK_REPO [REF]: do the engine at REF (default HEAD) and the card's search made from its rules play alike? Exit code 1 if not. No card needed.
#   1 the rules and option values here are those of REF (sync.py --check)
#   2 the engine itself, built with the small tables of the card's players, makes reference searches: N at 5,000 nodes a player, half as many with 8 sets of option values
#   3 the recursive form and the state machine repeat them, with every narrow register watched; also with values at the ends of a tune's ranges
#   4 the staged program repeats them on a CPU, its threads apart and in shuffled order, and plays GAMES whole games of a tune, which the engine repeats
# With PROGRAMS="staged-A:k staged-B:s staged-C:t" the card repeats them too (inside a turn, see turn.sh).
# FORCE=1 goes on although the rules are not the engine's: with an engine whose rules were changed on purpose this script has to fail in every step (tried 27 December).
# N, GAMES, NET, STARTS, CPUS (a taskset list) and JOBS can be set.
repo=$(cd "$1" && pwd) || exit 2; cd "$(dirname "$0")"; ref=$(git -C "$repo" rev-parse --verify "${2:-HEAD}^{commit}") || exit 2; N=${N:-1000}; GAMES=${GAMES:-200}
net=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}; G=${STARTS:-$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin}; r="nice -n 19 taskset -c ${CPUS:-4,5}"; w=$PWD/out/engine-${ref:0:8}; mkdir -p $w bin
K="tt=0 tt8=4096 cont=14 corr=12"; S="tt=9 cont=0 corr=10"; KM=tt8=32768,ways=8,cont=16384,corr=12; SM=tt=9,cont=0,corr=10; s=../gpu-search
rm -f $w/failed; say() { echo "$1: $2"; [ "$2" = "${2#WRONG}" ] || touch $w/failed; }  # a file: most of these run in a pipe, whose variables are lost
[ -d $w/src ] || { mkdir -p $w/src && git -C "$repo" archive $ref Cargo.toml src | tar -x -C $w/src; }
x=$(python3 sync.py $w/src --check) && say "1 rules" "those of ${ref:0:8}" || { say "1 rules" "WRONG: $x"; [ -n "$FORCE" ] || { echo "run sync.py on the engine first"; exit 1; }; }
[ -e $w/liblab.so ] || { (cd $s && $r gamemem/build_lab.sh "$repo" $ref) > $w/build.log 2>&1 && cp $s/bin/liblab.so $w/ && rm -rf $s/bin/.lab/$ref || { tail -20 $w/build.log; exit 1; }; }
C="${CXX:-g++} -std=c++17 -O3 -w"; [ -e $s/bin/enginerefs ] || $r $C $s/port/enginerefs.cpp -o $s/bin/enginerefs -ldl; [ -e $s/bin/tunereplay ] || $r $C $s/port/tunereplay.cpp -o $s/bin/tunereplay -ldl
export RD_BRIDGE=$w/liblab.so
mk() { [ -s $w/$1.ref ] || RD_MEM=$2 $r $s/bin/enginerefs $w/$1.ref --n $3 --nodes 5000 --sets $4 --seed $5 > /dev/null || { echo "no reference searches"; exit 1; }; }
mk k $KM $N 1 2701; mk s $SM $N 1 2702; mk sets $KM $((N / 2)) 8 2703; say "2 engine" "$((N * 2 + N / 2)) searches of its own"
# The last line that matches $2 has to say "N of N", N above 0; a line without such numbers is no pass.
right() { local l=$(grep -E "$2" | tail -1) a b; [[ $l =~ ([0-9]+)\ of\ ([0-9]+) ]] && { a=${BASH_REMATCH[1]}; b=${BASH_REMATCH[2]}; }; [ -n "$a" ] && [ "$a" = "$b" ] && [ "$b" -gt 0 ] && say "$1" "$a of $b" || say "$1" "WRONG: ${l:-no answer}"; }
[ "$(echo "0 of 200 games identical" | right t .)" != "t: WRONG: 0 of 200 games identical" ] && { echo "this script cannot tell a failure"; exit 1; }; [ -e $w/failed ] || { echo "this script forgets a failure"; exit 1; }; rm $w/failed
[ -n "$NOBUILD" ] || { DEFS="-DRG_TUNE -DGEN_CHECKED" $r ./build.sh check rustduck checked > $w/b1 2>&1; for p in k s t; do STAGED=1 WENT=${WENT:-orders/went-k.json} ORDER2=${ORDER2:-orders/staged.json} PLAYER=$p $r ./build.sh stand rustduck eng$p > $w/b$p 2>&1; done; }
for f in "k|$K" "s|$S" "sets|$K"; do for m in "" "--extreme 5"; do [ "${f%%|*}$m" = "sets--extreme 5" ] && continue
  $r bin/check-checked $net --ref $w/${f%%|*}.ref $m ${f#*|} 2>&1 | sed 's/recursive and machine the same: \([0-9]*\) of \([0-9]*\); recursive and known results: \([0-9]*\) of/both forms \1; known \3 of/' > $w/c; grep -q NARROW $w/c && say "3 registers" "WRONG: $(grep NARROW $w/c)"
  n=$(sed -n 's/^both forms \([0-9]*\);.* of \([0-9]*\);.*/\1 \2/p' $w/c); set -- $n; [ -n "$1" ] && [ "$1" = "$2" ] || say "3 two forms, ${f%%|*} $m" "WRONG: $(tail -1 $w/c)"; right "3 recursion and machine, ${f%%|*}${m:+, values at the ends of their ranges}" "^both forms" < $w/c; done; done
for f in "k k k" "s s s" "sets k t"; do set -- $f; REFS=$w NET=$net $r ./stand.sh stand-eng$3 $1 $2 2>&1 | right "4 staged on a CPU, $1" "IDENTICAL|NO ANSWER"; done
rm -f $w/g.log $w/g.dump; $r bin/stand-engt --net $net:${LAYOUT:-a}+skip --starts $G --lanes 128 --slots 8 --slice 20 --parts 2:1 --a "$K keep=7 eval=13 nodes=500" --tune log=$w/g.log,iterations=40,pairs=8,skip=0,dump=$w/g.dump,dumped=$GAMES > $w/g.out 2>&1
$r $s/bin/tunereplay $w/g.dump $GAMES $KM 500 $KM 500 2>&1 | tee $w/games.txt | tail -1 | right "4 whole games, repeated by the engine" "."
for x in $PROGRAMS; do p=${x%:*}; case ${x#*:} in k) f=k a=$K q=13:5;; s) f=s a=$S q=12:6;; t) f=sets a=$K q=13:5;; esac
  nice -n 5 taskset -c 8,9 bin/$p --net $net:${LAYOUT:-a}+skip --ref $w/$f.ref --lanes 2000 --parts $q --a "$a keep=7 eval=13" 2>&1 | right "5 card, $p" "^IDENTICAL"; done
[ -e $w/failed ] && { echo "DIFFERENT: engine ${ref:0:8} and the card's search"; exit 1; }; echo "ALIKE: engine ${ref:0:8} and the card's search"
