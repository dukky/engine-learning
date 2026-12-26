#!/bin/bash
# arm.sh name pairs start nodes "opts" [nodesA]
cd "$(dirname "$0")"; mkdir -p games/$1; cd games/$1
o=(); for x in $5; do o+=("option.$x"); done
nice -n 10 ~/rustduck-data/local-kit/fastchess -engine cmd=../../${BIN:-rdh} name=help nodes=${6:-$4} "${o[@]}" -engine cmd=../../${BIN:-rdh} name=plain nodes=$4 \
 -each proto=uci tc=inf option.Hash=16 -openings file=$HOME/rustduck-data/local-kit/UHO_Lichess_4852_v1.epd format=epd order=random start=$3 -srand 1226 \
 -rounds $2 -games 2 -repeat -concurrency ${CONC:-5} -resign movecount=3 score=600 -draw movenumber=40 movecount=8 score=10 -report penta=true -ratinginterval 50 \
 -pgnout file=g.pgn > log 2>&1
echo "$1 | $(grep -E '^Elo' log | tail -1) | $(grep -E '^Games' log | tail -1) | $(grep -E '^Ptnml' log | tail -1)" >> ../../results.txt
