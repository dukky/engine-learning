#!/bin/bash
# Is the net step limited by memory traffic? One command, under 3 minutes, all in nettest.txt. cuda/nettest.h says how.
cd "$(dirname "$0")"; [ -x bin/nettest ] || { echo "run build.sh first"; exit 1; }
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); O=nettest.txt; [ -e $O ] && mv $O nettest.$(date +%s).txt
export RG_KEEP_FREE_MB=1000
{
echo "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,clocks.max.mem,memory.used,memory.total --format=csv,noheader)"
(while :; do echo "$(date +%s.%N),$($SMI --query-gpu=power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory --format=csv,noheader,nounits)"; sleep 0.1; done > smi.tmp 2>/dev/null) & w=$!
timeout -k 5 160 bin/nettest --net data/rustduck.nnue --starts data/starts.bin --resume data/games.5000 --nodes ${NODES:-5000} --lanes ${LANES:-0} --budget 1 --seconds ${WARM:-15} --a keep=7 --nettest ${EACH:-0.7} > run.tmp 2>&1; rc=$?
kill $w 2> /dev/null
grep -v "^AT " run.tmp
echo; echo "Clocks and power while each variant ran (numbers as in the table above, from 0; memory: share of the time in which the card's memory was read or written, as nvidia-smi gives it)"
awk -F, 'FNR==NR{split($0,a," ");if(a[1]=="AT"){n++;t[n]=a[2];x[n]=a[3]};next}{for(k=1;k<n;k++)if($1>=t[k]+0.25&&$1<t[k+1]){v=x[k];c[v]++;p[v]+=$2;s[v]+=$3;m[v]+=$4;u[v]+=$6}}END{for(v=0;v<40;v++)if(c[v])printf "  variant %2d: %4.0f W, %4.0f MHz, memory clock %5.0f MHz, memory busy %3.0f%% (%d samples)\n",v,p[v]/c[v],s[v]/c[v],m[v]/c[v],u[v]/c[v],c[v]}' run.tmp smi.tmp
[ $rc = 0 ] || echo "ENDED WITH CODE $rc (124: out of time)"
if command -v nsys > /dev/null; then
  echo "Hardware counters: trying nsys"; timeout -k 5 45 nsys profile --gpu-metrics-devices=0 --force-overwrite=true -o nettest-nsys bin/nettest --net data/rustduck.nnue --starts data/starts.bin --resume data/games.5000 --nodes 5000 --lanes ${LANES:-0} --budget 1 --seconds 10 --a keep=7 2>&1 | grep -iE "permission|not supported|error|unable|generated|report" | head -4
  ls -la nettest-nsys* 2> /dev/null | awk '{print "  written:",$NF,$5,"bytes; not evaluated here"}'
else echo "Hardware counters: not read (nsys is not installed here); the shares above are nvidia-smi's, not a measurement of bytes"; fi
echo "== end $(date -u +%T)"
} 2>&1 | tee $O
rm -f run.tmp smi.tmp
