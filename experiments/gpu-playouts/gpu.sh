P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts
kid=$(pgrep -P $(pgrep -f run1.sh | head -1) rustduck); echo "paused $kid"; kill -STOP $kid; trap "kill -CONT $kid" EXIT
cd /private/tmp/claude-501/s/808620566713/scratchpad/metal/engine-learning/experiments/gpu-search
sleep 3; uptime
r() { echo "== lanes $1 nodes $2"; ./bin/rdsearch_metal --net bin/main.nnue --starts bin/starts.bin --lanes $1 --games $1 --nodes $2 --budget 3 keep=7 eval=14 2>&1 | tail -6 | cut -c1-500; }
sleep 20; for i in 1 2; do r 256 100; r 1024 100; r 4096 100; r 16384 100; r 4096 300; done
