#!/bin/bash
# The CPU's side of the table: the engine's own generator on THREADS threads, nothing else running. About 7 minutes with the two builds.
#   cuda/cpu-speed.sh ENGINE_SOURCE_FOLDER [THREADS]     a folder with Cargo.toml, src and net; copies are built, it is not touched
# nodes/s = searched moves of finished games x nodes a move / time. A run ends by its time; the games then in play are left out, which makes
# the figures up to about 3% low at 50,000 nodes. 5,000 nodes is there to compare with the known 22 M nodes/s.
src=$1; t=${2:-12}; w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
for h in 16 1; do
  mkdir -p $w/$h; cp -r "$src"/Cargo.toml "$src"/src "$src"/net $w/$h/
  sed -i "s/const DATAGEN_HASH_MB: usize = 16;/const DATAGEN_HASH_MB: usize = $h;/; s/\(const REPORT_EVERY: u64 = \)[0-9_]*;/\112;/" $w/$h/src/datagen.rs  # and a line every 12 games
  grep -q "DATAGEN_HASH_MB: usize = $h;" $w/$h/src/datagen.rs || { echo "hash size not found"; exit 1; }
  (cd $w/$h && RUSTFLAGS="-C target-cpu=native" cargo build --release --offline 2>&1 | tail -1) || exit 1
done
echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
for n in 5000 25000 50000; do for h in 16 1; do
  echo "datagen /dev/null 1000000 $n $t 1225001" | timeout 50 $w/$h/target/release/rustduck 2> $w/log > /dev/null
  echo "nodes=$n hash=$h MB: $(grep "^datagen:.*games/s" $w/log | tail -1)"
done; done
