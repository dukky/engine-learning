#!/bin/bash
# build on a server
cd ~/agents/vnet-need/src/experiments/gumbel-search
RUSTFLAGS="-C target-cpu=native" ~/agents/slot.sh cargo build --release 2>&1 | tail -3
