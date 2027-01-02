#!/bin/bash
# run.sh MINUTES: everything there is to run on the machine; ends by itself. Nothing is compiled.
cd "$(dirname "$0")"; need=""; command -v python3 > /dev/null || need="$need python3"; command -v taskset > /dev/null || need="$need util-linux"; [ -s /etc/ssl/certs/ca-certificates.crt ] || need="$need ca-certificates"
[ -z "$need" ] || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq --no-install-recommends $need > /dev/null; }
sha256sum -c --quiet SHA256SUMS || { echo "the package is damaged"; exit 1; }
chmod +x ours ours-mem; ulimit -n 65536 2> /dev/null; python3 --version; exec timeout -k 10 $(( ${1%.*} * 60 )) python3 -u scale.py "$1" out
