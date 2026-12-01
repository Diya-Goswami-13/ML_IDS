#!/bin/sh
set -e; cd "$(dirname "$0")/../data"
for f in KDDTrain+.txt KDDTest+.txt; do curl -sSL -o "$f" "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$f"; done
sha256sum -c CHECKSUMS.sha256
