#!/bin/bash
# Download the open Kimera-Multi subset that the authors' group publishes for its ROMAN demo
# (https://github.com/mit-acl/roman, README "Demo"; no form, no account) and the FastSAM-x
# weights linked in the same repository. Usage: fetch_kimera_subset.sh <data folder>
set -eu
mkdir -p "$1"
cd "$1"
get() {  # drive id, file name, size in bytes
    for _ in $(seq 1 30); do
        [ "$(stat -c %s "$2" 2>/dev/null || echo 0)" = "$3" ] && { echo "ok $2"; return 0; }
        curl -sSL --max-time 1500 --speed-limit 10000 --speed-time 60 -C - -o "$2" \
            "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t" || sleep 3
    done
    echo "could not fetch $2" >&2
    return 1
}
get 14uEvEXYRRrHPcQD38WQp2iYtHazahFHg sparkal1_gt.csv 151872
get 1Zl4Yr53LiZrm6xQSdjvKaRpo8TxqlipA sparkal2_gt.csv 150515
get 1SN0Y_jYYaTg9QYrfgQ1QhqWibfMSI9fv sparkal1_vio.bag 308407
get 1-ubVXZ1GP9WPmF5-mtRlbR_ZqECCg2fj sparkal2_vio.bag 315553
get 1m1sjY4ihXBU1fZXdQ-Xdj-mDltW-2Rqv FastSAM-x.pt 144943063
get 1mVby2dkM9ZURGcAP7fcQ3nzBFOwJGVFU sparkal1_camera.bag 2166787293
get 1eJ3ozQZCJEtd20y2cWQRJEnSObAVKOUX sparkal2_camera.bag 2178099981
