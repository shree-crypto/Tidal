#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Tidal AWS test, Linux (c6id.2xlarge: 8 vCPU, 16 GB RAM, local NVMe). Filled in by launch.py.
# The instance terminates itself when done (shutdown behaviour = terminate), at the latest after 5 h.
set -x
shutdown -h +300
exec > /var/log/tidal.log 2>&1
BIN_URL='__BIN_URL__'; PUT_LOG='__PUT_LOG__'; PUT_RES='__PUT_RES__'
upload(){ tar czf /tmp/res.tgz -C /mnt/nvme results 2>/dev/null; curl -s -X PUT -T /tmp/res.tgz "$PUT_RES"; curl -s -X PUT -T /var/log/tidal.log "$PUT_LOG"; }
trap 'upload; shutdown -h now' EXIT
DEV=$(lsblk -dpno NAME,MODEL | grep -i "Instance Storage" | head -1 | awk '{print $1}')
mkfs.ext4 -q -F $DEV && mkdir -p /mnt/nvme && mount $DEV /mnt/nvme
cd /mnt/nvme && mkdir -p results models/olmoe models/gguf spill
apt-get update -qq && apt-get install -y -qq cmake g++ git python3-pip >/dev/null
curl -s -o tidal "$BIN_URL" && chmod +x tidal
HF=https://huggingface.co/allenai/OLMoE-1B-7B-0924/resolve/main
for f in config.json tokenizer.json model.safetensors.index.json model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors; do curl -sL --retry 5 -o models/olmoe/$f $HF/$f; done
for q in q4_k_m q2_k; do curl -sL --retry 5 -o models/gguf/olmoe-$q.gguf https://huggingface.co/allenai/OLMoE-1B-7B-0924-GGUF/resolve/main/olmoe-1b-7b-0924-$q.gguf; done
curl -sL -o wt2.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet
pip install -q --break-system-packages pyarrow && python3 -c "import pyarrow.parquet as pq;open('wt2.txt','w').write(''.join(pq.read_table('wt2.parquet').column('text').to_pylist()))"
lscpu > results/lscpu.txt; free -g > results/free.txt; lsblk > results/lsblk.txt
./tidal pack --src models/olmoe --out pack --dense q8 2> results/pack.log
sync; echo 3 > /proc/sys/vm/drop_caches
B="./tidal bench --pack pack --threads 8 --tokens 64 --spill-dir spill"
run(){ name=$1; shift; "$@" > results/$name.json 2> results/$name.err; }
run full-allram $B --agents 1 --pause-every 0 --mode full --cache-mb 1700
run full-ssd    $B --agents 1 --pause-every 0 --mode full --cache-mb 200
run base        $B --agents 1 --pause-every 0 --mode base --cache-mb 0
run tidal25     $B --agents 1 --pause-every 0 --mode tidal --cache-mb 200 --budget-mb 25
run tidal50r4   $B --agents 1 --pause-every 0 --mode tidal --cache-mb 400 --budget-mb 50 --refine-top 4
for rt in 2 4; do for l in off on; do run agents4-rt$rt-lend-$l $B --agents 4 --tokens 48 --mode tidal --budget-mb 25 --refine-top $rt --mem-gb 3.85 --ctx 4096 --pause-every 12 --pause-len 12 --lending $l; done; done
P="./tidal ppl --pack pack --threads 8 --text wt2.txt --ctx 512 --prefix 64 --max-tokens 2048"
run ppl-full  $P --mode full --cache-mb 1700
run ppl-t25   $P --mode tidal --cache-mb 200 --budget-mb 25
run ppl-t50r4 $P --mode tidal --cache-mb 400 --budget-mb 50 --refine-top 4
run ppl-base  $P --mode base --cache-mb 0
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cmake -S llama.cpp -B lb -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build lb -j8 --target llama-bench >/dev/null
for q in q4_k_m q2_k; do lb/bin/llama-bench -m models/gguf/olmoe-$q.gguf -p 64 -n 64 -r 2 -t 8 -o csv > results/llama-bench-$q.csv 2>/dev/null; done
echo ALLDONE > results/done.txt
