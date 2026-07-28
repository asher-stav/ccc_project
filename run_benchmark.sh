#!/bin/bash

echo "=== Checking and installing dependencies ==="
pip3 install -r requirements.txt

echo ""
echo "=== Running Benchmark ==="
# Get the directory where this script is located
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

cd "$DIR/python"
python3 benchmark_lr.py
python3 benchmark_dt.py
python3 benchmark_dt_depth.py
