#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEAL_DIR="${SEAL_DIR:-/tmp/SEAL}"

echo "Installing Python requirements..."
python3 -m pip install --user -r "${PROJECT_DIR}/requirements.txt"

echo "Preparing Microsoft SEAL in ${SEAL_DIR}..."
if [ -d "${SEAL_DIR}/.git" ]; then
    git -C "${SEAL_DIR}" pull --ff-only
else
    rm -rf "${SEAL_DIR}"
    git clone https://github.com/microsoft/SEAL.git "${SEAL_DIR}"
fi

echo "Building Microsoft SEAL..."
cmake -S "${SEAL_DIR}" -B "${SEAL_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${SEAL_DIR}/build" -j

echo "Installing Microsoft SEAL. This may ask for your sudo password..."
sudo cmake --install "${SEAL_DIR}/build"

echo "Building ccc_he..."
cmake -S "${PROJECT_DIR}" -B "${PROJECT_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${PROJECT_DIR}/build" -j

echo "Checking Python import..."
PYTHONPATH="${PROJECT_DIR}/build/python" python3 -c "from ccc_he import SealHE; print(SealHE().slot_count)"

echo "Running tests..."
PYTHONPATH="${PROJECT_DIR}/build/python" python3 -m pytest -q "${PROJECT_DIR}/tests"

echo "Done."
