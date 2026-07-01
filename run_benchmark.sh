#!/bin/bash

# Function to check and install a python library via apt
install_if_missing() {
    local module=$1
    local apt_package=$2
    local pip_package=$3
    
    if ! python3 -c "import $module" &> /dev/null; then
        echo "Module '$module' is not installed. Attempting to install '$apt_package' via apt..."
        sudo apt-get install -y "$apt_package"
        
        # If apt install fails (e.g., python3-torch is not in the repo), fallback to pip
        if [ $? -ne 0 ]; then
            echo "Failed to install '$apt_package' via apt. Falling back to pip installation..."
            # Ensure pip is available
            if ! command -v pip3 &> /dev/null; then
                sudo apt-get install -y python3-pip
            fi
            # Use --break-system-packages since the environment is externally managed
            python3 -m pip install "$pip_package" --break-system-packages
        fi
    else
        echo "Module '$module' is already installed."
    fi
}

echo "=== Checking and installing dependencies ==="
install_if_missing pandas python3-pandas pandas
install_if_missing openpyxl python3-openpyxl openpyxl
install_if_missing torch python3-torch torch
install_if_missing sklearn python3-sklearn scikit-learn

echo ""
echo "=== Running Benchmark ==="
# Get the directory where this script is located
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

cd "$DIR/python"
python3 benchmark.py "$@"
