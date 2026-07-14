#!/bin/bash
set -e

# Install system dependencies
sudo apt update
sudo apt install -y \
    build-essential \
    cmake \
    g++ \
    git \
    curl \
    wget \
    m4 \
    libgmp-dev \
    libntl-dev \
    pybind11-dev \
    python3-dev \
    python3-pytest \
    python3-pip  \

# Install python dependencies
pip install -r requirements.txt
