#!/bin/bash
source ~/.bashrc
conda activate mpart

# Install MrHyDEBind
mkdir -p /root/build/MrHyDEBind
cd /root/build/MrHyDEBind
cmake \
    -DMRHYDE_FETCH_DEPS=OFF \
    -GNinja \
    /root/git-repos/MrHyDEBind

ninja -j $(nproc) install
