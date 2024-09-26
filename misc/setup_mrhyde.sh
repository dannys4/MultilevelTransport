#!/bin/bash
source ~/.bashrc

# Install MrHyDE
mkdir -p /root/build/MrHyDE
cd /root/build/MrHyDE
cmake \
    -DBUILD_SHARED_LIBS=ON \
    -GNinja \
    /root/git-repos/MrHyDE
ninja -j $(nproc) install
