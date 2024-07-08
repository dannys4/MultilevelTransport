#!/bin/bash
source ~/.bashrc

# Install MParT
mkdir -p /root/build/MParT
cd /root/build/MParT
conda activate mpart
cmake \
    -DBUILD_SHARED_LIBS=ON \
    -DMPART_FETCH_DEPS=OFF \
    -DMPART_BUILD_TESTS=OFF \
    -GNinja \
    /root/git-repos/MParT
ninja install

# Install MrHyDE
mkdir -p /root/build/MrHyDE
cd /root/build/MrHyDE
cmake \
    -DBUILD_SHARED_LIBS=ON \
    -GNinja \
    /root/git-repos/MrHyDE
ninja install

# Install MrHyDEBind
mkdir -p /root/build/MrHyDEBind
cd /root/build/MrHyDEBind
cmake \
    -DMRHYDEBIND_FETCH_DEPS=OFF \
    -GNinja \
    /root/git-repos/MrHyDEBind
ninja install