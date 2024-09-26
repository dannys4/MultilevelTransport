#!/bin/bash
source ~/.bashrc
conda activate mpart

# Create MParT-specific kokkos
wget -O ~/kokkos.tar.gz https://github.com/kokkos/kokkos/archive/refs/tags/3.7.02.tar.gz
tar -xf ~/kokkos.tar.gz -C ~/
mv ~/kokkos-3.7.02 ~/kokkos-src

# Install MParT kokkos
mkdir -p ~/kokkos-src/build
cd ~/kokkos-src/build
cmake -GNinja \
    -DKokkos_ENABLE_OPENMP=ON  \
    -DBUILD_SHARED_LIBS=ON     \
    -DKokkos_ENABLE_SERIAL=ON  \
    -DCMAKE_CXX_STANDARD=17    \
    -DCMAKE_INSTALL_PREFIX=~/KOKKOS_MPART_INSTALL/ \
    ../
ninja -j $(nproc) install

# Install MParT
mkdir -p /root/build/MParT
cd /root/build/MParT
cmake \
    -DBUILD_SHARED_LIBS=ON \
    -DMPART_FETCH_DEPS=OFF \
    -DMPART_BUILD_TESTS=OFF \
    -DKokkos_ROOT=/root/KOKKOS_MPART_INSTALL \
    -GNinja \
    /root/git-repos/MParT
ninja -j $(nproc) install
