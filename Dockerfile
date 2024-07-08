# syntax=docker/dockerfile:1
FROM dgsharp/mrhyde:serial_dev

EXPOSE 1234
SHELL ["/bin/bash", "-c"]

RUN rm -rf /git-repos

ENV MINIFORGE_INSTALLER=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    JULIA_VERSION=1.10.4 \
    JULIA_INSTALLER=https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-1.10.4-linux-x86_64.tar.gz \
    JULIA_BASE_DIR=/opt \
    CONDA_DIR=/opt/conda \
    MPART_ENV_FILE=git-repos/MParT/.github

RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    vim \
    && apt-get clean &&\
    wget --quiet ${MINIFORGE_INSTALLER} -O /tmp/miniforge.sh && \
    /bin/bash /tmp/miniforge.sh -b -p ${CONDA_DIR} && \
    rm /tmp/miniforge.sh

RUN ${CONDA_DIR}/bin/conda update -n base -c defaults conda && \
    ${CONDA_DIR}/bin/conda clean -ya && \
    ${CONDA_DIR}/bin/conda init && \
    ${CONDA_DIR}/bin/conda install -n base conda-libmamba-solver && \
    ${CONDA_DIR}/bin/conda config --set solver libmamba

COPY ${MPART_ENV_FILE}/environment.yml /root/environment.yml

RUN source /root/.bashrc && ${CONDA_DIR}/bin/conda env create -n mpart -f /root/environment.yml

RUN wget --quiet ${JULIA_INSTALLER} -O /tmp/julia.tar.gz && \
    tar -xf /tmp/julia.tar.gz -C ${JULIA_BASE_DIR} && \
    rm /tmp/julia.tar.gz && \
    mv ${JULIA_BASE_DIR}/julia-${JULIA_VERSION} ${JULIA_BASE_DIR}/julia && \
    ${JULIA_BASE_DIR}/julia/bin/julia -e 'using Pkg; Pkg.add(Pkg.PackageSpec("CxxWrap",v"0.14.2"))'

RUN echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib:/usr/local/julia:/usr/local/python' >> ~/.bashrc && \
    echo 'export PYTHONPATH=$PYTHONPATH:/usr/local/python' >> ~/.bashrc && \
    echo '[bee5971c-294f-5168-9fcd-9fb3c811d495]' >> ~/.julia/artifacts/Overrides.toml && \
    echo 'MParT = "/usr/local"' >> ~/.julia/artifacts/Overrides.toml

ENV PATH=${CONDA_DIR}/bin:${JULIA_BASE_DIR}/julia/bin:$PATH

COPY misc/setup_env.sh /root/setup_env.sh
COPY misc/*.toml /root/.julia/environments/v1.10/

RUN --mount=type=bind,source=git-repos,target=/root/git-repos /root/setup_env.sh

WORKDIR /root

CMD ["/bin/bash"]