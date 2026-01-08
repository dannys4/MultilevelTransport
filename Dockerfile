# syntax=docker/dockerfile:1
FROM dgsharp/mrhyde:serial_dev

EXPOSE 1234
SHELL ["/bin/bash", "-c"]

ENV MINICONDA_INSTALLER=https://repo.anaconda.com/miniconda/Miniconda3-py312_24.5.0-0-Linux-x86_64.sh \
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
    wget --quiet ${MINICONDA_INSTALLER} -O /tmp/miniconda.sh && \
    /bin/bash /tmp/miniconda.sh -b -p ${CONDA_DIR} && \
    rm /tmp/miniconda.sh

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
    mv ${JULIA_BASE_DIR}/julia-${JULIA_VERSION} ${JULIA_BASE_DIR}/julia

ENV PATH=${CONDA_DIR}/bin:${JULIA_BASE_DIR}/julia/bin:$PATH

COPY misc/Project.toml /root/.julia/environments/v1.10/

RUN julia -e "using Pkg; Pkg.Registry.add(); Pkg.Registry.add(RegistrySpec(url=\"https://github.com/dannys4/dannys4registry\")); Pkg.instantiate()"

RUN echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib:/usr/local/julia:/usr/local/python' >> ~/.bashrc && \
    echo 'export PYTHONPATH=$PYTHONPATH:/usr/local/python' >> /root/.bashrc && \
    echo '[bee5971c-294f-5168-9fcd-9fb3c811d495]' >> /root/.julia/artifacts/Overrides.toml && \
    echo 'MParT = "/usr/local"' >> /root/.julia/artifacts/Overrides.toml

COPY misc/*.sh /root

RUN --mount=type=bind,source=git-repos,target=/root/git-repos /root/setup_mpart.sh

RUN --mount=type=bind,source=git-repos,target=/root/git-repos /root/setup_mrhyde.sh

RUN --mount=type=bind,source=git-repos,target=/root/git-repos /root/setup_mrhydebind.sh

# Just adding extras and fixing minor issues

RUN apt-get install -y tmux && \
    echo 'export PATH=/opt/julia/bin:$PATH' >> /root/.bashrc && \
    rm -f /root/.julia/compiled/v1.10/MParT/* && \
    julia -e "using Pkg; Pkg.develop(PackageSpec(path=\"/usr/local/julia/MrHyDE\"))"

RUN conda run -n mpart pip install jupyter particles && \
    mkdir -p /root/.jupyter && \
    echo 'c = get_config(); c.ServerApp.ip = "0.0.0.0";' >> /root/.jupyter/jupyter_lab_config.py

WORKDIR /root

CMD ["/bin/bash"]
