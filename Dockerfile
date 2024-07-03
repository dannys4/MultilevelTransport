# syntax=docker/dockerfile:1
FROM dgsharp/mrhyde:serial_dev

EXPOSE 1234
SHELL ["/bin/bash", "-c"]

ENV MINIFORGE_INSTALLER=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    CONDA_DIR=/opt/conda \
    MPART_ENV_FILE=git-repos/MParT/.github

RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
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

ENV PATH=${CONDA_DIR}/bin:$PATH

RUN conda --version

CMD ["/bin/bash"]