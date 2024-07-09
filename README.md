# MultilevelTransport
A repository to recreate examples for the nonlinear transport for multi-level Bayesian inference paper.

## Setup
First, we need all the dependencies at the right commit version. This can be done with the `git submodule` command. Assuming you have the correct version of `git` installed, you should be able to run

```
git submodule update --init --recursive
```

which will download all submodules as needed.

Next, we will need to build the container via

```
docker compose build
```

> This _will_ build all of the packages, which can take a while. If you want to skip this step, you can use the pre-built container on Docker Hub `dgsharp/mrhydebind:latest`, which is quite large. When using this, if you get an error where `/var/tmp` runs out of space, try using `TMPDIR=/PATH/TO/TMPDIR docker pull dgsharp/mrhydebind:latest`

To run the container, you can use

```
docker compose up -d
```

## Installing dependencies inside container
To install the Julia dependencies inside the container, you can use

```
julia> using Pkg

julia> Pkg.instantiate()
```