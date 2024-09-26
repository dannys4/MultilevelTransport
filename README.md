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

To create an image with the container herein, you can use

```
docker compose up -d
```

## Installing dependencies inside container
To install the Julia dependencies inside the container, you can use

```
julia> using Pkg

julia> Pkg.instantiate()
```

## Using the docker image
To use the image, you can just run
```
docker exec -it ml_inf bash
```
which should open up a `bash` shell in the container. Then, after launching `julia` in this shell, you can launch Pluto notebooks _within_ the container via

```
julia> using Pluto
julia> Pluto.run(host="0.0.0.0", launch_browser=false)
```

Then, go in your browser and type in the URL that this spits out. Because some of the code takes a long time to run, it may be advisable to launch the original `julia` REPL in a `tmux` session, so it will persist beyond closing the immediate shell.