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

> This does _not_ build any of the packages, just ensures all dependencies are installed (the intention is to allow edits and recompilation of, e.g., MParT and MrHyDE without needing to rebuild the entire container).

To run the container, you can use

```
docker compose up -d
```

