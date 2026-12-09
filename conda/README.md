This directory contains YAML files defining the Conda dependencies for libcudf and GQE.
The Docker build uses them to create the environment before compiling libcudf from source.

- `docker-common.yml` contains the environment name, channels, and shared dependencies.
- `docker-x86_64.yml` and `docker-aarch64.yml` contain only architecture-specific dependencies.

Pass the common file and the matching architecture file to Mamba together so all
dependencies are solved in one operation:

```bash
mamba create --name gqe \
  --file conda/docker-common.yml \
  --file "conda/docker-$(uname -m).yml"
```

The dependency lists are additive. Keep shared version constraints in the common
file rather than attempting to override them in an architecture file.

The environment does not contain libcudf or the RAPIDS libraries it builds for
itself, such as rmm (`rapids-logger` is the exception, see `docker-common.yml`).
`scripts/build_libcudf.sh` builds and installs them into their own prefix, at the
versions that the chosen cuDF commit expects.
