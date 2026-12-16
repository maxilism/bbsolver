# Install and build bbsolver

Choose the wheel to install the `bbsolver` command, the standalone script
to try a single run, or the source archive for the tests, examples and
documentation. The reference simulator and Python checkers need only
Python 3.10 or newer and its standard library.

All three formats include the [MIT license](../LICENSE), which also
appears at the top of the standalone script.

## Verify a download

Obtain `SHA256SUMS` from a trusted source, since anyone who can replace
both the files and the checksum list can change the hashes too. On
Linux, run this check from the directory containing the release files.

```sh
sha256sum -c SHA256SUMS
```

On macOS use `shasum -a 256 -c SHA256SUMS`. For an individual download
on Windows, use `Get-FileHash bbsolver_standalone.py -Algorithm SHA256` in
PowerShell and compare the result with its line in `SHA256SUMS`.

## Install the wheel offline

Activate a virtual environment, then install the wheel and try a short run.

```sh
python3 -m pip install --no-index --no-deps bb_certsat-0.5.0.dev0-py3-none-any.whl
bbsolver --version
python3 -m bbsolver run 1RB---_1LZ--- --steps 2
```

Expect `bbsolver 0.5.0.dev0` and a `HALT` result at step 2. On Windows,
use `python` if that is the interpreter name in your environment.
Installing the `bb-certsat` distribution gives you both the `bbsolver`
command and the Python module of the same name.

The wheel includes [C and C++ sources](native.md) for optional native
tools. These tools can invoke a local compiler and write to a cache,
so set `BBSOLVER_NATIVE=0` if you want to disable compilation. See
[batch simulation](batch.md) for the optional JAX dependency and device
requirements.

## Run a single file

The standalone script checks its embedded wheel, unpacks it into a
private temporary directory and runs it without pip or a network
connection. Make sure temporary storage is writable. The script removes
the temporary copy on normal exit, leaving native caches and any results
you saved in place.

```sh
python3 -I bbsolver_standalone.py run 1RB---_1LZ--- --steps 2
```

For a notebook, put `bbsolver_standalone.py` in the runtime's
working directory and run this cell.

```text
!python -I bbsolver_standalone.py run 1RB---_1LZ--- --steps 2
```

The `-I` switch tells Python to ignore the working directory, user site
and Python environment variables. If you want to import `bbsolver` in
later notebook cells, install the wheel.

## Install from source

The source archive includes [working examples](../examples/check_basics.py)
and [distribution tests](../tests/test_distribution.py). Once you extract
it, you can run `python3 -m bbsolver` directly from the directory containing
`pyproject.toml`.

For an offline install from the archive, activate a virtual environment
that already has pip and setuptools 77 or newer.

```sh
python3 -m pip install --no-index --no-deps --no-build-isolation bb_certsat-0.5.0.dev0.tar.gz
```

The usual `python3 -m pip install .` in a source checkout can contact
a package index to create an isolated build environment.

## Build the release files

To build offline, use Python with setuptools 77 or newer and run these
commands from the directory containing `pyproject.toml`.

```sh
python3 -B tools/build.py
python3 -B -m unittest discover -s tests -p test_distribution.py -v
```

The builder writes to `../community-build` by default. Choose another
directory with `--out DIR`, preferably a fresh one for each release.
The builder refuses directories with unrelated entries, replaces
complete files in place and updates `SHA256SUMS` last.

List each reviewed source file in `MANIFEST.in` by its
literal relative path. The builder rejects globs, missing files, path
traversal and symlinks in those paths. It copies the listed files to a
temporary tree, compares every packaged file under `bbsolver` with that
snapshot and embeds the exact wheel in the standalone script.

To reproduce the 0.5.0.dev0 files, use the same source bytes with Python
3.14.4, setuptools 84.2.1 and zlib 1.3.1. The distribution tests rebuild
from the source archive and compare all four output files byte for byte.
They also check wheel records and the launcher's response to a bad
checksum.
