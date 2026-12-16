# Screen many machines on blank tape

[Overview](../README.md) · [Table notation](machines.md) · [Choose a method](methods.md)

Use `batch` to give many machines the same step budget. Each machine
starts in A with its head at cell 0 on an all-zero tape, and results
arrive in input order, including duplicates.

**STEP_LIMIT leaves halting undecided.** The command reports what happened
during each run without issuing an independent certificate.

```sh
python3 -m bbsolver batch examples/batch.txt --steps 6
python3 -m bbsolver batch examples/batch.txt --steps 6 --backend c
```

The first command chooses an engine automatically. The second uses the
[C interpreter](native.md#run-in-c) and requires a compiler on first use.
Both should give these results for the [example file](../examples/batch.txt).

| Line | Status | State | Steps | Head | Ones | Nonblank |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | HALT | Z | 6 | 0 | 4 | 4 |
| 2 | UNDEFINED | B | 1 | −1 | 1 | 1 |
| 3 | STEP_LIMIT | A | 6 | −6 | 6 | 6 |
| 4 | UNDEFINED | A | 2 | 0 | 1 | 2 |

The classic two-state machine on line 1 takes six steps, including the
final write and move into Z. The machine on line 2 encounters a missing
instruction after one left move, while the one on line 4 leaves a 2 on
the tape, explaining why its nonblank count exceeds its count of ones.

## Stream input and output

Give a file path or `-` for standard input and put one compact table or
one JSON array of rows on each UTF-8 line. You can mix table sizes and
alphabets in the same stream, but every line must contain a table.
Omit blank lines and comments.

```sh
printf '%s\n' '1LB---_------' '[[[1,"R","Z"],null]]' | python3 -m bbsolver batch - --steps 2 --undefined 1RZ --json
```

The terminal shows one summary per machine. Piping the output to another
command or redirecting it to a file gives you JSON Lines. Use `--human`
or `--json` to choose the format explicitly.

Each JSON object includes the one-based input `line`, actual `backend`
and all [RunResult fields](machines.md#use-the-public-python-api).

Keep the input file and check the exit code, since a malformed record
stops the command with code 2. Earlier chunks may already be on standard
output while valid records in the unfinished chunk may still be pending.

The default `--undefined stop` reports a missing instruction even when the
budget is exactly exhausted. With `--undefined 1RZ`, a missing instruction
needs one remaining step to write 1, move right and halt. The pipeline
above shows a replacement halt with `halt_kind="normalized"` followed by
an original halt with `halt_kind="explicit"`.

## Use Python

```python
from bbsolver import Machine
from bbsolver.batch import run_batch

tables = [Machine("1LB---_------"), "1RZ---"]
results = list(run_batch(tables, 2, undefined="1RZ"))
assert [r.halt_kind for r in results] == ["normalized", "explicit"]
assert [r.steps for r in results] == [2, 1]
```

`run_batch(machines, steps, *, backend="python", batch_size=None, undefined="stop")`
takes an iterable of parsed machines or table strings and starts
validating and running them when you request the first result. For large
inputs, iterate over the results directly to keep memory use independent
of the number of tables.

Use [`run`](machines.md) for a custom initial tape, head or state.

## Choose a backend

| Backend | When to use it |
| --- | --- |
| `auto` | The CLI defaults to auto, which chooses C when the first chunk has a total budget of at least 100,000 transitions and the library loads. Otherwise it uses Python. |
| `python` | The Python API defaults to processing one table at a time using the standard library. |
| `c` | Runs a chunk in one call to the [native interpreter](native.md), which may need to build a shared library on first use. |
| `cuda` | Runs binary tables with up to eight live states on an NVIDIA GPU. |
| `cuda-auto` | Tries CUDA for eligible tables and uses C, then Python, for the rest. |
| `jax-cpu`, `jax-gpu`, `jax-tpu` | Runs a vectorized integer simulation on the first local JAX device of the requested platform. |

An explicit request for C, CUDA or JAX fails if the engine is unavailable.
`auto` uses only C and Python. Set `BBSOLVER_NATIVE=0` to disable C and CUDA.

### Run a CUDA batch

Install an NVIDIA driver and a CUDA toolkit with `nvcc` and a compatible
C++17 host compiler. The first call builds and caches the library.

```sh
python3 -m bbsolver batch examples/batch.txt --steps 6 --backend cuda-auto
printf '%s\n' '1RB1LB_1LA1RZ' '1LA---' | python3 -m bbsolver batch - --steps 65536 --backend cuda
```

The example file has three binary machines and one ternary machine.
With CUDA available, the first three run on the GPU and the fourth runs
on the CPU. Check each result's `backend` field. If CUDA fails, `cuda-auto`
reruns the affected chunk on the CPU and stays there for the rest of the stream.

For large jobs, feed one process many tables. It reuses a CUDA stream and
about 67 MiB of device buffers, plus runtime overhead. Set
`CUDA_VISIBLE_DEVICES` before starting each worker to select its GPU.
Use `spawn` for new Python workers after CUDA starts.

To compare the GPU with the Python reference from a source checkout, run

```sh
BBSOLVER_TEST_CUDA=1 python3 -m unittest discover -s tests -p test_batch_cuda.py -v
python3 tools/benchmark.py --backends python,c,cuda --size 4096 --steps 4096
```

### Check a JAX device

If your environment needs JAX, install the optional extra from the source
directory with `python3 -m pip install ".[jax]"`. GPU and TPU platforms
also need a compatible runtime. Once the environment is ready, run the
hardware probe and try a small batch.

```sh
python3 -m bbsolver hardware --probe
python3 -m bbsolver batch examples/batch.txt --steps 6 --backend jax-cpu
BBSOLVER_TEST_JAX=cpu python3 -m unittest discover -s tests -p test_batch.py -k TestJaxParity -v
```

The probe lists devices on JAX's default local platform. To exercise a
specific platform, replace `cpu` in the backend name and test variable with
`gpu` or `tpu`.

The tests compare every result field against Python across mixed table
sizes, incomplete chunks and signed head positions. On the 53 mixed
tables, both missing-slot policies matched the Python reference on CPU,
an NVIDIA Tesla T4 GPU and a TPU v5e.

### Bounds and memory

* Set `--steps` to a value from 0 through 1,000,000 per machine and use
  tables with 1 to 256 live states and 2 to 10 symbols. The CLI limits each line
  to 65,536 bytes including its terminator, while the API limits table
  strings to 65,536 characters.
* `--batch-size` caps the number of machines per chunk. For `cuda` and
  `cuda-auto` the default and maximum are 65,536. Other backends default
  to 128 and accept up to 4,096. Each chunk holds at most 1,048,576
  transition slots. JAX pads tables to a few common sizes and
  splits chunks further to keep padded tables within the same slot limit.
* The C interpreter reuses up to two tapes per chunk, storing each cell
  in one byte for a total of about 4 MB at the maximum step budget.
* JAX needs `batch_size * (2 * steps + 1)` cells, with a limit of
  16,777,216. For 1,000,000 steps, choose `--batch-size 8` or less.
  Each tape covers every reachable cell from `-steps` to `+steps`,
  including the final read, and all tape values, coordinates and counts
  fit in signed 32-bit integers. Allow up to 64 MiB for the dense tape
  array plus additional memory for the runtime, compiled code, transition
  arrays and temporary buffers.

## Split a batch across workers

The [source tool](../tools/shards.py) splits a file into independent
groups of rows called shards. Try all four commands locally first.
Choose a new work directory and a new output file. The destination
filesystem for the merged file must support hard links.

```sh
python3 tools/shards.py split examples/batch.txt work --steps 6 --rows 2
python3 tools/shards.py run work 0 --backend python
python3 tools/shards.py run work 1 --backend python
python3 tools/shards.py merge work results.jsonl
```

Here each shard holds two tables. Use the same bbsolver version on all
workers and give each one access to the work directory. Assign distinct
shard numbers starting at 0. Set `--undefined` when splitting and choose
`--backend` and `--batch-size` on each worker.

Retrying a completed shard reuses its results if the checks pass, even
when you request a different backend. Merge after every worker finishes
to restore input order and the original line numbers starting at 1.

Share the work directory only with trusted workers, since anyone who
can read the files can see the tables. The hashes check file integrity,
but cannot authenticate the results or prove a computation correct.

### Run a Slurm job array

From the source directory on a filesystem shared by all nodes, choose
a fresh work directory and output file. This example uses one CPU per
task and needs a [C compiler](native.md) on the workers.

```sh
python3 tools/shards.py split examples/batch.txt cluster-work --steps 6 --rows 2 &&
sbatch --wait --array=0-1%2 --ntasks=1 --cpus-per-task=1 --wrap='python3 tools/shards.py run cluster-work "$SLURM_ARRAY_TASK_ID" --backend c' &&
python3 tools/shards.py merge cluster-work cluster-results.jsonl
```

Use the IDs printed by `split` for the array range. Here `%2` limits
concurrency to two tasks. With `--wait` and `&&`, the merge runs only
after every task succeeds. Add your site's account or partition options
if required. For GPU workers, request one GPU per task with
`--gres=gpu:1` and use `--backend cuda-auto` or `--backend jax-gpu`.

## Compare throughput

```sh
python3 tools/benchmark.py --backends python,c,jax-cpu --size 128 --steps 1024 --batch-size 128 --seed 1729 --repeat 3
```

The table gives rounded times in milliseconds for one 0.5.0rc2 test
on Linux x86-64 with one logical CPU, Python 3.12 and JAX 0.12.1.
Each time is the median of three calls after the first. Every result
matched the Python reference.

| Workload | Executed steps | Python | C | JAX CPU |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 36,935 | 4.0 | 0.25 | 1.2 |
| Scan | 131,072 | 14 | 0.39 | 1.2 |

The benchmark times simulation and collection of the results on
already parsed tables. The first JAX call took about a second here,
so include startup when estimating the cost of a short job.

In a separate test on a host with an NVIDIA L4, single-threaded C
had a lower warm median than JAX GPU in all six trials. Both workloads
ran with three combinations of batch size and step budget, 128 × 1,024,
4,096 × 2,047 and 512 × 16,383. To try these settings, replace
`jax-cpu` with `jax-gpu`, set both `--size` and `--batch-size` to the
first number and use the second for `--steps`.

In a JAX batch, stopped machines keep their place until the longest run
finishes. Compilation, padding and data transfer can outweigh any gains,
especially with small or uneven groups. [Measure your own workload](methods.md#measure-throughput)
before choosing a backend.
