"""List commands for top-level help without importing engines or installed plug-ins."""

from dataclasses import dataclass
from importlib.util import find_spec


@dataclass(frozen=True)
class Provider:
    """One module can register a family of related subcommands."""

    module: str
    register: str = "add_subparser"
    handler: str = "run_cli"
    takes_emit: bool = False
    proof_output: bool = False


@dataclass(frozen=True)
class Command:
    name: str
    group: str
    summary: str
    provider: Provider
    backend: str = "python"
    sat: str = ""

    def describe(self) -> dict[str, str | None]:
        return dict(name=self.name, group=self.group, summary=self.summary, backend=self.backend, sat=self.sat or None)


def _json(module: str, *, plural: bool = False, proof: bool = False) -> Provider:
    return Provider(module, register="add_subparsers" if plural else "add_subparser",
                    takes_emit=True, proof_output=proof)


_DECIDE = Provider("decide", "add_subparsers")
_TRACE = _json("trace_cli", plural=True, proof=True)
_DEEP = _json("deep")
_PLUGINS = _json("proposers", plural=True)
_NORMALIZE = Provider("machine", "add_canonicalize_subparser", "run_canonicalize_cli")

_RESULT = _json("cli.results", plural=True)

COMMANDS = (
    Command("run", "core", "Run one machine on a blank or supplied tape", _json("cli.literal"), "optional-c"),
    Command("score", "core", "Check exact steps, ones and nonblank cells", _RESULT, "optional-c-cpp"),
    Command("analyze", "core", "Investigate one machine or a stream of starts", _RESULT, "optional-c"),
    Command("prove", "core", "Find and check a proof", _RESULT, "optional-c"),
    Command("verify", "core", "Replay a saved result", _RESULT, "optional-cpp"),
    Command("inspect", "core", "Read a saved result", _RESULT),
    Command("resume", "core", "Continue an open result", _RESULT, "optional-c-cpp"),
    Command("canonicalize", "core", "Normalize a table in order of execution", _NORMALIZE),
    Command("batch", "core", "Screen a stream of blank-tape machines", _json("cli.batch"), "optional-c-cuda-jax"),
    Command("decide", "core", "Classify binary machines and save checked proofs", _DECIDE, "c"),
    Command("check-cert", "core", "Replay a saved verdict stream", _DECIDE, "optional-c"),
    Command("deep", "core", "Resume a staged run on a list of machines", _DEEP, "c"),
    Command("selftest", "core", "Run known-answer checks for the native tools", _DEEP, "c"),
    Command("search", "traces", "Screen, rank or vary blank-tape machines", _json("cli.discovery"), "optional-c-cuda-jax"),
    Command("accel", "traces", "Simulate using cached block transitions", _json("accel"), "optional-c"),
    Command("sym-run", "traces", "Explore a tape with symbolic run lengths", _json("symrun")),
    Command("discover-trace", "traces", "Find and verify a binary block trace", _TRACE),
    Command("check-trace", "traces", "Replay a saved binary block trace", _TRACE),
    Command("sweep", "traces", "Replay periodic binary sweeps", _json("cli.sweep", proof=True), "c++17"),
    Command("packed", "traces", "Compress repeated word crossings", _json("cli.packed", proof=True), "c++17"),
    Command("nested", "traces", "Verify nested repeats or an exact live prefix", _json("cli.nested", proof=True)),
    Command("paired", "traces", "Check terminal reads or drift using paired carries", _json("cli.paired", proof=True)),
    Command("reach", "proofs", "Prove first arrival at a signed tape position", _json("cli.reach", proof=True)),
    Command("frontier", "proofs", "Prove perpetual outward motion", _json("cli.frontier", proof=True)),
    Command("crossing", "proofs", "Prove growth or a local rewrite from edge histories", _json("cli.crossing", proof=True)),
    Command("countdown", "proofs", "Check binary countdowns over a larger alphabet", _json("cli.countdown", proof=True)),
    Command("guard", "proofs", "Check delayed tests or event times on blank tape", _json("cli.guard", proof=True)),
    Command("sync", "proofs", "Match finite landmarks or join blank starts", _json("cli.sync", proof=True)),
    Command("plugins", "extensions", "List trace proposers without running them", _PLUGINS),
    Command("propose", "extensions", "Run one trusted proposer and verify its trace", _PLUGINS),
)

BASE_COMMANDS = COMMANDS

if find_spec(__package__ + ".extra") is not None:
    from .extra import extend

    COMMANDS = extend(COMMANDS)

GROUPS = tuple(dict.fromkeys(command.group for command in COMMANDS))
BY_NAME = {command.name: command for command in COMMANDS}
