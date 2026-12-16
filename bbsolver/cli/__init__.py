"""Simulate Turing machines, find proofs and replay saved certificates."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from importlib import import_module
from importlib.util import find_spec

from .. import __version__
from .registry import BY_NAME, COMMANDS, GROUPS, Command

_encode = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode


def _suggest(word: str, choices, fallback: str = "") -> str:
    from difflib import get_close_matches

    match = get_close_matches(word, choices, n=1)
    return f"Did you mean '{match[0]}'?" if match else fallback


def _table_shape(text: str) -> bool:
    """Recognize compact rows without interpreting or modifying the table."""
    import re
    from ..labels import INSTRUCTION

    row = re.compile(INSTRUCTION.pattern + "{2,10}")
    return all(row.fullmatch(part) for part in text.split("_"))


class _Parser(argparse.ArgumentParser):
    """Apply the same help and positional syntax to each lazy provider."""

    children = None
    _unknown_flag = None

    def add_subparsers(self, **kwargs):
        self.children = super().add_subparsers(**kwargs)
        return self.children

    def format_help(self):
        from .examples import EXAMPLES

        key = tuple(self.prog.split()[1:])
        if not key or key not in EXAMPLES:
            return super().format_help()
        label = "Example from the source directory" if key in (("batch",), ("deep",)) else "Example"
        lines = "".join(f"  {line}\n" for line in EXAMPLES[key].splitlines())
        return f"{super().format_help()}\n{label}\n{lines}"

    def _parse_optional(self, arg_string):
        # Classify a leading missing instruction as data. Keep the token intact
        # for table validation, certificate binding and error reporting.
        if arg_string.startswith("---") and (
            self.prog == "bbsolver decide"
            or "--base" in self._option_string_actions
            or any(a.dest in ("table", "reference", "candidate") for a in self._get_positional_actions())
        ) and _table_shape(arg_string):
            return None
        # A typo in a required option can otherwise produce only a missing
        # argument error. Let argparse handle abbreviations and validation.
        if arg_string.startswith("--") and self._unknown_flag is None:
            flag = arg_string.partition("=")[0]
            options = self._option_string_actions
            if flag not in options and not any(name.startswith(flag) for name in options):
                self._unknown_flag = flag
        return super()._parse_optional(arg_string)

    def _match_arguments_partial(self, actions, pattern):
        # Older argparse consumes an absent optional FILE before it sees
        # intervening flags in "check TABLE --target 4 FILE". Defer that
        # positional until after the option, as newer Python versions do.
        counts = super()._match_arguments_partial(actions, pattern)
        if counts and counts[-1] == 0 and pattern.startswith("O", sum(counts)):
            counts.pop()
        return counts

    def error(self, message):
        flag = self._unknown_flag
        if flag:
            hint = _suggest(flag, self._option_string_actions)
            if hint:
                if flag not in message:
                    message = f"unknown option {flag!r}"
                message += f". {hint}"
        super().error(message)


def emit(result: object) -> None:
    """Write one complete JSON record, even in a streaming batch."""
    print(_encode(result), flush=True)


def _proof_writer(args):
    from .display import use_human

    if not use_human(args, emit=emit):
        return emit

    from .proof_display import format_proof

    def write(result: object) -> None:
        summary = format_proof(args.mode, result, out=getattr(args, "out", None))
        print(summary, flush=True)

    return write


def _listing(groups: Sequence[str]) -> str:
    titles = {"core": "Run and classify", "traces": "Trace and accelerate",
              "proofs": "Prove behavior", "extensions": "Trace plug-ins"}
    labels = {"c": "C", "c++17": "C++17", "optional-c-cuda-jax": "optional C, CUDA or JAX",
              "optional-c": "optional C", "optional-cpp": "optional C++17",
              "optional-c-cpp": "optional C or C++17"}
    lines = []
    for group in groups:
        lines.append(titles.get(group, group.capitalize()))
        for command in COMMANDS:
            if command.group == group:
                label = labels.get(command.backend)
                suffix = f" [{label}]" if label else ""
                lines.append(f"  {command.name:<17} {command.summary}{suffix}")
        lines.append("")
    return "\n".join(lines)


def _probe_devices() -> dict:
    """Probe devices in a child process because a driver failure can abort Python."""
    import subprocess
    from pathlib import Path

    package_root = Path(__file__).resolve().parents[2]
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from bbsolver.batch import device_info; print(json.dumps(device_info()))")
    flags = ["-B"]
    if sys.flags.isolated:
        flags.append("-I")
    if sys.flags.no_site:
        flags.append("-S")
    try:
        child = subprocess.run([sys.executable, *flags, "-c", code, str(package_root)],
                               cwd=package_root, timeout=30,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True)
        if child.returncode == 0:
            result = json.loads(child.stdout)
            if isinstance(result, dict) and type(result.get("available")) is bool:
                return result
        reason = "JAX device probe failed"
    except subprocess.TimeoutExpired:
        reason = "JAX device probe timed out"
    except (OSError, ValueError):
        reason = "could not read JAX device information"
    return {"available": False, "error": reason}


def _cpu_count() -> int | None:
    """Count the CPUs this process can use, respecting affinity when available."""
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count()
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count()


def _doctor(probe: bool = False) -> dict[str, object]:
    """Report available tools, compiling or initializing devices only on explicit request."""
    from .. import _cbuild

    try:
        present = find_spec("jax") is not None
    except (ValueError, ImportError):
        present = False
    report = {
        "version": __version__,
        "python": sys.version.split()[0],
        "cpus": _cpu_count(),
        "compiler_on_path": _cbuild.have_compiler(),
        "cpp_compiler_on_path": _cbuild.have_cpp_compiler(),
        "jax_on_path": present,
        "pysat_on_path": find_spec("pysat") is not None,
        "native": _cbuild.native_info(probe=probe),
    }
    if probe:
        report["jax"] = _probe_devices() if present else {"available": False, "error": "JAX not installed"}
    return report


def _print_doctor(report: dict) -> None:
    native = report["native"]
    print(f"bbsolver {report['version']}    Python {report['python']}")
    print(f"Platform          {native['platform']} {native['machine']} ({native['bits']}-bit)")
    print(f"Logical CPUs      {report['cpus'] or 'unknown'}")
    if native["disabled"]:
        print("Native tools      disabled")
    else:
        print(f"C compiler        {native['cc'] or 'not found'}")
        print(f"C++ compiler      {native['cxx'] or 'not found'}")
    print(f"JAX package       {'found' if report['jax_on_path'] else 'not found'}")
    if "jax" not in report:
        print("\nUse --probe to test the available tools and devices.")
        return
    print("\nBackend checks")
    for name, status in native["probes"].items():
        print(f"  {name:<16}{status}")
    jax = report["jax"]
    if jax["available"]:
        unit = "device" if jax["count"] == 1 else "devices"
        print(f"  JAX             {jax['platform']} ({jax['count']} {unit})")
        for name in dict.fromkeys(jax["kinds"]):
            print(f"                  {name}")
    else:
        print(f"  JAX             {jax['error']}")


def _root_parser() -> _Parser:
    parser = _Parser(
        prog="bbsolver", usage="%(prog)s COMMAND [OPTIONS]",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  run    score    analyze    search    prove    verify\n\n"
               "  inspect    resume    methods    doctor\n\n"
               "  bbsolver help COMMAND",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--help-all", action="store_true", help="list every method")
    return parser


def _help_parser() -> _Parser:
    parser = _Parser(prog="bbsolver help", description="Show help for a command or action.")
    parser.add_argument("command", nargs="?", metavar="COMMAND", help="method or utility name")
    parser.add_argument("action", nargs="?", metavar="ACTION", help="subcommand, e.g. check")
    return parser


def _info(argv: list[str], *, help_only=False) -> None:
    extra = ("commands", "methods", "doctor", "hardware", "help")
    if argv and argv[0] in extra:
        if help_only and len(argv) > 1:
            _help_parser().error(f"{argv[0]} takes no actions")
        if argv[0] == "help":
            _help_parser().print_help()
            return
        listing = argv[0] in ("commands", "methods")
        description = ("List available methods and their backend requirements." if listing else
                       "Inspect optional backends. Only --probe builds tools or initializes JAX.")
        parser = _Parser(prog=f"bbsolver {argv[0]}", description=description)
        parser.add_argument("--json", action="store_true", help="emit one JSON record")
        if listing:
            parser.add_argument("--group", choices=GROUPS)
        else:
            parser.add_argument("--probe", action="store_true",
                                help="compile and test native tools and query installed JAX devices")
        if help_only:
            parser.print_help()
            return
        args = parser.parse_args(argv[1:])
        if listing:
            groups = (args.group,) if args.group else GROUPS
            if args.json:
                emit({"commands": [c.describe() for c in COMMANDS if c.group in groups]})
            else:
                print(_listing(groups))
        else:
            result = _doctor(args.probe)
            if args.json:
                emit(result)
            else:
                _print_doctor(result)
        return
    parser = _root_parser()
    if argv and (help_only or not argv[0].startswith("-")):
        hint = _suggest(argv[0], [*BY_NAME, *extra], "See 'bbsolver commands'.")
        parser.error(f"unknown command {argv[0]!r}. {hint}")
    if parser.parse_args(argv).help_all:
        print(_listing(GROUPS))
    else:
        parser.print_help()


def _dispatch(command: Command, argv: list[str], *, help_only=False) -> None:
    parser = _Parser(prog="bbsolver")
    modes = parser.add_subparsers(dest="mode", required=True)
    provider = command.provider
    module = import_module(".." + provider.module, __package__)
    getattr(module, provider.register)(modes)
    sub = modes.choices[command.name]
    if not sub.description:
        sub.description = command.summary + "."
    rest = argv[1:]
    defaults = {"mode": command.name}
    # The legacy "search PROFILE --states N" accepts abbreviated options.
    # Leave unknown discovery actions to the normal spelling suggestions.
    if (command.name == "search" and command.sat and not help_only and rest
            and rest[0] not in sub.children.choices and rest[0] not in ("-h", "--help")):
        flags = (arg.partition("=")[0] for arg in rest if arg.startswith("--st"))
        if (any("--states".startswith(flag) for flag in flags)
                or rest[0] in module.profile_names() or rest[0].endswith(".json")):
            rest.insert(0, "synthesize")
    if rest and sub.children and (help_only or not rest[0].startswith("-")):
        action = rest[0]
        choices = sub.children.choices
        if action not in choices:
            hint = _suggest(action, choices, f"See 'bbsolver help {command.name}'.")
            sub.error(f"unknown action {action!r}. {hint}")
        defaults[sub.children.dest] = action
        sub = choices[action]
        rest = rest[1:]
    if provider.proof_output and not sub.children:
        from .display import add_format_flags

        add_format_flags(sub)
    if help_only:
        if rest:
            sub.error(f"{command.name} takes no actions")
        sub.print_help()
        return
    args = sub.parse_args(rest, namespace=argparse.Namespace(**defaults))
    handler = getattr(module, provider.handler)
    if provider.takes_emit:
        handler(args, _proof_writer(args) if provider.proof_output else emit)
    else:
        handler(args)


def main(argv: Sequence[str] | None = None) -> None:
    """Load the provider for the requested command and leave the others untouched."""
    words = list(sys.argv[1:] if argv is None else argv)
    help_only = words[:1] == ["help"]
    if help_only:
        topics = _help_parser().parse_args(words[1:])
        words = [word for word in (topics.command, topics.action) if word is not None]
    command = BY_NAME.get(words[0]) if words else None
    try:
        if command is None:
            _info(words, help_only=help_only)
        else:
            _dispatch(command, words, help_only=help_only)
    except ModuleNotFoundError as exc:
        if not exc.name or exc.name.split(".")[0] != "pysat":
            raise
        print('bbsolver: install SAT support with python -m pip install ".[sat]"', file=sys.stderr)
        raise SystemExit(2) from None
    except MemoryError as exc:
        print(f"bbsolver: {exc or 'memory exhausted'}", file=sys.stderr)
        raise SystemExit(2) from None
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        where = f" {command.name}" if command else ""
        print(f"bbsolver{where}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
