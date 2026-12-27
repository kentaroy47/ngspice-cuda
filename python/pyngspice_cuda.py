"""pyngspice_cuda — Zero-parse in-process Python API for ngspice-cuda (libngspice.so).

Loads large post-layout R+C+CC PEX netlists and PDKs once in memory, then runs
repeated `alter` / `altermod` / `alterparam` / `set_temp` / `tran` / `ac` / `noise`
sweeps with zero subprocess launch overhead, zero disk I/O, and direct NumPy vector
readback from C memory.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import multiprocessing as _mp
import multiprocessing.connection as _mp_conn
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

# Prevent Intel libiomp5 (bundled in MKL/Conda/EDA NumPy builds) from asserting
# in pthread_atfork when NgspiceCudaPool spawns workers alongside GNU libgomp.
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional fallback without numpy
    _np = None

__all__ = [
    "NgspiceError",
    "NgspiceCudaSession",
    "NgspiceCudaPool",
    "NgspiceTaskResult",
    "find_libngspice",
]
__version__ = "1.4.0"

# Upstream src/sharedspice.c:runc() copies commands into a fixed 1024-byte stack buffer
# via strncpy(buf, command, 1024) without forcing buf[1023] = '\0'.
_MAX_CMD_BYTES = 1022

# Characters that ngspice's nutmeg lexer (src/frontend/lexical.c) treats specially.
_NUTMEG_SPECIAL_RE = re.compile(r"[\s;&$~*?\[\]()<>'\"\\`|]")

# Error markers emitted on stdout/stderr by libngspice even when ngSpice_Command() returns 0.
_CMD_ERROR_SUBSTRINGS = (
    "stderr error:",
    "simulation interrupted due to error",
    "cannot alter parameters",
    "command 'alterparam' ignored",
    "simulation(s) aborted",
    "simulation aborted",
)


class NgspiceError(RuntimeError):
    """Raised when libngspice reports a command failure, analysis abort, or fatal exit."""


class _NgComplex(ctypes.Structure):
    _fields_ = [("cx_real", ctypes.c_double), ("cx_imag", ctypes.c_double)]


class _VectorInfo(ctypes.Structure):
    _fields_ = [
        ("v_name", ctypes.c_char_p),
        ("v_type", ctypes.c_int),
        ("v_flags", ctypes.c_short),
        ("v_realdata", ctypes.POINTER(ctypes.c_double)),
        ("v_compdata", ctypes.POINTER(_NgComplex)),
        ("v_length", ctypes.c_int),
    ]


_SEND_CHAR_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
_SEND_STAT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
_CTRL_EXIT_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p
)
_BG_RUN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p)


# Module-level immortal trampolines so C function pointers registered once with
# ngSpice_Init() never dangle across session recreation or Python shutdown.
def _tramp_char(msg: bytes, ident: int, user: Any) -> int:
    sess = NgspiceCudaSession._active_session
    if sess is not None:
        return sess._handle_char(msg, ident, user)
    return 0


def _tramp_stat(msg: bytes, ident: int, user: Any) -> int:
    sess = NgspiceCudaSession._active_session
    if sess is not None:
        return sess._handle_stat(msg, ident, user)
    return 0


def _tramp_exit(status: int, immediate: bool, quit_exit: bool, ident: int, user: Any) -> int:
    sess = NgspiceCudaSession._active_session
    if sess is not None:
        return sess._handle_exit(status, immediate, quit_exit, ident, user)
    return int(status)


def _tramp_bg(running: bool, ident: int, user: Any) -> int:
    sess = NgspiceCudaSession._active_session
    if sess is not None:
        return sess._handle_bg(running, ident, user)
    return 0


_IMMORTAL_CB_CHAR = _SEND_CHAR_CB(_tramp_char)
_IMMORTAL_CB_STAT = _SEND_STAT_CB(_tramp_stat)
_IMMORTAL_CB_EXIT = _CTRL_EXIT_CB(_tramp_exit)
_IMMORTAL_CB_BG = _BG_RUN_CB(_tramp_bg)


def find_libngspice(explicit_path: Optional[Union[str, os.PathLike]] = None) -> str:
    """Locate libngspice.so (explicit path -> $NGSPICE_LIB -> repo install/lib -> system)."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_lib = os.environ.get("NGSPICE_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("install/lib/libngspice.so", "install/lib64/libngspice.so", "install/lib/libngspice.so.0"):
        candidates.append(repo_root / rel)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    sys_lib = ctypes.util.find_library("ngspice")
    if sys_lib:
        return sys_lib
    for name in ("libngspice.so", "libngspice.so.0"):
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            continue
    raise FileNotFoundError(
        "Could not locate libngspice.so. Build with ./scripts/build_ngspice_cuda.sh "
        "(BUILD_SHARED=1) or set NGSPICE_LIB=/path/to/libngspice.so."
    )


def _format_value(val: Union[int, float, str]) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return f"{val:.15g}"
    return str(val)


def _quote_source_path(p_str: str) -> str:
    if "\n" in p_str or "\r" in p_str or "\x00" in p_str:
        raise ValueError(f"Netlist path contains illegal control characters: {p_str!r}")
    if _NUTMEG_SPECIAL_RE.search(p_str):
        # Nutmeg strips single quotes cleanly (unlike double quotes, which are kept literally).
        escaped = p_str.replace("'", "'\\''")
        return f"'{escaped}'"
    return p_str


class NgspiceCudaSession:
    """In-process ngspice-cuda session backed by libngspice.so.

    Because upstream libngspice maintains process-global state, at most one active
    session may exist per process at a time. Call `close()` (or exit the `with`
    context) before creating a new session, reuse one session via `remcirc()` /
    `alter()`, or spawn separate worker processes for multi-process concurrency.
    """

    _loaded_lib: Optional[ctypes.CDLL] = None
    _loaded_path: Optional[str] = None
    _initialized: bool = False
    _init_cwd: Optional[Path] = None
    _active_session: Optional["NgspiceCudaSession"] = None

    def __init__(
        self,
        lib_path: Optional[Union[str, os.PathLike]] = None,
        *,
        preset: Optional[str] = "moderate",
        use_gpu: bool = True,
        omp_threads: Optional[int] = None,
        verbose: bool = False,
        dedup_models: bool = True,
        ngbehavior: Optional[str] = None,
        nomodcheck: bool = False,
        init_cmds: Optional[Sequence[str]] = None,
        nospinit: bool = False,
        nospiceinit: bool = False,
        env: Optional[Dict[str, str]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        log_capacity: int = 4096,
    ) -> None:
        if (
            NgspiceCudaSession._active_session is not None
            and not NgspiceCudaSession._active_session._closed
        ):
            raise NgspiceError(
                "An active NgspiceCudaSession already exists in this process; "
                "close() it first or reuse it via remcirc()/alter()."
            )

        self._on_log = on_log
        self._logs: deque[str] = deque(maxlen=max(64, int(log_capacity)))
        self._log_seq: int = 0
        self._last_status: str = ""
        self._bg_running: bool = False
        self._fatal_exit: Optional[int] = None
        self._circuit_loaded: bool = False
        self._nospiceinit: bool = bool(nospiceinit)
        self._closed: bool = False

        # Configure process environment before ngSpice_Init / first setup
        # Clear sticky v1.2 transient-noise / hybrid-mem keys from any prior session in this process
        for _stale in (
            "NGSPICE_CUDSS_TRANNOISE",
            "NGSPICE_CUDSS_TRANNOISE_FMAX",
            "NGSPICE_CUDSS_TRANNOISE_FMIN",
            "NGSPICE_CUDSS_TRANNOISE_SEED",
            "NGSPICE_CUDSS_TRANNOISE_SCALE",
            "NGSPICE_CUDSS_TRANNOISE_TSTART",
            "NGSPICE_CUDSS_TRANNOISE_DEVICES",
            "NGSPICE_CUDSS_TRANNOISE_MAXSTEP",
            "NGSPICE_CUDSS_HYBRID_MEM",
            "NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB",
        ):
            if not (env and _stale in env):
                os.environ.pop(_stale, None)
        os.environ["NGSPICE_CUDSS"] = "1" if use_gpu else "0"
        if preset is not None:
            os.environ["NGSPICE_CUDSS_PRESET"] = str(preset)
        if omp_threads is not None:
            os.environ["OMP_NUM_THREADS"] = str(int(omp_threads))
        os.environ["NGSPICE_CUDSS_VERBOSE"] = "1" if verbose else "0"
        os.environ["NGSPICE_CUDSS_DEDUP_MODELS"] = "1" if dedup_models else "0"
        if env:
            for k, v in env.items():
                os.environ[str(k)] = str(v)

        resolved = find_libngspice(lib_path)
        if NgspiceCudaSession._loaded_lib is None:
            lib = ctypes.CDLL(resolved, mode=ctypes.RTLD_GLOBAL)
            self._bind_symbols(lib)
            NgspiceCudaSession._loaded_lib = lib
            NgspiceCudaSession._loaded_path = resolved
        elif lib_path is not None and os.path.realpath(str(lib_path)) != os.path.realpath(
            NgspiceCudaSession._loaded_path or ""
        ):
            raise NgspiceError(
                f"libngspice is already loaded from {NgspiceCudaSession._loaded_path}; "
                "use a separate process to load a different shared library."
            )

        self._lib = NgspiceCudaSession._loaded_lib
        self.lib_path = NgspiceCudaSession._loaded_path or resolved
        NgspiceCudaSession._active_session = self

        try:
            # ngSpice_Init() is non-idempotent in upstream ngspice (re-calls pthread_mutex_init),
            # so call it strictly once per process using immortal module-level trampolines.
            if not NgspiceCudaSession._initialized:
                if nospinit and hasattr(self._lib, "ngSpice_nospinit"):
                    self._lib.ngSpice_nospinit()
                if nospiceinit and hasattr(self._lib, "ngSpice_nospiceinit"):
                    self._lib.ngSpice_nospiceinit()
                rc = self._lib.ngSpice_Init(
                    _IMMORTAL_CB_CHAR,
                    _IMMORTAL_CB_STAT,
                    _IMMORTAL_CB_EXIT,
                    None,
                    None,
                    _IMMORTAL_CB_BG,
                    None,
                )
                if rc != 0:
                    raise NgspiceError(f"ngSpice_Init() failed with code {rc}")
                NgspiceCudaSession._initialized = True
                NgspiceCudaSession._init_cwd = Path.cwd().resolve()

            self._reload_env()
            self.cmd("set noaskquit")
            self.cmd("set nomoremode")
            if omp_threads is not None:
                self.cmd(f"set num_threads={int(omp_threads)}")
            if ngbehavior:
                self.cmd(f"set ngbehavior={ngbehavior}")
            if nomodcheck:
                self.cmd("set ng_nomodcheck")
            if init_cmds:
                for ic in init_cmds:
                    self.cmd(str(ic))
        except Exception:
            self._closed = True
            NgspiceCudaSession._active_session = None
            raise

    @staticmethod
    def _bind_symbols(lib: ctypes.CDLL) -> None:
        lib.ngSpice_Init.argtypes = [
            _SEND_CHAR_CB,
            _SEND_STAT_CB,
            _CTRL_EXIT_CB,
            ctypes.c_void_p,
            ctypes.c_void_p,
            _BG_RUN_CB,
            ctypes.c_void_p,
        ]
        lib.ngSpice_Init.restype = ctypes.c_int

        lib.ngSpice_Command.argtypes = [ctypes.c_char_p]
        lib.ngSpice_Command.restype = ctypes.c_int

        lib.ngSpice_Circ.argtypes = [ctypes.POINTER(ctypes.c_char_p)]
        lib.ngSpice_Circ.restype = ctypes.c_int

        lib.ngGet_Vec_Info.argtypes = [ctypes.c_char_p]
        lib.ngGet_Vec_Info.restype = ctypes.POINTER(_VectorInfo)

        lib.ngSpice_CurPlot.argtypes = []
        lib.ngSpice_CurPlot.restype = ctypes.c_char_p

        lib.ngSpice_AllPlots.argtypes = []
        lib.ngSpice_AllPlots.restype = ctypes.POINTER(ctypes.c_char_p)

        lib.ngSpice_AllVecs.argtypes = [ctypes.c_char_p]
        lib.ngSpice_AllVecs.restype = ctypes.POINTER(ctypes.c_char_p)

        if hasattr(lib, "ngSpice_Reset"):
            lib.ngSpice_Reset.argtypes = []
            lib.ngSpice_Reset.restype = ctypes.c_int

        if hasattr(lib, "ngSpice_nospinit"):
            lib.ngSpice_nospinit.argtypes = []
            lib.ngSpice_nospinit.restype = ctypes.c_int

        if hasattr(lib, "ngSpice_nospiceinit"):
            lib.ngSpice_nospiceinit.argtypes = []
            lib.ngSpice_nospiceinit.restype = ctypes.c_int

        if hasattr(lib, "ngspice_cudss_reload_env"):
            lib.ngspice_cudss_reload_env.argtypes = []
            lib.ngspice_cudss_reload_env.restype = None

    # ---- Callbacks ---------------------------------------------------------
    def _handle_char(self, msg: bytes, _ident: int, _user: Any) -> int:
        if msg:
            text = msg.decode("utf-8", errors="replace")
            self._logs.append(text)
            self._log_seq += 1
            if self._on_log is not None:
                self._on_log(text)
        return 0

    def _handle_stat(self, msg: bytes, _ident: int, _user: Any) -> int:
        if msg:
            self._last_status = msg.decode("utf-8", errors="replace")
        return 0

    def _handle_exit(
        self, status: int, _immediate: bool, _quit_exit: bool, _ident: int, _user: Any
    ) -> int:
        self._fatal_exit = int(status)
        return int(status)

    def _handle_bg(self, running: bool, _ident: int, _user: Any) -> int:
        self._bg_running = bool(running)
        return 0

    def _reload_env(self) -> None:
        if hasattr(self._lib, "ngspice_cudss_reload_env"):
            self._lib.ngspice_cudss_reload_env()

    def _require_open(self) -> None:
        if self._closed:
            raise NgspiceError("NgspiceCudaSession has been closed.")

    def _require_circuit(self, op: str) -> None:
        self._require_open()
        if not self._circuit_loaded:
            raise NgspiceError(f"Cannot run {op}: no circuit is currently loaded.")

    def _new_logs_since(self, start_seq: int) -> List[str]:
        n_new = self._log_seq - start_seq
        if n_new <= 0:
            return []
        if n_new >= len(self._logs):
            return list(self._logs)
        return list(self._logs)[-n_new:]

    def _check_fatal(self, context: str) -> None:
        if self._fatal_exit is not None:
            code = self._fatal_exit
            self._fatal_exit = None
            tail = "\n".join(list(self._logs)[-12:])
            raise NgspiceError(f"ngspice exited during {context} (status={code}):\n{tail}")

    def _check_log_errors(self, context: str, new_lines: List[str]) -> None:
        for ln in new_lines:
            lo = ln.lower()
            if any(marker in lo for marker in _CMD_ERROR_SUBSTRINGS):
                raise NgspiceError(f"{context} failed:\n" + "\n".join(new_lines[-12:]))

    # ---- Context manager & log inspection ----------------------------------
    def __enter__(self) -> "NgspiceCudaSession":
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def logs(self) -> List[str]:
        return list(self._logs)

    @property
    def log_seq(self) -> int:
        return self._log_seq

    def logs_since(self, seq: int) -> List[str]:
        """Return log lines emitted since a previous `sim.log_seq` snapshot."""
        return self._new_logs_since(seq)

    def clear_logs(self) -> None:
        self._logs.clear()

    def close(self) -> None:
        """Release active circuit & plots so GPU VRAM and host memory are freed."""
        if self._closed:
            return
        try:
            if self._circuit_loaded:
                self.remcirc()
            self.destroy_plots()
        except NgspiceError:
            pass
        finally:
            self._closed = True
            if NgspiceCudaSession._active_session is self:
                NgspiceCudaSession._active_session = None

    # ---- Command & Circuit Loading -----------------------------------------
    def cmd(self, command: str) -> int:
        """Execute a single ngspice interactive/control command synchronously."""
        self._require_open()
        encoded = command.encode("utf-8")
        if len(encoded) > _MAX_CMD_BYTES:
            raise ValueError(
                f"ngspice command length ({len(encoded)} bytes) exceeds libngspice's "
                f"{_MAX_CMD_BYTES}-byte command buffer limit."
            )
        self._fatal_exit = None
        rc = self._lib.ngSpice_Command(encoded)
        self._check_fatal(f"cmd({command!r})")
        if rc != 0:
            tail = "\n".join(list(self._logs)[-10:])
            raise NgspiceError(f"Command {command!r} failed (rc={rc}):\n{tail}")
        return rc

    def _cmd_checked(self, command: str) -> List[str]:
        start_seq = self._log_seq
        self.cmd(command)
        new_lines = self._new_logs_since(start_seq)
        self._check_log_errors(f"Command {command!r}", new_lines)
        return new_lines

    def source(
        self,
        netlist_path: Union[str, os.PathLike],
        *,
        load_local_spiceinit: bool = False,
    ) -> float:
        """Parse and load a SPICE netlist file once (returns wall time in seconds).

        When `load_local_spiceinit=True`, executes any `set`/`option`/`osdi` directives
        found in a `.spiceinit` file located alongside `netlist_path` before sourcing
        the netlist (useful for PDK decks relying on `set ngbehavior=hsa` / `ng_nomodcheck`
        when Python is launched from a different working directory).
        """
        self._require_open()
        p = Path(netlist_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Netlist not found: {p}")
        if load_local_spiceinit:
            local_init = p.parent / ".spiceinit"
            already_loaded = (
                not self._nospiceinit
                and NgspiceCudaSession._init_cwd is not None
                and p.parent == NgspiceCudaSession._init_cwd
            )
            if local_init.is_file() and not already_loaded:
                prev_cwd = os.getcwd()
                try:
                    os.chdir(p.parent)
                    for raw in local_init.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = raw.strip()
                        if not ln or ln.startswith("*") or ln.startswith("#") or ln.startswith(";"):
                            continue
                        self._cmd_checked(ln)
                finally:
                    os.chdir(prev_cwd)
        cmd_str = f"source {_quote_source_path(str(p))}"
        t0 = time.perf_counter()
        self._cmd_checked(cmd_str)
        self._circuit_loaded = True
        return time.perf_counter() - t0

    def load_netlist(self, netlist: Union[str, Sequence[str]]) -> float:
        """Load a netlist directly from an in-memory string or sequence of lines."""
        self._require_open()
        lines = netlist.splitlines() if isinstance(netlist, str) else list(netlist)
        if not lines:
            raise ValueError("Netlist is empty.")
        cleaned = [ln.rstrip("\r\n") for ln in lines]
        if not any(ln.strip().lower() == ".end" for ln in cleaned):
            cleaned.append(".end")
        arr_t = ctypes.c_char_p * (len(cleaned) + 1)
        c_lines = arr_t(*[ln.encode("utf-8") for ln in cleaned], None)
        self._fatal_exit = None
        start_seq = self._log_seq
        t0 = time.perf_counter()
        rc = self._lib.ngSpice_Circ(c_lines)
        dt = time.perf_counter() - t0
        self._check_fatal("load_netlist()")
        new_lines = self._new_logs_since(start_seq)
        if rc != 0:
            raise NgspiceError(f"ngSpice_Circ() failed (rc={rc}):\n" + "\n".join(new_lines[-12:]))
        self._check_log_errors("load_netlist()", new_lines)
        self._circuit_loaded = True
        return dt

    def remcirc(self) -> None:
        """Remove the current circuit and free its KLU/cuDSS GPU context."""
        self._require_open()
        self.cmd("remcirc")
        self._circuit_loaded = False

    def reset(self) -> None:
        """Reload the circuit from its parsed deck (`reset`).

        Note: In ngspice, `reset` re-instantiates the circuit from `mc_deck`
        (required after `alterparam`), which discards prior `alter`/`altermod`/
        `set_temp` mutations. Switching presets or GPU mode via `set_preset()`/
        `set_gpu()` does NOT require `reset()` — the next analysis automatically
        re-runs `CKTunsetup`/`CKTsetup` in memory with zero netlist re-parse.
        """
        self._require_circuit("reset()")
        self._reload_env()
        self._cmd_checked("reset")

    def destroy_plots(self) -> None:
        """Free all accumulated simulation plots in memory."""
        self._require_open()
        self.cmd("destroy all")

    # ---- Runtime Preset / Environment Control ------------------------------
    def set_env(self, name: str, value: Optional[str], *, reset: bool = False) -> None:
        """Update an NGSPICE_CUDSS_* environment variable and refresh cached flags.

        The updated setting takes effect automatically on the next analysis
        (`op`/`tran`/`ac`/`noise`) without re-parsing the netlist. Pass `reset=True`
        only if you explicitly want to reload the circuit from `mc_deck`.
        """
        self._require_open()
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(value)
        self._reload_env()
        if reset and self._circuit_loaded:
            self.reset()

    def set_preset(self, preset: str, *, reset: bool = False) -> None:
        """Switch accuracy preset ('conservative' | 'moderate' | 'liberal') in-process.

        Takes effect automatically on the next analysis with zero netlist re-parse
        while preserving prior `alter()` / `altermod()` / `set_temp()` mutations.
        """
        self.set_env("NGSPICE_CUDSS_PRESET", preset, reset=reset)

    def set_gpu(self, enabled: bool, *, reset: bool = False) -> None:
        """Enable or disable GPU cuDSS acceleration in-process (zero netlist re-parse)."""
        self.set_env("NGSPICE_CUDSS", "1" if enabled else "0", reset=reset)

    def set_trannoise(
        self,
        enabled: bool = True,
        *,
        fmax: Optional[Union[float, str]] = None,
        fmin: Optional[Union[float, str]] = None,
        seed: Optional[int] = None,
        scale: Optional[float] = None,
        tstart: Optional[Union[float, str]] = None,
        devices: Optional[str] = None,
        clamp_maxstep: Optional[bool] = None,
        reset: bool = False,
    ) -> None:
        """Configure automatic GPU/CPU transient noise (`NGSPICE_CUDSS_TRANNOISE`) in-process.

        Updates noise parameters cleanly without re-parsing the netlist, enabling
        zero-parse Monte-Carlo transient noise sweeps across seeds.

        Args:
            enabled: Enable or disable transient noise injection on subsequent `.tran` runs.
            fmax: Maximum noise bandwidth in Hz (or SPICE suffix string like '5G');
                  sets PWL noise sample spacing `dt_n = 1 / (2 * fmax)`.
            fmin: Optional lower cutoff Hz for 1/f flicker noise (0 = white noise only).
            seed: 64-bit deterministic RNG seed for independent noise realizations.
            scale: Noise amplitude scale factor (1.0 = physical, 0.0 = noiseless check).
            tstart: Start time [s] for noise injection (default 0.0).
            devices: Comma-separated subset of 'all', 'res', 'mos', 'osdi'.
            clamp_maxstep: Clamp `CKTmaxStep <= 0.25 / fmax` for Nyquist resolution (default True).
            reset: Force `reset()` from `mc_deck` (normally unnecessary).
        """
        self._require_open()
        if isinstance(fmax, (int, float)) and fmax <= 0:
            raise ValueError(f"fmax must be > 0, got {fmax}")
        if isinstance(fmin, (int, float)) and fmin < 0:
            raise ValueError(f"fmin must be >= 0, got {fmin}")
        if (
            isinstance(fmin, (int, float))
            and isinstance(fmax, (int, float))
            and fmin > 0
            and fmin >= fmax
        ):
            raise ValueError(f"fmin ({fmin}) must be strictly less than fmax ({fmax})")
        if scale is not None and scale < 0:
            raise ValueError(f"scale must be >= 0, got {scale}")
        if isinstance(tstart, (int, float)) and tstart < 0:
            raise ValueError(f"tstart must be >= 0, got {tstart}")

        os.environ["NGSPICE_CUDSS_TRANNOISE"] = "1" if enabled else "0"
        if fmax is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_FMAX"] = _format_value(fmax)
        if fmin is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_FMIN"] = _format_value(fmin)
        if seed is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_SEED"] = str(int(seed))
        if scale is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_SCALE"] = _format_value(scale)
        if tstart is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_TSTART"] = _format_value(tstart)
        if devices is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_DEVICES"] = str(devices)
        if clamp_maxstep is not None:
            os.environ["NGSPICE_CUDSS_TRANNOISE_MAXSTEP"] = "1" if clamp_maxstep else "0"
        self._reload_env()
        if reset and self._circuit_loaded:
            self.reset()

    def set_hybrid_mem(
        self,
        enabled: bool = True,
        limit_mb: Optional[int] = None,
        *,
        reset: bool = False,
    ) -> None:
        """Enable cuDSS Hybrid GPU+Host memory mode (`NGSPICE_CUDSS_HYBRID_MEM`).

        Allows huge PEX matrices whose LU factors exceed GPU VRAM to spill cleanly
        into pinned host RAM instead of throwing OOM. Pass `limit_mb=None` or `0`
        to let cuDSS auto-manage device VRAM usage.
        """
        self._require_open()
        if limit_mb is not None and int(limit_mb) < 0:
            raise ValueError(f"limit_mb must be >= 0, got {limit_mb}")
        os.environ["NGSPICE_CUDSS_HYBRID_MEM"] = "1" if enabled else "0"
        if not enabled or limit_mb is None or int(limit_mb) <= 0:
            os.environ.pop("NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB", None)
        else:
            os.environ["NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB"] = str(int(limit_mb))
        self._reload_env()
        if reset and self._circuit_loaded:
            self.reset()

    def _run_analysis(self, command: str) -> float:
        self._require_circuit(command)
        start_seq = self._log_seq
        t0 = time.perf_counter()
        self.cmd(command)
        dt = time.perf_counter() - t0
        new_lines = self._new_logs_since(start_seq)
        self._check_log_errors(f"Analysis {command!r}", new_lines)
        return dt

    # ---- In-Process Parameter & Corner Mutation (Zero Re-Parse) ------------
    def alter(
        self,
        device: str,
        value: Optional[Union[int, float, str]] = None,
        **params: Union[int, float, str],
    ) -> None:
        """Alter a device value or instance parameter(s) in memory (zero re-parse).

        Examples:
            sim.alter("vdd", 1.65)
            sim.alter("r1", 500)
            sim.alter("xdac[3].m1", w=2e-6, l=150e-9)
            sim.alter("vdd", pwl="[ 0 0 0.5n 1.62 ]")
        """
        self._require_circuit("alter()")
        if value is None and not params:
            raise ValueError("alter() requires either `value` or at least one keyword parameter.")
        dev = device.lower()
        if value is not None:
            self._cmd_checked(f"alter {dev} = {_format_value(value)}")
        for k, v in params.items():
            # Use `alter <dev> <param> = <val>` rather than `@dev[param]` so bus-indexed
            # subcircuit device names like `xdac[3].m1` parse cleanly in device.c.
            self._cmd_checked(f"alter {dev} {k.lower()} = {_format_value(v)}")

    def altermod(self, model: str, **params: Union[int, float, str]) -> None:
        """Alter one or more model parameters in memory (zero re-parse).

        Note: If altering individual subcircuit-scoped `.model` copies in a netlist
        with >32 identical subcircuit models, construct the session with
        `dedup_models=False` (or `NGSPICE_CUDSS_DEDUP_MODELS=0`) before `source()`.
        """
        self._require_circuit("altermod()")
        if not params:
            raise ValueError("altermod() requires at least one keyword parameter.")
        mod = model.lower()
        # Upstream com_altermod accepts a single `param = value` per invocation.
        for k, v in params.items():
            self._cmd_checked(f"altermod {mod} {k.lower()} = {_format_value(v)}")

    def alterparam(self, name: str, value: Union[int, float, str], *, reset: bool = True) -> None:
        """Alter a `.param` value (automatically runs `reset` unless `reset=False`)."""
        self._require_circuit("alterparam()")
        self._cmd_checked(f"alterparam {name.lower()}={_format_value(value)}")
        if reset and self._circuit_loaded:
            self.reset()

    def set_temp(self, temp_c: float) -> None:
        """Set simulation temperature [deg C] for subsequent analyses (zero re-parse)."""
        self._require_circuit("set_temp()")
        self._cmd_checked(f"option temp={_format_value(temp_c)}")

    # ---- Analyses ----------------------------------------------------------
    def op(self) -> float:
        """Run DC operating point (`.op`). Returns wall time in seconds."""
        return self._run_analysis("op")

    def dc(
        self,
        src: str,
        start: Union[float, str],
        stop: Union[float, str],
        step: Union[float, str],
        *,
        src2: Optional[str] = None,
        start2: Optional[Union[float, str]] = None,
        stop2: Optional[Union[float, str]] = None,
        step2: Optional[Union[float, str]] = None,
    ) -> float:
        """Run DC transfer curve sweep (`dc src start stop step [src2 start2 stop2 step2]`).

        Uses Tier-1 GPU pre-stamped linear RLCK matrices and Exact-Newton Woodbury/GMRES
        reuse across sweep points when GPU acceleration is active.
        Returns wall time in seconds.
        """
        def _check_dc_src(tok: str, label: str) -> str:
            s = str(tok).strip()
            if not s or any(ch.isspace() or ch in ";\n\r\x00'\"`$" for ch in s):
                raise ValueError(f"Invalid {label} token for dc(): {tok!r}")
            return s.lower()

        args = [
            "dc",
            _check_dc_src(src, "src"),
            _format_value(start),
            _format_value(stop),
            _format_value(step),
        ]
        if src2 is not None:
            if start2 is None or stop2 is None or step2 is None:
                raise ValueError("start2, stop2, and step2 are all required when src2 is set")
            args.extend([
                _check_dc_src(src2, "src2"),
                _format_value(start2),
                _format_value(stop2),
                _format_value(step2),
            ])
        return self._run_analysis(" ".join(args))

    def tran(
        self,
        tstep: Union[float, str],
        tstop: Union[float, str],
        *,
        tstart: Union[float, str] = 0,
        tmax: Optional[Union[float, str]] = None,
        uic: bool = False,
    ) -> float:
        """Run transient analysis (`tran`). Returns wall time in seconds."""
        args = ["tran", _format_value(tstep), _format_value(tstop)]
        if tmax is not None:
            args.extend([_format_value(tstart), _format_value(tmax)])
        elif tstart not in (0, 0.0, "0"):
            args.append(_format_value(tstart))
        if uic:
            args.append("uic")
        return self._run_analysis(" ".join(args))

    def ac(
        self,
        variation: str,
        points: int,
        fstart: Union[float, str],
        fstop: Union[float, str],
    ) -> float:
        """Run small-signal AC sweep (`ac dec|oct|lin ...`). Returns wall time in seconds."""
        return self._run_analysis(
            f"ac {variation.lower()} {int(points)} {_format_value(fstart)} {_format_value(fstop)}"
        )

    def sp(
        self,
        variation: str,
        points: int,
        fstart: Union[float, str],
        fstop: Union[float, str],
        *,
        do_noise: bool = False,
    ) -> float:
        """Run RF S-parameter sweep (`sp dec|oct|lin ... [donoise]`). Returns wall time in seconds.

        When `do_noise=True`, computes full RF noise correlation matrix `Cy`, noise figure
        (`NF`, `NFmin`), equivalent noise resistance `Rn`, and optimum reflection `SOpt`
        using GPU Multi-RHS Uniform-Batch forward + adjoint solves when enabled.
        """
        return self._run_analysis(
            f"sp {variation.lower()} {int(points)} {_format_value(fstart)} {_format_value(fstop)} "
            f"{1 if do_noise else 0}"
        )

    def noise(
        self,
        output: str,
        refsrc: str,
        variation: str,
        points: int,
        fstart: Union[float, str],
        fstop: Union[float, str],
        *,
        pts_per_summary: Optional[int] = None,
    ) -> float:
        """Run broadband noise analysis (`noise`). Returns wall time in seconds.

        Note: ngspice creates two plots per `.noise` run (`noiseK` spectrum and
        `noise(K+1)` integrated summary). Use `latest_noise_spectrum_plot()` or
        `sim.vector("onoise_spectrum", plot=...)` to read the spectrum cleanly.
        """
        cmd = (
            f"noise {output.lower()} {refsrc.lower()} {variation.lower()} {int(points)} "
            f"{_format_value(fstart)} {_format_value(fstop)}"
        )
        if pts_per_summary is not None:
            cmd += f" {int(pts_per_summary)}"
        return self._run_analysis(cmd)

    def latest_noise_spectrum_plot(self) -> str:
        """Return the plot name of the most recent `.noise` spectrum plot."""
        for pname in self.plots():
            if pname.startswith("noise") and "onoise_spectrum" in self.vector_names(pname):
                return pname
        raise KeyError("No noise spectrum plot found.")

    # ---- Direct Zero-File Vector Readback ----------------------------------
    def current_plot(self) -> str:
        self._require_open()
        name = self._lib.ngSpice_CurPlot()
        return name.decode("utf-8") if name else ""

    def plots(self) -> List[str]:
        self._require_open()
        ptr = self._lib.ngSpice_AllPlots()
        if not ptr:
            return []
        out: List[str] = []
        i = 0
        while ptr[i]:
            out.append(ptr[i].decode("utf-8"))
            i += 1
        return out

    def vector_names(self, plot: Optional[str] = None) -> List[str]:
        self._require_open()
        pname = (plot or self.current_plot()).encode("utf-8")
        ptr = self._lib.ngSpice_AllVecs(pname)
        if not ptr:
            return []
        out: List[str] = []
        i = 0
        while ptr[i]:
            out.append(ptr[i].decode("utf-8"))
            i += 1
        return out

    def vector(self, name: str, *, plot: Optional[str] = None) -> Any:
        """Read a simulation vector directly from C memory as a NumPy ndarray (copy)."""
        self._require_open()
        query = f"{plot}.{name}" if plot else name
        info_ptr = self._lib.ngGet_Vec_Info(query.encode("utf-8"))
        if not info_ptr and name.lower().startswith("v(") and name.endswith(")"):
            bare = name[2:-1]
            query2 = f"{plot}.{bare}" if plot else bare
            info_ptr = self._lib.ngGet_Vec_Info(query2.encode("utf-8"))
        if not info_ptr:
            raise KeyError(f"Vector {query!r} not found in plot {plot or self.current_plot()!r}")
        info = info_ptr.contents
        n = int(info.v_length)
        if n <= 0:
            if _np is not None:
                return _np.empty(0, dtype=_np.complex128 if info.v_compdata else _np.float64)
            return []
        if info.v_realdata:
            if _np is not None:
                arr = _np.ctypeslib.as_array(info.v_realdata, shape=(n,))
                return _np.array(arr, dtype=_np.float64, copy=True)
            return [float(info.v_realdata[i]) for i in range(n)]
        if info.v_compdata:
            if _np is not None:
                buf = ctypes.cast(info.v_compdata, ctypes.POINTER(ctypes.c_double))
                raw = _np.ctypeslib.as_array(buf, shape=(2 * n,))
                return raw.view(_np.complex128).copy()
            return [complex(info.v_compdata[i].cx_real, info.v_compdata[i].cx_imag) for i in range(n)]
        return _np.empty(0, dtype=_np.float64) if _np is not None else []

    def vectors(
        self,
        names: Optional[Iterable[str]] = None,
        *,
        plot: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read multiple simulation vectors (or all vectors in `plot`) as a dict."""
        target = list(names) if names is not None else self.vector_names(plot)
        return {n: self.vector(n, plot=plot) for n in target}


# ============================================================================
# v1.3.0: Multi-GPU / Multi-Worker Zero-Parse Pool (`NgspiceCudaPool`)
# ============================================================================


@dataclass
class NgspiceTaskResult:
    """Result returned by a worker in `NgspiceCudaPool`."""

    index: int
    ok: bool
    wall_s: float
    worker_id: int
    gpu: Optional[str]
    vectors: Dict[str, Any] = field(default_factory=dict)
    plot: str = ""
    error: Optional[str] = None


def _parse_cvd_tokens(raw: str) -> List[str]:
    """Parse CUDA_VISIBLE_DEVICES matching libcudart semantics (stops at '-1')."""
    tokens: List[str] = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        if t == "-1":
            break
        tokens.append(t)
    return tokens


def _detect_visible_gpus() -> List[str]:
    """Return list of GPU tokens available to this process without initializing CUDA."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return _parse_cvd_tokens(cvd)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace")
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def _resolve_pool_gpu_tokens(
    gpus: Optional[Sequence[Union[int, str]]],
    use_gpu: bool,
) -> List[str]:
    if not use_gpu:
        return []
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    parent_tokens: Optional[List[str]] = _parse_cvd_tokens(cvd) if cvd is not None else None

    if gpus is None:
        return list(parent_tokens) if parent_tokens is not None else _detect_visible_gpus()

    req = [str(g).strip() for g in gpus if str(g).strip() != ""]
    if not req:
        return []
    if parent_tokens is not None:
        if not parent_tokens:
            raise ValueError(
                f"Requested gpus={list(gpus)!r}, but CUDA_VISIBLE_DEVICES disables all GPUs."
            )
        # If every requested token matches a physical/UUID token in parent CUDA_VISIBLE_DEVICES,
        # keep it literally (e.g. CUDA_VISIBLE_DEVICES=1,2,3 and gpus=[1,2,3]).
        if all(tok in parent_tokens for tok in req):
            return req
        # Otherwise treat integers as 0-based logical indices into parent_tokens.
        resolved: List[str] = []
        for tok in req:
            try:
                idx = int(tok)
            except ValueError as exc:
                raise ValueError(
                    f"GPU token {tok!r} is not present in CUDA_VISIBLE_DEVICES={parent_tokens!r}"
                ) from exc
            if idx < 0 or idx >= len(parent_tokens):
                raise ValueError(
                    f"Logical GPU index {idx} out of range for CUDA_VISIBLE_DEVICES={parent_tokens!r}"
                )
            resolved.append(parent_tokens[idx])
        return resolved
    return req


def _run_pool_analysis(sim: NgspiceCudaSession, task: Dict[str, Any]) -> float:
    if "dc" in task and task["dc"] is not None:
        spec = task["dc"]
        if isinstance(spec, dict):
            return sim.dc(**spec)
        if isinstance(spec, (tuple, list)):
            return sim.dc(*spec)
        raise ValueError(f"Invalid 'dc' spec: {spec!r}")
    if "tran" in task and task["tran"] is not None:
        spec = task["tran"]
        if isinstance(spec, dict):
            return sim.tran(**spec)
        if isinstance(spec, (tuple, list)):
            return sim.tran(*spec)
        raise ValueError(f"Invalid 'tran' spec: {spec!r}")
    if "ac" in task and task["ac"] is not None:
        spec = task["ac"]
        if isinstance(spec, dict):
            return sim.ac(**spec)
        if isinstance(spec, (tuple, list)):
            return sim.ac(*spec)
        raise ValueError(f"Invalid 'ac' spec: {spec!r}")
    if "sp" in task and task["sp"] is not None:
        spec = task["sp"]
        if isinstance(spec, dict):
            return sim.sp(**spec)
        if isinstance(spec, (tuple, list)):
            return sim.sp(*spec)
        raise ValueError(f"Invalid 'sp' spec: {spec!r}")
    if "noise" in task and task["noise"] is not None:
        spec = task["noise"]
        if isinstance(spec, dict):
            return sim.noise(**spec)
        if isinstance(spec, (tuple, list)):
            return sim.noise(*spec)
        raise ValueError(f"Invalid 'noise' spec: {spec!r}")
    if task.get("op"):
        return sim.op()
    if "command" in task and task["command"]:
        return sim._run_analysis(str(task["command"]))
    raise ValueError(
        "Task must specify one analysis key: 'dc', 'tran', 'ac', 'sp', 'noise', 'op', or 'command'."
    )


_STICKY_TN_HYB_KEYS = (
    "NGSPICE_CUDSS_TRANNOISE",
    "NGSPICE_CUDSS_TRANNOISE_FMAX",
    "NGSPICE_CUDSS_TRANNOISE_FMIN",
    "NGSPICE_CUDSS_TRANNOISE_SEED",
    "NGSPICE_CUDSS_TRANNOISE_SCALE",
    "NGSPICE_CUDSS_TRANNOISE_TSTART",
    "NGSPICE_CUDSS_TRANNOISE_DEVICES",
    "NGSPICE_CUDSS_TRANNOISE_MAXSTEP",
    "NGSPICE_CUDSS_HYBRID_MEM",
    "NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB",
)


def _restore_worker_env(
    sim: NgspiceCudaSession,
    gpu_token: Optional[str],
    init_cfg: Dict[str, Any],
    touched_extra: Dict[str, Optional[str]],
) -> None:
    """Restore per-worker env vars back to pool baseline so tasks never bleed across workers."""
    for k, old_v in touched_extra.items():
        if old_v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = old_v
    touched_extra.clear()
    for k in _STICKY_TN_HYB_KEYS:
        os.environ.pop(k, None)
    os.environ["NGSPICE_CUDSS"] = "1" if (gpu_token is not None) else "0"
    if init_cfg["preset"] is not None:
        os.environ["NGSPICE_CUDSS_PRESET"] = str(init_cfg["preset"])
    if init_cfg["env"]:
        for k, v in init_cfg["env"].items():
            os.environ[str(k)] = str(v)
    if init_cfg["hybrid_mem"] is not None:
        sim.set_hybrid_mem(**init_cfg["hybrid_mem"], reset=False)
    if init_cfg["trannoise"] is not None:
        sim.set_trannoise(**init_cfg["trannoise"], reset=False)
    sim._reload_env()


def _pool_worker_main(
    worker_id: int,
    gpu_token: Optional[str],
    init_cfg: Dict[str, Any],
    task_q: Any,
    result_q: Any,
) -> None:
    """Persistent spawn worker: parses the PEX netlist ONCE and streams zero-parse tasks."""
    sim: Optional[NgspiceCudaSession] = None
    try:
        sim = NgspiceCudaSession(
            lib_path=init_cfg["lib_path"],
            preset=init_cfg["preset"],
            use_gpu=(gpu_token is not None),
            omp_threads=init_cfg["omp_threads"],
            verbose=init_cfg["verbose"],
            dedup_models=init_cfg["dedup_models"],
            ngbehavior=init_cfg["ngbehavior"],
            nomodcheck=init_cfg["nomodcheck"],
            init_cmds=init_cfg["init_cmds"],
            env=init_cfg["env"],
        )
        if init_cfg["is_netlist_text"]:
            parse_s = sim.load_netlist(init_cfg["netlist"])
        else:
            parse_s = sim.source(
                init_cfg["netlist"],
                load_local_spiceinit=bool(init_cfg["load_local_spiceinit"]),
            )
        if init_cfg["hybrid_mem"] is not None:
            sim.set_hybrid_mem(**init_cfg["hybrid_mem"], reset=False)
        if init_cfg["trannoise"] is not None:
            sim.set_trannoise(**init_cfg["trannoise"], reset=False)
        result_q.put(("READY", worker_id, gpu_token, parse_s))
    except Exception as exc:
        result_q.put(("INIT_ERROR", worker_id, gpu_token, f"{type(exc).__name__}: {exc}"))
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass
        return

    dirty_env = False
    touched_extra: Dict[str, Optional[str]] = {}
    try:
        while True:
            item = task_q.get()
            if item is None:
                break
            sweep_id, task_idx, task = item
            t0 = time.perf_counter()
            try:
                if dirty_env:
                    _restore_worker_env(sim, gpu_token, init_cfg, touched_extra)
                    dirty_env = False

                if task.get("reset"):
                    sim.reset()
                # Canonical mutation ordering: batched alterparam -> env/preset/gpu/hybrid/trannoise
                # -> temp -> altermod -> alter -> pre_cmds -> analysis -> vector readback -> destroy_plots
                ap = task.get("alterparam")
                if ap:
                    for pk, pv in ap.items():
                        sim.alterparam(pk, pv, reset=False)
                    sim.reset()
                t_env = task.get("env")
                if t_env:
                    dirty_env = True
                    for ek, ev in t_env.items():
                        ek_s = str(ek)
                        if ek_s not in touched_extra:
                            touched_extra[ek_s] = os.environ.get(ek_s)
                        sim.set_env(ek_s, None if ev is None else str(ev), reset=False)
                if "preset" in task and task["preset"] is not None:
                    dirty_env = True
                    sim.set_preset(str(task["preset"]), reset=False)
                if "use_gpu" in task and task["use_gpu"] is not None:
                    dirty_env = True
                    sim.set_gpu(bool(task["use_gpu"]), reset=False)
                if "hybrid_mem" in task and task["hybrid_mem"] is not None:
                    dirty_env = True
                    sim.set_hybrid_mem(**task["hybrid_mem"], reset=False)
                if "trannoise" in task and task["trannoise"] is not None:
                    dirty_env = True
                    # Clear sticky TRANNOISE_* keys before applying per-task dict so omitted
                    # keys (e.g. fmin) never bleed from pool-level or prior-task settings.
                    for tk in _STICKY_TN_HYB_KEYS[:8]:
                        os.environ.pop(tk, None)
                    sim.set_trannoise(**task["trannoise"], reset=False)
                if "temp" in task and task["temp"] is not None:
                    sim.set_temp(float(task["temp"]))
                am = task.get("altermod")
                if am:
                    for mod_name, mod_params in am.items():
                        sim.altermod(mod_name, **mod_params)
                al = task.get("alter")
                if al:
                    for dev_name, dev_val in al.items():
                        if isinstance(dev_val, dict):
                            sim.alter(dev_name, **dev_val)
                        else:
                            sim.alter(dev_name, dev_val)
                for pre_c in task.get("pre_cmds") or ():
                    sim.cmd(str(pre_c))

                _run_pool_analysis(sim, task)

                plot_req = task.get("plot")
                if plot_req == "latest_noise":
                    plot_name = sim.latest_noise_spectrum_plot()
                elif plot_req:
                    plot_name = str(plot_req)
                else:
                    plot_name = sim.current_plot()

                vec_req = task.get("vectors", ())
                vec_out: Dict[str, Any] = {}
                if vec_req == "*":
                    vec_out = sim.vectors(None, plot=plot_name)
                elif vec_req:
                    if isinstance(vec_req, str):
                        vec_out = {vec_req: sim.vector(vec_req, plot=plot_name)}
                    else:
                        vec_out = sim.vectors(vec_req, plot=plot_name)

                wall_s = time.perf_counter() - t0
                result_q.put(
                    (
                        "RESULT",
                        sweep_id,
                        NgspiceTaskResult(
                            index=int(task_idx),
                            ok=True,
                            wall_s=wall_s,
                            worker_id=worker_id,
                            gpu=gpu_token,
                            vectors=vec_out,
                            plot=plot_name,
                            error=None,
                        ),
                    )
                )
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                result_q.put(
                    (
                        "RESULT",
                        sweep_id,
                        NgspiceTaskResult(
                            index=int(task_idx),
                            ok=False,
                            wall_s=wall_s,
                            worker_id=worker_id,
                            gpu=gpu_token,
                            vectors={},
                            plot="",
                            error=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                )
            finally:
                try:
                    sim.destroy_plots()
                except Exception:
                    pass
    finally:
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass


class NgspiceCudaPool:
    """Multi-GPU / multi-worker zero-parse parallel pool backed by `libngspice.so`.

    Spawns persistent worker processes pinned across `gpus` (up to `workers_per_gpu`
    workers per GPU, or `cpu_workers` workers in CPU mode). Each worker parses the
    netlist and PDK ONCE at startup, then streams PVT corners, parameter sweeps, or
    Monte-Carlo transient-noise seeds with zero netlist re-parsing, strict per-worker
    `CUDA_VISIBLE_DEVICES` and `OMP_NUM_THREADS` isolation, and zero-deadlock crash
    detection via `multiprocessing.connection.wait`.

    Example:
        with NgspiceCudaPool(
            "dsm_pex.cir",
            gpus=[1, 2, 3],
            workers_per_gpu=1,
            ngbehavior="hsa",
            nomodcheck=True,
        ) as pool:
            tasks = [
                {
                    "trannoise": {"enabled": True, "fmax": "5g", "seed": s},
                    "tran": ("20p", "10n"),
                    "vectors": ("time", "v(out)"),
                }
                for s in range(1, 13)
            ]
            results = pool.run_sweep(tasks)
    """

    def __init__(
        self,
        netlist: Union[str, os.PathLike, Sequence[str]],
        *,
        is_netlist_text: bool = False,
        load_local_spiceinit: bool = False,
        gpus: Optional[Sequence[Union[int, str]]] = None,
        workers_per_gpu: int = 1,
        cpu_workers: Optional[int] = None,
        use_gpu: bool = True,
        omp_threads: Optional[int] = None,
        preset: str = "moderate",
        lib_path: Optional[Union[str, os.PathLike]] = None,
        jit_cache_dir: Optional[Union[str, os.PathLike]] = None,
        dedup_models: bool = True,
        ngbehavior: Optional[str] = None,
        nomodcheck: bool = False,
        init_cmds: Optional[Sequence[str]] = None,
        trannoise: Optional[Dict[str, Any]] = None,
        hybrid_mem: Optional[Dict[str, Any]] = None,
        env: Optional[Dict[str, str]] = None,
        verbose: bool = False,
    ) -> None:
        if workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be >= 1, got {workers_per_gpu}")

        resolved_lib = find_libngspice(lib_path)
        if not is_netlist_text:
            net_path = Path(netlist).resolve()
            if not net_path.is_file():
                raise FileNotFoundError(f"Netlist not found: {net_path}")
            netlist_payload: Any = str(net_path)
        else:
            netlist_payload = netlist

        gpu_tokens = _resolve_pool_gpu_tokens(gpus, use_gpu=use_gpu)
        worker_gpus: List[Optional[str]] = []
        if gpu_tokens:
            for gtok in gpu_tokens:
                for _ in range(int(workers_per_gpu)):
                    worker_gpus.append(gtok)
        else:
            n_cpu = int(cpu_workers) if cpu_workers is not None else max(1, min(4, os.cpu_count() or 2))
            if n_cpu < 1:
                raise ValueError(f"cpu_workers must be >= 1, got {n_cpu}")
            worker_gpus = [None] * n_cpu

        total_workers = len(worker_gpus)
        ncpu = os.cpu_count() or 4
        eff_omp = int(omp_threads) if omp_threads is not None else max(1, ncpu // total_workers)

        self._temp_jit_dir: Optional[tempfile.TemporaryDirectory] = None
        if jit_cache_dir is not None:
            jit_path = str(Path(jit_cache_dir).resolve())
            Path(jit_path).mkdir(parents=True, exist_ok=True)
        elif os.environ.get("NGSPICE_CUDSS_JIT_CACHE", "").strip():
            jit_path = os.environ["NGSPICE_CUDSS_JIT_CACHE"].strip()
        else:
            self._temp_jit_dir = tempfile.TemporaryDirectory(prefix="ngspice_cuda_jit_")
            jit_path = self._temp_jit_dir.name

        self._ctx = _mp.get_context("spawn")
        self._task_q: Any = self._ctx.Queue()
        self._result_q: Any = self._ctx.Queue()
        self._workers: List[Any] = []
        self._worker_gpus: List[Optional[str]] = worker_gpus
        self.worker_parse_times: Dict[int, float] = {}
        self._sweep_seq: int = 0
        self._closed: bool = False

        init_cfg: Dict[str, Any] = {
            "lib_path": resolved_lib,
            "netlist": netlist_payload,
            "is_netlist_text": bool(is_netlist_text),
            "load_local_spiceinit": bool(load_local_spiceinit),
            "preset": preset,
            "omp_threads": eff_omp,
            "verbose": bool(verbose),
            "dedup_models": bool(dedup_models),
            "ngbehavior": ngbehavior,
            "nomodcheck": bool(nomodcheck),
            "init_cmds": list(init_cmds) if init_cmds else None,
            "trannoise": dict(trannoise) if trannoise is not None else None,
            "hybrid_mem": dict(hybrid_mem) if hybrid_mem is not None else None,
            "env": dict(env) if env is not None else None,
        }

        # Spawn each worker with strict pre-execve CUDA_VISIBLE_DEVICES & OMP_NUM_THREADS
        # isolation so libgomp (.init_array) and the CUDA driver bind cleanly to ONLY
        # the assigned GPU (0 MB leaked onto excluded GPUs).
        saved_env_keys = (
            "CUDA_VISIBLE_DEVICES",
            "NGSPICE_CUDSS_DEVICE",
            "OMP_NUM_THREADS",
            "OMP_WAIT_POLICY",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "KMP_INIT_AT_FORK",
            "NGSPICE_CUDSS_JIT_CACHE",
        )
        saved_env = {k: os.environ.get(k) for k in saved_env_keys}
        # Python's multiprocessing 'spawn' tries to re-execute __main__.__file__ in each child.
        # When invoked from a heredoc (`python3 - << 'PY'`) or notebook where __file__ is
        # '<stdin>' / non-existent, temporarily hide __file__ during proc.start() because
        # _pool_worker_main lives in this importable module rather than __main__.
        main_mod = sys.modules.get("__main__")
        orig_main_file = getattr(main_mod, "__file__", None) if main_mod is not None else None
        hide_main_file = (
            orig_main_file is not None
            and (orig_main_file == "<stdin>" or not os.path.isfile(orig_main_file))
        )
        try:
            if hide_main_file and main_mod is not None:
                try:
                    delattr(main_mod, "__file__")
                except AttributeError:
                    hide_main_file = False
            for wid, gtok in enumerate(worker_gpus):
                if gtok is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = gtok
                    os.environ["NGSPICE_CUDSS_DEVICE"] = "0"
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = ""
                    os.environ["NGSPICE_CUDSS_DEVICE"] = "0"
                os.environ["OMP_NUM_THREADS"] = str(eff_omp)
                if total_workers > 1:
                    # Avoid libgomp active spin-wait contention across sibling workers on shared CPUs
                    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
                os.environ["OPENBLAS_NUM_THREADS"] = "1"
                os.environ["MKL_NUM_THREADS"] = "1"
                os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
                os.environ["NGSPICE_CUDSS_JIT_CACHE"] = jit_path

                proc = self._ctx.Process(
                    target=_pool_worker_main,
                    args=(wid, gtok, init_cfg, self._task_q, self._result_q),
                    daemon=False,
                )
                proc.start()
                self._workers.append(proc)
        finally:
            if hide_main_file and main_mod is not None:
                setattr(main_mod, "__file__", orig_main_file)
            for k, old_v in saved_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

        atexit.register(self.close)

        # Wait for all workers to complete one-time netlist parsing (zero-deadlock sentinel wait)
        ready_count = 0
        try:
            while ready_count < total_workers:
                msg = self._recv_or_detect_crash()
                kind = msg[0]
                if kind == "READY":
                    _, wid, _gtok, parse_s = msg
                    self.worker_parse_times[int(wid)] = float(parse_s)
                    ready_count += 1
                elif kind == "INIT_ERROR":
                    _, wid, gtok, err = msg
                    raise NgspiceError(
                        f"NgspiceCudaPool worker {wid} (gpu={gtok}) failed during initialization: {err}"
                    )
                else:
                    raise NgspiceError(f"Unexpected startup message from worker: {msg!r}")
        except Exception:
            self.close()
            raise

    @property
    def num_workers(self) -> int:
        return len(self._workers)

    @property
    def worker_gpus(self) -> Tuple[Optional[str], ...]:
        return tuple(self._worker_gpus)

    def _recv_or_detect_crash(self) -> Any:
        reader = self._result_q._reader  # type: ignore[attr-defined]
        while True:
            wait_handles = [reader] + [p.sentinel for p in self._workers]
            ready = _mp_conn.wait(wait_handles)
            if reader in ready:
                return self._result_q.get()
            for wid, p in enumerate(self._workers):
                if p.sentinel in ready:
                    # Drain any message queued right before worker exited
                    if reader.poll(0.05):
                        return self._result_q.get()
                    gtok = self._worker_gpus[wid]
                    pid = p.pid
                    code = p.exitcode
                    self.close()
                    raise NgspiceError(
                        f"NgspiceCudaPool worker {wid} (gpu={gtok}, pid={pid}) "
                        f"terminated unexpectedly with exitcode={code}."
                    )

    def imap_unordered(
        self,
        tasks: Iterable[Dict[str, Any]],
        *,
        raise_on_error: bool = False,
    ) -> Iterator[NgspiceTaskResult]:
        """Submit tasks with bounded in-flight pipelining and yield `NgspiceTaskResult` as they finish.

        Env-level per-task overrides (`trannoise`, `hybrid_mem`, `preset`, `use_gpu`, `env`)
        are automatically restored to pool defaults between tasks so worker assignment never
        causes state bleed. Circuit-level mutations (`alter`, `altermod`, `temp`) persist on
        a worker until overridden or reset (`'reset': True` or `'alterparam'`).
        """
        if self._closed:
            raise NgspiceError("NgspiceCudaPool has been closed.")
        self._sweep_seq += 1
        sweep_id = self._sweep_seq
        it = iter(enumerate(tasks))
        max_in_flight = max(1, len(self._workers) * 2)
        in_flight = 0
        exhausted = False

        def _push_one() -> bool:
            nonlocal in_flight, exhausted
            if exhausted:
                return False
            try:
                idx, t = next(it)
            except StopIteration:
                exhausted = True
                return False
            self._task_q.put((sweep_id, idx, t))
            in_flight += 1
            return True

        try:
            while in_flight < max_in_flight and _push_one():
                pass
            while in_flight > 0:
                msg = self._recv_or_detect_crash()
                if msg[0] != "RESULT":
                    raise NgspiceError(f"Unexpected worker message during sweep: {msg!r}")
                msg_sid, res = msg[1], msg[2]
                if msg_sid != sweep_id:
                    continue
                in_flight -= 1
                if raise_on_error and not res.ok:
                    raise NgspiceError(
                        f"Pool task {res.index} failed on worker {res.worker_id} "
                        f"(gpu={res.gpu}): {res.error}"
                    )
                _push_one()
                yield res
        finally:
            # Drain remaining bounded in-flight tasks so early `break` or exceptions never
            # desync `_result_q` or block worker pipes during `close()`.
            while in_flight > 0 and not self._closed:
                try:
                    msg = self._recv_or_detect_crash()
                except NgspiceError:
                    break
                if msg[0] == "RESULT" and msg[1] == sweep_id:
                    in_flight -= 1

    def run_sweep(
        self,
        tasks: Sequence[Dict[str, Any]],
        *,
        raise_on_error: bool = True,
    ) -> List[NgspiceTaskResult]:
        """Execute all tasks across the pool and return results sorted in input order."""
        out: List[Optional[NgspiceTaskResult]] = [None] * len(tasks)
        first_err: Optional[NgspiceTaskResult] = None
        for res in self.imap_unordered(tasks, raise_on_error=False):
            out[res.index] = res
            if not res.ok and first_err is None:
                first_err = res
        if raise_on_error and first_err is not None:
            raise NgspiceError(
                f"Pool task {first_err.index} failed on worker {first_err.worker_id} "
                f"(gpu={first_err.gpu}): {first_err.error}"
            )
        return [r for r in out if r is not None]

    def close(self) -> None:
        """Gracefully shut down all pool workers (guaranteeing zero orphan GPU processes)."""
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        for p in self._workers:
            if p.is_alive():
                try:
                    self._task_q.put_nowait(None)
                except Exception:
                    pass
        deadline = time.monotonic() + 5.0
        for p in self._workers:
            rem = max(0.05, deadline - time.monotonic())
            p.join(timeout=rem)
        for p in self._workers:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in self._workers:
            p.join(timeout=2.0)
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
                p.join(timeout=1.0)
        try:
            self._task_q.close()
            self._task_q.cancel_join_thread()
        except Exception:
            pass
        try:
            self._result_q.close()
            self._result_q.cancel_join_thread()
        except Exception:
            pass
        if self._temp_jit_dir is not None:
            try:
                self._temp_jit_dir.cleanup()
            except Exception:
                pass
            self._temp_jit_dir = None

    def __enter__(self) -> "NgspiceCudaPool":
        if self._closed:
            raise NgspiceError("NgspiceCudaPool has been closed.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
