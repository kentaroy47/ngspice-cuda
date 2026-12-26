"""pyngspice_cuda — Zero-parse in-process Python API for ngspice-cuda (libngspice.so).

Loads large post-layout R+C+CC PEX netlists and PDKs once in memory, then runs
repeated `alter` / `altermod` / `alterparam` / `set_temp` / `tran` / `ac` / `noise`
sweeps with zero subprocess launch overhead, zero disk I/O, and direct NumPy vector
readback from C memory.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional fallback without numpy
    _np = None

__all__ = ["NgspiceError", "NgspiceCudaSession", "find_libngspice"]
__version__ = "1.2.0"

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

            self._reload_env()
            self.cmd("set noaskquit")
            self.cmd("set nomoremode")
            if omp_threads is not None:
                self.cmd(f"set num_threads={int(omp_threads)}")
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

    def source(self, netlist_path: Union[str, os.PathLike]) -> float:
        """Parse and load a SPICE netlist file once (returns wall time in seconds)."""
        self._require_open()
        p = Path(netlist_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Netlist not found: {p}")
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
