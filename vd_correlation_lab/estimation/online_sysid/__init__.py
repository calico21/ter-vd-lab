"""TeR_OnlineSysID 3-layer real-time and post-run self-calibration package."""

from vd_correlation_lab.estimation.online_sysid.auto_trackside_sysid import (
    run_auto_trackside_pipeline,
    select_top_fisher_windows,
)
from vd_correlation_lab.estimation.online_sysid.c99_export.ctypes_wrapper import (
    C99OnlineSysID,
    ensure_c99_compiled,
)
from vd_correlation_lab.estimation.online_sysid.online_self_calibrator import (
    NUM_PARAMS,
    PARAM_NAMES,
    OnlineSysIdConfig,
    OnlineSysIdOutput,
    OnlineSysIdState,
    TeROnlineSysID,
)
from vd_correlation_lab.estimation.online_sysid.telemetry_stream_adapter import (
    OnlineTelemetryFrame,
    TelemetryStream,
    discover_telemetry_sources,
    load_mcap_stream,
    load_parquet_stream,
    load_telemetry_stream,
)

__all__ = [
    "C99OnlineSysID",
    "NUM_PARAMS",
    "OnlineSysIdConfig",
    "OnlineSysIdOutput",
    "OnlineSysIdState",
    "OnlineTelemetryFrame",
    "PARAM_NAMES",
    "TeROnlineSysID",
    "TelemetryStream",
    "discover_telemetry_sources",
    "ensure_c99_compiled",
    "load_mcap_stream",
    "load_parquet_stream",
    "load_telemetry_stream",
    "run_auto_trackside_pipeline",
    "select_top_fisher_windows",
]
