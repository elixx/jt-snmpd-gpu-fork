"""GPU and accelerator utilization and memory: the numbers Task Manager shows.

**What is published, and where**

Two private tables under the enterprise root, branch 4:

    JT.4.1  jtGpuAdapterEntry   one row per adapter that has been used since boot
    JT.4.2  jtGpuEngineEntry    one row per adapter x engine type

They are private OIDs rather than ENTITY-SENSOR rows for the same reason the
battery charge is (see jt_agent.py): ENTITY-SENSOR has no percent type, so
LibreNMS would create no sensor from them. A LibreNMS "Custom OID" entry
pointed at one leaf is what turns a column into a graph, which is also why
the memory figures are published as used, total **and** percent: a custom OID
reads one leaf and can never divide two.

**Why these numbers and not others**

- PDH reports `GPU Engine\\Utilization Percentage` once per process per
  engine. Summing every process is not the GPU load: an AMD compute queue
  runs several processes at once, and their sum reached 357% on one machine.
  Task Manager's headline is the busiest engine, and no engine is shown above
  100. Both are reproduced here: one number per engine type, capped at 100,
  and the headline is the largest of those.
- Engine types are strings the vendor supplies (`Compute 0`, `Video JPEG 0`).
  They are passed through as data. There is no enum to map them to, and a
  translation table would be wrong on the next driver.
- `Microsoft Basic Render Driver` has real counters and real memory. DXCore
  reports it as `IsHardware = false`, and it is left out on that basis, not
  on its name.
- An adapter no process has touched since boot has no counter instances.
  Nothing was measured, so it gets no row. Adapter numbers come from the
  adapter list alone and do not depend on which adapters have data.

**Adapters are named through DXCore, not DXGI**, because DXGI only lists
render-capable adapters. An NPU (PCI class ComputeAccelerator) never appears
there, while DXCore lists it under its NPU hardware-type attribute: on one
such machine the NPU's PDH adapter, with a single `Compute` engine, bears
its driver's description as its name. Every GUID and
vtable position below was read from microsoft/DirectX-Headers
`include/directx/dxcore_interface.h`, not from memory.

Where DXCore is unavailable (Windows before 10 2004) or fails, the table is
still published: those adapters are reported as kind `unknown` with their
LUID as the name. The numbers are the product; the name is decoration.

This module holds the aggregation as plain functions so it can be tested on
any OS. Only `read()` touches Windows.
"""

from __future__ import annotations

import bisect
import math
import re
import threading
import time

KIND_GPU = 1
KIND_COMPUTE_ACCELERATOR = 2
KIND_NPU = 3
KIND_MEDIA_ACCELERATOR = 4
KIND_UNKNOWN = 5

# Row order: GPUs first in enumeration order, then NPUs, then the rest.
_ORDER = {KIND_GPU: 0, KIND_NPU: 1, KIND_COMPUTE_ACCELERATOR: 2,
          KIND_MEDIA_ACCELERATOR: 3}

MIB = 1024 * 1024

# pid_1234_luid_0x00000000_0x00000011_phys_0_eng_2_engtype_Compute 0
_ENGINE_RE = re.compile(
    r"^pid_(\d+)_luid_0x([0-9A-Fa-f]{1,8})_0x([0-9A-Fa-f]{1,8})"
    r"_phys_(\d+)_eng_(\d+)_engtype_(.+)$")
# luid_0x00000000_0x00000022_phys_0
_MEMORY_RE = re.compile(
    r"^luid_0x([0-9A-Fa-f]{1,8})_0x([0-9A-Fa-f]{1,8})_phys_(\d+)$")


def parse_engine_instance(name: str) -> tuple[tuple[int, int], str] | None:
    """PDH `GPU Engine` instance -> ((luid high, luid low), engine type).

    The type is whatever follows `engtype_`, spaces included: it is vendor
    text, and `Compute 0` / `Compute 1` are two engines.
    """
    m = _ENGINE_RE.match(name or "")
    if m is None:
        return None
    return (int(m.group(2), 16), int(m.group(3), 16)), m.group(6)


def parse_memory_instance(name: str) -> tuple[int, int] | None:
    """PDH `GPU Adapter Memory` instance -> (luid high, luid low)."""
    m = _MEMORY_RE.match(name or "")
    if m is None:
        return None
    return int(m.group(1), 16), int(m.group(2), 16)


def _text(value, limit: int) -> str:
    """Driver-supplied text, made safe for one unfragmented SNMP varbind."""
    out = "".join(ch for ch in str(value or "") if ch.isprintable())
    return out.strip()[:limit]


def _luid_text(luid: tuple[int, int]) -> str:
    return f"0x{luid[0] & 0xFFFFFFFF:08X}_0x{luid[1] & 0xFFFFFFFF:08X}"


def _pct(value) -> int:
    return max(0, min(100, int(round(value))))


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _used_total_percent(used_mib, total_mib):
    """0/0 is not 0%: with no total there is no percentage to report."""
    if used_mib is None or not total_mib:
        return None
    return _pct(used_mib / total_mib * 100)


def build(adapters, engine_samples, memory) -> list[dict]:
    """Turn raw counter instances into the rows the agent publishes.

    adapters       metadata in enumeration order, dicts with `luid`, `name`,
                   `kind`, `is_hardware` and optional `dedicated_mib` /
                   `shared_mib` totals.
    engine_samples (instance name, percent) pairs from `GPU Engine`.
    memory         {luid: {"dedicated": bytes | None, "shared": bytes | None}}
                   from `GPU Adapter Memory`.

    Returns plain values only (str / int / None), in row-index order.
    """
    per_adapter: dict[tuple[int, int], dict[str, float]] = {}
    for name, value in engine_samples:
        parsed = parse_engine_instance(name)
        value = _number(value)
        if parsed is None or value is None or value < 0:
            continue
        luid, etype = parsed
        engines = per_adapter.setdefault(luid, {})
        etype = _text(etype, 32)
        engines[etype] = engines.get(etype, 0.0) + value

    hardware = sorted((a for a in adapters if a.get("is_hardware")),
                      key=lambda a: _ORDER.get(a.get("kind"), len(_ORDER)))

    # Adapter numbers come from the adapter list alone. An adapter with no
    # counter instances is skipped without giving its number to the next one,
    # because a LibreNMS custom OID row points at a fixed `...<index>` leaf.
    numbered = [(a.get("luid"), a.get("kind") or KIND_UNKNOWN, a.get("name")) for a in hardware]
    # Every adapter DXCore knows is placed already, software ones included:
    # they are excluded on purpose above and must not come back as unknowns.
    known = {a.get("luid") for a in adapters}
    for luid in sorted(set(per_adapter) | set(memory or {})):
        if luid not in known:
            numbered.append((luid, KIND_UNKNOWN, None))

    rows = []
    index = 0
    for luid, kind, name in numbered:
        index += 1
        engines = per_adapter.get(luid, {})
        mem = (memory or {}).get(luid) or {}
        if not engines and not mem:
            continue                      # nothing has been measured on it

        engine_rows = [{"index": i, "type": etype, "utilization": _pct(total)}
                       for i, (etype, total) in enumerate(sorted(engines.items()), start=1)]
        busiest = max(engine_rows, key=lambda e: e["utilization"]) if engine_rows else None

        def used(key):
            value = _number(mem.get(key))
            return None if value is None else max(0, int(value) // MIB)

        total = {"dedicated_mib": _total_mib(adapters, luid, "dedicated_mib"),
                 "shared_mib": _total_mib(adapters, luid, "shared_mib")}
        rows.append({
            "index": index,
            "name": _text(name, 64) if name else f"Adapter {_luid_text(luid)}",
            "luid_text": _luid_text(luid),
            "kind": kind,
            "utilization": busiest["utilization"] if busiest else None,
            "busiest": busiest["type"] if busiest else "",
            "engines": engine_rows,
            "dedicated_used_mib": used("dedicated"),
            "dedicated_total_mib": total["dedicated_mib"],
            "dedicated_utilization": None,
            "shared_used_mib": used("shared"),
            "shared_total_mib": total["shared_mib"],
            "shared_utilization": None,
        })
        row = rows[-1]
        row["dedicated_utilization"] = _used_total_percent(
            row["dedicated_used_mib"], total["dedicated_mib"])
        row["shared_utilization"] = _used_total_percent(
            row["shared_used_mib"], total["shared_mib"])
    return rows


def _total_mib(adapters, luid, key) -> int | None:
    """Segment size as the driver reports it, in MiB; None when unknown."""
    for a in adapters:
        if a.get("luid") == luid:
            value = _number(a.get(key))
            return None if value is None else max(0, int(value))
    return None


# --- Trailing window -----------------------------------------------------

# How often LibreNMS polls a device by default. The window exists because of
# the distance between that and the snapshot: read() runs every five seconds
# and whatever it measured is gone five seconds later, while the manager
# looks once every five minutes.
WINDOW_S = 300.0

_history: dict[str, list[tuple[float, int | None]]] = {}


def window_stats(history, now, window: float = WINDOW_S):
    """(average, peak) of one adapter's headline utilization over the window.

    `history` holds that adapter's (time, utilization) samples, oldest first.
    A sample taken exactly `window` seconds ago is still counted; a sample
    whose utilization is None says nothing and is skipped.

    Measured on one machine under a bursty workload: the GPU's Compute
    engine sat at 85% for 13 seconds and the NPU showed 21% in a single
    five-second snapshot. Each was back to 0 long before the next poll, so
    a graph of the snapshot alone shows idle accelerators.
    """
    since = now - window
    values = [v for ts, v in history if ts >= since and v is not None]
    if not values:
        return None, None
    return _pct(sum(values) / len(values)), _pct(max(values))


def remember(history, rows, now, window: float = WINDOW_S):
    """Record this snapshot in `history` and return the rows, each with
    `utilization_avg` and `utilization_peak` for the window added.

    `history` maps an adapter's LUID text to its samples. Samples older than
    the window are dropped, and so is an adapter that is no longer in `rows`:
    one that left on a driver update or an undock must not still be carrying
    its samples on the day it comes back.
    """
    since = now - window
    live = set()
    for row in rows:
        key = row.get("luid_text")
        if not key:
            continue
        live.add(key)
        samples = history.setdefault(key, [])
        samples.append((now, row.get("utilization")))
        # Samples are appended in time order, so everything before the first
        # one inside the window is outside it.
        del samples[:bisect.bisect_left(samples, (since,))]
        row["utilization_avg"], row["utilization_peak"] = window_stats(samples, now, window)
    for key in [k for k in history if k not in live]:
        del history[key]
    return rows


# --- Windows reads -------------------------------------------------------

_PDHS = {
    "eng": r"\GPU Engine(*)\Utilization Percentage",
    "ded": r"\GPU Adapter Memory(*)\Dedicated Usage",
    "shr": r"\GPU Adapter Memory(*)\Shared Usage",
}
_PDH_MORE_DATA = 0x800007D2
_PDH_INVALID_DATA = 0xC0000BBA
_PDH_FMT_DOUBLE = 0x00000200

# DXCoreAdapterProperty, dxcore_interface.h
_PROP_LUID = 0
_PROP_DRIVER_DESCRIPTION = 2
_PROP_DEDICATED_ADAPTER_MEMORY = 7
_PROP_SHARED_SYSTEM_MEMORY = 9
_PROP_IS_HARDWARE = 11

# Interface and attribute GUIDs from the same header, without their dashes.
_IID_FACTORY = "78ee5945c36e4b13a669005dd11c0f06"      # IID_IDXCoreAdapterFactory
_IID_LIST = "526c777640e9459bb711f32ad76dfc28"          # IID_IDXCoreAdapterList
_IID_ADAPTER = "f0db4c7ffe5a42a2bd62f2a6cf6fc83e"       # IID_IDXCoreAdapter
_LISTS = (
    ("b69eb2193ded4464979fa00bd4687006", KIND_GPU),      # HARDWARE_TYPE GPU
    ("d46140c4add7451b9e5606fe8c3b58ed", KIND_NPU),      # HARDWARE_TYPE NPU
    ("e0b195da58ef4a2290f11f28169cab8d", KIND_COMPUTE_ACCELERATOR),
    ("66bdb96a050b44c7a4fdd144ce0ab443", KIND_MEDIA_ACCELERATOR),
)
_FALLBACK_LIST = "248e2800a7934724abaa23a6de1be090"      # D3D12_CORE_COMPUTE

META_TTL_S = 300.0        # the adapter set changes on driver update, lid, dock
RETRY_S = 60.0            # counters missing: retry opening at this interval

_lock = threading.Lock()
_query = None             # (query handle, {counter key: counter handle}) while open
_meta: list = []
_meta_at = 0.0
_retry_at = 0.0
_guid_class = None
_pdh = None
_pdh_item = None


def _guid(hexstr):
    """A GUID from its 32 hex digits, laid out the way REFIID expects."""
    import ctypes

    global _guid_class
    if _guid_class is None:
        class GUID(ctypes.Structure):
            _fields_ = [("b", ctypes.c_ubyte * 16)]

        _guid_class = GUID
    b = bytes.fromhex(hexstr)
    g = _guid_class()
    # Data1, Data2 and Data3 are little-endian; Data4 is bytes, as written
    g.b[:] = b[0:4][::-1] + b[4:6][::-1] + b[6:8][::-1] + b[8:16]
    return g


def _vtable_method(obj, index, restype, argtypes):
    """COM method `index` slots into `obj`'s vtable, as a callable.

    The slot number is the method's position in its interface, counting
    IUnknown's three first. Every number used below was read from
    microsoft/DirectX-Headers `include/directx/dxcore_interface.h`, which is
    also where the GUIDs and property numbers come from:

        IDXCoreAdapterFactory  CreateAdapterList   3
        IDXCoreAdapterList     GetAdapter           3   GetAdapterCount  4
        IDXCoreAdapter         GetProperty          6   GetPropertySize  7
        IUnknown               Release              2
    """
    import ctypes

    table = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0],
                        ctypes.POINTER(ctypes.c_void_p))
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(table[index])


def _enumerate_adapters() -> list[dict]:
    """Adapter metadata from DXCore: LUID, name, kind, memory totals.

    Names are decoration on top of the PDH numbers, so a failure here yields
    an empty list and the table is still published, with adapters named by
    LUID. Never raises.
    """
    try:
        return _enumerate_adapters_dxcore()
    except (OSError, AttributeError, ValueError):  # noqa: BLE001
        return []


def _enumerate_adapters_dxcore() -> list[dict]:
    import ctypes
    from ctypes import wintypes as wt

    class LUID(ctypes.Structure):
        _fields_ = [("Low", wt.DWORD), ("High", wt.LONG)]

    iid_factory = _guid(_IID_FACTORY)
    iid_list = _guid(_IID_LIST)
    iid_adapter = _guid(_IID_ADAPTER)
    factory_ptr = ctypes.POINTER(ctypes.c_void_p)
    guid_ptr = ctypes.POINTER(_guid_class)

    dxcore = ctypes.WinDLL("dxcore")
    dxcore.DXCoreCreateAdapterFactory.argtypes = [guid_ptr, factory_ptr]
    dxcore.DXCoreCreateAdapterFactory.restype = ctypes.c_long

    factory = ctypes.c_void_p()
    hr = dxcore.DXCoreCreateAdapterFactory(ctypes.byref(iid_factory), ctypes.byref(factory))
    if hr != 0 or not factory:
        raise OSError(f"DXCoreCreateAdapterFactory 0x{hr & 0xFFFFFFFF:08X}")
    try:
        create_list = _vtable_method(factory, 3, ctypes.c_long,
                                     [wt.UINT, guid_ptr, guid_ptr, factory_ptr])
        return _metadata_adapters(
            lambda attr_hex, kind: _adapter_list(factory, create_list, attr_hex, kind,
                                                 iid_list, iid_adapter, LUID))
    finally:
        _vtable_method(factory, 2, wt.ULONG, [])(factory)       # Release


def _metadata_adapters(list_for) -> list[dict]:
    """Adapter metadata from the attribute filters; `list_for` returns the
    adapters matching one attribute, given `(attribute, kind)`.

    Current Windows 11 answers the hardware-type filters, which is what tells
    a GPU from an NPU. Windows 10 2004 through 11 23H2 have DXCore but not
    those attributes, and a filter nothing satisfies is not an error there:
    the list is created valid and empty. So the test is whether anything was
    found, never whether a list came back. When nothing was, one older filter
    takes over: everything render-capable is in it, and NPUs do not exist on
    those builds, so all of it is GPUs.

    An adapter reported by two filters keeps the kind of the first: GPU before
    NPU, so a GPU that is also a compute accelerator stays a GPU.
    """
    adapters: list[dict] = []
    for attr_hex, kind in _LISTS:
        adapters.extend(list_for(attr_hex, kind))
    if not adapters:
        adapters.extend(list_for(_FALLBACK_LIST, KIND_GPU))
    unique: dict[tuple[int, int], dict] = {}
    for a in adapters:
        unique.setdefault(a["luid"], a)
    return list(unique.values())


def _adapter_list(factory, create_list, attr_hex, kind, iid_list, iid_adapter,
                  LUID) -> list[dict]:
    """Every adapter matching one attribute filter; none when the list could
    not be created."""
    import ctypes
    from ctypes import wintypes as wt

    attr = _guid(attr_hex)
    lst = ctypes.c_void_p()
    hr = create_list(factory, 1, ctypes.byref(attr), ctypes.byref(iid_list), ctypes.byref(lst))
    if hr != 0 or not lst:
        return []
    try:
        get_adapter = _vtable_method(lst, 3, ctypes.c_long,
                                     [wt.UINT, ctypes.POINTER(_guid_class),
                                      ctypes.POINTER(ctypes.c_void_p)])
        count = _vtable_method(lst, 4, wt.UINT, [])(lst)
        out = []
        for i in range(count):
            ad = ctypes.c_void_p()
            hr = get_adapter(lst, i, ctypes.byref(iid_adapter), ctypes.byref(ad))
            if hr != 0 or not ad:
                continue
            try:
                out.append(_read_adapter(ad, kind, LUID))
            finally:
                _vtable_method(ad, 2, wt.ULONG, [])(ad)         # Release
        return out
    finally:
        _vtable_method(lst, 2, wt.ULONG, [])(lst)               # Release


def _read_adapter(ad, kind, LUID) -> dict:
    import ctypes
    from ctypes import wintypes as wt

    get_prop = _vtable_method(ad, 6, ctypes.c_long,
                              [wt.UINT, ctypes.c_size_t, ctypes.c_void_p])
    get_size = _vtable_method(ad, 7, ctypes.c_long,
                              [wt.UINT, ctypes.POINTER(ctypes.c_size_t)])

    luid = LUID()
    hr = get_prop(ad, _PROP_LUID, ctypes.sizeof(luid), ctypes.byref(luid))

    name = ""
    need = ctypes.c_size_t(0)
    if get_size(ad, _PROP_DRIVER_DESCRIPTION, ctypes.byref(need)) == 0 and need.value:
        raw = ctypes.create_string_buffer(need.value + 2)
        if get_prop(ad, _PROP_DRIVER_DESCRIPTION, need.value, raw) == 0:
            name = raw.raw.split(b"\0", 1)[0].decode("utf-8", "replace")

    def uint64(prop):
        value = ctypes.c_uint64(0)
        ok = get_prop(ad, prop, 8, ctypes.byref(value)) == 0
        return value.value if ok else None

    # If IsHardware cannot be read the adapter is kept: hiding a real GPU
    # because one property failed would take the whole table with it.
    hardware = wt.BYTE(1)
    is_hardware = (get_prop(ad, _PROP_IS_HARDWARE, 1, ctypes.byref(hardware)) != 0
                   or bool(hardware.value))
    dedicated = uint64(_PROP_DEDICATED_ADAPTER_MEMORY)
    shared = uint64(_PROP_SHARED_SYSTEM_MEMORY)
    return {
        "luid": (luid.High & 0xFFFFFFFF, luid.Low & 0xFFFFFFFF),
        "name": name if hr == 0 else "",
        "kind": kind,
        "is_hardware": is_hardware,
        "dedicated_mib": None if dedicated is None else dedicated // MIB,
        "shared_mib": None if shared is None else shared // MIB,
    }


def _pdh_api():
    """pdh.dll with its prototypes declared, and the layout it fills."""
    global _pdh, _pdh_item
    if _pdh is None:
        import ctypes
        from ctypes import wintypes as wt

        class ITEM(ctypes.Structure):
            # PDH_FMT_COUNTERVALUE_ITEM_W: name, CStatus, then the union,
            # read as a double because PDH_FMT_DOUBLE is requested.
            _fields_ = [("szName", wt.LPWSTR), ("CStatus", wt.DWORD),
                        ("value", ctypes.c_double)]

        handle = ctypes.c_void_p
        status = ctypes.c_ulong
        pdh = ctypes.WinDLL("pdh")
        pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(handle)]
        pdh.PdhOpenQueryW.restype = status
        pdh.PdhAddEnglishCounterW.argtypes = [
            handle, wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(handle)]
        pdh.PdhAddEnglishCounterW.restype = status
        pdh.PdhCollectQueryData.argtypes = [handle]
        pdh.PdhCollectQueryData.restype = status
        pdh.PdhGetFormattedCounterArrayW.argtypes = [
            handle, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.DWORD),
            ctypes.c_void_p]
        pdh.PdhGetFormattedCounterArrayW.restype = status
        pdh.PdhCloseQuery.argtypes = [handle]
        pdh.PdhCloseQuery.restype = status
        _pdh, _pdh_item = pdh, ITEM
    return _pdh, _pdh_item


def read() -> list[dict]:
    """One snapshot of GPU and accelerator rows.

    Raises when the counters cannot be read: the agent then publishes no
    rows and counts a collector error, which is the honest outcome. The
    first sample after the query is (re)opened returns [] instead. A rate
    counter needs two samples, and warming up is not a failure.
    """
    global _query, _meta, _meta_at

    with _lock:
        pdh, item = _pdh_api()
        if _query is None:
            if time.monotonic() < _retry_at:
                return []
            _query = _pdh_open(pdh)
        hq, handles = _query
        try:
            status = pdh.PdhCollectQueryData(hq)
            if status != 0:
                raise OSError(f"PdhCollectQueryData 0x{status & 0xFFFFFFFF:08X}")
            samples = {key: _pdh_read(pdh, item, hc) for key, hc in handles.items()}
        except OSError:
            # A query can go stale after sleep/resume (TEST_PLAN.md 7.2).
            # Closing it makes the next snapshot open a fresh one.
            _pdh_close(pdh, hq)
            _query = None
            raise
        if samples["eng"] is None:
            return []                      # no rate yet: the sample that primes
        if time.monotonic() - _meta_at > META_TTL_S:
            _meta = _enumerate_adapters()
            _meta_at = time.monotonic()
        return remember(_history, build(_meta, samples["eng"], _pdh_memory(samples)),
                        time.monotonic())


def _pdh_open(pdh):
    """Open the query and add its three wildcard counters."""
    global _retry_at

    import ctypes

    hq = ctypes.c_void_p()
    status = pdh.PdhOpenQueryW(None, None, ctypes.byref(hq))
    if status != 0:
        _retry_at = time.monotonic() + RETRY_S
        raise OSError(f"PdhOpenQueryW 0x{status & 0xFFFFFFFF:08X}")
    handles = {}
    try:
        for key, path in _PDHS.items():
            hc = ctypes.c_void_p()
            status = pdh.PdhAddEnglishCounterW(hq, path, None, ctypes.byref(hc))
            if status != 0:
                raise OSError(f"PdhAddEnglishCounterW({path}) 0x{status & 0xFFFFFFFF:08X}")
            handles[key] = hc
    except OSError:
        _pdh_close(pdh, hq)
        # No GPU counter object on this system, or the performance library
        # is not ready yet. Retry on a slower cadence than the snapshot
        # interval, so one missing object does not add five errors a minute.
        _retry_at = time.monotonic() + RETRY_S
        raise
    return hq, handles


def _pdh_close(pdh, hq):
    try:
        pdh.PdhCloseQuery(hq)
    except Exception:  # noqa: BLE001
        pass


def _pdh_read(pdh, item_type, hc) -> list[tuple[str, float]] | None:
    """All valid instances of one wildcard counter; None when there is no
    rate yet (the first sample after the query is opened)."""
    import ctypes

    size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
    status = pdh.PdhGetFormattedCounterArrayW(
        hc, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), None)
    if status == _PDH_INVALID_DATA:
        return None
    if status != _PDH_MORE_DATA:
        raise OSError(f"PdhGetFormattedCounterArrayW(size) 0x{status & 0xFFFFFFFF:08X}")
    buf = ctypes.create_string_buffer(size.value)
    status = pdh.PdhGetFormattedCounterArrayW(
        hc, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), buf)
    if status == _PDH_INVALID_DATA:
        return None
    if status != 0:
        raise OSError(f"PdhGetFormattedCounterArrayW 0x{status & 0xFFFFFFFF:08X}")
    items = ctypes.cast(buf, ctypes.POINTER(item_type))
    out = []
    for i in range(count.value):
        entry = items[i]
        if entry.CStatus in (0, 1):       # PDH_CSTATUS_VALID_DATA / NEW_DATA
            out.append((entry.szName, entry.value))
    return out


def _pdh_memory(samples) -> dict:
    memory: dict[tuple[int, int], dict] = {}
    for key, field in (("ded", "dedicated"), ("shr", "shared")):
        for name, value in samples.get(key) or []:
            luid = parse_memory_instance(name)
            if luid is not None and value >= 0:
                memory.setdefault(luid, {})[field] = value
    return memory
