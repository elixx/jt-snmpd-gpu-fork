"""GPU and accelerator utilization and memory: what a row means before any of it
reaches PDH or DXCore.

**Why these semantics need a test holding them in place**

- **The numbers are aggregates, and the obvious aggregate is wrong.** PDH reports
  one value per process per engine. Adding them all up is not the GPU load: an
  AMD compute queue runs several processes at once and the sum reached 357% on
  one machine. Task Manager's headline is the busiest engine, and per-engine
  numbers never exceed 100. A graph labelled 357% would be read as a bug in the
  agent, or worse, as a GPU running at three and a half times capacity.
- **Engine names are data, not an enum.** `Compute 0`, `Video JPEG 0` — the
  vendor supplies the string and it contains spaces. A parser that splits on
  the last underscore would turn the first one into `0`.
- **Which adapters are shown is a decision.** `Microsoft Basic Render Driver`
  has real counters and real memory, and nobody means it when they ask how the
  GPU is doing. An adapter that has never been touched since boot has no
  counters at all; inventing a zero for it is a claim nobody measured.
- **An index that moves breaks every graph built on it.** LibreNMS custom OID
  rows point at adapter 2's utilization leaf, labelled "GPU 2 utilization".
  If adapter 2 could become adapter 1 whenever the first one is idle, the
  graph would silently switch to a different adapter. Numbering therefore
  comes from the adapter list alone, never from which adapters happen to
  have data.

Everything here is pure logic and runs on Linux CI. The Windows reads (PDH,
DXCore) are thin and are verified against the live machine, not mocked.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"
AGENT = DEPLOY / "jt_agent.py"

import sys  # noqa: E402

sys.path.insert(0, str(DEPLOY))
import gpu  # noqa: E402

RADEON = (0, 0x00000011)
NPU = (0, 0x00000022)
WARP = (0, 0x0000000A)


def _meta(luid, name, kind, hardware=True, dedicated_mib=None, shared_mib=None):
    return {"luid": luid, "name": name, "kind": kind, "is_hardware": hardware,
            "dedicated_mib": dedicated_mib, "shared_mib": shared_mib}


def _eng(luid, pid, eng, etype, value):
    hi, lo = luid
    return (f"pid_{pid}_luid_0x{hi:08X}_0x{lo:08X}_phys_0_eng_{eng}_engtype_{etype}", value)


# --- parsing -------------------------------------------------------------

def test_engine_instance_name_yields_adapter_and_engine_type():
    """`pid_1234_luid_0x00000000_0x00000011_phys_0_eng_2_engtype_Compute 0`"""
    parsed = gpu.parse_engine_instance(
        "pid_1234_luid_0x00000000_0x00000011_phys_0_eng_2_engtype_Compute 0")
    assert parsed == (RADEON, "Compute 0")


def test_engine_type_keeps_its_spaces_and_digits():
    """The type is vendor text and the last token is not a number to strip:
    `Compute 0` and `Compute 1` are different engines."""
    assert gpu.parse_engine_instance(
        "pid_7_luid_0x00000000_0x00000011_phys_0_eng_6_engtype_Video JPEG 0") == (
        RADEON, "Video JPEG 0")


def test_engine_instance_name_that_does_not_parse_is_dropped():
    """Guessing a LUID out of an unrecognised name would file one adapter's
    load under another. Anything unparseable is ignored."""
    for bad in ("", "pid_1234", "luid_0x00000000_0x00000011_phys_0",
                "pid_x_luid_0x00000000_0x00000011_phys_0_eng_2_engtype_3D",
                "pid_1_luid_0x00000000_0x00000011_phys_0_eng_2"):
        assert gpu.parse_engine_instance(bad) is None, bad


def test_adapter_memory_instance_name_yields_the_adapter():
    assert gpu.parse_memory_instance("luid_0x00000000_0x00000022_phys_0") == NPU
    assert gpu.parse_memory_instance("luid_0x00000000_0x00000022") is None
    assert gpu.parse_memory_instance("pid_1_luid_0x00000000_0x00000022_phys_0") is None


# --- aggregation ---------------------------------------------------------

def test_utilization_is_summed_per_engine_type_and_capped_at_100():
    """Two processes on one compute engine plus a second engine of the same
    type: 60 + 50 + 30. Task Manager never shows more than 100 for an engine,
    and neither may this."""
    rows = gpu.build(
        [_meta(RADEON, "AMD Radeon(TM) Graphics", gpu.KIND_GPU)],
        [_eng(RADEON, 10, 2, "Compute 0", 60.0),
         _eng(RADEON, 11, 2, "Compute 0", 50.0),
         _eng(RADEON, 10, 5, "Compute 0", 30.0),
         _eng(RADEON, 10, 0, "3D", 12.4)],
        {})
    engines = {e["type"]: e["utilization"] for e in rows[0]["engines"]}
    assert engines == {"Compute 0": 100, "3D": 12}


def test_headline_is_the_busiest_engine_type_and_names_it():
    rows = gpu.build(
        [_meta(RADEON, "Radeon", gpu.KIND_GPU)],
        [_eng(RADEON, 10, 0, "3D", 15.0), _eng(RADEON, 11, 2, "Compute 0", 71.6)],
        {})
    assert rows[0]["utilization"] == 72
    assert rows[0]["busiest"] == "Compute 0"


def test_headline_tie_is_decided_by_engine_type_order():
    """A tie must not flip between snapshots, or the busiest-engine string
    changes on every poll for no reason."""
    samples = [_eng(RADEON, 10, 0, "3D", 40.0), _eng(RADEON, 11, 2, "Compute 0", 40.0)]
    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU)], samples, {})
    again = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU)], list(reversed(samples)), {})
    assert rows[0]["busiest"] == again[0]["busiest"] == "3D"


def test_a_measured_zero_is_reported_as_zero():
    """An idle adapter that has counters is at 0%, which is a measurement.
    It must not be confused with 'no data' and dropped."""
    rows = gpu.build([_meta(NPU, "NPU", gpu.KIND_NPU)],
                     [_eng(NPU, 1, 0, "Compute", 0.0)], {})
    assert rows[0]["utilization"] == 0
    assert rows[0]["engines"] == [{"index": 1, "type": "Compute", "utilization": 0}]


# --- which adapters appear, and how they are numbered --------------------

def test_software_adapters_are_left_out_even_when_they_have_counters():
    """Microsoft Basic Render Driver carries real counters on every Windows
    desktop. It is not what anyone means by 'the GPU'."""
    rows = gpu.build(
        [_meta(RADEON, "Radeon", gpu.KIND_GPU),
         _meta(WARP, "Microsoft Basic Render Driver", gpu.KIND_GPU, hardware=False)],
        [_eng(RADEON, 10, 0, "3D", 5.0), _eng(WARP, 20, 0, "3D", 90.0)],
        {})
    assert [r["name"] for r in rows] == ["Radeon"]


def test_an_untouched_adapter_gets_no_row_and_keeps_its_number():
    """No process has run on adapter 2 since boot, so PDH has no counter
    instance for it. There is nothing measured to publish — and adapter 3
    must not slide down into its slot."""
    rows = gpu.build(
        [_meta(RADEON, "GPU 1", gpu.KIND_GPU),
         _meta((0, 0x00020001), "GPU 2", gpu.KIND_GPU),
         _meta(NPU, "NPU", gpu.KIND_NPU)],
        [_eng(RADEON, 10, 0, "3D", 5.0), _eng(NPU, 10, 0, "Compute", 5.0)],
        {})
    assert [(r["index"], r["name"]) for r in rows] == [(1, "GPU 1"), (3, "NPU")]


def test_an_adapter_with_memory_but_no_engine_sample_still_appears():
    """Memory is the more stable of the two: data can sit resident on the
    GPU for hours with zero utilization. Dropping the adapter because no
    engine sample arrived would erase that. The utilization is then omitted
    rather than written as 0: no engine counter was read, so nothing is
    known about it."""
    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU)], [],
                     {RADEON: {"dedicated": 2 * 1024**3, "shared": None}})
    assert rows[0]["utilization"] is None
    assert rows[0]["engines"] == []
    assert rows[0]["busiest"] == ""


def test_an_adapter_pdh_knows_and_dxcore_does_not_is_reported_as_unknown():
    """Silently hiding an adapter with load on it is worse than a plain name.
    It goes last, after every adapter that could be identified."""
    rows = gpu.build(
        [_meta(RADEON, "Radeon", gpu.KIND_GPU)],
        [_eng(RADEON, 10, 0, "3D", 5.0),
         _eng((0, 0x00020002), 10, 0, "Compute", 9.0),
         _eng((0, 0x00020001), 10, 0, "Compute", 8.0)],
        {})
    assert [(r["index"], r["kind"], r["name"]) for r in rows] == [
        (1, gpu.KIND_GPU, "Radeon"),
        (2, gpu.KIND_UNKNOWN, "Adapter 0x00000000_0x00020001"),
        (3, gpu.KIND_UNKNOWN, "Adapter 0x00000000_0x00020002"),
    ]


def test_adapters_are_numbered_gpu_then_npu_in_enumeration_order():
    rows = gpu.build(
        [_meta(RADEON, "Radeon", gpu.KIND_GPU), _meta(NPU, "NPU", gpu.KIND_NPU)],
        [_eng(RADEON, 10, 0, "3D", 5.0), _eng(NPU, 10, 0, "Compute", 5.0)],
        {})
    assert [(r["index"], r["kind"]) for r in rows] == [(1, gpu.KIND_GPU), (2, gpu.KIND_NPU)]


# --- adapter metadata ----------------------------------------------------

def test_a_type_filter_that_matches_nothing_falls_back_to_the_older_list():
    """Windows 10 has DXCore but not the hardware-type attributes. A filter
    nothing satisfies is not an error there: the list is created valid and
    empty. Read as "this Windows has the attribute", that left a Windows 10
    host with every adapter kind `unknown` and named by LUID."""
    asked = []

    def list_for(attr_hex, kind):
        asked.append((attr_hex, kind))
        if attr_hex == gpu._FALLBACK_LIST:
            return [_meta(RADEON, "Discrete Radeon GPU", kind, dedicated_mib=4096)]
        return []                      # created, and empty

    found = gpu._metadata_adapters(list_for)

    assert [(a["name"], a["kind"], a["dedicated_mib"]) for a in found] == [
        ("Discrete Radeon GPU", gpu.KIND_GPU, 4096)]
    assert asked[-1] == (gpu._FALLBACK_LIST, gpu.KIND_GPU)


def test_type_filters_that_match_keep_their_kinds_and_skip_the_fallback():
    gpu_type, npu_type = gpu._LISTS[0][0], gpu._LISTS[1][0]

    def list_for(attr_hex, kind):
        assert attr_hex != gpu._FALLBACK_LIST, "fallback used although a type filter matched"
        return {gpu_type: [_meta(RADEON, "Radeon", kind)],
                npu_type: [_meta(NPU, "NPU", kind)]}.get(attr_hex, [])

    found = gpu._metadata_adapters(list_for)

    assert [(a["name"], a["kind"]) for a in found] == [
        ("Radeon", gpu.KIND_GPU), ("NPU", gpu.KIND_NPU)]


def test_no_list_matching_anything_leaves_the_metadata_empty():
    assert gpu._metadata_adapters(lambda attr_hex, kind: []) == []


# --- memory --------------------------------------------------------------

def test_memory_is_published_in_mib_with_a_percent_against_the_total():
    """Task Manager shows `9.68/12.50 GB (77%)`. MiB keeps the number inside
    Gauge32; the percent is computed here because a LibreNMS custom OID can
    only read one leaf, never divide two."""
    rows = gpu.build(
        [_meta(RADEON, "Radeon", gpu.KIND_GPU,
               dedicated_mib=12 * 1024 + 512, shared_mib=24 * 1024 + 576)],
        [],
        {RADEON: {"dedicated": 9 * 1024**3 + 700 * 1024**2, "shared": 1312 * 1024**2}},
    )
    r = rows[0]
    assert (r["dedicated_used_mib"], r["dedicated_total_mib"], r["dedicated_utilization"]) == (
        9 * 1024 + 700, 12 * 1024 + 512, 77)
    assert (r["shared_used_mib"], r["shared_total_mib"], r["shared_utilization"]) == (
        1312, 24 * 1024 + 576, 5)


def test_memory_without_a_total_has_no_percent():
    """The NPU has no dedicated segment: usage 0, total 0. 0/0 is not 0%, it is
    nothing, and it is published as nothing."""
    rows = gpu.build([_meta(NPU, "NPU", gpu.KIND_NPU, dedicated_mib=0, shared_mib=None)],
                     [_eng(NPU, 10, 0, "Compute", 1.0)],
                     {NPU: {"dedicated": 0, "shared": 512 * 1024**2}})
    r = rows[0]
    assert (r["dedicated_used_mib"], r["dedicated_total_mib"], r["dedicated_utilization"]) == (
        0, 0, None)
    assert (r["shared_used_mib"], r["shared_total_mib"], r["shared_utilization"]) == (
        512, None, None)


def test_memory_use_above_the_reported_total_caps_at_100_percent():
    """Drivers can report more in use than the nominal segment (shared memory
    is not a hard limit). 120% on a graph reads as a fault."""
    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU, shared_mib=1024)], [],
                     {RADEON: {"dedicated": None, "shared": 2048 * 1024**2}})
    assert rows[0]["shared_utilization"] == 100


# --- text ----------------------------------------------------------------

def test_names_are_shortened_and_control_characters_removed():
    """The agent caps a single varbind at 1400 bytes and never fragments. A
    driver description is not trusted to respect either."""
    rows = gpu.build([_meta(RADEON, "A" * 80 + "\x00" + "B", gpu.KIND_GPU)],
                     [_eng(RADEON, 10, 0, "C" * 40, 1.0)], {})
    assert rows[0]["name"] == "A" * 64
    assert rows[0]["engines"][0]["type"] == "C" * 32


def test_luid_is_written_the_way_task_manager_and_pdh_write_it():
    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU)],
                     [_eng(RADEON, 10, 0, "3D", 1.0)], {})
    assert rows[0]["luid_text"] == "0x00000000_0x00000011"


def test_rows_contain_only_values_an_snmp_agent_can_encode():
    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU, dedicated_mib=1, shared_mib=2)],
                     [_eng(RADEON, 10, 0, "3D", 1.6)], {RADEON: {"dedicated": 1, "shared": 2}})

    def plain(v):
        return v is None or isinstance(v, (str, int)) and not isinstance(v, bool)

    for r in rows:
        assert all(plain(v) for k, v in r.items() if k != "engines"), r
        assert all(plain(v) for e in r["engines"] for v in e.values()), r


# --- the agent side: where the rows land ---------------------------------

def _lift(*names):
    """Lift `octet` and `_emit_gpu` out of the agent source.

    Importing the agent needs winreg and ctypes.windll; ast keeps this
    runnable on Linux exactly like test_collector_health does."""
    from pysnmp.proto import rfc1902

    tree = ast.parse(AGENT.read_text(encoding="utf-8"))
    ns = {"rfc1902": rfc1902}
    found = set()
    wanted = {"JT", "JTGPU", "JTGPUE", "U32"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "<agent>", "exec"), ns)  # noqa: S102
            found.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted):
            exec(compile(ast.Module([node], []), "<agent>", "exec"), ns)  # noqa: S102
    assert found == set(names), f"not found in the agent: {set(names) - found}"
    return ns


JT = (1, 3, 6, 1, 4, 1, 99999, 1)


def _emit(rows):
    ns = _lift("octet", "_emit_gpu")
    leaves: dict[tuple, object] = {}

    def add(oid, value):
        assert oid not in leaves, f"{oid} added twice"
        leaves[tuple(oid)] = value

    ns["_emit_gpu"](add, ns["octet"], rows)
    return leaves


def _leaf(leaves, oid):
    assert oid in leaves, f"missing leaf {oid}; have {sorted(leaves)}"
    return leaves[oid]


def test_adapter_row_lands_on_the_gpu_adapter_table():
    from pysnmp.proto import rfc1902

    rows = gpu.build(
        [_meta(RADEON, "AMD Radeon(TM) Graphics", gpu.KIND_GPU,
               dedicated_mib=16384, shared_mib=32768)],
        [_eng(RADEON, 10, 2, "Compute 0", 72.0)],
        {RADEON: {"dedicated": 8192 * 1024**2, "shared": 8192 * 1024**2}},
    )
    leaves = _emit(rows)
    a = (1,)
    assert isinstance(_leaf(leaves, JT + (4, 1, 1) + a), rfc1902.Integer32)
    assert int(_leaf(leaves, JT + (4, 1, 1) + a)) == 1                     # jtGpuIndex
    assert bytes(_leaf(leaves, JT + (4, 1, 2) + a)) == b"AMD Radeon(TM) Graphics"
    assert bytes(_leaf(leaves, JT + (4, 1, 3) + a)) == b"0x00000000_0x00000011"
    assert int(_leaf(leaves, JT + (4, 1, 4) + a)) == 1                     # jtGpuKind: GPU
    util = _leaf(leaves, JT + (4, 1, 5) + a)
    assert isinstance(util, rfc1902.Gauge32) and int(util) == 72
    assert bytes(_leaf(leaves, JT + (4, 1, 6) + a)) == b"Compute 0"
    assert int(_leaf(leaves, JT + (4, 1, 7) + a)) ==  8192                 # dedicated used
    assert int(_leaf(leaves, JT + (4, 1, 8) + a)) == 16384                 # dedicated total
    assert int(_leaf(leaves, JT + (4, 1, 9) + a)) == 50                    # dedicated %
    assert int(_leaf(leaves, JT + (4, 1, 10) + a)) == 8192                 # shared used
    assert int(_leaf(leaves, JT + (4, 1, 11) + a)) == 32768                # shared total
    assert int(_leaf(leaves, JT + (4, 1, 12) + a)) == 25                   # shared %


def test_engine_rows_land_on_the_gpu_engine_table_numbered_by_type():
    from pysnmp.proto import rfc1902

    rows = gpu.build([_meta(RADEON, "Radeon", gpu.KIND_GPU)],
                     [_eng(RADEON, 10, 2, "Compute 0", 72.0), _eng(RADEON, 10, 0, "3D", 3.0)],
                     {})
    leaves = _emit(rows)
    e3d, ecmp = (1, 1), (1, 2)      # "3D" sorts before "Compute 0"
    assert int(_leaf(leaves, JT + (4, 2, 1) + e3d)) == 1                  # jtGpuEngineIndex
    assert bytes(_leaf(leaves, JT + (4, 2, 2) + e3d)) == b"3D"
    assert int(_leaf(leaves, JT + (4, 2, 3) + e3d)) == 3
    assert int(_leaf(leaves, JT + (4, 2, 1) + ecmp)) == 2
    assert bytes(_leaf(leaves, JT + (4, 2, 2) + ecmp)) == b"Compute 0"
    v = _leaf(leaves, JT + (4, 2, 3) + ecmp)
    assert isinstance(v, rfc1902.Gauge32) and int(v) == 72


def test_an_unmeasured_value_leaves_no_leaf_behind():
    """A missing total is omitted, not zero: 0 MiB of memory would be read as
    an adapter without memory."""
    rows = gpu.build([_meta(NPU, "NPU", gpu.KIND_NPU,
                            dedicated_mib=0, shared_mib=None)],
                     [_eng(NPU, 10, 0, "Compute", 0.0)],
                     {NPU: {"dedicated": 0, "shared": 512 * 1024**2}})
    leaves = _emit(rows)
    a = (1,)
    assert JT + (4, 1, 8) + a in leaves and int(leaves[JT + (4, 1, 8) + a]) == 0
    for col in (9, 11, 12):
        assert JT + (4, 1, col) + a not in leaves, col
    assert int(_leaf(leaves, JT + (4, 1, 10) + a)) == 512


def test_no_rows_means_no_leaves_at_all():
    assert _emit([]) == {}


def test_collector_table_row_for_gpu_is_registered():
    """The agent must ask for the GPU collector by name, and the import has to
    be optional the way `sensors` is: one module missing must not stop the
    agent from answering everything else."""
    src = AGENT.read_text(encoding="utf-8")
    assert "import gpu as _gpu" in src
    assert '_collector("gpu",' in src


def test_gpu_tables_take_the_first_free_branch_under_the_enterprise_root():
    """JT.1 is the agent, JT.2 the collector table, JT.3 disk health. A table
    placed under a branch that already means something else replaces it on
    every walk."""
    import re

    src = AGENT.read_text(encoding="utf-8")
    bases = {m.group(1): tuple(int(x) for x in m.group(2).split(",") if x.strip())
             for m in re.finditer(r"^(JT\w*)\s*=\s*JT \+ \(([\d, ]+)\)", src, re.M)}
    assert bases["JTGPU"] == (4, 1)
    assert bases["JTGPUE"] == (4, 2)
    others = {k: v for k, v in bases.items() if k not in ("JTGPU", "JTGPUE")}
    assert others, "no other JT branch found: the pattern no longer matches"
    for name, suffix in others.items():
        assert suffix[:1] != (4,), f"{name} already occupies JT.4"
    assert (DEPLOY / "gpu.py").exists()


def _row(luid, utilization, **extra):
    """One adapter row as build() returns it, with only `utilization` set."""
    row = {"index": 1, "luid_text": gpu._luid_text(luid), "name": "x",
           "kind": gpu.KIND_NPU, "utilization": utilization, "busiest": "", "engines": [],
           "dedicated_used_mib": None, "dedicated_total_mib": None,
           "dedicated_utilization": None, "shared_used_mib": None, "shared_total_mib": None,
           "shared_utilization": None}
    row.update(extra)
    return row


def test_a_burst_is_still_visible_after_it_ends():
    """The snapshot is five seconds wide, and LibreNMS polls every five
    minutes. A 15-second burst that ended a minute ago reads 0 on the
    instantaneous gauge, so a graph of that gauge shows an idle accelerator
    however busy it really was. The peak and the average over the window
    are what make a bursty workload visible."""
    history = [(700.0 + 5 * i, v) for i, v in enumerate([0] * 57 + [85] * 3)]
    assert gpu.window_stats(history, now=995.0) == (4, 85)


def test_the_window_is_five_minutes_because_that_is_how_often_librenms_polls():
    assert gpu.WINDOW_S == 300
    history = [(500.0, 100), (700.0, 10), (900.0, 10)]
    assert gpu.window_stats(history, now=900.0) == (10, 10)     # 500 is outside
    assert gpu.window_stats(history, now=705.0) == (40, 100)    # 500 is inside


def test_without_one_usable_sample_the_average_and_peak_are_unknown():
    assert gpu.window_stats([], now=1000.0) == (None, None)
    assert gpu.window_stats([(995.0, None), (1000.0, None)], now=1000.0) == (None, None)
    assert gpu.window_stats([(995.0, None), (1000.0, 7)], now=1000.0) == (7, 7)


def test_each_adapter_keeps_its_own_history_and_a_gone_adapter_is_forgotten():
    history = {}
    first = gpu.remember(history, [_row(NPU, 21)], now=100.0)
    assert (first[0]["utilization_avg"], first[0]["utilization_peak"]) == (21, 21)
    npu, radeon = gpu.remember(history, [_row(NPU, 0), _row(RADEON, 50)], now=105.0)
    assert (npu["utilization"], npu["utilization_avg"], npu["utilization_peak"]) == (0, 10, 21)
    assert (radeon["utilization_avg"], radeon["utilization_peak"]) == (50, 50)
    gpu.remember(history, [_row(RADEON, 0)], now=110.0)
    assert set(history) == {gpu._luid_text(RADEON)}, \
        "an adapter that left must not keep its samples"


def test_history_is_bounded_by_the_window_not_by_uptime():
    history = {}
    for i in range(2000):              # 2000 five-second samples: almost three hours
        gpu.remember(history, [_row(NPU, 3)], now=100.0 + 5 * i)
    assert len(history[gpu._luid_text(NPU)]) == 61     # 300 s / 5 s, plus the sample on the edge
    row = gpu.remember(history, [_row(NPU, 3)], now=100.0 + 5 * 2000)[0]
    assert (row["utilization_avg"], row["utilization_peak"]) == (3, 3)


def test_the_adapter_row_carries_the_five_minute_average_and_peak():
    leaves = _emit([_row(NPU, 0, utilization_avg=4, utilization_peak=85)])
    a = (1,)
    assert int(_leaf(leaves, JT + (4, 1, 13) + a)) == 4       # jtGpuUtilizationAvg
    assert int(_leaf(leaves, JT + (4, 1, 14) + a)) == 85      # jtGpuUtilizationPeak
    leaves = _emit([_row(NPU, 0)])
    assert JT + (4, 1, 13) + a not in leaves
    assert JT + (4, 1, 14) + a not in leaves
