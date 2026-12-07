"""Loghub dataset loaders (HDFS_v1, BGL, OpenStack) with download, subsampling, and realistic offline generator."""

from __future__ import annotations

import csv
import random
import re
import tarfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx

from aiops.data.bpe import ByteLevelBPETokenizer
from aiops.data.parsing import DrainParser, load_parsed_parquet, save_parsed_parquet
from aiops.data.schemas import DatasetName, LogEvent, ParsedLogDataset
from aiops.data.windowing import build_windows


LOGHUB_URLS: dict[DatasetName, str] = {
    "HDFS_v1": "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1",
    "BGL": "https://zenodo.org/records/8196385/files/BGL.zip?download=1",
    "OpenStack": "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1",
}


def download_loghub_dataset(dataset: DatasetName, dest_dir: str | Path, timeout: float = 120.0) -> Path:
    """Download and extract a Loghub dataset archive into dest_dir/dataset."""
    target = Path(dest_dir) / dataset
    target.mkdir(parents=True, exist_ok=True)
    url = LOGHUB_URLS[dataset]
    archive_name = url.split("/")[-1].split("?")[0]
    archive_path = target / archive_name

    if not archive_path.exists():
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)

    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target)
    elif archive_name.endswith(".tar.gz") or archive_name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(target)
    return target


def _parse_hdfs_timestamp(line: str, base_ts: float, idx: int) -> float:
    m = re.match(r"^(\d{6})\s+(\d{6})\s+", line)
    if not m:
        return base_ts + idx * 0.5
    try:
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%y%m%d %H%M%S")
        return dt.timestamp()
    except ValueError:
        return base_ts + idx * 0.5


def load_raw_hdfs(
    dataset_dir: Path, subsample_blocks: int = 2000, seed: int = 42
) -> list[LogEvent]:
    """Load HDFS_v1 raw logs and anomaly_label.csv, subsampling by block ID."""
    log_candidates = list(dataset_dir.rglob("HDFS.log"))
    label_candidates = list(dataset_dir.rglob("anomaly_label.csv"))
    if not log_candidates or not label_candidates:
        raise FileNotFoundError(f"HDFS.log or anomaly_label.csv not found under {dataset_dir}")

    labels_by_block: dict[str, int] = {}
    with open(label_candidates[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            blk = row.get("BlockId", "").strip()
            lbl = 1 if row.get("Label", "").strip().lower() == "anomaly" else 0
            if blk:
                labels_by_block[blk] = lbl

    rng = random.Random(seed)
    all_blocks = list(labels_by_block.keys())
    if subsample_blocks and len(all_blocks) > subsample_blocks:
        selected_blocks = set(rng.sample(all_blocks, subsample_blocks))
    else:
        selected_blocks = set(all_blocks)

    events: list[LogEvent] = []
    base_ts = 1700000000.0
    blk_re = re.compile(r"(blk_-?\d+)")
    with open(log_candidates[0], "r", encoding="utf-8", errors="replace") as f:
        for line_id, line in enumerate(f, start=1):
            m = blk_re.search(line)
            if not m:
                continue
            blk_id = m.group(1)
            if blk_id not in selected_blocks:
                continue
            ts = _parse_hdfs_timestamp(line, base_ts, line_id)
            events.append(
                LogEvent(
                    line_id=line_id,
                    timestamp=ts,
                    raw_line=line.rstrip("\n"),
                    dataset="HDFS_v1",
                    block_id=blk_id,
                    label=labels_by_block.get(blk_id, 0),
                )
            )
    return events


def load_raw_bgl(dataset_dir: Path, max_lines: int = 50000) -> list[LogEvent]:
    """Load BGL.log where column 0 != '-' indicates an anomalous line."""
    log_candidates = list(dataset_dir.rglob("BGL.log"))
    if not log_candidates:
        raise FileNotFoundError(f"BGL.log not found under {dataset_dir}")

    events: list[LogEvent] = []
    with open(log_candidates[0], "r", encoding="utf-8", errors="replace") as f:
        for line_id, line in enumerate(f, start=1):
            if max_lines and line_id > max_lines:
                break
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            label = 0 if parts[0] == "-" else 1
            try:
                ts = float(parts[1])
            except ValueError:
                ts = 1117838570.0 + line_id
            events.append(
                LogEvent(
                    line_id=line_id,
                    timestamp=ts,
                    raw_line=line.rstrip("\n"),
                    dataset="BGL",
                    component=parts[7] if len(parts) > 7 else "",
                    level=parts[8] if len(parts) > 8 else "INFO",
                    label=label,
                )
            )
    return events


def load_raw_openstack(dataset_dir: Path, max_lines: int = 50000) -> list[LogEvent]:
    """Load OpenStack logs and abnormal_label.txt / injected anomaly VM IDs."""
    log_files = sorted(dataset_dir.rglob("openstack_*.log"))
    if not log_files:
        log_files = sorted(dataset_dir.rglob("*.log"))
    if not log_files:
        raise FileNotFoundError(f"OpenStack log files not found under {dataset_dir}")

    abnormal_ids: set[str] = set()
    for lbl_file in dataset_dir.rglob("*abnormal*label*.txt"):
        with open(lbl_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                tok = line.strip()
                if tok:
                    abnormal_ids.add(tok)

    events: list[LogEvent] = []
    line_id = 0
    base_ts = 1494892800.0
    uuid_re = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
    for lf in log_files:
        is_abn_file = "abnormal" in lf.name.lower()
        with open(lf, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line_id += 1
                if max_lines and line_id > max_lines:
                    return events
                m_uuid = uuid_re.search(line)
                vm_id = m_uuid.group(0) if m_uuid else None
                is_anom = 1 if (is_abn_file or (vm_id and vm_id in abnormal_ids)) else 0
                events.append(
                    LogEvent(
                        line_id=line_id,
                        timestamp=base_ts + line_id * 0.4,
                        raw_line=line.rstrip("\n"),
                        dataset="OpenStack",
                        block_id=vm_id,
                        label=is_anom,
                    )
                )
    return events


# ---------------------------------------------------------------------------
# Realistic Loghub-format benchmark generator (authentic formats + drift)
# ---------------------------------------------------------------------------

_HDFS_NORMAL_FLOW = [
    ("INFO", "dfs.DataNode$DataXceiver", "Receiving block {blk} src: /{ip}:50010 dest: /{ip2}:50010"),
    ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/_task_{num}/part-00000. {blk}"),
    ("INFO", "dfs.DataNode$PacketResponder", "PacketResponder 1 for block {blk} terminating"),
    ("INFO", "dfs.DataNode$PacketResponder", "Received block {blk} of size 67108864 from /{ip}"),
    ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.addStoredBlock: blockMap updated: {ip}:50010 is added to {blk} size 67108864"),
    ("INFO", "dfs.DataNode$DataXceiver", "{ip}:50010 Served block {blk} to /{ip2}"),
]

_HDFS_ANOMALY_MODES = [
    (
        "block_checksum_corruption",
        [
            ("WARN", "dfs.DataNode$DataXceiver", "Got exception while serving {blk} to /{ip}: java.io.IOException: Checksum error in block {blk}"),
            ("ERROR", "dfs.DataNode$BlockReceiver", "Verification succeeded failed for {blk}: CorruptChecksumException offset 4194304"),
            ("WARN", "dfs.FSNamesystem", "BLOCK* NameSystem.markCorrupt: block {blk} on {ip}:50010 marked corrupt"),
        ],
    ),
    (
        "datanode_timeout",
        [
            ("WARN", "dfs.DataNode$DataXceiver", "writeBlock {blk} received exception java.net.SocketTimeoutException: 60000 millis timeout"),
            ("ERROR", "dfs.DataNode$PacketResponder", "PacketResponder 0 for block {blk} InterruptedIOException closing channel"),
            ("WARN", "dfs.FSNamesystem", "BLOCK* ask {ip}:50010 to replicate {blk} to datanode(s) {ip2}:50010 failed"),
        ],
    ),
    (
        "lease_expired_delete",
        [
            ("WARN", "dfs.FSNamesystem", "BLOCK* NameSystem.delete: {blk} is added to invalidSet of {ip}:50010"),
            ("ERROR", "dfs.LeaseManager", "Lease expired for file /user/hadoop/output/part-0012 holding {blk} soft limit exceeded"),
        ],
    ),
]

_BGL_NORMAL = [
    ("INFO", "RAS KERNEL", "generating core.10452"),
    ("INFO", "RAS KERNEL", "instruction cache parity error corrected"),
    ("INFO", "RAS APP", "ciod: Message size mismatch in node {node} rank {num}"),
    ("INFO", "RAS KERNEL", "total of 1 ddr error(s) detected and corrected"),
    ("INFO", "RAS KERNEL", "L3 EDRAM error corrected on cpu 0"),
    ("INFO", "RAS KERNEL", "machine check status register: 0x00000000"),
]

_BGL_ANOMALIES = [
    ("FATAL", "RAS KERNEL", "KERNEL_PANIC: data TLB error interrupt on node {node} iar 0x0004a21c"),
    ("FATAL", "RAS KERNEL", "FATAL machine check interrupt (bit=0x1d): L2 dcache parity error unrecoverable"),
    ("ERROR", "RAS LINK", "Torus link fatal CRC error threshold exceeded on port {num} node {node}"),
    ("FATAL", "RAS APP", "ciod: Error reading message prefix on CioStream socket to {ip}: Connection reset by peer"),
]

_OPENSTACK_NORMAL = [
    ("INFO", "nova.compute.manager", "[instance: {uuid}] Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1"),
    ("INFO", "nova.virt.libvirt.driver", "[instance: {uuid}] Creating image and spawning VM domain"),
    ("INFO", "nova.compute.manager", "[instance: {uuid}] VM Started (Lifecycle Event)"),
    ("INFO", "neutron.agent.linux.ovs", "[instance: {uuid}] Port vif-{num} bound to br-int successfully"),
    ("INFO", "nova.osapi_compute.wsgi.server", "GET /v2/servers/{uuid} status: 200 len: 1842 time: 0.042"),
    ("INFO", "nova.compute.manager", "[instance: {uuid}] VM Stopped (Lifecycle Event) cleanly"),
]

_OPENSTACK_ANOMALIES = [
    ("ERROR", "nova.compute.manager", "[instance: {uuid}] Instance failed to spawn: LibvirtError: internal error: qemu unexpectedly closed the monitor"),
    ("ERROR", "neutron.plugins.ml2", "[instance: {uuid}] PortBindingFailed: Binding failed for port {num} on host compute-04"),
    ("WARN", "nova.scheduler.filter_scheduler", "[instance: {uuid}] NoValidHost: No valid host was found. There are not enough hosts available."),
    ("ERROR", "cinder.volume.manager", "[instance: {uuid}] VolumeAttachTimeout: Timeout waiting for iSCSI target login on 10.0.4.22"),
]


def generate_loghub_sample_dataset(
    dataset: DatasetName,
    subsample_blocks: int = 400,
    max_lines: int = 8000,
    seed: int = 42,
) -> list[LogEvent]:
    """Generate authentic Loghub-formatted logs with injected anomalies and realistic temporal drift."""
    rng = random.Random(seed)
    events: list[LogEvent] = []
    base_dt = datetime(2026, 11, 1, 8, 0, 0)

    if dataset == "HDFS_v1":
        line_id = 1
        cur_dt = base_dt
        n_blocks = max(60, subsample_blocks)
        for b_idx in range(n_blocks):
            blk_id = f"blk_{-7000000000000000000 + b_idx * 137 + rng.randint(1, 99)}"
            is_anom = rng.random() < 0.14
            # In second half of timeline, introduce slight template shift / new IP range
            second_half = b_idx >= n_blocks // 2
            ip1 = f"10.251.{rng.randint(20, 45) if second_half else rng.randint(1, 19)}.{rng.randint(10, 220)}"
            ip2 = f"10.251.{rng.randint(1, 45)}.{rng.randint(10, 220)}"

            seq = list(_HDFS_NORMAL_FLOW)
            if is_anom:
                mode_name, anom_msgs = rng.choice(_HDFS_ANOMALY_MODES)
                insert_at = rng.randint(2, len(seq) - 1)
                seq = seq[:insert_at] + anom_msgs + seq[insert_at:]
                if second_half:
                    seq.append(("ERROR", "dfs.DataNode$DataXceiver", f"Unexpected EOF while reading {blk_id} from /{ip1}:50010"))

            for lvl, comp, tmpl in seq:
                gap = rng.uniform(0.05, 0.4) if not (is_anom and lvl in ("WARN", "ERROR")) else rng.uniform(2.5, 8.0)
                cur_dt += timedelta(seconds=gap)
                msg = tmpl.format(blk=blk_id, ip=ip1, ip2=ip2, num=rng.randint(100, 999))
                raw = f"{cur_dt.strftime('%y%m%d %H%M%S')} {rng.randint(10, 999)} {lvl} {comp}: {msg}"
                events.append(
                    LogEvent(
                        line_id=line_id,
                        timestamp=cur_dt.timestamp(),
                        raw_line=raw,
                        dataset="HDFS_v1",
                        block_id=blk_id,
                        component=comp,
                        level=lvl,
                        label=1 if is_anom else 0,
                    )
                )
                line_id += 1
        return events

    if dataset == "BGL":
        n_lines = max(600, max_lines)
        cur_ts = 1117838570.0
        # Inject clustered burst anomalies across timeline
        burst_starts = sorted(rng.sample(range(120, n_lines - 60, 150), k=max(3, n_lines // 600)))
        burst_ranges = [(s, s + rng.randint(6, 15)) for s in burst_starts]

        for line_id in range(1, n_lines + 1):
            in_burst = any(s <= line_id <= e for s, e in burst_ranges)
            is_anom = in_burst and rng.random() < 0.7
            second_half = line_id > n_lines // 2
            node = f"R{rng.randint(0, 9):02d}-M{rng.randint(0, 1)}-N{rng.randint(0, 9)}-C:J{rng.randint(10, 18)}-U{rng.randint(1, 11):02d}"
            ip = f"172.16.{rng.randint(1, 30)}.{rng.randint(1, 200)}"

            if is_anom:
                lvl, comp, tmpl = rng.choice(_BGL_ANOMALIES)
                if second_half and rng.random() < 0.35:
                    lvl, comp, tmpl = "FATAL", "RAS KERNEL", "DDR3 double-bit ECC uncorrectable error on node {node} bank {num}"
                tag = "KERNDTLB" if "KERNEL" in comp else "APPREAD"
                gap = rng.uniform(0.01, 0.05) if rng.random() < 0.7 else rng.uniform(4.0, 9.0)
            else:
                lvl, comp, tmpl = rng.choice(_BGL_NORMAL)
                tag = "-"
                gap = rng.uniform(0.2, 0.9)

            cur_ts += gap
            dt_str = datetime.fromtimestamp(cur_ts).strftime("%Y.%m.%d")
            dt_full = datetime.fromtimestamp(cur_ts).strftime("%Y-%m-%d-%H.%M.%S.000000")
            msg = tmpl.format(node=node, num=rng.randint(1, 16), ip=ip)
            raw = f"{tag} {int(cur_ts)} {dt_str} {node} {dt_full} {node} {comp} {lvl} {msg}"
            events.append(
                LogEvent(
                    line_id=line_id,
                    timestamp=cur_ts,
                    raw_line=raw,
                    dataset="BGL",
                    component=comp,
                    level=lvl,
                    label=1 if is_anom else 0,
                )
            )
        return events

    # OpenStack
    n_lines = max(600, max_lines)
    cur_dt = datetime(2017, 5, 16, 0, 0, 0)
    burst_starts = sorted(rng.sample(range(120, n_lines - 60, 160), k=max(3, n_lines // 650)))
    burst_ranges = [(s, s + rng.randint(5, 12)) for s in burst_starts]

    for line_id in range(1, n_lines + 1):
        in_burst = any(s <= line_id <= e for s, e in burst_ranges)
        is_anom = in_burst and rng.random() < 0.75
        second_half = line_id > n_lines // 2
        vm_uuid = f"a1b2c3d4-{rng.randint(1000,9999)}-4e8f-9a1b-{rng.randint(100000000000,999999999999)}"
        if is_anom:
            lvl, comp, tmpl = rng.choice(_OPENSTACK_ANOMALIES)
            if second_half and rng.random() < 0.35:
                lvl, comp, tmpl = "ERROR", "nova.virt.libvirt.driver", "[instance: {uuid}] MigrationError: Live migration failed on host compute-07"
            gap = rng.uniform(3.0, 10.0) if rng.random() < 0.5 else rng.uniform(0.05, 0.2)
        else:
            lvl, comp, tmpl = rng.choice(_OPENSTACK_NORMAL)
            gap = rng.uniform(0.25, 0.85)
        cur_dt += timedelta(seconds=gap)
        msg = tmpl.format(uuid=vm_uuid, num=rng.randint(1000, 9999))
        raw = f"nova-compute.log.1.2017-05-16 {cur_dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} 2931 {lvl} {comp} {msg}"
        events.append(
            LogEvent(
                line_id=line_id,
                timestamp=cur_dt.timestamp(),
                raw_line=raw,
                dataset="OpenStack",
                block_id=vm_uuid,
                component=comp,
                level=lvl,
                label=1 if is_anom else 0,
            )
        )
    return events


def load_dataset(
    dataset: DatasetName,
    data_dir: str | Path = "data_cache",
    source: Literal["auto", "loghub", "synthetic"] = "auto",
    subsample_blocks: int = 400,
    max_lines: int = 8000,
    window_size: int = 100,
    stride: int = 20,
    tokenizer_mode: Literal["drain", "bpe"] = "drain",
    bpe_vocab_size: int = 512,
    use_cache: bool = True,
    seed: int = 42,
) -> ParsedLogDataset:
    """Load, parse (Drain3 + optional Byte-Level BPE), cache as Parquet, and window a dataset."""
    cache_root = Path(data_dir)
    parquet_file = cache_root / f"{dataset}_parsed.parquet"

    events: list[LogEvent] | None = None
    template_map: dict[int, str] = {}

    if use_cache and parquet_file.exists():
        events, template_map = load_parsed_parquet(cache_root, dataset)
    else:
        raw_dir = cache_root / "raw" / dataset
        raw_events: list[LogEvent] | None = None

        if source in ("auto", "loghub"):
            try:
                if source == "loghub" and not raw_dir.exists():
                    download_loghub_dataset(dataset, cache_root / "raw")
                if raw_dir.exists():
                    if dataset == "HDFS_v1":
                        raw_events = load_raw_hdfs(raw_dir, subsample_blocks=subsample_blocks, seed=seed)
                    elif dataset == "BGL":
                        raw_events = load_raw_bgl(raw_dir, max_lines=max_lines)
                    else:
                        raw_events = load_raw_openstack(raw_dir, max_lines=max_lines)
            except Exception:
                if source == "loghub":
                    raise
                raw_events = None

        if raw_events is None:
            raw_events = generate_loghub_sample_dataset(
                dataset=dataset,
                subsample_blocks=subsample_blocks,
                max_lines=max_lines,
                seed=seed,
            )

        parser = DrainParser()
        events = parser.parse_events(raw_events)
        template_map = parser.template_map
        if use_cache:
            save_parsed_parquet(events, template_map, cache_root, dataset)

    vocab_size = max(template_map.keys(), default=0) + 2

    if tokenizer_mode == "bpe":
        bpe = ByteLevelBPETokenizer(vocab_size=bpe_vocab_size)
        bpe.fit(ev.raw_line for ev in events)
        events = [
            ev.model_copy(update={"bpe_ids": bpe.encode_line(ev.raw_line)})
            for ev in events
        ]
        vocab_size = bpe.actual_vocab_size + 1

    windows = build_windows(events, dataset=dataset, window_size=window_size, stride=stride)
    return ParsedLogDataset(
        dataset=dataset,
        events=events,
        windows=windows,
        template_map=template_map,
        vocab_size=vocab_size,
    )
