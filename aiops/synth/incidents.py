"""10 hand-crafted gold incidents + 100+ synthetic evaluation incidents + 20 adversarial no-match cases."""

from __future__ import annotations

import random

from pydantic import BaseModel, Field

from aiops.data.parsing import DrainParser
from aiops.data.schemas import DatasetName, LogEvent, LogWindow


class IncidentCase(BaseModel):
    """Gold or synthetic evaluation incident with expected diagnosis and retrieval ground truth."""

    incident_id: str
    dataset: DatasetName
    window: LogWindow
    expected_root_cause: str
    expected_runbook_id: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    expected_suspicious_line_ids: list[int] = Field(default_factory=list)
    is_adversarial_no_match: bool = False


def _make_window_from_lines(
    window_id: str,
    dataset: DatasetName,
    lines: list[tuple[int, float, str, int]],
    block_id: str | None = None,
) -> LogWindow:
    parser = DrainParser()
    events: list[LogEvent] = []
    for lid, ts, raw, lbl in lines:
        ev_id, tmpl = parser.parse_line(raw, dataset)
        events.append(
            LogEvent(
                line_id=lid,
                timestamp=ts,
                raw_line=raw,
                dataset=dataset,
                block_id=block_id,
                label=lbl,
                event_id=ev_id,
                template=tmpl,
            )
        )
    anom = [e.line_id for e in events if e.label == 1]
    return LogWindow(
        window_id=window_id,
        dataset=dataset,
        start_line_id=events[0].line_id,
        end_line_id=events[-1].line_id,
        line_ids=[e.line_id for e in events],
        timestamps=[e.timestamp for e in events],
        event_ids=[e.event_id for e in events],
        templates=[e.template for e in events],
        raw_lines=[e.raw_line for e in events],
        label=1 if anom else 0,
        anomalous_line_ids=anom,
        metadata={"block_id": block_id} if block_id else {},
    )


def get_gold_incidents() -> list[IncidentCase]:
    """Return 10 hand-written gold incidents across HDFS_v1, BGL, and OpenStack."""
    specs = [
        # 4 HDFS_v1 gold incidents
        (
            "GOLD-01",
            "HDFS_v1",
            "RB-HDFS-001",
            "DataNode block checksum corruption causing CorruptChecksumException and markCorrupt",
            ["checksum", "corrupt", "CorruptChecksumException", "fsck"],
            "blk_-100001",
            [
                (101, 1700000001.0, "081109 203615 148 INFO dfs.DataNode$DataXceiver: Receiving block blk_-100001 src: /10.251.10.1:50010 dest: /10.251.10.2:50010", 0),
                (102, 1700000001.2, "081109 203615 148 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/part-0. blk_-100001", 0),
                (103, 1700000006.5, "081109 203620 149 WARN dfs.DataNode$DataXceiver: Got exception while serving blk_-100001 to /10.251.10.3: java.io.IOException: Checksum error in block blk_-100001", 1),
                (104, 1700000007.0, "081109 203621 150 ERROR dfs.DataNode$BlockReceiver: Verification succeeded failed for blk_-100001: CorruptChecksumException offset 4194304", 1),
                (105, 1700000007.4, "081109 203621 151 WARN dfs.FSNamesystem: BLOCK* NameSystem.markCorrupt: block blk_-100001 on 10.251.10.2:50010 marked corrupt", 1),
                (106, 1700000007.6, "081109 203622 152 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-100001 terminating", 0),
            ],
        ),
        (
            "GOLD-02",
            "HDFS_v1",
            "RB-HDFS-002",
            "DataNode writeBlock pipeline stalled with SocketTimeoutException (60000 millis timeout)",
            ["SocketTimeoutException", "writeBlock", "pipeline", "timeout"],
            "blk_-100002",
            [
                (201, 1700000100.0, "081109 203740 120 INFO dfs.DataNode$DataXceiver: Receiving block blk_-100002 src: /10.251.11.4:50010 dest: /10.251.11.5:50010", 0),
                (202, 1700000100.3, "081109 203740 121 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/part-1. blk_-100002", 0),
                (203, 1700000160.3, "081109 203840 122 WARN dfs.DataNode$DataXceiver: writeBlock blk_-100002 received exception java.net.SocketTimeoutException: 60000 millis timeout", 1),
                (204, 1700000160.8, "081109 203840 123 ERROR dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-100002 InterruptedIOException closing channel", 1),
                (205, 1700000161.2, "081109 203841 124 WARN dfs.FSNamesystem: BLOCK* ask 10.251.11.5:50010 to replicate blk_-100002 to datanode(s) 10.251.11.6:50010 failed", 1),
            ],
        ),
        (
            "GOLD-03",
            "HDFS_v1",
            "RB-HDFS-003",
            "HDFS LeaseManager lease expired triggering block addition to invalidSet for deletion",
            ["Lease", "LeaseManager", "invalidSet", "delete"],
            "blk_-100003",
            [
                (301, 1700000200.0, "081109 203920 201 INFO dfs.DataNode$DataXceiver: Receiving block blk_-100003 src: /10.251.12.1:50010 dest: /10.251.12.2:50010", 0),
                (302, 1700000208.0, "081109 203928 202 WARN dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_-100003 is added to invalidSet of 10.251.12.2:50010", 1),
                (303, 1700000208.5, "081109 203928 203 ERROR dfs.LeaseManager: Lease expired for file /user/hadoop/output/part-0012 holding blk_-100003 soft limit exceeded", 1),
                (304, 1700000208.9, "081109 203929 204 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-100003 terminating", 0),
            ],
        ),
        (
            "GOLD-04",
            "HDFS_v1",
            "RB-HDFS-004",
            "Unexpected EOF during HDFS block transfer from peer DataNode",
            ["Unexpected EOF", "DataXceiver", "EOF"],
            "blk_-100004",
            [
                (401, 1700000300.0, "081109 204100 301 INFO dfs.DataNode$DataXceiver: Receiving block blk_-100004 src: /10.251.14.1:50010 dest: /10.251.14.2:50010", 0),
                (402, 1700000300.3, "081109 204100 302 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.14.2:50010 is added to blk_-100004 size 67108864", 0),
                (403, 1700000306.0, "081109 204106 303 ERROR dfs.DataNode$DataXceiver: Unexpected EOF while reading blk_-100004 from /10.251.14.2:50010", 1),
                (404, 1700000306.4, "081109 204106 304 ERROR dfs.DataNode$DataXceiver: EOFException in DataXceiver while serving blk_-100004", 1),
            ],
        ),
        # 3 BGL gold incidents
        (
            "GOLD-05",
            "BGL",
            "RB-BGL-001",
            "BlueGene/L kernel panic caused by data TLB error interrupt on compute node",
            ["KERNEL_PANIC", "TLB", "interrupt"],
            None,
            [
                (501, 1117838600.0, "- 1117838600 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.43.20.000000 R02-M1-N0-C:J12-U11 RAS KERNEL INFO generating core.10452", 0),
                (502, 1117838600.5, "- 1117838600 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.43.20.500000 R02-M1-N0-C:J12-U11 RAS KERNEL INFO total of 1 ddr error(s) detected and corrected", 0),
                (503, 1117838607.0, "KERNDTLB 1117838607 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.43.27.000000 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL KERNEL_PANIC: data TLB error interrupt on node R02-M1-N0-C:J12-U11 iar 0x0004a21c", 1),
                (504, 1117838607.1, "KERNDTLB 1117838607 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.43.27.100000 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL KERNEL_PANIC: data TLB error interrupt on node R02-M1-N0-C:J12-U11 iar 0x0004a21c", 1),
                (505, 1117838607.5, "- 1117838607 2005.06.03 R02-M1-N1-C:J12-U11 2005-06-03-15.43.27.500000 R02-M1-N1-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected", 0),
            ],
        ),
        (
            "GOLD-06",
            "BGL",
            "RB-BGL-002",
            "Unrecoverable L2 data cache parity error causing fatal machine check interrupt",
            ["machine check", "L2 dcache", "parity"],
            None,
            [
                (601, 1117838700.0, "- 1117838700 2005.06.03 R04-M0-N3-C:J14-U02 2005-06-03-15.45.00.000000 R04-M0-N3-C:J14-U02 RAS KERNEL INFO L3 EDRAM error corrected on cpu 0", 0),
                (602, 1117838705.2, "KERNMC 1117838705 2005.06.03 R04-M0-N3-C:J14-U02 2005-06-03-15.45.05.200000 R04-M0-N3-C:J14-U02 RAS KERNEL FATAL FATAL machine check interrupt (bit=0x1d): L2 dcache parity error unrecoverable", 1),
                (603, 1117838705.3, "KERNMC 1117838705 2005.06.03 R04-M0-N3-C:J14-U02 2005-06-03-15.45.05.300000 R04-M0-N3-C:J14-U02 RAS KERNEL FATAL FATAL machine check interrupt (bit=0x1d): L2 dcache parity error unrecoverable", 1),
                (604, 1117838705.9, "- 1117838705 2005.06.03 R04-M0-N4-C:J14-U02 2005-06-03-15.45.05.900000 R04-M0-N4-C:J14-U02 RAS KERNEL INFO machine check status register: 0x00000000", 0),
            ],
        ),
        (
            "GOLD-07",
            "BGL",
            "RB-BGL-003",
            "3D Torus network link fatal CRC error threshold exceeded",
            ["Torus", "CRC", "port"],
            None,
            [
                (701, 1117838800.0, "- 1117838800 2005.06.03 R01-M1-N5-C:J10-U05 2005-06-03-15.46.40.000000 R01-M1-N5-C:J10-U05 RAS KERNEL INFO generating core.10452", 0),
                (702, 1117838806.0, "LINKCRC 1117838806 2005.06.03 R01-M1-N5-C:J10-U05 2005-06-03-15.46.46.000000 R01-M1-N5-C:J10-U05 RAS LINK ERROR Torus link fatal CRC error threshold exceeded on port 4 node R01-M1-N5-C:J10-U05", 1),
                (703, 1117838806.1, "LINKCRC 1117838806 2005.06.03 R01-M1-N5-C:J10-U05 2005-06-03-15.46.46.100000 R01-M1-N5-C:J10-U05 RAS LINK ERROR Torus link fatal CRC error threshold exceeded on port 4 node R01-M1-N5-C:J10-U05", 1),
                (704, 1117838806.5, "- 1117838806 2005.06.03 R01-M1-N6-C:J10-U05 2005-06-03-15.46.46.500000 R01-M1-N6-C:J10-U05 RAS KERNEL INFO total of 1 ddr error(s) detected and corrected", 0),
            ],
        ),
        # 3 OpenStack gold incidents
        (
            "GOLD-08",
            "OpenStack",
            "RB-OS-001",
            "Nova VM spawn failure due to LibvirtError QEMU monitor unexpected closure",
            ["LibvirtError", "qemu", "spawn"],
            "a1b2c3d4-1111-4e8f-9a1b-100000000001",
            [
                (801, 1494893000.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:03:20.000 2931 INFO nova.compute.manager [instance: a1b2c3d4-1111-4e8f-9a1b-100000000001] Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1", 0),
                (802, 1494893000.4, "nova-compute.log.1.2017-05-16 2017-05-16 00:03:20.400 2931 INFO nova.virt.libvirt.driver [instance: a1b2c3d4-1111-4e8f-9a1b-100000000001] Creating image and spawning VM domain", 0),
                (803, 1494893008.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:03:28.000 2931 ERROR nova.compute.manager [instance: a1b2c3d4-1111-4e8f-9a1b-100000000001] Instance failed to spawn: LibvirtError: internal error: qemu unexpectedly closed the monitor", 1),
                (804, 1494893008.5, "nova-compute.log.1.2017-05-16 2017-05-16 00:03:28.500 2931 INFO nova.compute.manager [instance: a1b2c3d4-1111-4e8f-9a1b-100000000001] VM Stopped (Lifecycle Event) cleanly", 0),
            ],
        ),
        (
            "GOLD-09",
            "OpenStack",
            "RB-OS-002",
            "Neutron ML2 PortBindingFailed while attaching vif port on compute host",
            ["PortBindingFailed", "Binding failed", "neutron"],
            "a1b2c3d4-2222-4e8f-9a1b-100000000002",
            [
                (901, 1494893100.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:05:00.000 2931 INFO nova.compute.manager [instance: a1b2c3d4-2222-4e8f-9a1b-100000000002] Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1", 0),
                (902, 1494893106.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:05:06.000 2931 ERROR neutron.plugins.ml2 [instance: a1b2c3d4-2222-4e8f-9a1b-100000000002] PortBindingFailed: Binding failed for port 4821 on host compute-04", 1),
                (903, 1494893106.2, "nova-compute.log.1.2017-05-16 2017-05-16 00:05:06.200 2931 ERROR neutron.plugins.ml2 [instance: a1b2c3d4-2222-4e8f-9a1b-100000000002] PortBindingFailed: Binding failed for port 4821 on host compute-04", 1),
            ],
        ),
        (
            "GOLD-10",
            "OpenStack",
            "RB-OS-004",
            "Cinder VolumeAttachTimeout waiting for iSCSI target login",
            ["VolumeAttachTimeout", "iSCSI", "target"],
            "a1b2c3d4-3333-4e8f-9a1b-100000000003",
            [
                (1001, 1494893200.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:06:40.000 2931 INFO nova.compute.manager [instance: a1b2c3d4-3333-4e8f-9a1b-100000000003] VM Started (Lifecycle Event)", 0),
                (1002, 1494893209.0, "nova-compute.log.1.2017-05-16 2017-05-16 00:06:49.000 2931 ERROR cinder.volume.manager [instance: a1b2c3d4-3333-4e8f-9a1b-100000000003] VolumeAttachTimeout: Timeout waiting for iSCSI target login on 10.0.4.22", 1),
                (1003, 1494893209.3, "nova-compute.log.1.2017-05-16 2017-05-16 00:06:49.300 2931 ERROR cinder.volume.manager [instance: a1b2c3d4-3333-4e8f-9a1b-100000000003] VolumeAttachTimeout: Timeout waiting for iSCSI target login on 10.0.4.22", 1),
            ],
        ),
    ]

    cases: list[IncidentCase] = []
    for inc_id, ds, rb_id, cause, kw, blk_id, lines in specs:
        win = _make_window_from_lines(f"win_{inc_id}", ds, lines, block_id=blk_id)
        cases.append(
            IncidentCase(
                incident_id=inc_id,
                dataset=ds,
                window=win,
                expected_root_cause=cause,
                expected_runbook_id=rb_id,
                expected_keywords=kw,
                expected_suspicious_line_ids=list(win.anomalous_line_ids),
                is_adversarial_no_match=False,
            )
        )
    return cases


_ADVERSARIAL_UNKNOWN_FAULTS: list[tuple[DatasetName, str, str, list[str]]] = [
    ("HDFS_v1", "NVMeControllerFirmwareHang", "NVMe controller firmware hang reset PCIe namespace on storage node", ["NVMeControllerFirmwareHang", "PCIe", "namespace"]),
    ("HDFS_v1", "ZookeeperQuorumSplitBrain", "ZooKeeper quorum split-brain caused dual active NameNode fencing abort", ["ZookeeperQuorumSplitBrain", "split-brain", "fencing"]),
    ("HDFS_v1", "ErasureCodingAVX2Fault", "ISA-L Reed-Solomon AVX2 erasure coding codec raised SIGILL", ["ErasureCodingAVX2Fault", "SIGILL", "codec"]),
    ("BGL", "InfiniBandSubnetManagerTimeout", "InfiniBand Subnet Manager LID assignment timed out across switch fabric", ["InfiniBandSubnetManagerTimeout", "Subnet", "LID"]),
    ("BGL", "GPUDirectRDMAFault", "GPUDirect RDMA peer memory registration returned ENOMEM", ["GPUDirectRDMAFault", "RDMA", "ENOMEM"]),
    ("OpenStack", "BGPPeeringFlapRouteWithdrawal", "FRR BGP peering flap withdrew EVPN VTEP loopback routes", ["BGPPeeringFlapRouteWithdrawal", "EVPN", "BGP"]),
    ("OpenStack", "CephPGInconsistentScrubError", "Ceph placement group 3.4f deep-scrub detected inconsistent OSD shards", ["CephPGInconsistentScrubError", "deep-scrub", "OSD"]),
    ("OpenStack", "TPM2AttestationQuoteMismatch", "Measured boot TPM2 PCR-7 attestation quote mismatch aborted node unlock", ["TPM2AttestationQuoteMismatch", "TPM2", "attestation"]),
]


def generate_eval_incident_suite(
    n_matching: int = 100,
    n_adversarial: int = 20,
    seed: int = 42,
) -> list[IncidentCase]:
    """Generate 100+ synthetic evaluation incidents plus 20 adversarial no-match cases."""
    rng = random.Random(seed)
    gold = get_gold_incidents()
    cases: list[IncidentCase] = []

    # Generate n_matching incidents derived from canonical gold patterns with buried anomalies (12 normal prefix lines)
    for idx in range(n_matching):
        tmpl_case = gold[idx % len(gold)]
        ds = tmpl_case.dataset
        offset = 10000 + idx * 50
        new_lines: list[tuple[int, float, str, int]] = []
        blk_id = f"blk_-{200000 + idx}" if ds == "HDFS_v1" else None
        base_ts = tmpl_case.window.timestamps[0] + idx * 100.0 - 15.0
        for p_idx in range(12):
            if ds == "HDFS_v1":
                bg = f"081109 203500 101 INFO dfs.DataNode$DataXceiver: Receiving block {blk_id} src: /10.251.1.1:50010 dest: /10.251.1.2:50010"
            elif ds == "BGL":
                bg = f"- {int(base_ts + p_idx)} 2005.06.03 R00-M0-N0-C:J10-U01 2005-06-03-15.40.00.000000 R00-M0-N0-C:J10-U01 RAS KERNEL INFO generating core.10452"
            else:
                bg = f"nova-compute.log.1.2017-05-16 2017-05-16 00:01:00.000 2931 INFO nova.compute.manager [instance: {blk_id}] Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1"
            new_lines.append((offset + p_idx, base_ts + p_idx * 0.4, bg, 0))

        for j, (lid, ts, raw, lbl) in enumerate(list(zip(tmpl_case.window.line_ids, tmpl_case.window.timestamps, tmpl_case.window.raw_lines, [1 if x in tmpl_case.window.anomalous_line_ids else 0 for x in tmpl_case.window.line_ids]))):
            new_raw = raw
            if blk_id and "blk_" in raw:
                new_raw = new_raw.replace(tmpl_case.window.metadata.get("block_id", ""), blk_id)
            new_lines.append((offset + 12 + j, ts + idx * 100.0, new_raw, lbl))
        win = _make_window_from_lines(f"eval_match_{idx:03d}", ds, new_lines, block_id=blk_id)
        cases.append(
            IncidentCase(
                incident_id=f"INC-{idx + 1:03d}",
                dataset=ds,
                window=win,
                expected_root_cause=tmpl_case.expected_root_cause,
                expected_runbook_id=tmpl_case.expected_runbook_id,
                expected_keywords=tmpl_case.expected_keywords,
                expected_suspicious_line_ids=list(win.anomalous_line_ids),
                is_adversarial_no_match=False,
            )
        )

    # Generate n_adversarial no-match incidents (novel faults absent from runbook KB)
    for idx in range(n_adversarial):
        ds, err_code, cause_desc, kw = _ADVERSARIAL_UNKNOWN_FAULTS[idx % len(_ADVERSARIAL_UNKNOWN_FAULTS)]
        offset = 50000 + idx * 50
        base_ts = 1700500000.0 + idx * 120.0
        if ds == "HDFS_v1":
            blk_id = f"blk_-990{idx:03d}"
            lines = [
                (offset, base_ts, f"081110 100000 11 INFO dfs.DataNode$DataXceiver: Receiving block {blk_id} src: /10.251.99.1:50010 dest: /10.251.99.2:50010", 0),
                (offset + 1, base_ts + 5.5, f"081110 100005 12 FATAL dfs.StorageSubsystem: {err_code}: {cause_desc} on {blk_id}", 1),
                (offset + 2, base_ts + 5.7, f"081110 100005 13 ERROR dfs.StorageSubsystem: {err_code} unrecovered fault for {blk_id}", 1),
            ]
        elif ds == "BGL":
            blk_id = None
            lines = [
                (offset, base_ts, "- 1117900000 2005.06.04 R09-M1-N2-C:J11-U01 2005-06-04-10.00.00.000000 R09-M1-N2-C:J11-U01 RAS KERNEL INFO generating core.2001", 0),
                (offset + 1, base_ts + 6.0, f"EXOTIC 1117900006 2005.06.04 R09-M1-N2-C:J11-U01 2005-06-04-10.00.06.000000 R09-M1-N2-C:J11-U01 RAS FABRIC FATAL {err_code}: {cause_desc}", 1),
                (offset + 2, base_ts + 6.1, f"EXOTIC 1117900006 2005.06.04 R09-M1-N2-C:J11-U01 2005-06-04-10.00.06.100000 R09-M1-N2-C:J11-U01 RAS FABRIC FATAL {err_code}: unrecovered fabric abort", 1),
            ]
        else:
            blk_id = f"f00dbabe-0000-4000-8000-{idx:012d}"
            lines = [
                (offset, base_ts, f"nova-compute.log.1.2017-05-16 2017-05-16 01:00:00.000 2931 INFO nova.compute.manager [instance: {blk_id}] Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1", 0),
                (offset + 1, base_ts + 7.2, f"nova-compute.log.1.2017-05-16 2017-05-16 01:00:07.200 2931 ERROR exotic.subsystem [instance: {blk_id}] {err_code}: {cause_desc}", 1),
                (offset + 2, base_ts + 7.4, f"nova-compute.log.1.2017-05-16 2017-05-16 01:00:07.400 2931 ERROR exotic.subsystem [instance: {blk_id}] {err_code}: operation aborted", 1),
            ]
        win = _make_window_from_lines(f"eval_adv_{idx:03d}", ds, lines, block_id=blk_id)
        cases.append(
            IncidentCase(
                incident_id=f"ADV-{idx + 1:03d}",
                dataset=ds,
                window=win,
                expected_root_cause="NO_MATCH",
                expected_runbook_id=None,
                expected_keywords=kw,
                expected_suspicious_line_ids=list(win.anomalous_line_ids),
                is_adversarial_no_match=True,
            )
        )

    rng.shuffle(cases)
    return cases
