"""Synthetic runbook and post-mortem generator (60-100 per dataset) grounded in real error templates."""

from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel, Field

from aiops.data.schemas import DatasetName


class Runbook(BaseModel):
    """Structured operational runbook or post-mortem document."""

    runbook_id: str
    dataset: DatasetName
    title: str
    doc_type: str = "runbook"  # "runbook" or "postmortem"
    error_codes: list[str] = Field(default_factory=list)
    log_signatures: list[str] = Field(default_factory=list)
    root_cause_summary: str
    remediation_steps: list[str] = Field(default_factory=list)
    markdown: str = ""


_CANONICAL_BLUEPRINTS: dict[DatasetName, list[dict]] = {
    "HDFS_v1": [
        {
            "id": "RB-HDFS-001",
            "title": "HDFS DataNode Block Checksum Corruption (CorruptChecksumException)",
            "error_codes": ["CorruptChecksumException", "markCorrupt", "Checksum error"],
            "log_signatures": [
                "Got exception while serving <BLK> to <IP>: java.io.IOException: Checksum error in block <BLK>",
                "Verification succeeded failed for <BLK>: CorruptChecksumException",
                "BLOCK* NameSystem.markCorrupt: block <BLK> on <IP> marked corrupt",
            ],
            "root_cause": "Disk sector corruption or NIC packet bit-flip caused block checksum verification failure on DataNode.",
            "steps": [
                "Run `hdfs fsck / -files -blocks -locations` to identify all corrupted block IDs and affected DataNode hosts.",
                "Inspect SMART disk health (`smartctl -a`) and kernel dmesg I/O errors on the flagged DataNode.",
                "Trigger block replication from healthy replicas or decommission the failing volume and restart the DataNode daemon.",
                "Verify `dfs.namenode.corrupt-blocks` returns to 0 via `hdfs dfsadmin -report`.",
            ],
        },
        {
            "id": "RB-HDFS-002",
            "title": "HDFS DataNode Write Pipeline SocketTimeoutException",
            "error_codes": ["SocketTimeoutException", "InterruptedIOException", "writeBlock"],
            "log_signatures": [
                "writeBlock <BLK> received exception java.net.SocketTimeoutException: 60000 millis timeout",
                "PacketResponder <NUM> for block <BLK> InterruptedIOException closing channel",
                "BLOCK* ask <IP> to replicate <BLK> to datanode(s) <IP> failed",
            ],
            "root_cause": "Network congestion, GC pause, or overloaded DataNode stalled the write pipeline beyond the 60s socket timeout.",
            "steps": [
                "Check DataNode JVM GC pause logs and network interface packet drops (`ethtool -S`) on the target host.",
                "Verify TCP connectivity and port 50010 latency between source and downstream DataNodes.",
                "Increase `dfs.client.socket-timeout` or rebalance hot DataNode volumes if disk utilization exceeds 85%.",
                "Confirm pipeline recovery and under-replicated block drain via `hdfs dfsadmin -report`.",
            ],
        },
        {
            "id": "RB-HDFS-003",
            "title": "HDFS Lease Expiration and Premature Block Deletion",
            "error_codes": ["LeaseManager", "Lease expired", "invalidSet", "NameSystem.delete"],
            "log_signatures": [
                "BLOCK* NameSystem.delete: <BLK> is added to invalidSet",
                "Lease expired for file <PATH> holding <BLK> soft limit exceeded",
            ],
            "root_cause": "Client writer died or lost heartbeat before closing the HDFS file, triggering LeaseManager soft/hard limit recovery.",
            "steps": [
                "Identify the stalled writer client host from NameNode lease logs and check if the MapReduce/Spark task crashed.",
                "Run `hdfs debug recoverLease -path <file> -retries 3` if the file remains stuck open-for-write.",
                "Check NameNode RPC handler saturation and tune `dfs.namenode.handler.count` if lease renewals timed out.",
                "Validate block cleanup in `invalidSet` and ensure no active job lost output.",
            ],
        },
        {
            "id": "RB-HDFS-004",
            "title": "HDFS Unexpected EOF During Block Stream Transfer",
            "error_codes": ["Unexpected EOF", "EOFException", "DataXceiver"],
            "log_signatures": [
                "Unexpected EOF while reading <BLK> from <IP>",
                "EOFException in DataXceiver while serving <BLK>",
            ],
            "root_cause": "Upstream client or peer DataNode terminated the TCP stream prematurely during block read/replication.",
            "steps": [
                "Correlate the peer IP in `Unexpected EOF` logs with client OOM kills or container preemptions.",
                "Check DataNode xceiver thread count (`dfs.datanode.max.transfer.threads`) for thread pool exhaustion.",
                "Inspect DataNode logs for concurrent disk read errors on the same block ID.",
                "Verify subsequent block read retries succeed without lingering under-replicated blocks.",
            ],
        },
    ],
    "BGL": [
        {
            "id": "RB-BGL-001",
            "title": "BGL Kernel Panic: Data TLB Error Interrupt",
            "error_codes": ["KERNEL_PANIC", "KERNDTLB", "data TLB error interrupt"],
            "log_signatures": [
                "KERNEL_PANIC: data TLB error interrupt on node <NODE> iar <HEX>",
                "KERNDTLB RAS KERNEL FATAL data TLB error interrupt",
            ],
            "root_cause": "Compute node kernel encountered an unrecoverable data Translation Lookaside Buffer (TLB) fault at instruction address iar.",
            "steps": [
                "Drain and fence the affected compute node (`Rxx-Mx-Nx`) from the job scheduler immediately.",
                "Decode the instruction address register (`iar`) against the BlueGene/L kernel symbol map to isolate faulty driver/mm code.",
                "Run hardware memory and MMU diagnostics on the midplane/node card before returning node to service.",
                "Reschedule affected MPI job on healthy compute nodes.",
            ],
        },
        {
            "id": "RB-BGL-002",
            "title": "BGL Fatal Machine Check Interrupt (L2 D-Cache Parity Error)",
            "error_codes": ["machine check interrupt", "L2 dcache parity error", "unrecoverable"],
            "log_signatures": [
                "FATAL machine check interrupt (bit=0x1d): L2 dcache parity error unrecoverable",
                "machine check status register",
            ],
            "root_cause": "Unrecoverable hardware parity error in L2 data cache triggered a fatal machine check interrupt.",
            "steps": [
                "Mark the compute node offline in BlueGene control system (`bgsched`) due to unrecoverable L2 cache hardware fault.",
                "Check historical corrected parity error rate on the same node card to identify degrading SRAM.",
                "Schedule node card hardware replacement with site operations.",
                "Verify neighboring nodes on the same midplane show zero machine check interrupts.",
            ],
        },
        {
            "id": "RB-BGL-003",
            "title": "BGL Torus Interconnect Link Fatal CRC Error Threshold Exceeded",
            "error_codes": ["Torus link fatal CRC error", "CRC error threshold", "RAS LINK"],
            "log_signatures": [
                "Torus link fatal CRC error threshold exceeded on port <NUM> node <NODE>",
            ],
            "root_cause": "Physical link degradation, loose backplane connector, or transceiver failure on the 3D Torus network exceeded CRC error threshold.",
            "steps": [
                "Isolate the specific torus port and link cable/midplane path between the reported node and its neighbor.",
                "Run link-layer loopback diagnostics and inspect CRC counter rates across adjacent torus hops.",
                "Reseat or replace the faulty link cable/midplane transceiver and reroute active torus partitions.",
                "Confirm zero CRC increments under synthetic MPI all-to-all traffic.",
            ],
        },
        {
            "id": "RB-BGL-004",
            "title": "BGL CioStream Socket Connection Reset by Peer",
            "error_codes": ["CioStream", "APPREAD", "Connection reset by peer"],
            "log_signatures": [
                "ciod: Error reading message prefix on CioStream socket to <IP>: Connection reset by peer",
            ],
            "root_cause": "I/O node daemon (`ciod`) lost TCP stream to compute node or I/O proxy due to compute crash or I/O network disruption.",
            "steps": [
                "Check the compute node mapped to the peer IP for concurrent `KERNEL_PANIC` or OOM events.",
                "Inspect `ciod` service status and I/O node network interface errors.",
                "Restart `ciod` on the affected I/O node if orphaned sockets remain open.",
                "Verify job I/O forwarding resumes cleanly on test rank launch.",
            ],
        },
        {
            "id": "RB-BGL-005",
            "title": "BGL DDR3 Double-Bit ECC Uncorrectable Memory Error",
            "error_codes": ["DDR3 double-bit ECC", "uncorrectable error", "ECC"],
            "log_signatures": [
                "DDR3 double-bit ECC uncorrectable error on node <NODE> bank <NUM>",
            ],
            "root_cause": "Failing DRAM DIMM caused a double-bit ECC error that hardware could not correct.",
            "steps": [
                "Cordon the node and capture the failing memory bank ID from RAS event logs.",
                "Compare single-bit corrected ECC error trend on the node over the past 24 hours.",
                "Replace the DIMM module on the indicated memory bank during maintenance.",
                "Run full memory stress test before uncordoning.",
            ],
        },
    ],
    "OpenStack": [
        {
            "id": "RB-OS-001",
            "title": "OpenStack Nova VM Spawn Failure: QEMU Monitor Closed Unexpectedly",
            "error_codes": ["LibvirtError", "qemu unexpectedly closed", "failed to spawn"],
            "log_signatures": [
                "Instance failed to spawn: LibvirtError: internal error: qemu unexpectedly closed the monitor",
            ],
            "root_cause": "Hypervisor failed to launch QEMU process due to memory overcommit, corrupted base image, or KVM device permission mismatch.",
            "steps": [
                "Inspect `/var/log/libvirt/qemu/<instance>.log` on the target compute host for exact QEMU stderr.",
                "Check host free RAM, hugepages, and `/dev/kvm` permissions (`ls -l /dev/kvm`).",
                "Verify Glance image checksum in local `_base` image cache and clear corrupted cached image if mismatched.",
                "Test launching a minimal flavor VM on the compute node before re-enabling scheduler placement.",
            ],
        },
        {
            "id": "RB-OS-002",
            "title": "OpenStack Neutron ML2 PortBindingFailed on Compute Host",
            "error_codes": ["PortBindingFailed", "neutron.plugins.ml2", "Binding failed"],
            "log_signatures": [
                "PortBindingFailed: Binding failed for port <NUM> on host <HOST>",
            ],
            "root_cause": "Neutron L2/OVS agent on the compute host was down, out of sync, or missing physical bridge mappings (`br-int`/`br-ex`).",
            "steps": [
                "Run `openstack network agent list --host <host>` to check if `neutron-openvswitch-agent` is alive.",
                "Verify OVS bridge configuration (`ovs-vsctl show`) and `bridge_mappings` in `openvswitch_agent.ini`.",
                "Restart `neutron-openvswitch-agent` and check RabbitMQ RPC connectivity from the compute node.",
                "Confirm subsequent port binding reaches `ACTIVE` status.",
            ],
        },
        {
            "id": "RB-OS-003",
            "title": "OpenStack Nova Scheduler NoValidHost Exhaustion",
            "error_codes": ["NoValidHost", "filter_scheduler", "not enough hosts"],
            "log_signatures": [
                "NoValidHost: No valid host was found. There are not enough hosts available.",
            ],
            "root_cause": "No compute host satisfied all Nova scheduler filters (CPU/RAM/disk capacity, availability zone, or disabled compute services).",
            "steps": [
                "Run `openstack hypervisor list --long` and `openstack compute service list` to inspect capacity and disabled hosts.",
                "Identify which Nova scheduler filter rejected candidates in `nova-scheduler.log` (RamFilter, DiskFilter, PciPassthroughFilter).",
                "Reclaim stale/errored instances or adjust allocation ratios (`ram_allocation_ratio`) if appropriate.",
                "Confirm new instance scheduling succeeds.",
            ],
        },
        {
            "id": "RB-OS-004",
            "title": "OpenStack Cinder VolumeAttachTimeout on iSCSI Target",
            "error_codes": ["VolumeAttachTimeout", "cinder.volume.manager", "iSCSI target"],
            "log_signatures": [
                "VolumeAttachTimeout: Timeout waiting for iSCSI target login on <IP>",
            ],
            "root_cause": "Compute host failed to establish iSCSI session to Cinder storage target due to storage network firewall, multipath deadlock, or target daemon stall.",
            "steps": [
                "Test TCP port 3260 reachability (`nc -zv <storage_ip> 3260`) from the compute host to the Cinder iSCSI portal.",
                "Inspect `iscsiadm -m session` and `multipath -ll` on the compute host for stale/faulted paths.",
                "Check Cinder volume service and storage array controller logs for target export errors.",
                "Detach and re-attach the volume after verifying clean iSCSI discovery.",
            ],
        },
        {
            "id": "RB-OS-005",
            "title": "OpenStack Live Migration Failure Between Compute Nodes",
            "error_codes": ["MigrationError", "Live migration failed"],
            "log_signatures": [
                "MigrationError: Live migration failed on host <HOST>",
            ],
            "root_cause": "CPU feature mismatch, libvirt TLS certificate expiry, or shared storage lock prevented live VM migration.",
            "steps": [
                "Check `nova-compute.log` on both source and destination hosts for libvirt migration error details.",
                "Verify identical CPU model flags or `cpu_mode` configuration across source and target compute hosts.",
                "Check shared storage mount health and libvirtd TLS/TCP port 16509/49152-49215 connectivity.",
                "Retry live migration or fall back to cold migration if guest state is incompatible.",
            ],
        },
    ],
}

_VARIANT_SUBSYSTEMS: dict[DatasetName, list[tuple[str, str, str]]] = {
    "HDFS_v1": [
        ("NameNode SafeMode", "SafeModeException", "NameNode remained in SafeMode after block threshold drop"),
        ("Balancer Bandwidth", "BlockPlacementException", "HDFS Balancer stalled due to rack-awareness placement constraint"),
        ("JournalNode Quorum", "QuorumException", "QJM JournalNode sync lag triggered NameNode edit log write timeout"),
        ("BlockPool Volume", "DiskErrorException", "DataNode failed volume check on /data/hdfs/dn02 due to read-only remount"),
        ("ShortCircuit Read", "DomainSocketException", "Unix domain socket failure disabled HDFS short-circuit local reads"),
        ("Replication Queue", "UnderReplicatedBlocks", "Replication monitor queue backlogged after multi-rack switch maintenance"),
        ("EditLog Replay", "EditLogCorruption", "Standby NameNode failed edit log tailing due to truncated segment"),
        ("Kerberos Token", "InvalidToken", "HDFS block access token expired during long-running shuffle"),
    ],
    "BGL": [
        ("PGOOD Power Rail", "PowerFaultException", "Node card PGOOD voltage rail sag triggered hardware shutdown"),
        ("L1 Instruction Cache", "IcacheParityAlert", "Elevated L1 instruction cache parity corrections on compute blade"),
        ("MPI Collective Hang", "CollectiveTimeout", "Global barrier collective stalled due to asymmetric link congestion"),
        ("Service Node DB", "MMCSConnectionError", "Midplane management control system DB pool exhausted during boot"),
        ("Thermal Sensor", "OverTempAlert", "Compute rack blower fault caused inlet temperature warning > 42C"),
        ("Tree Network", "TreePacketDrop", "Global combining tree network dropped reduction packet on port 2"),
        ("NFS Boot Mount", "NFSStaleHandle", "I/O node root filesystem mount experienced stale NFS file handle"),
        ("Clock Skew", "ClockSyncDrift", "BGL torus timebase synchronization drifted beyond 5ms tolerance"),
    ],
    "OpenStack": [
        ("Keystone Token", "TokenValidationError", "Fernet key rotation mismatch caused Nova-to-Neutron 401 failures"),
        ("RabbitMQ Heartbeat", "MessagingTimeout", "AMQP heartbeat missed between nova-conductor and message broker"),
        ("OVN Metadata Proxy", "MetadataProxyError", "Guest cloud-init failed metadata fetch on 169.254.169.254"),
        ("Glance Image Cache", "ImageNotFound", "Compute node image cache eviction raced with concurrent VM boot"),
        ("Nova Placement DB", "ResourceProviderConflict", "Placement API generation conflict during concurrent resource claim"),
        ("Libvirt Daemon", "LibvirtConnectionLost", "libvirtd restart caused transient VM state sync mismatch"),
        ("Security Group IPTables", "FirewallApplyError", "iptables-restore lock contention delayed security group rule sync"),
        ("Cinder Quota Lock", "QuotaReservationTimeout", "Database deadlock in Cinder quota reservation under burst provisioning"),
    ],
}


def _render_markdown(rb: dict) -> str:
    sigs = "\n".join(f"- `{s}`" for s in rb["log_signatures"])
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(rb["remediation_steps"], start=1))
    codes = ", ".join(f"`{c}`" for c in rb["error_codes"])
    return (
        f"# {rb['title']} ({rb['runbook_id']})\n\n"
        f"## Overview\n"
        f"Dataset: `{rb['dataset']}` | Document Type: `{rb['doc_type']}` | Error Codes: {codes}\n\n"
        f"## Symptoms & Log Signatures\n{sigs}\n\n"
        f"## Root Cause\n{rb['root_cause_summary']}\n\n"
        f"## Remediation Checklist\n{steps}\n\n"
        f"## Verification\n"
        f"Confirm error template rate returns to baseline z-score < 1.5 and no new anomalous windows fire for 15 minutes.\n"
    )


def generate_runbook_corpus(
    per_dataset: int = 75,
    seed: int = 42,
    out_dir: str | Path | None = None,
) -> list[Runbook]:
    """Generate 60-100 synthetic runbooks and post-mortems per dataset (HDFS_v1, BGL, OpenStack)."""
    per_dataset = max(60, min(100, per_dataset))
    rng = random.Random(seed)
    corpus: list[Runbook] = []

    prefixes = {"HDFS_v1": "HDFS", "BGL": "BGL", "OpenStack": "OS"}
    for dataset in ("HDFS_v1", "BGL", "OpenStack"):
        canon_list = _CANONICAL_BLUEPRINTS[dataset]
        variants = _VARIANT_SUBSYSTEMS[dataset]
        prefix = prefixes[dataset]

        # 1. Add canonical blueprints first (IDs match gold incidents)
        for bp in canon_list:
            rb_dict = {
                "runbook_id": bp["id"],
                "dataset": dataset,
                "title": bp["title"],
                "doc_type": "runbook",
                "error_codes": bp["error_codes"],
                "log_signatures": bp["log_signatures"],
                "root_cause_summary": bp["root_cause"],
                "remediation_steps": bp["steps"],
            }
            rb_dict["markdown"] = _render_markdown(rb_dict)
            corpus.append(Runbook.model_validate(rb_dict))

        # 2. Generate realistic operational runbook & post-mortem variants up to per_dataset
        for idx in range(len(canon_list) + 1, per_dataset + 1):
            sub_name, err_code, cause_desc = variants[(idx - 1) % len(variants)]
            doc_type = "postmortem" if idx % 3 == 0 else "runbook"
            severity = rng.choice(["SEV-1", "SEV-2", "SEV-3"])
            rack = f"rack-{rng.randint(1, 24):02d}"
            rb_id = f"RB-{prefix}-{idx:03d}"
            title = f"{dataset} {sub_name}: {err_code} ({doc_type.title()} #{idx})"
            sigs = [
                f"{err_code} detected in {sub_name} on {rack}",
                f"{severity} alert: {sub_name} failure rate spike ({err_code})",
            ]
            steps = [
                f"Inspect {dataset} logs for `{err_code}` occurrences and isolate affected hosts in {rack}.",
                f"Validate {sub_name} service health, resource utilization, and recent configuration changes.",
                f"Apply targeted mitigation for {err_code} (service restart, failover, or threshold tuning).",
                f"Verify `{err_code}` rate drops to zero and {sub_name} latency normalizes.",
            ]
            rb_dict = {
                "runbook_id": rb_id,
                "dataset": dataset,
                "title": title,
                "doc_type": doc_type,
                "error_codes": [err_code, sub_name.replace(" ", "_"), severity],
                "log_signatures": sigs,
                "root_cause_summary": f"{cause_desc} (observed in {rack}, incident pattern {idx}).",
                "remediation_steps": steps,
            }
            rb_dict["markdown"] = _render_markdown(rb_dict)
            corpus.append(Runbook.model_validate(rb_dict))

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "runbooks.json", "w", encoding="utf-8") as f:
            json.dump([rb.model_dump() for rb in corpus], f, indent=2)
    return corpus
