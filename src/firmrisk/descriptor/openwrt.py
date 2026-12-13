from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from firmrisk.descriptor.schema import (
    Architecture,
    Artifacts,
    ConfigurationSemantics,
    Credential,
    Endpoint,
    FirmwareDescriptor,
    Metadata,
    Policy,
    Service,
    StructuralAbstraction,
)
from firmrisk.descriptor.uci import UciPackage, load_uci_dir

_KNOWN_LISTENERS: dict[str, list[tuple[str, int]]] = {
    "dropbear": [("tcp", 22)],
    "uhttpd": [("tcp", 80), ("tcp", 443)],
    "dnsmasq": [("udp", 53), ("udp", 67)],
    "odhcpd": [("udp", 547)],
    "telnet": [("tcp", 23)],
    "miniupnpd": [("udp", 1900), ("tcp", 5000)],
    "snmpd": [("udp", 161)],
    "samba4": [("tcp", 445)],
    "mosquitto": [("tcp", 1883)],
    "sysntpd": [("udp", 123)],
    "cwmpd": [("tcp", 7547)],
    "vsftpd": [("tcp", 21)],
    "lighttpd": [("tcp", 80)],
    "nginx": [("tcp", 80), ("tcp", 443)],
}
_NON_LISTENING = frozenset({"boot", "done", "sysfixtime", "system", "urandom_seed", "gpio_switch", "led", "sysctl", "umount"})
_RELEASE_KV = re.compile(r"^(?P<k>[A-Z_]+)=['\"]?(?P<v>.*?)['\"]?$")
_RC_LINK = re.compile(r"^S(?P<prio>\d{2,3})(?P<name>.+)$")
_PROCD_USER = re.compile(r"procd_set_param\s+user\s+(?P<user>\S+)")
_PROCD_CAPS = re.compile(r"procd_set_param\s+capabilities\s+(?P<path>\S+)")
_PROCD_JAIL = re.compile(r"procd_add_jail|procd_set_param\s+(?:seccomp|no_new_privs)")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


@dataclass
class OpenWrtDescriptorBuilder:
    rootfs: Path
    structural_report: Path | None = None
    descriptor_id: str | None = None
    lan_zones: frozenset[str] = frozenset({"lan"})
    wan_zones: frozenset[str] = frozenset({"wan", "wan6"})
    _uci: dict[str, UciPackage] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.rootfs = Path(self.rootfs)
        if not self.rootfs.is_dir():
            raise FileNotFoundError(f"rootfs directory not found: {self.rootfs}")
        self._uci = load_uci_dir(self.rootfs / "etc" / "config")

    def metadata(self) -> Metadata:
        kv: dict[str, str] = {}
        for line in _read(self.rootfs / "etc" / "openwrt_release").splitlines():
            m = _RELEASE_KV.match(line.strip())
            if m:
                kv[m["k"]] = m["v"]
        target = kv.get("DISTRIB_TARGET")
        arch = kv.get("DISTRIB_ARCH") or target
        return Metadata(
            vendor="OpenWrt",
            family=kv.get("DISTRIB_ID", "OpenWrt"),
            version=kv.get("DISTRIB_RELEASE"),
            target=target,
            architecture=Architecture.coerce(arch),
            extras={k: v for k, v in kv.items() if k in {"DISTRIB_REVISION", "DISTRIB_DESCRIPTION", "DISTRIB_TAINTS"}},
        )

    def _enabled_initscripts(self) -> dict[str, int]:
        rc = self.rootfs / "etc" / "rc.d"
        enabled: dict[str, int] = {}
        if rc.is_dir():
            for p in rc.iterdir():
                m = _RC_LINK.match(p.name)
                if m:
                    enabled[m["name"]] = int(m["prio"])
        return enabled

    def _zone_of_interfaces(self) -> dict[str, str]:
        fw = self._uci.get("firewall")
        mapping: dict[str, str] = {}
        if fw:
            for z in fw.of_type("zone"):
                zname = z.get("name") or z.name or "unknown"
                for net in z.all("network"):
                    mapping[net] = zname
        return mapping

    def _zone_exposure(self, zone: str | None) -> str:
        if zone is None:
            return "lan"
        if zone in self.wan_zones:
            return "wan"
        if zone in self.lan_zones:
            return "lan"
        return "local"

    def _service_interfaces(self, name: str) -> list[str]:
        zone_of = self._zone_of_interfaces()
        pkg = self._uci.get(name)
        zones: list[str] = []
        if pkg:
            for sec in pkg.sections:
                for key in ("Interface", "interface", "listen_http", "listen_https"):
                    for v in sec.all(key):
                        if v.startswith(("0.0.0.0", "[::]")):
                            zones.append("wan")
                        else:
                            zones.append(self._zone_exposure(zone_of.get(v, v)))
        return zones or ["lan"]

    def _auth_state(self, name: str) -> str:
        pkg = self._uci.get(name)
        if name == "dropbear" and pkg:
            sec = next(pkg.of_type("dropbear"), None)
            if sec is not None:
                if sec.flag("PasswordAuth", True) and sec.flag("RootPasswordAuth", True):
                    return "password"
                return "key"
        if name == "telnet":
            return "none"
        if name == "uhttpd":
            return "password"
        return "unknown"

    def _passwd(self) -> list[Credential]:
        shadow: dict[str, str] = {}
        for line in _read(self.rootfs / "etc" / "shadow").splitlines():
            parts = line.split(":")
            if len(parts) >= 2:
                shadow[parts[0]] = parts[1]
        creds = []
        for line in _read(self.rootfs / "etc" / "passwd").splitlines():
            parts = line.split(":")
            if len(parts) < 7:
                continue
            acct, pw, uid, gid, _, _, shell = parts[:7]
            h = shadow.get(acct, pw)
            if h in ("", None):
                state = "empty"
            elif h in ("*", "!", "!!", "x") or h.startswith("!"):
                state = "locked"
            elif h.startswith("$"):
                state = "hashed"
            else:
                state = "unknown"
            creds.append(
                Credential(
                    account=acct,
                    uid=int(uid) if uid.isdigit() else None,
                    gid=int(gid) if gid.isdigit() else None,
                    shell=shell,
                    password_state=state,
                )
            )
        return creds

    def _capabilities(self, path: str) -> list[str]:
        p = self.rootfs / path.lstrip("/")
        try:
            data = json.loads(_read(p) or "{}")
        except json.JSONDecodeError:
            return []
        caps: set[str] = set()
        for key in ("bounding", "effective", "permitted", "inheritable", "ambient"):
            caps.update(map(str, data.get(key, [])))
        return sorted(caps)

    def services(self) -> list[Service]:
        enabled = self._enabled_initscripts()
        init_dir = self.rootfs / "etc" / "init.d"
        names = sorted({p.name for p in init_dir.iterdir()} if init_dir.is_dir() else set()) or sorted(enabled)
        out = []
        for name in names:
            script = _read(init_dir / name)
            user_m = _PROCD_USER.search(script)
            caps_m = _PROCD_CAPS.search(script)
            user = user_m["user"] if user_m else "root"
            caps = self._capabilities(caps_m["path"]) if caps_m else []
            listeners = _KNOWN_LISTENERS.get(name, [])
            endpoints = []
            if name not in _NON_LISTENING:
                zones = self._service_interfaces(name)
                endpoints = [Endpoint(protocol=proto, port=port, interface=z) for proto, port in listeners for z in sorted(set(zones))]
            out.append(
                Service(
                    name=name,
                    enabled=name in enabled,
                    user=user,
                    privileged=user == "root" or bool(caps),
                    capabilities=caps,
                    endpoints=endpoints,
                    authentication=self._auth_state(name),
                    start_priority=enabled.get(name),
                    sandboxed=bool(_PROCD_JAIL.search(script)) if script else None,
                )
            )
        return out

    def policies(self) -> tuple[list[Policy], dict[str, dict[str, Any]]]:
        fw = self._uci.get("firewall")
        if not fw:
            return [], {}
        zones = {}
        for z in fw.of_type("zone"):
            zones[z.get("name") or z.name or "unknown"] = {
                "input": z.get("input"),
                "output": z.get("output"),
                "forward": z.get("forward"),
                "masq": z.flag("masq"),
                "networks": z.all("network"),
            }
        rules = []
        for kind in ("rule", "redirect"):
            for r in fw.of_type(kind):
                if not r.flag("enabled", True):
                    continue
                port = r.get("dest_port") or r.get("src_dport")
                rules.append(
                    Policy(
                        name=r.get("name") or r.name,
                        source_zone=r.get("src"),
                        dest_zone=r.get("dest"),
                        target=r.get("target") or ("DNAT" if kind == "redirect" else "ACCEPT"),
                        proto=r.get("proto"),
                        dest_port=int(port) if port and port.isdigit() else port,
                    )
                )
        for name, z in zones.items():
            if name in self.wan_zones and str(z.get("input", "")).upper() == "ACCEPT":
                rules.append(Policy(name=f"zone-{name}-input", source_zone=name, target="ACCEPT"))
        return rules, zones

    def configuration(self) -> ConfigurationSemantics:
        services = self.services()
        policies, zones = self.policies()
        privileged = sorted(
            {s.name for s in services if s.enabled and s.privileged}
            | {c.account for c in self._passwd() if c.uid == 0 and c.account != "root"}
        )
        return ConfigurationSemantics(
            services=services,
            policies=policies,
            credentials=self._passwd(),
            privileged_components=privileged,
            zones=zones,
        )

    def structure(self) -> StructuralAbstraction:
        if self.structural_report is None or not Path(self.structural_report).is_file():
            return StructuralAbstraction(source=None)
        data = json.loads(Path(self.structural_report).read_text(encoding="utf-8"))
        allowed = set(StructuralAbstraction.model_fields)
        payload = {k: v for k, v in data.items() if k in allowed}
        payload.setdefault("source", str(self.structural_report))
        return StructuralAbstraction(**payload)

    def build(self) -> FirmwareDescriptor:
        meta = self.metadata()
        did = self.descriptor_id or f"openwrt-{meta.version or 'unknown'}-{meta.target or 'generic'}".replace("/", "_")
        cfg = self.configuration()
        return FirmwareDescriptor(
            descriptor_id=did,
            metadata=meta,
            configuration=cfg,
            structure=self.structure(),
            artifacts=Artifacts(extracted_rootfs=None),
            tags={
                "source": "openwrt-config",
                "active_services": len(cfg.active_services),
                "privileged_components": len(cfg.privileged_components),
            },
        )


def build_many(rootfs_dirs: Iterable[Path], reports_dir: Path | None = None) -> list[FirmwareDescriptor]:
    out = []
    for d in rootfs_dirs:
        report = reports_dir / f"{Path(d).name}.json" if reports_dir else None
        out.append(OpenWrtDescriptorBuilder(Path(d), structural_report=report).build())
    return out
