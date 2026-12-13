import json
from pathlib import Path

from firmrisk.benchmark.cve import CVEReferenceCollection
from firmrisk.descriptor.features import DescriptorFeaturizer
from firmrisk.descriptor.masking import AttributeMask
from firmrisk.descriptor.openwrt import OpenWrtDescriptorBuilder
from firmrisk.descriptor.uci import parse_uci
from firmrisk.types import DescriptorCategory

FIREWALL = """
config defaults
\toption input 'ACCEPT'

config zone
\toption name 'lan'
\tlist network 'lan'
\toption input 'ACCEPT'

config zone
\toption name 'wan'
\tlist network 'wan'
\toption input 'REJECT'

config rule
\toption name 'Allow-SSH-WAN'
\toption src 'wan'
\toption proto 'tcp'
\toption dest_port '22'
\toption target 'ACCEPT'
"""

DROPBEAR = """
config dropbear
\toption PasswordAuth 'on'
\toption RootPasswordAuth 'on'
\toption Interface 'wan'
"""


def _rootfs(tmp: Path) -> Path:
    (tmp / "etc/config").mkdir(parents=True)
    (tmp / "etc/init.d").mkdir()
    (tmp / "etc/rc.d").mkdir()
    (tmp / "etc/capabilities").mkdir()
    (tmp / "etc/openwrt_release").write_text(
        "DISTRIB_ID='OpenWrt'\nDISTRIB_RELEASE='23.05.3'\nDISTRIB_TARGET='ramips/mt7621'\nDISTRIB_ARCH='mipsel_24kc'\n"
    )
    (tmp / "etc/config/firewall").write_text(FIREWALL)
    (tmp / "etc/config/dropbear").write_text(DROPBEAR)
    (tmp / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/ash\nnobody:*:65534:65534:nobody:/var:/bin/false\n")
    (tmp / "etc/shadow").write_text("root::0:0:99999:7:::\nnobody:*:0:0:99999:7:::\n")
    (tmp / "etc/capabilities/dnsmasq.json").write_text(json.dumps({"bounding": ["CAP_NET_BIND_SERVICE", "CAP_NET_RAW"]}))
    (tmp / "etc/init.d/dropbear").write_text("#!/bin/sh /etc/rc.common\nUSE_PROCD=1\n")
    (tmp / "etc/init.d/dnsmasq").write_text(
        "#!/bin/sh /etc/rc.common\n"
        "procd_set_param user dnsmasq\n"
        "procd_set_param capabilities /etc/capabilities/dnsmasq.json\n"
        "procd_add_jail dnsmasq\n"
    )
    (tmp / "etc/init.d/boot").write_text("#!/bin/sh\n")
    for link in ("S19dropbear", "S19dnsmasq", "S10boot"):
        (tmp / "etc/rc.d" / link).write_text("")
    return tmp


def test_uci_parser():
    pkg = parse_uci(FIREWALL, "firewall")
    zones = list(pkg.of_type("zone"))
    assert [z.get("name") for z in zones] == ["lan", "wan"]
    assert zones[0].all("network") == ["lan"]


def test_openwrt_builder(tmp_path):
    d = OpenWrtDescriptorBuilder(_rootfs(tmp_path)).build()
    assert d.metadata.version == "23.05.3"
    assert d.metadata.architecture.value == "mipsel"
    svc = {s.name: s for s in d.configuration.services}
    assert svc["dropbear"].exposure == "wan" and svc["dropbear"].privileged
    assert svc["dnsmasq"].user == "dnsmasq" and svc["dnsmasq"].sandboxed
    assert "CAP_NET_RAW" in svc["dnsmasq"].capabilities
    assert any(c.account == "root" and c.password_state == "empty" for c in d.configuration.credentials)
    feats = DescriptorFeaturizer().transform(d)
    assert 0 < feats["service_exposure"] < 1 and 0 < feats["privilege_concentration"] < 1
    assert feats["structural_irregularity"] is None
    assert "structure" in d.missing_evidence()


def test_masking_is_deterministic(tmp_path):
    d = OpenWrtDescriptorBuilder(_rootfs(tmp_path)).build()
    m = AttributeMask(DescriptorCategory.CONFIGURATION, 0.5, seed=1)
    assert m.apply(d).model_dump() == m.apply(d).model_dump()
    assert len(m.apply(d).configuration.services) <= len(d.configuration.services)


def test_cve_characterization():
    c = CVEReferenceCollection().characterization()
    assert c == {
        "documented_cves": 4,
        "distinct_firmware_releases": 5,
        "affected_remediated_cve_cases": 4,
        "unique_release_transitions": 3,
        "affected_component_categories": 4,
        "official_security_advisories": 4,
    }
