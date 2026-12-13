from firmrisk.descriptor.features import DescriptorFeaturizer, FeaturizerWeights
from firmrisk.descriptor.io import iter_descriptors, read_descriptor, write_descriptor, write_descriptors
from firmrisk.descriptor.masking import AttributeMask
from firmrisk.descriptor.openwrt import OpenWrtDescriptorBuilder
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

__all__ = [
    "Architecture",
    "Artifacts",
    "ConfigurationSemantics",
    "Credential",
    "Endpoint",
    "FirmwareDescriptor",
    "Metadata",
    "Policy",
    "Service",
    "StructuralAbstraction",
    "DescriptorFeaturizer",
    "FeaturizerWeights",
    "AttributeMask",
    "OpenWrtDescriptorBuilder",
    "read_descriptor",
    "write_descriptor",
    "iter_descriptors",
    "write_descriptors",
]
