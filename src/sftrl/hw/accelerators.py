"""TPU slice facts, written once: hosts, JAX devices, HBM per device and physical topology.

Each experiment's layouts.py used to restate these in prose ("v6e-32 is 8 hosts of 4 chips of 31.25 GiB"). Here they are
data, and a layout's hosts/devices are checked against them.

Naming: v5p-N counts TensorCores (2 per chip, fused into one JAX device by megacore), so v5p-32 is 16 chips and 16
devices. v6e-N counts chips (1 TensorCore and 1 device each). Hosts carry 4 chips, except single-host slices (v5p-8 has
4 chips, v6e-8 has 8). HBM is what JAX reports per device (v5p 95.74 GiB, v6e 31.25 GiB). Topologies are the default
slice shapes Google provisions for each size; a slice created with a non-default topology (or a v6e-8 provisioned as
two VMs through GKE) needs its own entry. The catalog lists the sizes used here, not every size Google offers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Accelerator:
  name: str
  family: str
  chips: int
  devices: int
  hosts: int
  hbm_gib: float                # per JAX device
  topology: tuple               # physical chip grid, e.g. (4, 8)

  @property
  def chips_per_host(self):
    return self.chips // self.hosts


_FAMILIES = {
    # family: (cores per chip in the name, devices per chip, HBM GiB per device, chips per host when multi-host,
    #          largest single-host slice in chips, {size in the name: topology})
    'v5p': (2, 1, 95.74, 4, 4, {8: (2, 2, 1), 16: (2, 2, 2), 32: (2, 2, 4), 64: (2, 4, 4), 128: (4, 4, 4),
                                256: (4, 4, 8), 512: (4, 8, 8)}),
    'v6e': (1, 1, 31.25, 4, 8, {1: (1, 1), 4: (2, 2), 8: (2, 4), 16: (4, 4), 32: (4, 8), 64: (8, 8), 128: (8, 16),
                                256: (16, 16)}),
}


def get(name):
  """The Accelerator for a type name such as 'v6e-32'. Raises KeyError for a type or size not in the catalog."""
  family, _, size = name.partition('-')
  if family not in _FAMILIES or not size.isdigit():
    raise KeyError(f'unknown accelerator {name!r} (catalog families: {sorted(_FAMILIES)})')
  cores_per_chip, dev_per_chip, hbm, per_host, single_host_max, topologies = _FAMILIES[family]
  n = int(size)
  if n not in topologies:
    raise KeyError(f'{name!r}: no default topology for {family} size {n} (known: {sorted(topologies)})')
  chips = n // cores_per_chip
  hosts = 1 if chips <= single_host_max else chips // per_host
  return Accelerator(name=name, family=family, chips=chips, devices=chips * dev_per_chip, hosts=hosts, hbm_gib=hbm,
                     topology=topologies[n])


def names():
  """Every type name in the catalog."""
  return [f'{fam}-{n}' for fam, spec in _FAMILIES.items() for n in sorted(spec[5])]
