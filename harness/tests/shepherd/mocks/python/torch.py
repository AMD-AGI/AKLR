"""As much of torch as the simulated kernel campaign asks of its GPUs."""

import os
from types import SimpleNamespace


def ones(count, device):
    return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: count))


cuda = SimpleNamespace(
    device_count=lambda: len(os.environ["HIP_VISIBLE_DEVICES"].split(",")),
    get_device_properties=lambda index: SimpleNamespace(gcnArchName="gfx950"),
)
