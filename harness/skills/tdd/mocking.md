# When to Mock

Mock at **system boundaries** only:

- Environment variables (`AKLR_*`, `HIP_VISIBLE_DEVICES`)
- The GPU, its driver and the compilers, wherever the behavior under test does not need them. A test that
  does need them carries a mark of `tests/machine.py` (`tests/README.md`, section 2)
- git (sometimes - prefer a real repository in `tmp_path`)
- Time/randomness
- File system (sometimes - prefer `tmp_path`)

Replace a boundary with pytest's `monkeypatch` fixture (`setattr`, `setenv`), which undoes itself after the test:

```python
def test_a_switch_is_what_it_is_set_to(monkeypatch):
    monkeypatch.setenv("AKLR_TEST_SWITCH", "0")
    assert env_flag("AKLR_TEST_SWITCH") is False
```

Don't mock:

- Your own classes/modules
- Internal collaborators
- Anything you control

## Designing for Mockability

At system boundaries, design interfaces that are easy to mock:

**1. Use dependency injection**

Pass external dependencies in rather than creating them internally:

```python
# Easy to mock: kernel_files() is handed the arch, so the test names one (or none) on a machine with no GPU
def kernel_files(given, device_arch): ...


def test_a_directory_stands_for_the_kernel_files_under_it(operator):
    kernel = kernel_file([workload(4)])
    write(operator, "000000b1", kernel, results=None)
    file = directory(operator) / "impls" / kernel["arch"] / "000000b1.json"
    assert kernel_files([directory(operator)], device_arch=None) == [file]


# Hard to mock: kernel_files() asks the GPU itself, so the test has to patch the driver query
def kernel_files(given):
    device_arch = arch(torch.cuda.current_device())
    ...


def test_a_directory_stands_for_the_kernel_files_under_it(monkeypatch, operator):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
    )
    write(operator, "000000b1", kernel_file([workload(4)]) | {"arch": "gfx942"}, results=None)
    file = directory(operator) / "impls" / "gfx942" / "000000b1.json"
    assert kernel_files([directory(operator)]) == [file]
```

**2. Prefer SDK-style interfaces over generic fetchers**

Create specific methods for each external operation instead of one generic function with conditional logic:

```python
# GOOD: Each question to the driver is its own call, independently mockable
def test_a_gpu_aklr_knows_as_another_arch_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "AMD Instinct MI355X")
    properties = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    with pytest.raises(ValueError, match="AKLR knows MI355X as gfx950"):
        machine(0)


# BAD: One generic query(), so the mock needs conditional logic
def query(device, what): ...


def test_a_gpu_aklr_knows_as_another_arch_raises(monkeypatch):
    def fake_query(device, what):
        if what == "name":
            return "AMD Instinct MI355X"
        if what == "arch":
            return "gfx942:sramecc+:xnack-"
        raise AssertionError(what)

    monkeypatch.setattr(device_module, "query", fake_query)
    with pytest.raises(ValueError, match="AKLR knows MI355X as gfx950"):
        machine(0)
```

The SDK approach means:
- Each mock returns one specific shape
- No conditional logic in test setup
- Easier to see which operations a test exercises
- Type safety per operation
