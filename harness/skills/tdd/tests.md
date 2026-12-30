# Good and Bad Tests

## Good Tests

**Integration-style**: Test through real interfaces, not mocks of internal parts.

```python
# GOOD: Tests observable behavior
def test_a_switch_set_to_anything_but_0_or_1_raises(monkeypatch):
    monkeypatch.setenv("AKLR_TEST_SWITCH", "yes")
    with pytest.raises(ValueError, match="AKLR_TEST_SWITCH='yes': a switch is 0 or 1"):
        env_flag("AKLR_TEST_SWITCH")
```

Characteristics:

- Tests behavior users/callers care about
- Uses public API only
- Survives internal refactors
- Describes WHAT, not HOW
- One logical assertion per test

## Bad Tests

**Implementation-detail tests**: Coupled to internal structure.

```python
# BAD: Tests implementation details
def test_env_flag_reads_the_variable(monkeypatch):
    names = []
    monkeypatch.setattr(os.environ, "get", lambda name, default=None: names.append(name) or default)
    env_flag("AKLR_TEST_SWITCH")
    assert "AKLR_TEST_SWITCH" in names
```

Red flags:

- Mocking internal collaborators
- Testing private methods
- Asserting on call counts/order
- Test breaks when refactoring without behavior change
- Test name describes HOW not WHAT
- Verifying through external means instead of interface

```python
# BAD: Reaches behind the interface
def test_hip_cannot_be_built_without_hipcc(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))  # no bin/hipcc under it
    assert not versions._can_build("hip")


# GOOD: Verifies through interface
def test_hip_is_not_installed_where_it_cannot_be_compiled(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    monkeypatch.setattr(torch.version, "hip", "7.15.26333-abc")
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))  # no bin/hipcc under it
    try:
        version.cache_clear()
        assert version("hip") is None
    finally:
        version.cache_clear()
```

**Tautological tests**: Expected value restates the implementation, so the test passes by construction.

```python
# BAD: Expected value is recomputed the way the code computes it
def test_a_switch_is_what_it_is_set_to(monkeypatch):
    monkeypatch.setenv("AKLR_TEST_SWITCH", "0")
    assert env_flag("AKLR_TEST_SWITCH") == (os.environ["AKLR_TEST_SWITCH"] == "1")


# GOOD: Expected value is an independent, known literal
def test_a_switch_is_what_it_is_set_to(monkeypatch):
    monkeypatch.setenv("AKLR_TEST_SWITCH", "0")
    assert env_flag("AKLR_TEST_SWITCH") is False
```
