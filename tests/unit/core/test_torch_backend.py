from __future__ import annotations

from types import ModuleType
from unittest.mock import patch

import pytest

from plasma_surrogate.core import torch_backend


@pytest.fixture(autouse=True)
def isolated_backend_import():
    torch_backend._load_torch.cache_clear()
    yield
    torch_backend._load_torch.cache_clear()


def test_selected_backend_imports_once_without_environment_switch():
    module = ModuleType("torch")
    with patch("plasma_surrogate.core.torch_backend.importlib.import_module", return_value=module) as load:
        assert torch_backend.require_torch() is module
        assert torch_backend.torch_runtime_available()
        assert torch_backend.require_torch() is module
    load.assert_called_once_with("torch")


@pytest.mark.parametrize("error", [ImportError("not installed"), OSError("missing DLL")])
def test_unavailable_selected_backend_reports_import_cause(error):
    with patch("plasma_surrogate.core.torch_backend.importlib.import_module", side_effect=error):
        assert not torch_backend.torch_runtime_available()
        with pytest.raises(RuntimeError, match=r"Install plasma-surrogate\[torch\]") as caught:
            torch_backend.require_torch()
        assert caught.value.__cause__ is error
