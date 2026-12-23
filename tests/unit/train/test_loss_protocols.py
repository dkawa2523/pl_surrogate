
from plasma_surrogate.train.loss_protocols import resolve_loss_protocol




def test_resolve_loss_protocol_without_protocol_preserves_user_config():
    raw = {"supervised": {"type": "mse", "mask": "none"}}

    resolved = resolve_loss_protocol(raw, target_role_schema={})

    assert resolved["protocol_effective"] == "none"
    assert resolved["supervised"] == raw["supervised"]
    assert "region_balance" not in resolved["supervised"]
    assert raw == {"supervised": {"type": "mse", "mask": "none"}}
