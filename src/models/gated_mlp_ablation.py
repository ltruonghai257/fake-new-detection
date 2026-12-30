"""Opt-in GatedMLP ablations for the official COOLANT training notebook.

Production COOLANT classes are unchanged. Each switch replaces every GatedMLP
in one logical module with a bias-enabled MLP of approximately equal parameter
count. Replacements are installed before optimizer creation.
"""

from __future__ import annotations

import torch.nn as nn

from .coolant_official import GatedMLP


GATE_GROUPS = ("cl_projection", "post_cmf", "final_classifier")


class PlainMLP(nn.Module):
    """Linear -> activation -> Dropout -> Linear, with biases like a standard MLP."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        activation: str = "relu",
        use_layernorm: bool = False,
    ):
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.norm = nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()
        self.fc_in = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.ReLU() if activation == "relu" else nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fc_out(self.dropout(self.activation(self.fc_in(x))))


def matched_hidden_dim(in_dim: int, out_dim: int, gated_hidden_dim: int) -> int:
    """Match gated (2*in*h + h*out) to biased plain MLP parameters."""
    in_plus_out = in_dim + out_dim
    return max(1, round((2 * in_dim * gated_hidden_dim - out_dim) / (in_plus_out + 1)))


def replace_gated_mlps(
    module: nn.Module,
    activation: str = "relu",
    dropout: float = 0.0,
    use_layernorm: bool = False,
) -> list[dict]:
    """Replace all GatedMLP descendants; return a serializable audit trail."""
    replacements = []

    def visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, GatedMLP):
                hidden = matched_hidden_dim(
                    child.gate_proj.in_features,
                    child.down_proj.out_features,
                    child.gate_proj.out_features,
                )
                replacement = PlainMLP(
                    child.gate_proj.in_features,
                    hidden,
                    child.down_proj.out_features,
                    dropout=dropout,
                    activation=activation,
                    use_layernorm=use_layernorm,
                )
                before = sum(p.numel() for p in child.parameters())
                after = sum(p.numel() for p in replacement.parameters())
                replacements.append(
                    {
                        "path": path,
                        "in_dim": child.gate_proj.in_features,
                        "gated_hidden_dim": child.gate_proj.out_features,
                        "plain_hidden_dim": hidden,
                        "out_dim": child.down_proj.out_features,
                        "activation": activation,
                        "layernorm": use_layernorm,
                        "parameters_before": before,
                        "parameters_after": after,
                    }
                )
                replacement.to(child.gate_proj.weight.device)
                setattr(parent, name, replacement)
            else:
                visit(child, path)

    visit(module, "")
    return replacements


def set_gated_layernorm(module: nn.Module, enabled: bool) -> list[dict]:
    """Toggle the input LayerNorm of every GatedMLP descendant."""
    changes = []

    def visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, GatedMLP):
                child.norm = (
                    nn.LayerNorm(child.gate_proj.in_features)
                    if enabled
                    else nn.Identity()
                )
                child.norm = child.norm.to(child.gate_proj.weight.device)
                changes.append({"path": path, "layernorm": enabled})
            else:
                visit(child, path)

    visit(module, "")
    return changes


GATE_MODES = ("gated", "gated_no_ln", "mlp", "mlp_ln")


def _normalize_gate_mode(value) -> str:
    if isinstance(value, bool):
        return "gated" if value else "mlp"
    if value not in GATE_MODES:
        raise ValueError(f"Unknown gate mode: {value!r}")
    return value


def configure_gate_ablation(
    model: nn.Module,
    gates: dict[str, bool | str] | None = None,
    activation: str = "relu",
    dropout: float = 0.0,
) -> dict:
    """Apply three independent switches to a COOLANT_Official instance.

    Each gate accepts a mode: "gated" keeps the original GatedMLP,
    "gated_no_ln" keeps it but removes its input LayerNorm, "mlp" installs
    a parameter-matched PlainMLP, and "mlp_ln" the same with LayerNorm.
    Booleans map True→"gated" and False→"mlp". Only the three target
    positions are touched: CL projections, post-CMF projection, or final
    classifier. Similarity and unimodal GatedMLPs remain untouched.
    """
    gates = gates or {}
    unknown = set(gates) - set(GATE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown gate groups: {sorted(unknown)}")
    modes = {group: _normalize_gate_mode(gates.get(group, True)) for group in GATE_GROUPS}
    if modes["cl_projection"] != "gated" and not model.use_itc:
        raise ValueError("cl_projection ablation requires use_itc=True; CLIP module is absent")
    if activation != "relu" and any(m not in ("mlp", "mlp_ln") for m in modes.values()):
        raise ValueError("activation is only supported when all gates use plain MLP")

    changes = []
    for group, mode in modes.items():
        if mode == "gated":
            continue
        if group == "cl_projection":
            target = model.clip_module
        elif group == "post_cmf":
            target = model.detection_module.cross_module
        else:
            target = model.detection_module.classifier_corre
        if mode == "gated_no_ln":
            changes += set_gated_layernorm(target, enabled=False)
        else:
            changes += replace_gated_mlps(
                target, activation, dropout, use_layernorm=(mode == "mlp_ln")
            )

    model.gate_ablation = {
        "gates": modes,
        "plain_activation": activation,
        "replacements": changes,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    return model.gate_ablation
