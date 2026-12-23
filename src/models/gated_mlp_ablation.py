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
    ):
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.fc_in = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.ReLU() if activation == "relu" else nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        return self.fc_out(self.dropout(self.activation(self.fc_in(x))))


def matched_hidden_dim(in_dim: int, out_dim: int, gated_hidden_dim: int) -> int:
    """Match gated (2*in*h + h*out) to biased plain MLP parameters."""
    in_plus_out = in_dim + out_dim
    return max(1, round((2 * in_dim * gated_hidden_dim - out_dim) / (in_plus_out + 1)))


def replace_gated_mlps(
    module: nn.Module,
    activation: str = "relu",
    dropout: float = 0.0,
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


def configure_gate_ablation(
    model: nn.Module,
    gates: dict[str, bool] | None = None,
    activation: str = "relu",
    dropout: float = 0.0,
) -> dict:
    """Apply three independent switches to a COOLANT_Official instance.

    True keeps the original GatedMLP. False replaces only the three target
    positions: CL projections, post-CMF projection, or final classifier.
    Similarity and unimodal GatedMLPs remain untouched in every variant.
    """
    gates = gates or {}
    unknown = set(gates) - set(GATE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown gate groups: {sorted(unknown)}")
    enabled = {group: bool(gates.get(group, True)) for group in GATE_GROUPS}
    if not enabled["cl_projection"] and not model.use_itc:
        raise ValueError("cl_projection=False requires use_itc=True; CLIP module is absent")
    if activation != "relu" and any(enabled.values()):
        raise ValueError("activation is only supported when all gates are disabled")

    replacements = []
    if not enabled["cl_projection"]:
        replacements += replace_gated_mlps(model.clip_module, activation, dropout)
    if not enabled["post_cmf"]:
        replacements += replace_gated_mlps(
            model.detection_module.cross_module, activation, dropout
        )
    if not enabled["final_classifier"]:
        replacements += replace_gated_mlps(
            model.detection_module.classifier_corre, activation, dropout
        )

    model.gate_ablation = {
        "gates": enabled,
        "plain_activation": activation,
        "replacements": replacements,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    return model.gate_ablation
