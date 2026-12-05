from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open


EXPERT_DIR = Path(__file__).resolve().parents[1] / "model_params" / "expert_prams"
QUANTIZATION_BITS = 4
QUANTIZATION_GROUP_SIZE = 64


class Expert:
    def __init__(self, layer_id, expert_id, saved_weights=None, *, expert_weights=None):

        self.layer_id = layer_id
        self.expert_id = expert_id

        if expert_weights is not None:
            self.weights = expert_weights
            return

        if saved_weights is None:
            checkpoint = EXPERT_DIR / f"layer_{layer_id}_experts.safetensors"
            saved_weights = mx.load(str(checkpoint))

        num_experts = saved_weights["switch_mlp.gate_proj.weight"].shape[0]
        if not 0 <= expert_id < num_experts:
            raise ValueError(
                f"Layer {layer_id} has expert IDs 0 through {num_experts - 1}, "
                f"but received {expert_id}"
            )

        self.weights = {
            name: tensor[expert_id]
            for name, tensor in saved_weights.items()
            if name.startswith("switch_mlp.")
        }

    def use_expert(self, input):
        """Apply this expert to hidden states along their last dimension."""
        gate = self.project(input, "gate_proj")
        up = self.project(input, "up_proj")
        return self.project(nn.silu(gate) * up, "down_proj")

    def project(self, hidden_states, projection):
        prefix = f"switch_mlp.{projection}."
        return mx.quantized_matmul(
            hidden_states,
            self.weights[prefix + "weight"],
            self.weights[prefix + "scales"],
            self.weights[prefix + "biases"],
            transpose=True,
            group_size=QUANTIZATION_GROUP_SIZE,
            bits=QUANTIZATION_BITS,
        )


class Edge_Nodes:
    def __init__(self, this_node_experts):
        self.deploy(this_node_experts)

    def deploy(self, assignments, checkpoint_source=None):
        experts = {}
        for layer_id, expert_ids in assignments.items():
            if type(layer_id) is not int or layer_id < 0:
                raise ValueError("Layer IDs must be nonnegative integers")
            expert_ids = tuple(dict.fromkeys(expert_ids))
            if not expert_ids:
                continue
            if any(type(expert_id) is not int or expert_id < 0 for expert_id in expert_ids):
                raise ValueError(f"Expert IDs for layer {layer_id} must be nonnegative integers")

            checkpoint = EXPERT_DIR / f"layer_{layer_id}_experts.safetensors"
            checkpoint_file = (
                checkpoint_source(checkpoint.name) if checkpoint_source else nullcontext(checkpoint)
            )
            with checkpoint_file as path, safe_open(path, framework="numpy") as source:
                projections = {
                    name: source.get_slice(name)
                    for name in source.keys()
                    if name.startswith("switch_mlp.")
                }
                count = projections["switch_mlp.gate_proj.weight"].get_shape()[0]
                for expert_id in expert_ids:
                    if expert_id >= count:
                        raise ValueError(f"Invalid expert ID {expert_id!r} for layer {layer_id}")
                    weights = {
                        name: tensor[expert_id]
                        for name, tensor in projections.items()
                    }
                    experts[layer_id, expert_id] = self._create_deployed_expert(
                        layer_id, expert_id, weights
                    )

        self.experts = experts

    def _create_deployed_expert(self, layer_id, expert_id, weights):
        arrays = {name: mx.array(weight) for name, weight in weights.items()}
        mx.eval(*arrays.values())
        return Expert(layer_id, expert_id, expert_weights=arrays)

    def add_layer(self, layer_id, expert_ids, saved_weights=None):
        if saved_weights is None:
            checkpoint = EXPERT_DIR / f"layer_{layer_id}_experts.safetensors"
            saved_weights = mx.load(str(checkpoint))
        for expert_id in expert_ids:
            self.experts[(layer_id, expert_id)] = Expert(layer_id, expert_id, saved_weights)

    def run_routed_experts(self, layer_id, token_rows, expert_ids):
        """Run one expert per input row, preserving the routing order."""
        deployed = self.experts
        slots = {expert_id: slot for slot, expert_id in enumerate(dict.fromkeys(expert_ids))}
        experts = [deployed[(layer_id, expert_id)] for expert_id in slots]
        if len(experts) == 1:
            return experts[0].use_expert(token_rows)

        indices = mx.array([slots[expert_id] for expert_id in expert_ids], dtype=mx.uint32)
        row_indices = mx.arange(len(expert_ids), dtype=mx.uint32)
        x = token_rows[:, None, :]
        gate = self._project_batch(x, experts, "gate_proj", indices, row_indices)
        up = self._project_batch(x, experts, "up_proj", indices, row_indices)
        result = self._project_batch(
            nn.silu(gate) * up, experts, "down_proj", indices, row_indices
        )
        return result.squeeze(axis=-2)    

    @staticmethod
    def _project_batch(x, experts, projection, rhs_indices, lhs_indices=None):
        prefix = f"switch_mlp.{projection}."
        weight, scales, biases = (
            mx.stack([expert.weights[prefix + name] for expert in experts])
            for name in ("weight", "scales", "biases")
        )
        return mx.gather_qmm(
            x, weight, scales, biases,
            lhs_indices=lhs_indices,
            rhs_indices=rhs_indices,
            group_size=QUANTIZATION_GROUP_SIZE,
            bits=QUANTIZATION_BITS,
        )
