"""Run packed affine 4-bit expert projections through Vulkan."""

import numpy as np
import wgpu

if __package__:
    from .expert_runner import Edge_Nodes, QUANTIZATION_BITS, QUANTIZATION_GROUP_SIZE
else:
    from expert_runner import Edge_Nodes, QUANTIZATION_BITS, QUANTIZATION_GROUP_SIZE


PROJECTION = """
struct Shape {
    input_width: u32,
    output_width: u32,
    group_size: u32,
}
@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> offsets: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputs: array<f32>;
var<workgroup> sums: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) job: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let weights_start = job.x * (shape.input_width / 8u);
    let groups_start = job.x * (shape.input_width / shape.group_size);
    let input_start = job.y * shape.input_width;
    var sum = 0.0;
    for (var i = lane; i < shape.input_width; i += 64u) {
        let word = packed[weights_start + i / 8u];
        let code = f32((word >> ((i % 8u) * 4u)) & 15u);
        let group = groups_start + i / shape.group_size;
        sum += inputs[input_start + i] * (code * scales[group] + offsets[group]);
    }
    sums[lane] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        outputs[job.y * shape.output_width + job.x] =
            unpack2x16float(pack2x16float(vec2<f32>(sums[0], 0.0))).x;
    }
}
"""

ACTIVATION = """
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> hidden: array<f32>;

fn half_round(value: f32) -> f32 {
    return unpack2x16float(pack2x16float(vec2<f32>(value, 0.0))).x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&hidden)) {
        let x = gate[id.x];
        let silu = half_round(x / (1.0 + exp(-x)));
        hidden[id.x] = half_round(silu * up[id.x]);
    }
}
"""


class VulkanCompute:
    def __init__(self, device):
        self.device = device
        self.projection = self._pipeline(PROJECTION)
        self.activation = self._pipeline(ACTIVATION)

    def _pipeline(self, code):
        shader = self.device.create_shader_module(code=code)
        return self.device.create_compute_pipeline(
            layout="auto", compute={"module": shader, "entry_point": "main"}
        )

    def _upload(self, values, usage=wgpu.BufferUsage.STORAGE):
        return self.device.create_buffer_with_data(data=np.ascontiguousarray(values), usage=usage)

    def _output(self, count, *, readback=False):
        usage = wgpu.BufferUsage.STORAGE
        if readback:
            usage |= wgpu.BufferUsage.COPY_SRC
        return self.device.create_buffer(size=4 * count, usage=usage)

    def _dispatch(self, encoder, pipeline, buffers, x, y=1):
        bindings = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": index, "resource": {"buffer": buffer, "offset": 0, "size": buffer.size}}
                for index, buffer in enumerate(buffers)
            ],
        )
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(pipeline)
        compute.set_bind_group(0, bindings)
        compute.dispatch_workgroups(x, y)
        compute.end()

    def upload_projection(self, weights, name):
        prefix = f"switch_mlp.{name}_proj."
        packed = weights[prefix + "weight"]
        output_width, packed_width = packed.shape
        input_width = packed_width * (32 // QUANTIZATION_BITS)
        if input_width % QUANTIZATION_GROUP_SIZE:
            raise ValueError(f"Invalid quantization group size for {name}")
        group_shape = (output_width, input_width // QUANTIZATION_GROUP_SIZE)
        scales = weights[prefix + "scales"]
        offsets = weights[prefix + "biases"]
        if scales.shape != group_shape or offsets.shape != group_shape:
            raise ValueError(f"Invalid quantization parameters for {name}")
        shape = np.array([input_width, output_width, QUANTIZATION_GROUP_SIZE, 0], dtype=np.uint32)
        buffers = (
            self._upload(shape, wgpu.BufferUsage.UNIFORM),
            self._upload(packed.astype(np.uint32, copy=False)),
            self._upload(scales.astype(np.float32)),
            self._upload(offsets.astype(np.float32)),
        )
        return input_width, output_width, buffers

    def run(self, projections, rows):
        batch_size, width = rows.shape
        gate_in, intermediate, gate_weights = projections["gate"]
        up_in, up_out, up_weights = projections["up"]
        down_in, down_out, down_weights = projections["down"]
        if (gate_in, up_in, up_out, down_in, down_out) != (
            width, width, intermediate, intermediate, width
        ):
            raise ValueError("Hidden-state width does not match the expert projections")

        inputs = self._upload(rows.astype(np.float32))
        gate = self._output(batch_size * intermediate)
        up = self._output(batch_size * intermediate)
        hidden = self._output(batch_size * intermediate)
        outputs = self._output(batch_size * width, readback=True)

        encoder = self.device.create_command_encoder()
        self._dispatch(encoder, self.projection, (gate_weights[0], inputs, *gate_weights[1:], gate),
                       intermediate, batch_size)
        self._dispatch(encoder, self.projection, (up_weights[0], inputs, *up_weights[1:], up),
                       intermediate, batch_size)
        self._dispatch(encoder, self.activation, (gate, up, hidden),
                       (batch_size * intermediate + 63) // 64)
        self._dispatch(encoder, self.projection, (down_weights[0], hidden, *down_weights[1:], outputs),
                       width, batch_size)
        self.device.queue.submit([encoder.finish()])
        data = self.device.queue.read_buffer(outputs)
        return np.frombuffer(data, dtype=np.float32).reshape(rows.shape).astype(np.float16)


class VulkanEdgeNode(Edge_Nodes):
    def __init__(self):
        adapters = wgpu.gpu.enumerate_adapters_sync()
        adapter = next((
            candidate for candidate in adapters
            if candidate.info["backend_type"] == "Vulkan"
            and candidate.info["adapter_type"] in ("IntegratedGPU", "DiscreteGPU", "VirtualGPU")
        ), None)
        if adapter is None:
            found = ", ".join(candidate.summary for candidate in adapters)
            raise RuntimeError(f"No hardware Vulkan adapter found. Detected: {found or 'none'}")
        self.adapter_name = adapter.summary
        self.compute = VulkanCompute(adapter.request_device_sync())
        super().__init__({})

    def _create_deployed_expert(self, layer_id, expert_id, weights):
        return {name: self.compute.upload_projection(weights, name) for name in ("gate", "up", "down")}

    def run_routed_experts(self, layer_id, token_rows, expert_ids):
        deployed = self.experts
        ids = np.asarray(expert_ids)
        outputs = np.empty_like(token_rows)
        for expert_id in dict.fromkeys(expert_ids):
            selected = ids == expert_id
            outputs[selected] = self.compute.run(deployed[layer_id, expert_id], token_rows[selected])
        return outputs
