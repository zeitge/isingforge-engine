/*
 * Isingforge Shader
 * Copyright (C) 2026 Herman Nythe
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
 */
 

struct Node {
    phase: f32,
    confidence: f32,
    frustration: f32,
    velocity: f32,
    edge_start: u32,
    edge_count: u32,
    local_bias: f32,
    _pad: u32,
}

struct Edge {
    target_node: u32,
    weight: f32,
}

struct Params {
    num_nodes: u32,
    tick: u32,
    temperature: f32,
    inhibition_weight: f32,
    friction_base: f32,
    stubbornness_base: f32,
    noise_mult: f32,
    bifurcation_pull: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes_in: array<Node>;
@group(0) @binding(2) var<storage, read_write> nodes_out: array<Node>;
@group(0) @binding(3) var<storage, read> edges: array<Edge>;

fn hash(u: u32) -> f32 {
    var x = u;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return f32(x) / f32(0xFFFFFFFFu);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_nodes) { return; }
    
    let node_in = nodes_in[idx];
    var phase = node_in.phase;
    var conf = node_in.confidence;
    var stress = node_in.frustration;

    var field_force = 0.0;
    var max_peer_stress = 0.0;

    for (var i = 0u; i < node_in.edge_count; i++) {
        let edge_idx = node_in.edge_start + i;
        let edge = edges[edge_idx];
        let peer = nodes_in[edge.target_node];
        
        if (peer.frustration > max_peer_stress) {
            max_peer_stress = peer.frustration;
        }

        let force = edge.weight * peer.phase * (peer.confidence * peer.confidence);
        field_force += force; 
    }

    field_force += node_in.local_bias;

    let energy_penalty = phase * field_force;
    
    if (energy_penalty > 0.0) {
        stress += 0.05 * energy_penalty;
    } else {
        stress *= 0.90; // Kjøler seg ned
    }

    let thermal_insulation = max(0.1, 1.0 - conf);
    if (max_peer_stress > stress) {
        stress += (max_peer_stress - stress) * 0.05 * thermal_insulation;
    }
    stress = clamp(stress, 0.0, 1.0);

    let stubbornness = params.stubbornness_base + (hash(idx * 73u) * 0.4);
    if (stress > stubbornness) {
        conf *= 0.5;
    } else {
        let clarity = abs(phase);
        conf = (conf * 0.9) + (clarity * 0.1);
    }
    conf = clamp(conf, 0.0, 1.0);

    let local_temp = params.temperature + (stress * 1.5);
    let chaotic_seed = idx * 1973u + params.tick * 9277u + bitcast<u32>(phase);
    let noise = (hash(chaotic_seed) - 0.5) * local_temp * params.noise_mult;
    
    let bifurcation_pull = phase * (1.0 - (phase * phase)) * params.bifurcation_pull * conf;
    
    let acceleration = -(field_force * params.inhibition_weight) + bifurcation_pull + noise;

    var vel = node_in.velocity;
    
    let friction = params.friction_base - (stress * (params.friction_base - 0.5));
    
    vel = (vel * friction) + acceleration;
    vel = clamp(vel, -0.5, 0.5); 

    phase += vel;
    
    if (phase >= 1.0) {
        phase = 1.0;
        if (vel > 0.0) { vel *= 0.1; }
    } else if (phase <= -1.0) {
        phase = -1.0;
        if (vel < 0.0) { vel *= 0.1; }
    }

    var node_out = node_in;
    node_out.phase = phase;
    node_out.confidence = conf;
    node_out.frustration = stress;
    node_out.velocity = vel;
    nodes_out[idx] = node_out;
}
