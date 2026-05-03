/*
 * Isingforge Engine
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
 

use eframe::egui;
use bytemuck::{Pod, Zeroable};
use rand::Rng;
use eframe::wgpu;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Edge {
    target_node: u32,
    weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

struct GpuState {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    params_buffer: wgpu::Buffer,
    buffer_nodes_a: wgpu::Buffer,
    buffer_nodes_b: wgpu::Buffer,
    buffer_edges: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    bind_group_a_to_b: wgpu::BindGroup,
    bind_group_b_to_a: wgpu::BindGroup,
    use_a_as_read: bool,
    num_nodes: u32,
    tick: u32,
    download_rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

impl GpuState {
    fn new(device: std::sync::Arc<wgpu::Device>, queue: std::sync::Arc<wgpu::Queue>, nodes_in: &[Node], edges_in: &[Edge]) -> Self {
        
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ISINGFORGE Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))),
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, 
            layout: None, 
            module: &shader, 
            entry_point: Some("main"),
            compilation_options: Default::default(), 
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Params Buffer"),
            size: std::mem::size_of::<Params>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let _nodes_size = (nodes_in.len() * std::mem::size_of::<Node>()) as wgpu::BufferAddress;
        
        let buffer_nodes_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nodes A"),
            size: _nodes_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer_nodes_a, 0, bytemuck::cast_slice(nodes_in));

        let buffer_nodes_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nodes B"),
            size: _nodes_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Buffer"),
            size: _nodes_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let _edges_size = (edges_in.len() * std::mem::size_of::<Edge>()) as wgpu::BufferAddress;
        let safe_edges_size = if _edges_size == 0 { 4 } else { _edges_size };
        
        let buffer_edges = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Edges Buffer"),
            size: safe_edges_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if edges_in.len() > 0 {
            queue.write_buffer(&buffer_edges, 0, bytemuck::cast_slice(edges_in));
        }

        let bind_group_layout = pipeline.get_bind_group_layout(0);
        
        let bind_group_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_nodes_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffer_nodes_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buffer_edges.as_entire_binding() },
            ],
        });

        let bind_group_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_nodes_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffer_nodes_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buffer_edges.as_entire_binding() },
            ],
        });

        Self {
            device, 
            queue,
            pipeline,
            params_buffer,
            buffer_nodes_a,
            buffer_nodes_b,
            buffer_edges,
            bind_group_a_to_b,
            bind_group_b_to_a,
            use_a_as_read: true,
            num_nodes: nodes_in.len() as u32,
            tick: 0,
            staging_buffer,
            download_rx: None,
        }
    }

    fn step_batched(&mut self, app_params: &Params, steps: u32) {
        let mut p = *app_params;
        p.num_nodes = self.num_nodes;
        p.tick = self.tick;
        self.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&p));
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let workgroups = (self.num_nodes + 63) / 64;

        for _ in 0..steps {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, if self.use_a_as_read { &self.bind_group_a_to_b } else { &self.bind_group_b_to_a }, &[]);
                cpass.dispatch_workgroups(workgroups, 1, 1); 
            }
            self.use_a_as_read = !self.use_a_as_read;
        }
        
        self.queue.submit(Some(encoder.finish()));
        self.tick += steps;
    }

    fn trigger_download(&mut self) {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let src = if self.use_a_as_read { &self.buffer_nodes_a } else { &self.buffer_nodes_b };
        encoder.copy_buffer_to_buffer(src, 0, &self.staging_buffer, 0, self.staging_buffer.size());
        self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        self.staging_buffer.slice(..).map_async(wgpu::MapMode::Read, move |v| {
            let _ = tx.send(v);
        });
        self.download_rx = Some(rx);
    }

    fn try_finish_download(&mut self) -> Option<Vec<Node>> {
        if let Some(rx) = &self.download_rx {
            if let Ok(Ok(())) = rx.try_recv() { 
                let data = self.staging_buffer.slice(..).get_mapped_range();
                let res: Vec<Node> = bytemuck::cast_slice(&data).to_vec();
                drop(data);
                self.staging_buffer.unmap();
                self.download_rx = None;
                return Some(res);
            }
        }
        None
    }
}

fn generate_random_graph(num_nodes: usize, density: f32) -> (Vec<Node>, Vec<Edge>) {
    let mut rng = rand::thread_rng();
    let mut adjacency: Vec<Vec<Edge>> = vec![Vec::new(); num_nodes];
    
    for i in 0..num_nodes {
        for j in (i + 1)..num_nodes {
            if rng.gen::<f32>() < density {
                adjacency[i].push(Edge { target_node: j as u32, weight: 1.0 });
                adjacency[j].push(Edge { target_node: i as u32, weight: 1.0 });
            }
        }
    }

    let mut nodes = vec![Node {
        phase: 0.0, confidence: 0.0, frustration: 0.0, velocity: 0.0,
        edge_start: 0, edge_count: 0, local_bias: 0.0, _pad: 0
    }; num_nodes];

    let mut final_edges = Vec::new();
    for i in 0..num_nodes {
        nodes[i].edge_start = final_edges.len() as u32;
        nodes[i].edge_count = adjacency[i].len() as u32;
        nodes[i].phase = rng.gen_range(-0.1..0.1); 
        final_edges.append(&mut adjacency[i]);
    }

    (nodes, final_edges)
}

fn parse_gset(content: &str) -> Result<(Vec<Node>, Vec<Edge>), String> {
    let mut lines = content.lines().filter(|l| !l.trim().is_empty());
    
    let first_line = lines.next().ok_or("Dataset file is empty.")?;
    let parts: Vec<&str> = first_line.split_whitespace().collect();
    if parts.is_empty() { return Err("Invalid file header.".into()); }

    let num_nodes: usize = parts[0].parse().map_err(|_| "First line must start with the number of nodes.")?;
    if num_nodes == 0 || num_nodes > 200_000 { return Err("Invalid number of nodes (too large or zero).".into()); }

    let mut adjacency: Vec<Vec<Edge>> = vec![Vec::new(); num_nodes];

    for (line_idx, line) in lines.enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 {
            let n1: usize = parts[0].parse::<usize>().map_err(|_| format!("Invalid Node ID on line {}", line_idx + 2))? - 1;
            let n2: usize = parts[1].parse::<usize>().map_err(|_| format!("Invalid Node ID on line {}", line_idx + 2))? - 1;
            let weight: f32 = parts[2].parse().map_err(|_| format!("Invalid Edge weight on line {}", line_idx + 2))?;

            if n1 >= num_nodes || n2 >= num_nodes { return Err(format!("Node ID out of bounds on line {}", line_idx + 2)); }

            adjacency[n1].push(Edge { target_node: n2 as u32, weight });
            adjacency[n2].push(Edge { target_node: n1 as u32, weight }); 
        }
    }

    let mut nodes = vec![Node {
        phase: 0.0, confidence: 0.0, frustration: 0.0, velocity: 0.0,
        edge_start: 0, edge_count: 0, local_bias: 0.0, _pad: 0
    }; num_nodes];

    let mut final_edges = Vec::new();
    let mut rng = rand::thread_rng();

    for i in 0..num_nodes {
        nodes[i].edge_start = final_edges.len() as u32;
        nodes[i].edge_count = adjacency[i].len() as u32;
        nodes[i].phase = rng.gen_range(-0.1..0.1); 
        final_edges.append(&mut adjacency[i]);
    }

    Ok((nodes, final_edges))
}

fn parse_qubo(content: &str) -> Result<(Vec<Node>, Vec<Edge>), String> {
    let mut lines = content.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('c'));
    
    let num_nodes: usize = lines.next()
        .ok_or("QUBO file is empty")?
        .trim()
        .parse()
        .map_err(|_| "First line must be number of nodes")?;

    let mut qubo_matrix: Vec<Vec<f32>> = vec![vec![0.0; num_nodes]; num_nodes];

    for (line_idx, line) in lines.enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 {
            let i: usize = parts[0].parse().map_err(|_| format!("Invalid row at line {}", line_idx + 2))?;
            let j: usize = parts[1].parse().map_err(|_| format!("Invalid col at line {}", line_idx + 2))?;
            let weight: f32 = parts[2].parse().map_err(|_| format!("Invalid weight at line {}", line_idx + 2))?;
            
            if i >= num_nodes || j >= num_nodes { return Err("Node ID out of bounds".into()); }
            
            qubo_matrix[i][j] += weight;
            if i != j { qubo_matrix[j][i] += weight; }
        }
    }

    let mut nodes = vec![Node {
        phase: 0.0, confidence: 0.0, frustration: 0.0, velocity: 0.0,
        edge_start: 0, edge_count: 0, local_bias: 0.0, _pad: 0
    }; num_nodes];
    
    let mut adjacency: Vec<Vec<Edge>> = vec![Vec::new(); num_nodes];
    
    for i in 0..num_nodes {
        let mut h_i = qubo_matrix[i][i] / 2.0;
        
        for j in 0..num_nodes {
            if i != j && qubo_matrix[i][j] != 0.0 {
                let j_ij = qubo_matrix[i][j] / 4.0;
                h_i += j_ij;
                adjacency[i].push(Edge { target_node: j as u32, weight: j_ij });
            }
        }
        nodes[i].local_bias = h_i;
    }

    let mut final_edges = Vec::new();
    let mut rng = rand::thread_rng();

    for i in 0..num_nodes {
        nodes[i].edge_start = final_edges.len() as u32;
        nodes[i].edge_count = adjacency[i].len() as u32;
        nodes[i].phase = rng.gen_range(-0.1..0.1); 
        final_edges.append(&mut adjacency[i]);
    }

    Ok((nodes, final_edges))
}

struct WebGpuErrorApp;

impl eframe::App for WebGpuErrorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        #[allow(deprecated)]
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(26, 27, 32)))
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(150.0);
                    ui.heading(egui::RichText::new("⚠️ WebGPU is not enabled or supported").size(36.0).color(egui::Color32::from_rgb(255, 100, 100)));
                    ui.add_space(20.0);
                    ui.label(egui::RichText::new("IsingForge Engine requires WebGPU hardware acceleration to run simulations.").size(20.0).color(egui::Color32::from_gray(220)));
                    ui.add_space(15.0);
                    ui.label(egui::RichText::new("Please open this application in a WebGPU-compatible browser (like Chrome, Edge, or Brave),\nor enable WebGPU in your browser's experimental flags (e.g., chrome://flags/#enable-unsafe-webgpu).").size(16.0).color(egui::Color32::from_gray(150)));
                });
            });
    }

    fn ui(&mut self, _ui: &mut egui::Ui, _frame: &mut eframe::Frame) {}
}

struct DummyApp;
impl eframe::App for DummyApp {
    fn update(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {}
    fn ui(&mut self, _ui: &mut egui::Ui, _frame: &mut eframe::Frame) {}
}

struct App {
    gpu: GpuState,
    running: bool,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    epoch_ticks: u32,
    epoch: u32,
    best_global_cut: f32,
    current_cut: f32,
    file_receiver: crossbeam_channel::Receiver<(String, String, bool)>,
    file_sender: crossbeam_channel::Sender<(String, String, bool)>,
    loaded_filename: String,
    load_error: Option<String>,
    has_dataset: bool,
    current_temp: f32,
    current_velocity: f32,
    is_waiting_for_gpu: bool,
    render_graphics: bool,
    auto_pause: bool,
    render_edges: bool,
    node_scale: f32,
    export_toast_time: f64,
    hp_friction: f32,
    hp_inhibit: f32,
    hp_stubborn: f32,
    hp_noise: f32,
    hp_pull: f32,
    config_import_string: String,
    baked_in_g1: &'static str,
    show_g1_confirm: bool,
    best_group_a: Vec<usize>,
    best_group_b: Vec<usize>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, nodes: Vec<Node>, edges: Vec<Edge>) -> Self {
        let wgpu_state = cc.wgpu_render_state.as_ref().unwrap();
        let device = wgpu_state.device.clone();
        let queue = wgpu_state.queue.clone();
        let gpu = GpuState::new(device.into(), queue.into(), &nodes, &edges);
        let (file_sender, file_receiver) = crossbeam_channel::unbounded();
        
        Self {
            gpu,
            running: false,
            nodes,
            edges,
            epoch_ticks: 0,
            epoch: 1,
            best_global_cut: 0.0,
            current_cut: 0.0,
            file_sender,
            file_receiver,
            loaded_filename: "None".to_string(),
            load_error: None,
            has_dataset: false,
            current_temp: 0.8,
            current_velocity: 0.0,
            is_waiting_for_gpu: false,
            render_graphics: true,
            auto_pause: false,
            render_edges: false,
            node_scale: 2.5,
            export_toast_time: -10.0,
            hp_friction: 0.95,
            hp_inhibit: 0.05,
            hp_stubborn: 0.20,
            hp_noise: 1.0,
            hp_pull: 0.1,
            config_import_string: String::new(),
            baked_in_g1: include_str!("G1.txt"), // download here: https://web.stanford.edu/~yyye/yyye/Gset/
            show_g1_confirm: false,
            best_group_a: Vec::new(),
            best_group_b: Vec::new(),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        if let Ok((filename, content, is_qubo)) = self.file_receiver.try_recv() {
            let parse_result = if is_qubo { parse_qubo(&content) } else { parse_gset(&content) };
            
            match parse_result {
                Ok((new_nodes, new_edges)) => {
                    self.nodes = new_nodes;
                    self.edges = new_edges;
                    self.gpu = GpuState::new(self.gpu.device.clone(), self.gpu.queue.clone(), &self.nodes, &self.edges);
                    self.epoch = 1;
                    self.epoch_ticks = 0;
                    self.best_global_cut = 0.0;
                    self.best_group_a.clear();
                    self.best_group_b.clear();
                    self.current_cut = 0.0;
                    self.current_temp = 0.8;
                    self.current_velocity = 0.0;
                    self.is_waiting_for_gpu = false;
                    self.loaded_filename = filename;
                    self.load_error = None; 
                    self.has_dataset = true;
                },
                Err(error_msg) => {
                    self.load_error = Some(error_msg); 
                    self.running = false;
                }
            }
        }
        
        if self.show_g1_confirm {
            egui::Window::new("Overwrite Dataset?")
                .collapsible(false).resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(30, 32, 38)).corner_radius(12.0).inner_margin(20.0).stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(80))))
                .show(&ctx, |ui| {
                    ui.heading("Warning: Overwrite Current Progress?");
                    ui.add_space(10.0);
                    ui.label("Loading Stanford G1 will discard your currently loaded dataset and reset all progress.");
                    ui.add_space(20.0);
                    
                    ui.horizontal(|h_ui| {
                        if h_ui.add_sized([100.0, 30.0], egui::Button::new("Cancel")).clicked() {
                            self.show_g1_confirm = false;
                        }
                        
                        if h_ui.add_sized([150.0, 30.0], egui::Button::new(egui::RichText::new("⚡ Load G1").color(egui::Color32::BLACK)).fill(egui::Color32::from_rgb(0, 255, 150))).clicked() {
                            if let Ok((new_nodes, new_edges)) = parse_gset(self.baked_in_g1) {
                                self.nodes = new_nodes;
                                self.edges = new_edges;
                                self.gpu = GpuState::new(self.gpu.device.clone(), self.gpu.queue.clone(), &self.nodes, &self.edges);
                                self.epoch = 1; self.epoch_ticks = 0;
                                self.best_global_cut = 0.0; 
                                self.best_group_a.clear();
                                self.best_group_b.clear();
                                self.current_cut = 0.0;
                                self.current_temp = 0.8; self.current_velocity = 0.0;
                                self.is_waiting_for_gpu = false;
                                self.loaded_filename = "Stanford G1 (Built-in)".to_string();
                                self.load_error = None; 
                                self.has_dataset = true;
                            }
                            self.show_g1_confirm = false;
                        }
                    });
                });
        }

        if self.running {
            if !self.is_waiting_for_gpu {
                let min_cooling_ticks = 20_000;
                let progress = (self.epoch_ticks as f32 / min_cooling_ticks as f32).clamp(0.0, 1.0);
                self.current_temp = 0.8 * (1.0 - progress).powf(3.0) + 0.002;

                let params = Params {
                    num_nodes: 0, tick: 0,
                    temperature: self.current_temp,
                    inhibition_weight: self.hp_inhibit, 
                    friction_base: self.hp_friction,
                    stubbornness_base: self.hp_stubborn,
                    noise_mult: self.hp_noise,
                    bifurcation_pull: self.hp_pull,
                };

                self.gpu.step_batched(&params, 20);
                self.epoch_ticks += 20;
                self.gpu.trigger_download();
                self.is_waiting_for_gpu = true;

            } else if let Some(new_nodes) = self.gpu.try_finish_download() {
                self.nodes = new_nodes;
                self.is_waiting_for_gpu = false;

                let mut total_velocity = 0.0;
                for node in self.nodes.iter() {
                    total_velocity += node.velocity.abs();
                }
                self.current_velocity = if self.nodes.len() > 0 { total_velocity / self.nodes.len() as f32 } else { 0.0 };

                let max_cooling_ticks = 80_000;
                let is_frozen = self.current_velocity < 0.05;
                
                let mut should_trigger_epoch = false;
                
                if self.epoch_ticks > 20_000 && is_frozen {
                    if self.auto_pause {
                        self.running = false; 
                    } else {
                        should_trigger_epoch = true; 
                    }
                } else if self.epoch_ticks > max_cooling_ticks {
                    should_trigger_epoch = true; 
                }

                if self.render_graphics || self.epoch_ticks % 100 == 0 || is_frozen {
                    let mut cut_value = 0.0;
                    let mut total_edges = 0.0;
                    for node in self.nodes.iter() {
                        for e in 0..node.edge_count {
                            let edge = &self.edges[(node.edge_start + e) as usize];
                            let peer = &self.nodes[edge.target_node as usize];
                            total_edges += 1.0;
                            if node.phase * peer.phase < 0.0 { cut_value += 1.0; }
                        }
                    }
                    self.current_cut = if total_edges > 0.0 { (cut_value / 2.0) / (total_edges / 2.0) } else { 0.0 };
                    
                    if self.current_cut > self.best_global_cut {
                        self.best_global_cut = self.current_cut;
                        
                        self.best_group_a.clear();
                        self.best_group_b.clear();
                        for (i, node) in self.nodes.iter().enumerate() {
                            if node.phase >= 0.0 { 
                                self.best_group_a.push(i + 1); 
                            } else { 
                                self.best_group_b.push(i + 1); 
                            }
                        }
                    }
                }

                if should_trigger_epoch {
                    self.epoch += 1;
                    self.epoch_ticks = 0; 
                }
            }
            
            if self.render_graphics {
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(100)); 
            }
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(12, 12, 14))) 
            .show_inside(ui, |_| {});

        egui::Window::new("ISINGFORGE_Cockpit")
            .title_bar(false).resizable(false).movable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::NONE.fill(egui::Color32::from_rgb(26, 27, 32))
                    .corner_radius(16.0)
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_white_alpha(15)))
            )
            .show(&ctx, |app_ui| {
                app_ui.set_width(1450.0);
                app_ui.set_height(750.0);

                egui::Panel::left("command_center")
                    .exact_size(300.0)
                    .frame(egui::Frame::NONE.inner_margin(25.0))
                    .show_inside(app_ui, |left_ui| {
                        left_ui.add_space(5.0);
                        left_ui.horizontal(|h_ui| {
                            h_ui.spacing_mut().item_spacing.x = 0.0; 
                            h_ui.label(egui::RichText::new("ISING")
                                .size(28.0)
                                .color(egui::Color32::from_gray(180)));
                            h_ui.label(egui::RichText::new("FORGE")
                                .size(28.0)
                                .strong()
                                .color(egui::Color32::from_rgb(0, 180, 255)));
                            h_ui.label(egui::RichText::new(" ENGINE")
                                .size(28.0)
                                .color(egui::Color32::from_gray(120)));
                        });
                        
                        left_ui.add_space(2.0);
                        left_ui.add_space(20.0);
                        
                        left_ui.group(|group_ui| {
                            group_ui.heading("Data Source");
                                    group_ui.add_space(5.0);
                                    
                                    if self.has_dataset {
                                        group_ui.label(egui::RichText::new(format!("Current: {}", self.loaded_filename)).color(egui::Color32::from_rgb(0, 255, 150)));
                                    } else {
                                        group_ui.label(egui::RichText::new("No dataset loaded.").color(egui::Color32::from_gray(100)));
                                    }
                                    
                                    group_ui.add_space(10.0);
                                    group_ui.horizontal(|h_ui| {
                                        let spacing = h_ui.spacing().item_spacing.x;
                                        let btn_width = (h_ui.available_width() - (spacing * 2.0)) / 3.0;
                                        
                                        h_ui.add_enabled_ui(!self.running, |disabled_ui| {
                                            if disabled_ui.add_sized([btn_width, 25.0], egui::Button::new("📂 G-Set")).on_hover_text("Import Max-Cut format").clicked() {
                                                let sender = self.file_sender.clone();
                                                let ctx_clone = ctx.clone();
                                                wasm_bindgen_futures::spawn_local(async move {
                                                    let file = rfd::AsyncFileDialog::new().add_filter("Text", &["txt"]).pick_file().await;
                                                    if let Some(file) = file {
                                                        let filename = file.file_name();
                                                        let content = file.read().await;
                                                        let _ = sender.send((filename, String::from_utf8_lossy(&content).to_string(), false));
                                                        ctx_clone.request_repaint();
                                                    }
                                                });
                                            }
                                        });
                                        
                                        h_ui.add_enabled_ui(!self.running, |disabled_ui| {
                                            if disabled_ui.add_sized([btn_width, 25.0], egui::Button::new("🧊 QUBO"))
                                                .on_hover_text("Import QUBO format")
                                                .clicked() 
                                            {
                                                let sender = self.file_sender.clone();
                                                let ctx_clone = ctx.clone();
                                                wasm_bindgen_futures::spawn_local(async move {
                                                    let file = rfd::AsyncFileDialog::new().add_filter("Text", &["txt", "qubo"]).pick_file().await;
                                                    if let Some(file) = file {
                                                        let filename = file.file_name();
                                                        let content = file.read().await;
                                                        let _ = sender.send((filename, String::from_utf8_lossy(&content).to_string(), true));
                                                        ctx_clone.request_repaint();
                                                    }
                                                });
                                            }
                                        });
                                        
                                        h_ui.add_enabled_ui(!self.running, |disabled_ui| {
                                            if disabled_ui.add_sized([btn_width, 25.0], egui::Button::new("⚡ G1")).on_hover_text("Load Stanford G1 Benchmark").clicked() {
                                                if self.has_dataset {
                                                    self.show_g1_confirm = true; 
                                                } else {
                                                    if let Ok((new_nodes, new_edges)) = parse_gset(self.baked_in_g1) {
                                                        self.nodes = new_nodes;
                                                        self.edges = new_edges;
                                                        self.gpu = GpuState::new(self.gpu.device.clone(), self.gpu.queue.clone(), &self.nodes, &self.edges);
                                                        self.epoch = 1; self.epoch_ticks = 0;
                                                        self.best_global_cut = 0.0; 
                                                        self.best_group_a.clear();
                                                        self.best_group_b.clear();
                                                        self.current_cut = 0.0;
                                                        self.current_temp = 0.8; self.current_velocity = 0.0;
                                                        self.is_waiting_for_gpu = false;
                                                        self.loaded_filename = "Stanford G1".to_string();
                                                        self.load_error = None; 
                                                        self.has_dataset = true;
                                                    }
                                                }
                                            }
                                        });
                                    });
                                    
                                    if let Some(err) = &self.load_error {
                                        group_ui.add_space(5.0);
                                        group_ui.label(egui::RichText::new(format!("⚠️ Error: {}", err)).color(egui::Color32::from_rgb(255, 80, 80)));
                                    }
                        });

                        left_ui.add_space(20.0);

                        left_ui.horizontal(|h_ui| {
                            let is_frozen_pause = self.epoch_ticks > 20_000 && self.current_velocity < 0.05 && self.auto_pause;
                            let (btn_text, fill_color, text_color) = if self.running { 
                                ("⏸ PAUSE ENGINE", egui::Color32::from_rgb(40, 42, 48), egui::Color32::WHITE) 
                            } else if is_frozen_pause {
                                ("▶ RESUME (NEXT EPOCH)", egui::Color32::from_rgb(255, 170, 0), egui::Color32::BLACK)
                            } else { 
                                ("▶ START ENGINE", egui::Color32::from_rgb(0, 180, 255), egui::Color32::BLACK)
                            };
                            
                            h_ui.add_enabled_ui(self.has_dataset, |disabled_ui| {
                                if disabled_ui.add_sized(
                                    [disabled_ui.available_width(), 35.0], 
                                    egui::Button::new(egui::RichText::new(btn_text).strong().color(text_color).size(15.0)).fill(fill_color)
                                ).clicked() {
                                    if !self.running && is_frozen_pause {
                                        self.epoch += 1;
                                        self.epoch_ticks = 0;
                                    }
                                    self.running = !self.running;
                                    self.load_error = None; 
                                }
                            });
                        });
                        
                        left_ui.add_space(20.0);
                        left_ui.separator();
                        left_ui.add_space(15.0);
                        
                        left_ui.heading("System Telemetry");
                        left_ui.horizontal(|h_ui| {
                            h_ui.label(format!("Epoch (Cycle): {}", self.epoch));
                            h_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |right_ui| {
                                right_ui.add_enabled_ui(self.has_dataset && self.running, |disabled_ui| {
                                    if disabled_ui.small_button("🔥 Force").on_hover_text("Inject heat").clicked() {
                                        self.epoch += 1;
                                        self.epoch_ticks = 0;
                                    }
                                });
                            });
                        });
                        
                        left_ui.label(format!("Local Ticks: {}", self.epoch_ticks));
                        left_ui.add_space(15.0);
                        left_ui.label(format!("Temperature: {:.4}", self.current_temp));
                        left_ui.label(format!("Kinetic Agitation: {:.4}", self.current_velocity));
                        
                        let status = if self.has_dataset { 
                                if self.running { "▶ Running" } else { "⏸ Paused" } 
                            } else { 
                                "Idle"
                            };
                        left_ui.label(format!("State: {}", status));
                        
                        left_ui.add_space(20.0);
                        left_ui.separator();
                        left_ui.add_space(10.0);
                        
                        left_ui.heading("Optimization Performance");
                        left_ui.label(format!("Current Cut: {:.2}%", self.current_cut * 100.0));
                        left_ui.add(egui::ProgressBar::new(self.current_cut).animate(self.running));
                        
                        left_ui.add_space(10.0);
                        left_ui.label(format!("Global Minimum: {:.2}%", self.best_global_cut * 100.0));
                        left_ui.add(egui::ProgressBar::new(self.best_global_cut));
                        
                        left_ui.add_space(20.0);
                        left_ui.separator();

                        left_ui.add_space(10.0);
                        left_ui.group(|group_ui| {
                            group_ui.heading("Data Export");
                            group_ui.label(egui::RichText::new("Extract current phase arrays").small().color(egui::Color32::from_gray(120)));
                            group_ui.add_space(5.0);
                            
                            let has_data_to_export = self.best_global_cut > 0.0 || self.epoch > 1;
                            
                            group_ui.horizontal(|h_ui| {
                                h_ui.add_enabled_ui(has_data_to_export, |disabled_ui| {
                                    
                                    if disabled_ui.add_sized([105.0, 25.0], egui::Button::new("📋 To Clipboard")).clicked() {
                                        let result = format!("IsingForge Engine Export\nBest Cut: {:.2}%\n\n[GROUP A]\n{:?}\n\n[GROUP B]\n{:?}", 
                                        self.best_global_cut * 100.0, self.best_group_a, self.best_group_b);
                                        disabled_ui.ctx().copy_text(result);
                                        self.export_toast_time = disabled_ui.input(|i| i.time);
                                    }

                                    if disabled_ui.add_sized([105.0, 25.0], egui::Button::new("💾 Save .txt")).clicked() {
                                        let result = format!("IsingForge Engine Export\nBest Cut: {:.2}%\n\n[GROUP A]\n{:?}\n\n[GROUP B]\n{:?}", 
                                        self.best_global_cut * 100.0, self.best_group_a, self.best_group_b);
                                        let base_name = self.loaded_filename.replace(".txt", "").replace(" ", "_");
                                        let date = js_sys::Date::new_0();
                                        let timestamp = format!("{}-{:02}-{:02}_{:02}-{:02}", 
                                            date.get_full_year(), date.get_month() + 1, date.get_date(), 
                                            date.get_hours(), date.get_minutes()
                                        );
                                        
                                        let export_filename = format!("ISINGFORGE_Solution_{}_{}.txt", base_name, timestamp);

                                        wasm_bindgen_futures::spawn_local(async move {
                                            let file_handle = rfd::AsyncFileDialog::new()
                                                .set_file_name(&export_filename)
                                                .save_file()
                                                .await;
                                                
                                            if let Some(handle) = file_handle {
                                                handle.write(result.as_bytes()).await;
                                            }
                                        });
                                    }
                                });
                            });
                        });
                    });
                    
                if ctx.input(|i| i.time) - self.export_toast_time < 3.0 {
                    egui::Window::new("Toast_Clipboard")
                        .title_bar(false)
                        .resizable(false)
                        .collapsible(false)
                        .movable(false)
                        .anchor(egui::Align2::RIGHT_BOTTOM, [-1470.0, -20.0]) 
                        .frame(egui::Frame::window(&ctx.global_style())
                            .fill(egui::Color32::from_rgb(30, 32, 38))
                            .corner_radius(8.0)
                            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(0, 180, 255)))
                            .inner_margin(12.0)
                        )
                        .show(&ctx, |toast_ui| {
                            toast_ui.label(egui::RichText::new("✅ Data copied to clipboard!")
                                .color(egui::Color32::WHITE)
                                .strong());
                        });
                }
                
                egui::Panel::right("hyper_panel")
                    .exact_size(310.0)
                    .frame(egui::Frame::NONE.inner_margin(25.0))
                    .show_inside(app_ui, |right_ui| {
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE)
                            .show_inside(right_ui, |main_right_ui| {
                                
                                main_right_ui.heading("Engine Settings");
                                main_right_ui.add_space(10.0);
                                
                                egui::ScrollArea::vertical().show(main_right_ui, |scroll_ui| {
                                scroll_ui.group(|g| {
                                    g.heading("Physics & Heuristics");
                                    g.add_space(5.0);
                                    g.add(egui::Slider::new(&mut self.hp_friction, 0.8..=0.99).text("Base Friction"));
                                    g.add(egui::Slider::new(&mut self.hp_inhibit, 0.01..=0.20).text("Inhibition W."));
                                    g.add(egui::Slider::new(&mut self.hp_stubborn, 0.0..=0.50).text("Stubbornness"));
                                    g.add(egui::Slider::new(&mut self.hp_noise, 0.1..=3.0).text("Noise Mult."));
                                    g.add(egui::Slider::new(&mut self.hp_pull, 0.05..=0.50).text("Bifurcation Pull"));
                                });
                                    
                                scroll_ui.add_space(10.0);
                                scroll_ui.group(|g| {
                                    g.horizontal(|h| {
                                        h.heading("Config Profile");
                                    });
                                    g.add_space(5.0);
                                    
                                    if g.button("📋 Copy Current Profile").clicked() {
                                        let config = format!("{:.3}:{:.3}:{:.3}:{:.3}:{:.3}", self.hp_friction, self.hp_inhibit, self.hp_stubborn, self.hp_noise, self.hp_pull);
                                        g.ctx().copy_text(config);
                                    }
                                    g.add_space(5.0);
                                    g.horizontal(|h| {
                                        h.add_sized([120.0, 25.0], egui::TextEdit::singleline(&mut self.config_import_string).hint_text("Paste config..."));
                                        if h.button("Load").clicked() {
                                            let parts: Vec<&str> = self.config_import_string.split(':').collect();
                                            if parts.len() == 5 {
                                                if let (Ok(f), Ok(i), Ok(s), Ok(n), Ok(p)) = (
                                                    parts[0].parse::<f32>(), parts[1].parse::<f32>(), 
                                                    parts[2].parse::<f32>(), parts[3].parse::<f32>(), parts[4].parse::<f32>()
                                                ) {
                                                    self.hp_friction = f; self.hp_inhibit = i; self.hp_stubborn = s; self.hp_noise = n; self.hp_pull = p;
                                                    self.config_import_string.clear();
                                                }
                                            }
                                        }
                                    });
                                });

                                    scroll_ui.add_space(10.0);

                                    scroll_ui.group(|g| {
                                        g.heading("System & Display");
                                        g.add_space(5.0);
                                        
                                        g.checkbox(&mut self.auto_pause, "Auto-Pause on Freeze")
                                            .on_hover_text("Halts the engine instead of triggering a new epoch when the graph crystallizes.");
                                            
                                        g.add_space(10.0);
                                        g.separator();
                                        g.add_space(10.0);
                                        
                                        g.checkbox(&mut self.render_graphics, "Render Split UI");
                                        g.checkbox(&mut self.render_edges, "Show Frustrated Edges")
                                            .on_hover_text("Draws lines between nodes that are in conflict. Heavy on CPU for dense graphs!");
                                        
                                        g.add_space(5.0);
                                        g.add(egui::Slider::new(&mut self.node_scale, 1.0..=5.0).text("Node Size"));
                                    });
                                });
                            });
                    });

                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.inner_margin(25.0))
                    .show_inside(app_ui, |central_ui| {
                        
                        let available = central_ui.available_size();
                        let (rect, _response) = central_ui.allocate_exact_size(available, egui::Sense::hover());
                        let painter = central_ui.painter();
                        let center = rect.center();
                        let usable_height = rect.height() - 150.0;
                        painter.rect_filled(rect, 8.0, egui::Color32::from_rgb(18, 19, 23));
                        let grid_spacing = 50.0; 
                        let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(28, 30, 36)); 
                        
                        let mut x = center.x;
                        while x < rect.right() {
                            painter.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], grid_stroke);
                            let left_x = center.x - (x - center.x);
                            painter.line_segment([egui::pos2(left_x, rect.top()), egui::pos2(left_x, rect.bottom())], grid_stroke);
                            x += grid_spacing;
                        }
                        
                        let mut y = center.y;
                        while y < rect.bottom() {
                            painter.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], grid_stroke);
                            let top_y = center.y - (y - center.y);
                            painter.line_segment([egui::pos2(rect.left(), top_y), egui::pos2(rect.right(), top_y)], grid_stroke);
                            y += grid_spacing;
                        }
                        
                        painter.rect_stroke(rect, 8.0, egui::Stroke::new(1.0, egui::Color32::from_white_alpha(10)), egui::StrokeKind::Inside);

                        let font_id = egui::FontId::proportional(16.0);
                        let text_color = egui::Color32::from_white_alpha(50);
                        painter.text(egui::pos2(rect.left() + 25.0, rect.top() + 25.0), egui::Align2::LEFT_TOP, "PHASE +1.0\nGROUP A", font_id.clone(), text_color);
                        painter.text(egui::pos2(rect.right() - 25.0, rect.top() + 25.0), egui::Align2::RIGHT_TOP, "PHASE -1.0\nGROUP B", font_id, text_color);

                        let mut count_a = 0; let mut count_b = 0; let mut unstable = 0;
                        if self.has_dataset {
                            for node in self.nodes.iter() {
                                if node.phase >= 0.0 { count_a += 1; } else { count_b += 1; }
                                if node.frustration > 0.5 { unstable += 1; }
                            }
                        }

                        let hud_font = egui::FontId::monospace(14.0);
                        painter.text(egui::pos2(rect.left() + 25.0, rect.bottom() - 25.0), egui::Align2::LEFT_BOTTOM, format!("Stable A: {}\nUnstable: {}", count_a, unstable), hud_font.clone(), egui::Color32::from_rgb(0, 180, 255));
                        painter.text(egui::pos2(rect.right() - 25.0, rect.bottom() - 25.0), egui::Align2::RIGHT_BOTTOM, format!("Stable B: {}\n", count_b), hud_font, egui::Color32::from_rgb(255, 60, 100));

                        let hover_a = egui::Rect::from_min_size(egui::pos2(rect.left() + 25.0, rect.bottom() - 55.0), egui::vec2(120.0, 40.0));
                        central_ui.interact(hover_a, central_ui.id().with("hover_a"), egui::Sense::hover())
                            .on_hover_text("Phase +1.0: Nodes aligned to the positive magnetic state.");

                        let hover_b = egui::Rect::from_min_size(egui::pos2(rect.right() - 120.0, rect.bottom() - 55.0), egui::vec2(100.0, 40.0));
                        central_ui.interact(hover_b, central_ui.id().with("hover_b"), egui::Sense::hover())
                            .on_hover_text("Phase -1.0: Nodes aligned to the negative magnetic state.");

                        if self.has_dataset {
                            painter.line_segment([egui::pos2(center.x, rect.top() + 75.0), egui::pos2(center.x, rect.bottom() - 75.0)], egui::Stroke::new(1.0, egui::Color32::from_white_alpha(20)));
                            painter.line_segment([egui::pos2(rect.left() + 15.0, rect.bottom() - 75.0), egui::pos2(rect.right() - 15.0, rect.bottom() - 75.0)], egui::Stroke::new(1.0, egui::Color32::from_white_alpha(15)));

                            if self.render_graphics && self.render_edges {
                                for node in self.nodes.iter() {
                                    let x_offset1 = node.phase * (rect.width() * 0.45);
                                    let y_offset1 = (0.5 - node.frustration) * usable_height;
                                    let pos1 = center + egui::Vec2::new(x_offset1, y_offset1);

                                    for e in 0..node.edge_count {
                                        let edge = &self.edges[(node.edge_start + e) as usize];
                                        let peer = &self.nodes[edge.target_node as usize];
                                        if node.phase * peer.phase > 0.0 {
                                            let x_offset2 = peer.phase * (rect.width() * 0.45);
                                            let y_offset2 = (0.5 - peer.frustration) * usable_height;
                                            let pos2 = center + egui::Vec2::new(x_offset2, y_offset2);
                                            painter.line_segment([pos1, pos2], egui::Stroke::new(0.5, egui::Color32::from_white_alpha(10)));
                                        }
                                    }
                                }
                            }

                            if self.render_graphics {
                                for node in self.nodes.iter() {
                                    let x_offset = node.phase * (rect.width() * 0.45);
                                    let y_offset = (0.5 - node.frustration) * usable_height;
                                    let pos = center + egui::Vec2::new(x_offset, y_offset);

                                    let mut base_color = if node.phase > 0.0 { egui::Color32::from_rgb(0, 180, 255) } 
                                                         else { egui::Color32::from_rgb(255, 60, 100) };
                                    if node.frustration > 0.7 { base_color = egui::Color32::from_rgb(255, 255, 255); }
                                    painter.circle_filled(pos, self.node_scale, base_color);
                                }
                            } else {
                                painter.text(center, egui::Align2::CENTER_CENTER, "COMPUTING IN BACKGROUND\n(Graphics Disabled)", egui::FontId::proportional(24.0), egui::Color32::from_white_alpha(30));
                            }
                                } else {
                                    let time = central_ui.input(|i| i.time) as f64;
                                    central_ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));

                                    if central_ui.input(|i| i.focused) {
                                        let pulse = ((time * 2.5).sin() * 0.5 + 0.5) as f32;

                                        let node_center = egui::pos2(center.x, center.y - 45.0);

                                        painter.circle_filled(node_center, 6.0, egui::Color32::from_rgb(0, 240, 255));

                                        let ring_radius = 13.0 + pulse * 5.0;
                                        let alpha = (40 + (pulse * 60.0) as u8).min(100);
                                        painter.circle_stroke(
                                            node_center,
                                            ring_radius,
                                            egui::Stroke::new(1.6, egui::Color32::from_rgba_premultiplied(0, 240, 255, alpha))
                                        );
                                    } else {
                                        let node_center = egui::pos2(center.x, center.y - 45.0);
                                        painter.circle_filled(node_center, 6.0, egui::Color32::from_rgb(0, 240, 255));
                                        painter.circle_stroke(
                                            node_center,
                                            14.0,
                                            egui::Stroke::new(1.4, egui::Color32::from_rgba_premultiplied(0, 240, 255, 35))
                                        );
                                    }

                                    let center_pos = egui::pos2(center.x, center.y + 35.0);

                                    painter.text(
                                        center_pos,
                                        egui::Align2::CENTER_CENTER,
                                        "READY TO RUN",
                                        egui::FontId::proportional(22.0),
                                        egui::Color32::from_rgb(0, 240, 255)
                                    );

                                    painter.text(
                                        egui::pos2(center.x, center.y + 62.0),
                                        egui::Align2::CENTER_CENTER,
                                        "Load a dataset or try G1 benchmark to begin.",
                                        egui::FontId::proportional(15.0),
                                        egui::Color32::from_gray(160)
                                    );

                                    let text_rect = egui::Rect::from_center_size(
                                        egui::pos2(center.x, center.y + 48.0),
                                        egui::vec2(400.0, 95.0)
                                    );
                                    painter.rect_filled(text_rect, 8.0, egui::Color32::from_rgba_premultiplied(18, 19, 23, 50));
                                    painter.rect_stroke(text_rect, 8.0, egui::Stroke::new(1.0, egui::Color32::from_white_alpha(15)), egui::StrokeKind::Inside);
                                }
                        
                    });
            });
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {
    eframe::WebLogger::init(log::LevelFilter::Debug).ok();
    let web_options = eframe::WebOptions::default(); 

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;
        let window = web_sys::window().expect("Could not find window");
        let document = window.document().expect("Could not find document");
        let canvas = document
            .get_element_by_id("main_canvas")
            .expect("Could not find canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("Not a canvas");

        let num_nodes = 100;
        let nodes = vec![Node {
            phase: 0.0, confidence: 0.0, frustration: 0.0, velocity: 0.0,
            edge_start: 0, edge_count: 0, local_bias: 0.0, _pad: 0
        }; num_nodes];
        let edges = Vec::new();

        eframe::WebRunner::new()
            .start(
                canvas, 
                web_options,
                Box::new(move |cc| {
                    if cc.wgpu_render_state.is_none() {
                        let win = web_sys::window().unwrap();
                        let doc = win.document().unwrap();
    
                        if let Some(canv) = doc.get_element_by_id("main_canvas") {
                            canv.set_attribute("style", "display: none;").unwrap();
                        }

                        if let Some(err) = doc.get_element_by_id("webgpu_error") {
                            err.set_attribute("style", "display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh;").unwrap();
                        }
                        
                        Ok(Box::new(DummyApp) as Box<dyn eframe::App>)
                        
                    } else {
                        Ok(Box::new(App::new(cc, nodes, edges)) as Box<dyn eframe::App>)
                    }
                }),
            )
            .await
            .expect("Failed to start the ISINGFORGE Engine");
    });
}