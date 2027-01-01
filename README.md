# FlyWire-RL-Engine: The Connectome Controller

**Can a biological brain beat Super Mario Bros?**  

<p align="center">
  <img src="assets/flywire_mario_brain.gif" alt="Live Drosophila MCNS 3D brain activations while playing Super Mario Bros" width="100%" />
</p>

<p align="center">
  <em>Live side-by-side rollout: Super Mario Bros (World 1-1) sensory input (28×28 ommatidial retina) driving real-time ΔF/F neural activity across 596 traced neurons &amp; 12,339 verified biological synapses from Janelia's adult male Drosophila CNS connectome (<code>male-cns:v1.0.1</code>) — from Optic Lobe (<code>LO(R)</code>) through Central Brain, Mushroom Body (<code>aL</code>/<code>bL</code>), and Central Complex (<code>EB</code>) down to the Ventral Nerve Cord (<code>LTct</code>).</em>
</p>

---

## Overview

Modern Reinforcement Learning agents rely on dense, uniform artificial networks where internal decision-making is functionally opaque. In contrast, biological brains operate on highly specialized, sparse, and evolutionarily tuned circuit topologies.

`FlyWire-RL` constructs an embodied controller whose computation graph strictly follows actual biological synapses:
- Visual game states project onto simulated **optic lobe** photoreceptors.
- Signals propagate across biological pathways through the **central brain** and **mushroom body**.
- Motor commands are decoded directly from **descending motor neurons** to trigger NES controller buttons.

Every activation pathway in the network corresponds to real neurons, enabling full, mechanistic interpretability of every decision the agent makes.

---

## Architecture & Biological Mapping

```
[ Game Frame / Depth ]
         │
         ▼
 1. Optic Lobes (Sensory Inputs)
         │
         ▼
 2. Central Complex & Mushroom Body (Associative Processing & Plasticity)
         │
         ▼
 3. Descending Neurons (Ventral Nerve Cord / Motor Primitives)
         │
         ▼
[ NES Controller Actions (Run, Jump, Steer) ]
```

### 1. Sensory Interface (Vision)
Visual frames from `gym-super-mario-bros` are downsampled into spatial grid signals and mapped directly to photoreceptor input clusters in the fly's optic lobes (lobula and medulla circuits).

### 2. Connectome Policy Graph
Using open synaptic datasets, the policy is structured as an adjacency-constrained sparse graph network:
- **Nodes**: Biological neurons.
- **Edges**: Verified synaptic connections (restricted to biological coordinates).
- **Signal Dynamics**: Recurrent propagation mimicking forward and feedback neuronal circuits.

### 3. Motor Decoding (Actions)
Specific clusters of descending motor neurons responsible for directional locomotion and flight-initiation are monitored. Their summed firing rates determine discrete NES controller inputs (e.g., `Right`, `A` [Jump], `B` [Sprint]).

### 4. Biologically Grounded Plasticity
Rather than treating all network weights uniformly:
- **Structural Constancy**: Structural connectivity is fixed to biological ground truth.
- **Selective Plasticity**: Learning (via PPO/RL updates) is localized primarily to known plastic sites (e.g., Kenyon cell–mushroom body output neuron synapses driven by simulated dopamine pathways).

---

## Tech Stack

| Component | Library | Purpose |
| :--- | :--- | :--- |
| **RL Environment** | `gym-super-mario-bros`, `nes-py` | NES emulation, RAM/frame state extraction, and discrete control execution |
| **Connectome Extraction** | `neuprint-python`, `navis` | Querying synaptic adjacency matrices, cell morphology, and connectomic subgraphs |
| **3D Mesh & Activation Viz** | `pyvista`, `vedo` | Real-time 3D volumetric rendering of brain morphology and active neural signal tracing |

---

## Quickstart

### Prerequisites
- [uv](https://docs.astral.sh/uv/) project manager and Python 3.14+
- A Janelia neuPrint auth token stored in `.env` as `NEUPRINT_APPLICATION_CREDENTIALS` (from `https://neuprint.janelia.org` → Account → Auth Token)

### Installation

```bash
# Clone repository
git clone https://github.com/Gary-XC/flywire-rl-engine.git
cd flywire-rl-engine

# Sync dependencies (installs CUDA PyTorch + torch-geometric + neuprint/navis/pyvista via uv)
uv sync
```

### Run the End-to-End Vertical Slice

```bash
# 1. Export & cache a live male-cns:v1.0.1 visuomotor subgraph + 3D ROI meshes
uv run python scripts/run_vertical_slice.py --export-only

# 2. Run the full Mario -> Connectome GRNN -> PPO -> 3D PyVista render slice
uv run python train.py --rollout-steps 16 --ppo-epochs 2

# 3. Record a side-by-side Mario + live 3D brain activation GIF & MP4
uv run python scripts/record_brain_demo.py

# 4. Run automated tests
uv run pytest -v
```

---

## Project Structure

```text
flywire-rl-engine/
├── connectome/         # MCNS neuPrint exporter, PyG Data schema, synthetic test fixture
├── data/cache/         # Cached MCNS connectome subgraphs (.pt) & NAVis ROI meshes (.vtp)
├── env/                # Mario Gymnasium wrapper & grid/hex ommatidial sensory encoder
├── model/              # Connectome Graph RNN (PyG MessagePassing + GRUCell) & PPO trainer
├── visualizer/         # PyVista 3D ROI brain activation visualizer (static & live)
├── scripts/            # Schema inspection and vertical-slice runner scripts
├── tests/              # Automated pytest verification suite
├── train.py            # Top-level training / vertical-slice entry point
├── pyproject.toml      # uv project manifest & PyTorch CUDA index configuration
├── uv.lock             # Reproducible uv lockfile
└── README.md
```

---

## Roadmap

- [x] Fetch optic lobe to descending/VNC motor neuron subgraphs via NeuPrint (`male-cns:v1.0.1`).
- [x] Implement sensory projection wrapper for 8-bit NES video streams (Cartesian grid + hexagonal ommatidial sampling).
- [x] Build baseline sparse forward-pass Graph RNN in PyTorch / PyTorch Geometric (`ConnectomeSynapseConv` + `GRUCell`).
- [x] Connect descending/VNC motor neuron outputs to discrete NES input actions (`SIMPLE_MOVEMENT`) with PPO rollout + update.
- [x] Implement mushroom-body-restricted selective plasticity mask (`Kenyon_Cell` / `MBON` / `DAN` synapses).
- [x] Render 3D ROI brain activations via NAVis + PyVista (static snapshot verified; ready for real-time gameplay streaming).
- [ ] Scale neuron subgraph size, multi-env PPO training runs, and live frame-rate 3D streaming during gameplay.

---
