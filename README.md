# Edge-Compute Feasibility of Cooperative Perception for Connected Autonomous Vehicles

**Graduate research (CS 7000), Texas Tech University** · Advisor: Dr. Liangkai Liu · Fall 2026

**Question:** Can LiDAR cooperative-perception models (V2VNet, when2com) run within a **100 ms/frame** real-time budget on the computer a vehicle actually carries, and what does each cost for the accuracy it adds?

## Key results

| Finding | Result |
|---|---|
| Setup validated | All 3 pretrained models reproduce published accuracy within **0.01 mAP** on 1,000 V2X-Sim 2.0 test frames |
| Value of cooperation | **V2VNet: +0.184 mAP** over a single agent. when2com: −0.059 (worse than no sharing) |
| Root cause of the when2com result | Attention collapse: a disabled scaling step makes softmax all-or-nothing, so shared features are effectively ignored |
| Speed-up without retraining | **V2VNet 98.4 → 60.0 ms (1.64x)** via 16-bit compute, 2 message rounds and 4-bit messages (8x smaller), keeping **80%** of the accuracy gain |
| Energy (Jetson AGX Xavier, 15 W) | Optimized V2VNet uses about **half** the energy per frame of the original |
| Memory | Never the bottleneck: under **0.6 GB** peak for every model |
| Edge feasibility | One Xavier cannot run all 5 agents in 100 ms; per vehicle, a Xavier-class board plausibly fits (estimate). A Jetson Nano does not fit (132–201 ms per agent, estimated) |
| Network | Links of ~100 Mbps fit the budget; below that, radio time alone can break it |

**Recommendation:** V2VNet with 16-bit compute, 2 rounds and 4-bit messages, on a Xavier-class computer in every vehicle, over a link of about 100 Mbps.

## Method

```mermaid
flowchart LR
    A["V2X-Sim 2.0<br/>1,000 test frames<br/>3–5 agents"] --> B["3 pretrained models<br/>Lowerbound · V2VNet · when2com"]
    B --> C["Profile on cloud T4 GPU<br/>latency · memory · accuracy"]
    C --> D["Optimize without retraining<br/>FP16 · fewer rounds · 4-bit messages"]
    D --> E["Measure on Jetson AGX Xavier<br/>15 W · 30 W · MAXN, energy"]
    E --> F["Model radio link + Nano estimate<br/>feasibility verdict"]
```

- Same conditions for every comparison: LiDAR only, 5 agent slots, same frames and machine.
- I ran and timed every model myself; no numbers are copied from papers.
- Limits: one simulated dataset, pretrained models only; the per-agent, Nano and radio numbers are estimates.

## Repository contents

| File | What it is |
|---|---|
| `Copy of Week3_CS7000.ipynb`, `Copy of Week4.ipynb` | Profiling notebooks (accuracy, latency, memory) |
| `PreProcessing Doc.md` | Data preparation notes |
| `CS7000_Proposal_Revised_v3.docx` / `v2.pdf` | Research proposal |
| `CS7000_Progress_Update_Week3-4.pptx`, `CS7000_Comprehensive_Work_Report_Weeks1-4.docx` | Progress reports |

Dataset and checkpoints are not tracked (too large for GitHub).

## Next steps

- Measure one agent's pass on the Xavier to replace the divide-by-5 estimate
- Try TensorRT to close the remaining gap on a single board
- Retrain when2com with the scaling step fixed; add a newer model (e.g. Where2comm) and a real-world dataset

**Tech:** Python · PyTorch · CUDA · NVIDIA Jetson AGX Xavier · Google Colab (T4) · V2X-Sim 2.0
