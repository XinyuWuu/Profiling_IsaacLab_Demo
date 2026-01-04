# Profiling Isaac Lab Training with Nsight Systems

This project demonstrates how to identify performance bottlenecks in NVIDIA Isaac Lab environments using **Nsight Systems (`nsys`)** and **NVTX markers**.

By comparing a naive CPU-based reward calculation against an optimized GPU-based implementation, we visualize a **100x performance gap** and identify specific function call durations in the profiling timeline.

## 1. Setup

We use the official Isaac Sim Docker image and install Isaac Lab from source, as recommended by the [official documentation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html#local-installation).

### Installation Steps

1.  **Clone the Repository**
    ```sh
    git clone --depth 1 --branch v2.3.1 https://github.com/isaac-sim/IsaacLab.git
    ```

2.  **Start the Container**
    We start the container using a Docker Compose override file to mount our local `src` and `logs` directories:
    ```sh
    cd IsaacLab
    python3 docker/container.py start --files $(dirname $(pwd))/docker-compose.override.yaml
    ```

3.  **Enter the Container**
    ```sh
    python3 docker/container.py enter
    ```

4.  **Install Nsight Systems (Inside Container)**
    The default container may not have the latest CLI tools. We install Nsight Systems manually from the deb archive:
    ```sh
    wget -O NsightSystems.deb https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2025_6/NsightSystems-linux-cli-public-2025.6.1.190-3689520.deb
    dpkg -i NsightSystems.deb && rm NsightSystems.deb
    ```

---

## 2. Run the Profiling

We run two variations of the training script. We use `nsys` to capture CUDA kernels, NVTX markers, and OS runtime events.

```sh
cd /workspace
mkdir -p /workspace/logs/nsys
mkdir -p /workspace/logs/training

# 1. Profile the Unoptimized (Bad) Implementation
# Uses sequential CPU loops for reward calculation
nsys profile --trace=cuda,nvtx,osrt --output=logs/nsys/report_bad isaaclab/isaaclab.sh -p src/profile_demo.py --mode bad --num_envs 4096

# 2. Profile the Optimized (Good) Implementation
# Uses vectorized GPU tensors (PyTorch JIT)
nsys profile --trace=cuda,nvtx,osrt --output=logs/nsys/report_good isaaclab/isaaclab.sh -p src/profile_demo.py --mode good --num_envs 4096
```
---

## 3. Analysis & Results

Open the generated report files (`logs/nsys/report_bad.nsys-rep` and `logs/nsys/report_good.nsys-rep`) using the **NVIDIA Nsight Systems GUI** on your host machine.

### The "Bad" Implementation (CPU Bottleneck)

In the unoptimized version, the timeline shows sparse GPU activity. Checking the NVTX Push/Pop Range trace reveals the bottleneck:

- Observation: Each "Bad Reward Calc" operation takes approximately **24ms**.
- Impact: One full training iteration takes roughly **4 seconds**.

![bad demo](images/bad_demo.png)

### The "Good" Implementation (GPU Vectorized)

In the optimized version, the timeline shows dense GPU utilization.

- Observation: Each "Good Reward Calc" operation takes approximately **220µs**.
- Impact: One full training iteration takes roughly **2 seconds**.

![good demo](images/good_demo.png)

### Conclusion
By using Nsight Systems and NVTX markers, we successfully pinpointed the bottleneck. The transition from CPU loops to GPU vectorization resulted in a 100x speedup (24ms vs 0.22ms) for the reward calculation function.

---

## 4. Further Steps to Learn
Now that the critical bottleneck is identified and resolved, the following steps can further optimize and validate the project and learn about GPU profiling:

1. **Visualize Training Convergence:** Verify that the mathematical logic remains equivalent by monitoring the agent's learning curve. Since the GPU implementation is logically identical to the CPU version, the agent should achieve the same reward scores significantly faster. `tensorboard --logdir logs/profiling_demo`
2. **Profile Observation Latency:** Apply the same NVTX methodology to the `_get_observations()` function. Complex sensors (e.g., Lidar, Depth Images) often introduce hidden CPU overheads that can be vectorized similarly.
3. **Scale to Multi-GPU:** Utilize `torch.distributed` to scale the optimized environment across multiple GPUs. Profiling distributed runs often reveals new overheads related to NCCL synchronization, which can be visualized in the Nsight Systems timeline.
4. **Memory Optimization:** Use the Nsight Systems "GPU Memory" row to track VRAM allocation. Optimizing tensor lifecycles allows for larger batch sizes (more environments) on the same hardware, further increasing throughput.
