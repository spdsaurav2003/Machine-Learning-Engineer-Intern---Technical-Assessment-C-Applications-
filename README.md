# 3-DOF Robotic Arm Control System

**Machine Learning Engineer Intern Technical Assessment (C++ Applications)**

A complete implementation of a simulated 3-DOF robotic arm command and control system using both **traditional analytical methods** and **machine learning (neural network)** approaches, with performance comparison.

---

## 📋 Features

- **Analytical IK Solver**: Geometric closed-form inverse kinematics (up to 4 solutions)
- **Smooth Motion Planning**: Quintic polynomial trajectories with velocity/acceleration constraints
- **Obstacle Avoidance**: Artificial Potential Fields (spheres + boxes)
- **ML IK Solver**: PyTorch MLP trained on 55k+ samples, exported to ONNX, inferred via ONNX Runtime in C++
- **Real-time Control Loop**: Simulated 10ms feedback loop
- **Benchmarking**: Accuracy, speed, and robustness comparison
- **Cross-platform**: Windows + Linux support via CMake

---

## 🛠️ Project Structure
```
3dof-arm-control/
├── CMakeLists.txt
├── README.md
├── report.md
├── include/
│   ├── kinematics.hpp
│   ├── trajectory_planner.hpp
│   ├── obstacle_avoidance.hpp
│   ├── control_loop.hpp
│   ├── ml_kinematics.hpp
│   └── utils.hpp
├── src/
│   ├── kinematics.cpp
│   ├── trajectory_planner.cpp
│   ├── obstacle_avoidance.cpp
│   ├── control_loop.cpp
│   ├── ml_kinematics.cpp
│   ├── main_algorithmic.cpp
│   ├── main_ml.cpp
│   ├── generate_dataset.cpp
│   └── benchmark.cpp
├── ml/
│   ├── requirements.txt
│   ├── model.py
│   ├── train.py
│   └── ik_model.onnx
└── build/ (generated)
```

---

## 🚀 Build & Run Instructions

### Prerequisites

- **C++**: CMake 3.18+, Visual Studio 2022 / GCC 9+
- **Python** (for training): Python 3.9+
- **Libraries**: Eigen (auto-fetched), ONNX Runtime (auto-fetched)

### 1. Build Instructions (Windows PowerShell)

```powershell
# Configure the CMake project (automatically downloads Eigen and ONNX Runtime)
& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -G "Visual Studio 17 2022" -A x64 -B build -S .

# Build the targets in Release configuration
& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

### 2. Run the Solutions

```powershell
# Algorithmic (Traditional) Solution
.\build\Release\algorithmic_control_system.exe

# ML Solution
.\build\Release\ml_control_system.exe

# Benchmark Comparison
.\build\Release\benchmark.exe

# Generate new dataset (optional)
.\build\Release\generate_dataset.exe
```

---

## 📊 Performance Results

| Metric | Analytical | ML (ONNX) | Winner |
| :--- | :--- | :--- | :--- |
| **IK Solve Time** | **0.90 μs** | 23 μs | Analytical |
| **Position Error** | **0.00 mm** | ~11.8 mm | Analytical |
| **Control Cycle** | **< 1 ms** | < 1 ms | Tie (Both < 10ms) |
| **Success Rate** | Excellent | Very Good | Tie |
| **Robustness** | High | **Excellent** | ML |

Detailed analysis: See [report.md](file:///c:/Users/DELL/OneDrive/Desktop/Machine%20Learning%20Engineer%20Intern%20-%20Technical%20Assessment%20%28C++%20Applications%29/report.md)
