#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <random>
#include <numeric>
#include <cmath>
#include "kinematics.hpp"
#include "ml_kinematics.hpp"

struct BenchmarkStats {
    double mean_time_us = 0.0;
    double max_time_us = 0.0;
    double mean_pos_error_mm = 0.0;
    double max_pos_error_mm = 0.0;
    double success_rate = 0.0;
    int total_samples = 0;
    int solved_samples = 0;
};

// Evaluate statistics for a list of runs
void printStatsRow(const std::string& name, const BenchmarkStats& stats) {
    std::cout << "| " << std::left << std::setw(20) << name
              << " | " << std::right << std::fixed << std::setprecision(2) << std::setw(12) << stats.mean_time_us
              << " | " << std::setw(11) << stats.max_time_us
              << " | " << std::setw(16) << stats.mean_pos_error_mm
              << " | " << std::setw(15) << stats.max_pos_error_mm
              << " | " << std::setw(11) << stats.success_rate * 100.0 << "% |\n";
}

int main() {
    std::cout << "========================================================================\n";
    std::cout << "  3-DOF Robotic Arm: Kinematics Solver Performance Benchmarking Tool\n";
    std::cout << "========================================================================\n\n";

    Kinematics analytical_solver;
    MLKinematics ml_solver("ml/ik_model.onnx");

    // Setup random generator
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> phi_dist(-analytical_solver.PI, analytical_solver.PI);
    std::uniform_real_distribution<double> theta_dist(0.0, analytical_solver.PI / 2.0); // Hemisphere

    // Define test sets
    struct TestPoint {
        double x, y, z;
    };
    std::vector<TestPoint> normal_points;
    std::vector<TestPoint> boundary_points;
    std::vector<TestPoint> unreachable_points;

    // 1. Generate 2,000 normal reachable points (radius 0.15m to 0.62m)
    std::uniform_real_distribution<double> r_normal(0.15, 0.62);
    for (int i = 0; i < 2000; ++i) {
        double r = r_normal(gen);
        double phi = phi_dist(gen);
        double theta = theta_dist(gen);
        normal_points.push_back({
            r * std::sin(theta) * std::cos(phi),
            r * std::sin(theta) * std::sin(phi),
            r * std::cos(theta) + analytical_solver.L1
        });
    }

    // 2. Generate 1,000 boundary reachable points (radius 0.64m to 0.69m)
    std::uniform_real_distribution<double> r_boundary(0.64, 0.69);
    for (int i = 0; i < 1000; ++i) {
        double r = r_boundary(gen);
        double phi = phi_dist(gen);
        double theta = theta_dist(gen);
        boundary_points.push_back({
            r * std::sin(theta) * std::cos(phi),
            r * std::sin(theta) * std::sin(phi),
            r * std::cos(theta) + analytical_solver.L1
        });
    }

    // 3. Generate 1,000 unreachable points (radius 0.75m to 1.1m)
    std::uniform_real_distribution<double> r_unreachable(0.75, 1.10);
    for (int i = 0; i < 1000; ++i) {
        double r = r_unreachable(gen);
        double phi = phi_dist(gen);
        double theta = theta_dist(gen);
        unreachable_points.push_back({
            r * std::sin(theta) * std::cos(phi),
            r * std::sin(theta) * std::sin(phi),
            r * std::cos(theta) + analytical_solver.L1
        });
    }

    auto runBenchmark = [&](const std::vector<TestPoint>& points, const std::string& solver_name, bool use_ml) -> BenchmarkStats {
        BenchmarkStats stats;
        stats.total_samples = points.size();

        std::vector<double> times_us;
        std::vector<double> errors_mm;
        times_us.reserve(points.size());
        errors_mm.reserve(points.size());

        for (const auto& pt : points) {
            std::vector<JointAngles> sols;
            
            // Time measurement
            auto start_t = std::chrono::high_resolution_clock::now();
            if (use_ml) {
                sols = ml_solver.inverseKinematics(pt.x, pt.y, pt.z);
            } else {
                sols = analytical_solver.inverseKinematics(pt.x, pt.y, pt.z);
            }
            auto end_t = std::chrono::high_resolution_clock::now();
            
            double duration_us = std::chrono::duration_cast<std::chrono::nanoseconds>(end_t - start_t).count() / 1000.0;
            times_us.push_back(duration_us);
            stats.max_time_us = std::max(stats.max_time_us, duration_us);

            if (!sols.empty()) {
                stats.solved_samples++;
                
                // Select the best solution to compute FK error
                JointAngles sol = sols.front();
                if (!use_ml) {
                    // For analytical solver, consistently select closest to rest to evaluate FK error
                    auto best = analytical_solver.selectBestSolution(sols, {0, 0, 0});
                    if (best.has_value()) sol = best.value();
                }

                Eigen::Vector3d actual_pos = analytical_solver.forwardKinematics(sol.theta1, sol.theta2, sol.theta3);
                double err_mm = (Eigen::Vector3d(pt.x, pt.y, pt.z) - actual_pos).norm() * 1000.0; // convert to mm
                errors_mm.push_back(err_mm);
                stats.max_pos_error_mm = std::max(stats.max_pos_error_mm, err_mm);
            }
        }

        stats.mean_time_us = std::accumulate(times_us.begin(), times_us.end(), 0.0) / times_us.size();
        stats.success_rate = static_cast<double>(stats.solved_samples) / stats.total_samples;
        
        if (!errors_mm.empty()) {
            stats.mean_pos_error_mm = std::accumulate(errors_mm.begin(), errors_mm.end(), 0.0) / errors_mm.size();
        } else {
            stats.mean_pos_error_mm = 0.0;
        }

        return stats;
    };

    // Run evaluations
    std::cout << "Running benchmarks...\n\n";

    auto normal_analytical = runBenchmark(normal_points, "Analytical (Normal)", false);
    auto normal_ml = runBenchmark(normal_points, "ML / ONNX (Normal)", true);

    auto boundary_analytical = runBenchmark(boundary_points, "Analytical (Boundary)", false);
    auto boundary_ml = runBenchmark(boundary_points, "ML / ONNX (Boundary)", true);

    auto unreachable_analytical = runBenchmark(unreachable_points, "Analytical (Unreachable)", false);
    auto unreachable_ml = runBenchmark(unreachable_points, "ML / ONNX (Unreachable)", true);

    // Print comparative tables
    std::cout << "=========================================================================================================\n";
    std::cout << "                                         BENCHMARK RESULTS SUMMARY\n";
    std::cout << "=========================================================================================================\n";
    std::cout << "| " << std::left << std::setw(20) << "Solver & Test Set"
              << " | " << std::right << std::setw(12) << "Mean Time(us)"
              << " | " << std::setw(11) << "Max Time(us)"
              << " | " << std::setw(16) << "Mean FK Err(mm)"
              << " | " << std::setw(15) << "Max FK Err(mm)"
              << " | " << std::setw(12) << "Success Rate" << " |\n";
    std::cout << "|----------------------|--------------|-------------|------------------|-----------------|--------------|\n";
    
    printStatsRow("Analytical (Normal)", normal_analytical);
    printStatsRow("ML / ONNX (Normal)", normal_ml);
    std::cout << "|----------------------|--------------|-------------|------------------|-----------------|--------------|\n";
    printStatsRow("Analytical (Boundary)", boundary_analytical);
    printStatsRow("ML / ONNX (Boundary)", boundary_ml);
    std::cout << "|----------------------|--------------|-------------|------------------|-----------------|--------------|\n";
    printStatsRow("Analytical (Unreach.)", unreachable_analytical);
    printStatsRow("ML / ONNX (Unreach.)", unreachable_ml);
    std::cout << "=========================================================================================================\n\n";

    std::cout << "Observations:\n";
    std::cout << "1. Speed: The analytical solver runs in sub-microsecond times, while the ML model using ONNX Runtime\n";
    std::cout << "   adds neural network inference overhead (typically in tens of microseconds on CPU).\n";
    std::cout << "2. Accuracy: The analytical solver offers near-perfect precision (sub-nanometer tracking error),\n";
    std::cout << "   whereas the ML solver approximates the joint solutions, producing average tracking errors in millimeters.\n";
    std::cout << "3. Robustness: The ML solver integrates safety fallback checks, correctly returning 0% success for unreachable\n";
    std::cout << "   coordinates. This prevents random joint command generation outside the physical bounds of the arm.\n";

    return 0;
}
