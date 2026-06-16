#include <iostream>
#include <fstream>
#include <random>
#include <filesystem>
#include <cmath>
#include "kinematics.hpp"

int main() {
    std::cout << "==================================================\n";
    std::cout << "  3-DOF Robotic Arm: Dataset Generation Utility\n";
    std::cout << "==================================================\n\n";

    Kinematics kinematics;

    // Create directories for the dataset
    std::filesystem::create_directories("ml/dataset");
    std::string csv_path = "ml/dataset/training_data.csv";
    std::ofstream csv_file(csv_path);
    if (!csv_file.is_open()) {
        std::cerr << "Error: Could not open output file at " << csv_path << "\n";
        return -1;
    }

    // Write CSV header
    csv_file << "x,y,z,theta1,theta2,theta3\n";

    // Setup random number generators
    std::random_device rd;
    std::mt19937 gen(rd());
    
    // We sample target coordinates in a sphere-like workspace
    // R <= 0.68m to stay safely away from the absolute boundary (0.7m)
    // We sample z between 0.0m and 0.68m (vertical hemisphere relative to base)
    std::uniform_real_distribution<double> r_dist(0.12, 0.68); // stay clear of joint self-collision near origin
    std::uniform_real_distribution<double> phi_dist(-kinematics.PI, kinematics.PI);
    std::uniform_real_distribution<double> theta_dist(0.0, kinematics.PI / 2.0); // Hemisphere (z >= 0)
    
    // Noise distribution (1mm standard deviation Gaussian noise on target positions)
    std::normal_distribution<double> noise_dist(0.0, 0.001);

    int target_samples = 55000;
    int valid_samples = 0;
    int attempts = 0;

    std::cout << "Generating " << target_samples << " valid training examples...\n";

    // Reference angles for closest config fallback
    JointAngles reference_angles{0.0, 0.0, 0.0, true};

    while (valid_samples < target_samples) {
        attempts++;
        
        // Spherical sampling to get points in the workspace volume
        double r = r_dist(gen);
        double phi = phi_dist(gen);
        double theta = theta_dist(gen); // Elevation angle from Z axis

        double x = r * std::sin(theta) * std::cos(phi);
        double y = r * std::sin(theta) * std::sin(phi);
        double z = r * std::cos(theta) + kinematics.L1; // Offset by base height L1

        // Solve IK for this point
        std::vector<JointAngles> ik_sols = kinematics.inverseKinematics(x, y, z);
        if (ik_sols.empty()) {
            continue;
        }

        // To make the mapping (x,y,z) -> (theta1,theta2,theta3) a unique function,
        // we consistently choose the elbow-up configuration branch (theta3 >= 0.0)
        JointAngles selected_sol;
        bool found_consistent = false;
        for (const auto& sol : ik_sols) {
            if (sol.theta3 >= 0.0) {
                selected_sol = sol;
                found_consistent = true;
                break;
            }
        }

        // Fallback to standard selection if elbow-up is not in the set
        if (!found_consistent) {
            auto best = kinematics.selectBestSolution(ik_sols, reference_angles);
            if (best.has_value()) {
                selected_sol = best.value();
                found_consistent = true;
            }
        }

        if (found_consistent) {
            // Add Gaussian noise to position coordinates to simulate real-world conditions
            double noisy_x = x + noise_dist(gen);
            double noisy_y = y + noise_dist(gen);
            double noisy_z = z + noise_dist(gen);

            csv_file << noisy_x << "," << noisy_y << "," << noisy_z << ","
                     << selected_sol.theta1 << "," << selected_sol.theta2 << "," << selected_sol.theta3 << "\n";
            
            valid_samples++;
            
            if (valid_samples % 10000 == 0) {
                std::cout << "Generated " << valid_samples << " / " << target_samples << " samples...\n";
            }
        }
    }

    csv_file.close();

    std::cout << "\nDataset generation complete!\n";
    std::cout << "Total attempts   : " << attempts << "\n";
    std::cout << "Valid samples saved: " << valid_samples << "\n";
    std::cout << "Output path        : " << csv_path << "\n";

    return 0;
}
