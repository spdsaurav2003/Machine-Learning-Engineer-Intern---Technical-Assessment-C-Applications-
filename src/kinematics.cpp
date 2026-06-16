#include "kinematics.hpp"
#include <cmath>
#include <algorithm>
#include <limits>

// Forward Kinematics: joint angles (radians) -> end effector position (x, y, z)
Eigen::Vector3d Kinematics::forwardKinematics(double theta1, double theta2, double theta3) const {
    double r = L2 * std::cos(theta2) + L3 * std::cos(theta2 + theta3);
    double x = r * std::cos(theta1);
    double y = r * std::sin(theta1);
    double z = L1 + L2 * std::sin(theta2) + L3 * std::sin(theta2 + theta3);
    return Eigen::Vector3d(x, y, z);
}

// Check if joint angles are within limits (allowing small numerical tolerance)
bool Kinematics::isWithinLimits(const JointAngles& angles) const {
    constexpr double TOLERANCE = 1e-6;
    return std::abs(angles.theta1) <= (JOINT_LIMIT + TOLERANCE) &&
           std::abs(angles.theta2) <= (JOINT_LIMIT + TOLERANCE) &&
           std::abs(angles.theta3) <= (JOINT_LIMIT + TOLERANCE);
}

// Solve Geometric Inverse Kinematics
std::vector<JointAngles> Kinematics::solveGeometricIK(double x, double y, double z) const {
    std::vector<JointAngles> solutions;
    
    // 1. Calculate possible base angles (theta1)
    double theta1_sol1 = 0.0;
    double theta1_sol2 = 0.0;
    
    // Handle singularity when end effector is directly on the Z-axis
    if (std::abs(x) < 1e-9 && std::abs(y) < 1e-9) {
        theta1_sol1 = 0.0;
        theta1_sol2 = PI; // Alternative direction
    } else {
        theta1_sol1 = std::atan2(y, x);
        theta1_sol2 = std::atan2(-y, -x);
    }
    
    std::array<double, 2> theta1_candidates = {theta1_sol1, theta1_sol2};
    double z_prime = z - L1;
    
    for (double theta1 : theta1_candidates) {
        // Calculate the radial distance in the plane of the arm
        double r = x * std::cos(theta1) + y * std::sin(theta1);
        
        // Target distance squared in the vertical plane
        double d_sq = r * r + z_prime * z_prime;
        
        // Cosine law for the elbow angle (theta3)
        // r^2 + z'^2 = L2^2 + L3^2 + 2*L2*L3*cos(theta3)
        double cos_theta3 = (d_sq - L2 * L2 - L3 * L3) / (2.0 * L2 * L3);
        
        // If target is out of reach (too far or too close), skip this candidate
        if (cos_theta3 < -1.0 - 1e-6 || cos_theta3 > 1.0 + 1e-6) {
            continue;
        }
        
        // Clamp to avoid NaN from sqrt due to floating point precision
        cos_theta3 = std::clamp(cos_theta3, -1.0, 1.0);
        
        // Two possible elbow configurations: elbow-up and elbow-down
        double sin_theta3_up = std::sqrt(1.0 - cos_theta3 * cos_theta3);
        double sin_theta3_down = -sin_theta3_up;
        
        std::array<double, 2> theta3_candidates = {
            std::atan2(sin_theta3_up, cos_theta3),
            std::atan2(sin_theta3_down, cos_theta3)
        };
        
        for (double theta3 : theta3_candidates) {
            // Solve for shoulder angle (theta2) using form:
            // r = A * cos(theta2) - B * sin(theta2)
            // z_prime = A * sin(theta2) + B * cos(theta2)
            // where A = L2 + L3*cos(theta3), B = L3*sin(theta3)
            double A = L2 + L3 * cos_theta3;
            double B = L3 * std::sin(theta3);
            
            // Using scale-invariant atan2:
            // theta2 = atan2(A * z_prime - B * r, A * r + B * z_prime)
            double theta2 = std::atan2(A * z_prime - B * r, A * r + B * z_prime);
            
            JointAngles solution{theta1, theta2, theta3, true};
            if (isWithinLimits(solution)) {
                solutions.push_back(solution);
            }
        }
    }
    
    return solutions;
}

// Inverse Kinematics wrapper
std::vector<JointAngles> Kinematics::inverseKinematics(double x, double y, double z) const {
    return solveGeometricIK(x, y, z);
}

// Select the best configuration (closest to current joint angles in joint space)
std::optional<JointAngles> Kinematics::selectBestSolution(const std::vector<JointAngles>& solutions, 
                                                         const JointAngles& current) const {
    if (solutions.empty()) {
        return std::nullopt;
    }
    
    std::optional<JointAngles> best_sol = std::nullopt;
    double min_dist = std::numeric_limits<double>::max();
    
    for (const auto& sol : solutions) {
        if (!sol.is_valid) continue;
        
        // L2 distance in joint space (no wrap-around since joints have hard limits at [-PI, PI])
        double d1 = sol.theta1 - current.theta1;
        double d2 = sol.theta2 - current.theta2;
        double d3 = sol.theta3 - current.theta3;
        
        double dist = d1 * d1 + d2 * d2 + d3 * d3;
        if (dist < min_dist) {
            min_dist = dist;
            best_sol = sol;
        }
    }
    
    return best_sol;
}
