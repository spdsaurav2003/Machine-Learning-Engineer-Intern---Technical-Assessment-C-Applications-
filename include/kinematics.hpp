#pragma once
#include <Eigen/Dense>
#include <vector>
#include <array>
#include <optional>

struct JointAngles {
    double theta1 = 0.0; // in radians
    double theta2 = 0.0; // in radians
    double theta3 = 0.0; // in radians
    bool is_valid = true;
};

class Kinematics {
public:
    // Link lengths (in meters)
    static constexpr double L1 = 0.3;  // Base to shoulder (vertical offset / Link 1 height)
    static constexpr double L2 = 0.25; // Upper arm length (Link 2)
    static constexpr double L3 = 0.15; // Forearm length (Link 3)

    static constexpr double PI = 3.14159265358979323846;
    static constexpr double JOINT_LIMIT = PI;  // 180 degrees (Limits are [-180, 180])

    // Forward Kinematics: joint angles -> end effector position (x, y, z)
    Eigen::Vector3d forwardKinematics(double theta1, double theta2, double theta3) const;

    // Inverse Kinematics: position -> possible joint configurations
    std::vector<JointAngles> inverseKinematics(double x, double y, double z) const;

    // Check if joint angles are within limits
    bool isWithinLimits(const JointAngles& angles) const;

    // Select best configuration (e.g., closest to current)
    std::optional<JointAngles> selectBestSolution(const std::vector<JointAngles>& solutions, 
                                                 const JointAngles& current = {0.0, 0.0, 0.0}) const;

private:
    // Helper for analytical IK
    std::vector<JointAngles> solveGeometricIK(double x, double y, double z) const;
};
