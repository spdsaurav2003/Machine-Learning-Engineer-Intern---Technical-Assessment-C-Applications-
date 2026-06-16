#include "trajectory_planner.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>

// Helper to solve the linear system for the quintic polynomial coefficients
Eigen::VectorXd TrajectoryPlanner::computeQuinticCoefficients(
    double q0, double qf, 
    double v0, double vf, 
    double a0, double af, 
    double T
) const {
    Eigen::VectorXd coeffs(6);
    coeffs[0] = q0;
    coeffs[1] = v0;
    coeffs[2] = 0.5 * a0;

    if (T <= 0.0) {
        coeffs[3] = 0.0;
        coeffs[4] = 0.0;
        coeffs[5] = 0.0;
        return coeffs;
    }

    double T2 = T * T;
    double T3 = T2 * T;
    double T4 = T3 * T;
    double T5 = T4 * T;

    // Set up linear system: M * a = B
    // [ T^3   T^4   T^5  ] [ a3 ]   [ qf - q0 - v0*T - 0.5*a0*T^2 ]
    // [ 3T^2  4T^3  5T^4 ] [ a4 ] = [ vf - v0 - a0*T               ]
    // [ 6T    12T^2 20T^3] [ a5 ]   [ af - a0                      ]
    Eigen::Matrix3d M;
    M << T3, T4, T5,
         3.0 * T2, 4.0 * T3, 5.0 * T4,
         6.0 * T, 12.0 * T2, 20.0 * T3;

    Eigen::Vector3d B;
    B << qf - q0 - v0 * T - 0.5 * a0 * T2,
         vf - v0 - a0 * T,
         af - a0;

    Eigen::Vector3d a = M.colPivHouseholderQr().solve(B);
    coeffs[3] = a[0];
    coeffs[4] = a[1];
    coeffs[5] = a[2];

    return coeffs;
}

// Generate smooth joint-space trajectory using quintic polynomials
std::vector<Waypoint> TrajectoryPlanner::planJointTrajectory(
    const JointAngles& start,
    const JointAngles& goal,
    double duration,
    const Constraints& constraints,
    double dt
) const {
    std::vector<Waypoint> trajectory;

    // 1. Calculate minimum time required to satisfy velocity & acceleration constraints
    double max_t_v = 0.0;
    double max_t_a = 0.0;

    auto compute_min_time = [&](double q0, double qf) {
        double diff = std::abs(qf - q0);
        // For a quintic polynomial starting and ending at rest, maximum velocity is:
        // v_max = 1.875 * |qf - q0| / T => T_min_v = 1.875 * |qf - q0| / v_max_limit
        double t_v = 1.875 * diff / constraints.max_velocity;
        
        // Maximum acceleration is:
        // a_max = 5.7735 * |qf - q0| / T^2 => T_min_a = sqrt(5.7735 * |qf - q0| / a_max_limit)
        double t_a = std::sqrt(5.7735 * diff / constraints.max_acceleration);
        
        max_t_v = std::max(max_t_v, t_v);
        max_t_a = std::max(max_t_a, t_a);
    };

    compute_min_time(start.theta1, goal.theta1);
    compute_min_time(start.theta2, goal.theta2);
    compute_min_time(start.theta3, goal.theta3);

    double min_duration = std::max(max_t_v, max_t_a);
    double actual_duration = duration;

    if (min_duration > duration) {
        std::cout << "[TrajectoryPlanner] Warning: Requested duration (" << duration 
                  << "s) violates constraints. Scaling duration to " << min_duration << "s.\n";
        actual_duration = min_duration;
    }

    if (actual_duration <= 0.0) {
        actual_duration = 0.1; // Ensure a positive non-zero duration
    }

    // 2. Compute quintic polynomial coefficients for each joint (assuming rest-to-rest)
    Eigen::VectorXd c1 = computeQuinticCoefficients(start.theta1, goal.theta1, 0.0, 0.0, 0.0, 0.0, actual_duration);
    Eigen::VectorXd c2 = computeQuinticCoefficients(start.theta2, goal.theta2, 0.0, 0.0, 0.0, 0.0, actual_duration);
    Eigen::VectorXd c3 = computeQuinticCoefficients(start.theta3, goal.theta3, 0.0, 0.0, 0.0, 0.0, actual_duration);

    // 3. Interpolate points along the trajectory
    int steps = static_cast<int>(std::ceil(actual_duration / dt)) + 1;
    for (int i = 0; i < steps; ++i) {
        double t = i * dt;
        if (t > actual_duration) t = actual_duration; // Clamp end point

        double t2 = t * t;
        double t3 = t2 * t;
        double t4 = t3 * t;
        double t5 = t4 * t;

        Waypoint wp;
        wp.time = t;

        // Position evaluation
        wp.angles.theta1 = c1[0] + c1[1]*t + c1[2]*t2 + c1[3]*t3 + c1[4]*t4 + c1[5]*t5;
        wp.angles.theta2 = c2[0] + c2[1]*t + c2[2]*t2 + c2[3]*t3 + c2[4]*t4 + c2[5]*t5;
        wp.angles.theta3 = c3[0] + c3[1]*t + c3[2]*t2 + c3[3]*t3 + c3[4]*t4 + c3[5]*t5;
        wp.angles.is_valid = true;

        // Velocity evaluation
        wp.velocities.theta1 = c1[1] + 2.0*c1[2]*t + 3.0*c1[3]*t2 + 4.0*c1[4]*t3 + 5.0*c1[5]*t4;
        wp.velocities.theta2 = c2[1] + 2.0*c2[2]*t + 3.0*c2[3]*t2 + 4.0*c2[4]*t3 + 5.0*c2[5]*t4;
        wp.velocities.theta3 = c3[1] + 2.0*c3[2]*t + 3.0*c3[3]*t2 + 4.0*c3[4]*t3 + 5.0*c3[5]*t4;
        wp.velocities.is_valid = true;

        // Acceleration evaluation
        wp.accelerations.theta1 = 2.0*c1[2] + 6.0*c1[3]*t + 12.0*c1[4]*t2 + 20.0*c1[5]*t3;
        wp.accelerations.theta2 = 2.0*c2[2] + 6.0*c2[3]*t + 12.0*c2[4]*t2 + 20.0*c2[5]*t3;
        wp.accelerations.theta3 = 2.0*c3[2] + 6.0*c3[3]*t + 12.0*c3[4]*t2 + 20.0*c3[5]*t3;
        wp.accelerations.is_valid = true;

        trajectory.push_back(wp);
    }

    return trajectory;
}

// Generate simple linear trajectory (constant speed, ignoring dynamics)
std::vector<Waypoint> TrajectoryPlanner::planLinearTrajectory(
    const JointAngles& start,
    const JointAngles& goal,
    int num_steps
) const {
    std::vector<Waypoint> trajectory;
    if (num_steps <= 1) return trajectory;

    for (int i = 0; i < num_steps; ++i) {
        double s = static_cast<double>(i) / (num_steps - 1);
        
        Waypoint wp;
        wp.time = s; // Normalized time

        wp.angles.theta1 = start.theta1 + s * (goal.theta1 - start.theta1);
        wp.angles.theta2 = start.theta2 + s * (goal.theta2 - start.theta2);
        wp.angles.theta3 = start.theta3 + s * (goal.theta3 - start.theta3);
        wp.angles.is_valid = true;

        wp.velocities = {0.0, 0.0, 0.0, true};
        wp.accelerations = {0.0, 0.0, 0.0, true};

        trajectory.push_back(wp);
    }

    return trajectory;
}
