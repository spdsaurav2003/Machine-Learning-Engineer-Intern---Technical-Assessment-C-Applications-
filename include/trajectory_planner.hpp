#pragma once
#include <Eigen/Dense>
#include <vector>
#include "kinematics.hpp"

struct Waypoint {
    JointAngles angles;
    double time = 0.0;          // seconds from start
    JointAngles velocities;     // rad/s at this waypoint
    JointAngles accelerations;  // rad/s^2 at this waypoint
};

class TrajectoryPlanner {
public:
    struct Constraints {
        double max_velocity = 2.0;      // rad/s
        double max_acceleration = 5.0;  // rad/s²
    };

    // Generate smooth joint-space trajectory using quintic polynomials
    // If the requested duration is too short for the velocity/acceleration constraints,
    // the planner will automatically scale the duration up to the minimum safe duration.
    std::vector<Waypoint> planJointTrajectory(
        const JointAngles& start,
        const JointAngles& goal,
        double duration = 3.0,           // total time in seconds
        const Constraints& constraints = {},
        double dt = 0.01                 // time step in seconds
    ) const;

    // Simple linear interpolation (fallback)
    std::vector<Waypoint> planLinearTrajectory(
        const JointAngles& start,
        const JointAngles& goal,
        int num_steps = 100
    ) const;

private:
    // Quintic polynomial coefficients for one joint (6 coefficients)
    Eigen::VectorXd computeQuinticCoefficients(double q0, double qf, 
                                               double v0, double vf, 
                                               double a0, double af, 
                                               double T) const;
};
