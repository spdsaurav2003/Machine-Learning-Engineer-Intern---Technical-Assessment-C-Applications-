#pragma once
#include <Eigen/Dense>
#include <vector>
#include <memory>
#include "kinematics.hpp"
#include "trajectory_planner.hpp"

struct Obstacle {
    enum class Type { Sphere, Box };
    Type type;

    // Sphere
    Eigen::Vector3d center;
    double radius = 0.0;

    // Box (axis-aligned)
    Eigen::Vector3d min_corner;
    Eigen::Vector3d max_corner;

    static Obstacle createSphere(const Eigen::Vector3d& center, double radius);
    static Obstacle createBox(const Eigen::Vector3d& min_corner, const Eigen::Vector3d& max_corner);
};

class ObstacleAvoidance {
public:
    struct APFParams {
        double attractive_gain = 1.0;
        double repulsive_gain = 0.5;
        double repulsive_threshold = 0.15;  // distance at which repulsion starts
        double max_repulsive_force = 2.0;
    };

    ObstacleAvoidance(const APFParams& params = {});

    void addObstacle(const Obstacle& obstacle);
    void clearObstacles();

    // Check if a point or trajectory collides with any obstacle
    bool hasCollision(const Eigen::Vector3d& position) const;
    bool hasTrajectoryCollision(const std::vector<Waypoint>& trajectory) const;

    // Modify trajectory using potential fields (attractive + repulsive)
    std::vector<Waypoint> avoidObstacles(
        const std::vector<Waypoint>& original_trajectory,
        const JointAngles& current_angles
    ) const;

    // Simple re-planning: try to lift the trajectory or perturb target
    Eigen::Vector3d findSafeTarget(const Eigen::Vector3d& target, 
                                   const Eigen::Vector3d& current_pos) const;

private:
    std::vector<Obstacle> obstacles_;
    APFParams params_;

    // Compute repulsive force from all obstacles
    Eigen::Vector3d computeRepulsiveForce(const Eigen::Vector3d& position) const;

    // Distance to closest obstacle surface
    double distanceToObstacles(const Eigen::Vector3d& position) const;

    // Check collision with a single obstacle
    bool collidesWithObstacle(const Eigen::Vector3d& position, const Obstacle& obs) const;
};
