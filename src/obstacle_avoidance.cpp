#include "obstacle_avoidance.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <limits>

Obstacle Obstacle::createSphere(const Eigen::Vector3d& center, double radius) {
    Obstacle obs;
    obs.type = Type::Sphere;
    obs.center = center;
    obs.radius = radius;
    return obs;
}

Obstacle Obstacle::createBox(const Eigen::Vector3d& min_corner, const Eigen::Vector3d& max_corner) {
    Obstacle obs;
    obs.type = Type::Box;
    obs.min_corner = min_corner;
    obs.max_corner = max_corner;
    return obs;
}

ObstacleAvoidance::ObstacleAvoidance(const APFParams& params) : params_(params) {}

void ObstacleAvoidance::addObstacle(const Obstacle& obstacle) {
    obstacles_.push_back(obstacle);
}

void ObstacleAvoidance::clearObstacles() {
    obstacles_.clear();
}

bool ObstacleAvoidance::collidesWithObstacle(const Eigen::Vector3d& position, const Obstacle& obs) const {
    if (obs.type == Obstacle::Type::Sphere) {
        return (position - obs.center).norm() < obs.radius;
    } else { // Box
        return position.x() >= obs.min_corner.x() && position.x() <= obs.max_corner.x() &&
               position.y() >= obs.min_corner.y() && position.y() <= obs.max_corner.y() &&
               position.z() >= obs.min_corner.z() && position.z() <= obs.max_corner.z();
    }
}

bool ObstacleAvoidance::hasCollision(const Eigen::Vector3d& position) const {
    for (const auto& obs : obstacles_) {
        if (collidesWithObstacle(position, obs)) return true;
    }
    return false;
}

bool ObstacleAvoidance::hasTrajectoryCollision(const std::vector<Waypoint>& trajectory) const {
    Kinematics kinematics;
    for (const auto& wp : trajectory) {
        Eigen::Vector3d pos = kinematics.forwardKinematics(wp.angles.theta1, wp.angles.theta2, wp.angles.theta3);
        if (hasCollision(pos)) return true;
    }
    return false;
}

double ObstacleAvoidance::distanceToObstacles(const Eigen::Vector3d& position) const {
    double min_dist = std::numeric_limits<double>::infinity();
    for (const auto& obs : obstacles_) {
        double dist = 0.0;
        if (obs.type == Obstacle::Type::Sphere) {
            dist = (position - obs.center).norm() - obs.radius;
        } else {
            // Simple distance to box
            Eigen::Vector3d closest = position.cwiseMax(obs.min_corner).cwiseMin(obs.max_corner);
            dist = (position - closest).norm();
        }
        min_dist = std::min(min_dist, dist);
    }
    return min_dist > 0 ? min_dist : 0.0;
}

Eigen::Vector3d ObstacleAvoidance::computeRepulsiveForce(const Eigen::Vector3d& position) const {
    Eigen::Vector3d force = Eigen::Vector3d::Zero();
    double d = distanceToObstacles(position);

    if (d < params_.repulsive_threshold && d > 1e-6) {
        double repulsive = params_.repulsive_gain * (1.0 / d - 1.0 / params_.repulsive_threshold);
        repulsive = std::min(repulsive, params_.max_repulsive_force);

        // Approximate gradient direction (away from closest obstacle)
        // For simplicity, push upward in z when close
        force.z() += repulsive * 1.5;
        if (d < 0.05) force += Eigen::Vector3d::Random() * 0.1; // small random perturbation
    }
    return force;
}

Eigen::Vector3d ObstacleAvoidance::findSafeTarget(const Eigen::Vector3d& target, 
                                                  const Eigen::Vector3d& current_pos) const {
    Eigen::Vector3d safe_target = target;
    if (!hasCollision(target)) return safe_target;

    // Simple strategy: lift target upward
    safe_target.z() += 0.15;
    if (!hasCollision(safe_target)) return safe_target;

    // Try lateral shift
    safe_target = target + Eigen::Vector3d(0.1, 0.1, 0.1);
    return safe_target;
}

std::vector<Waypoint> ObstacleAvoidance::avoidObstacles(
    const std::vector<Waypoint>& original_trajectory,
    const JointAngles& current_angles) const 
{
    if (obstacles_.empty() || !hasTrajectoryCollision(original_trajectory)) {
        return original_trajectory;
    }

    std::cout << "[ObstacleAvoidance] Collision detected. Applying potential field adjustment.\n";

    // For now: simple lift strategy (can be extended with full APF gradient descent)
    auto last_wp = original_trajectory.back();
    Kinematics kinematics;
    Eigen::Vector3d current_pos = kinematics.forwardKinematics(
        current_angles.theta1, current_angles.theta2, current_angles.theta3);
    Eigen::Vector3d target_pos = kinematics.forwardKinematics(
        last_wp.angles.theta1, last_wp.angles.theta2, last_wp.angles.theta3);

    Eigen::Vector3d safe_target = findSafeTarget(target_pos, current_pos);

    // Re-plan trajectory to safe target
    TrajectoryPlanner planner;
    TrajectoryPlanner::Constraints constraints;
    
    auto ik_solutions = kinematics.inverseKinematics(safe_target.x(), safe_target.y(), safe_target.z());
    auto best_ik = kinematics.selectBestSolution(ik_solutions, current_angles);
    
    return planner.planJointTrajectory(
        current_angles, 
        best_ik.value_or(last_wp.angles),
        4.0, 
        constraints
    );
}
