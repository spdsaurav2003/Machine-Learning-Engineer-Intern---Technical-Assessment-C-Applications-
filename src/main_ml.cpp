#include <iostream>
#include <iomanip>
#include "kinematics.hpp"
#include "ml_kinematics.hpp"
#include "trajectory_planner.hpp"
#include "obstacle_avoidance.hpp"
#include "control_loop.hpp"

int main() {
    std::cout << "==================================================\n";
    std::cout << "  3-DOF Robotic Arm: Machine Learning Solution Demo\n";
    std::cout << "==================================================\n\n";

    Kinematics kinematics;
    MLKinematics ml_kinematics("ml/ik_model.onnx");
    TrajectoryPlanner planner;
    
    // 1. Define start and target configurations
    JointAngles start_angles{0.0, 0.0, 0.0, true};
    Eigen::Vector3d start_pos = kinematics.forwardKinematics(start_angles.theta1, start_angles.theta2, start_angles.theta3);
    std::cout << "Start Position: " << std::fixed << std::setprecision(3)
              << "(" << start_pos.x() << ", " << start_pos.y() << ", " << start_pos.z() << ") meters\n";

    // Target position in Cartesian workspace (identical to Phase 1)
    Eigen::Vector3d target_pos(0.15, 0.25, 0.30);
    std::cout << "Target Position: (" << target_pos.x() << ", " << target_pos.y() << ", " << target_pos.z() << ") meters\n";

    // 2. Solve Inverse Kinematics using Neural Network (ONNX Runtime)
    std::vector<JointAngles> ik_solutions = ml_kinematics.inverseKinematics(target_pos.x(), target_pos.y(), target_pos.z());
    
    if (ik_solutions.empty()) {
        std::cerr << "[Warning] ML solver failed or prediction was out of accuracy limits.\n";
        std::cerr << "Falling back to analytical IK for safety...\n";
        ik_solutions = kinematics.inverseKinematics(target_pos.x(), target_pos.y(), target_pos.z());
    } else {
        std::cout << "ML solver successfully found a valid joint configuration.\n";
    }

    if (ik_solutions.empty()) {
        std::cerr << "Error: No valid joint angles could be resolved.\n";
        return -1;
    }

    // Since ML returns a single consistent solution branch, we take the first element
    JointAngles goal_angles = ik_solutions.front();
    
    // Compute actual Cartesian coordinate of the predicted angles
    Eigen::Vector3d predicted_pos = kinematics.forwardKinematics(goal_angles.theta1, goal_angles.theta2, goal_angles.theta3);
    double initial_err = (target_pos - predicted_pos).norm();

    std::cout << "Predicted Joint Angles: ("
              << goal_angles.theta1 * 180.0 / kinematics.PI << "°, "
              << goal_angles.theta2 * 180.0 / kinematics.PI << "°, "
              << goal_angles.theta3 * 180.0 / kinematics.PI << "°)\n";
    std::cout << "Predicted Position: (" 
              << predicted_pos.x() << ", " << predicted_pos.y() << ", " << predicted_pos.z() << ") meters\n";
    std::cout << "Initial Position Error from ML Prediction: " << initial_err * 1000.0 << " mm\n\n";

    // 3. Plan Initial Smooth Quintic Trajectory
    TrajectoryPlanner::Constraints constraints;
    constraints.max_velocity = 2.0;
    constraints.max_acceleration = 5.0;

    double nominal_duration = 2.0;
    std::vector<Waypoint> original_trajectory = planner.planJointTrajectory(
        start_angles, goal_angles, nominal_duration, constraints
    );

    // 4. Setup Obstacle and Obstacle Avoidance
    ObstacleAvoidance obstacle_avoidance;
    Eigen::Vector3d obs_center(0.27, 0.125, 0.30);
    double obs_radius = 0.08;
    obstacle_avoidance.addObstacle(Obstacle::createSphere(obs_center, obs_radius));
    std::cout << "Added spherical obstacle at center (" << obs_center.x() << ", " 
              << obs_center.y() << ", " << obs_center.z() << ") with radius " << obs_radius << "m.\n";

    bool collision = obstacle_avoidance.hasTrajectoryCollision(original_trajectory);
    std::cout << "Collision check along original trajectory: " << (collision ? "COLLISION DETECTED ❌" : "SAFE ✅") << "\n\n";

    // Apply Potential Field Path Adaptation
    std::vector<Waypoint> final_trajectory = obstacle_avoidance.avoidObstacles(original_trajectory, start_angles);
    std::cout << "Final trajectory has " << final_trajectory.size() << " waypoints.\n\n";

    // 5. Execute Trajectory in Real-time Control Loop (100 Hz / 10ms cycle)
    ControlLoop control_loop;
    
    int log_divider = 0;
    control_loop.setStateCallback([&](const JointAngles& current, const JointAngles& target, double time_s) {
        log_divider++;
        if (log_divider % 10 == 0) {
            Eigen::Vector3d current_xyz = kinematics.forwardKinematics(current.theta1, current.theta2, current.theta3);
            Eigen::Vector3d target_xyz = kinematics.forwardKinematics(target.theta1, target.theta2, target.theta3);
            bool collides = obstacle_avoidance.hasCollision(current_xyz);

            std::cout << "t = " << std::setw(4) << time_s << "s | "
                      << "Pos: (" << current_xyz.x() << ", " << current_xyz.y() << ", " << current_xyz.z() << ") | "
                      << "Err: " << (target_xyz - current_xyz).norm() * 1000.0 << " mm | "
                      << "Status: " << (collides ? "COLLISION! ❌" : "OK" ) << "\n";
        }
    });

    std::cout << "Starting execution in 100Hz Control Loop thread...\n";
    if (!control_loop.start(final_trajectory)) {
        std::cerr << "Failed to start control loop.\n";
        return -1;
    }

    while (!control_loop.isFinished()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    control_loop.stop();

    std::cout << "\nExecution finished successfully!\n";
    
    // Evaluate tracking performance
    auto history = control_loop.getExecutionHistory();
    double max_tracking_error = 0.0;
    double avg_tracking_error = 0.0;
    int collision_ticks = 0;

    for (size_t i = 0; i < history.size() && i < final_trajectory.size(); ++i) {
        Eigen::Vector3d actual_xyz = kinematics.forwardKinematics(history[i].angles.theta1, history[i].angles.theta2, history[i].angles.theta3);
        Eigen::Vector3d target_xyz = kinematics.forwardKinematics(final_trajectory[i].angles.theta1, final_trajectory[i].angles.theta2, final_trajectory[i].angles.theta3);
        double err = (target_xyz - actual_xyz).norm();
        max_tracking_error = std::max(max_tracking_error, err);
        avg_tracking_error += err;

        if (obstacle_avoidance.hasCollision(actual_xyz)) {
            collision_ticks++;
        }
    }
    avg_tracking_error /= history.size();

    std::cout << "--------------------------------------------------\n";
    std::cout << "Tracking Summary (ML-based Controller):\n";
    std::cout << "  Total Execution Time : " << history.size() * 0.01 << " seconds\n";
    std::cout << "  Average Position Error: " << avg_tracking_error * 1000.0 << " mm\n";
    std::cout << "  Maximum Position Error: " << max_tracking_error * 1000.0 << " mm\n";
    std::cout << "  Collision occurrences : " << collision_ticks << " control cycles\n";
    std::cout << "--------------------------------------------------\n";

    return 0;
}
