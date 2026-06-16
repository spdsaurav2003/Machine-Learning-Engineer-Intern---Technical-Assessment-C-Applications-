#pragma once
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <functional>
#include "kinematics.hpp"
#include "trajectory_planner.hpp"

class ControlLoop {
public:
    // Callback definition for logging/monitoring: (current_angles, target_angles, time_s)
    using StateCallback = std::function<void(const JointAngles&, const JointAngles&, double)>;

    ControlLoop(double loop_rate_hz = 100.0); // Default 100 Hz = 10ms cycle time
    ~ControlLoop();

    // Start the real-time control loop thread with a target trajectory
    bool start(const std::vector<Waypoint>& trajectory);

    // Stop the control loop thread
    void stop();

    // Check if trajectory execution is completed
    bool isFinished() const;

    // Get current and target joint angles (thread-safe)
    JointAngles getCurrentAngles() const;
    JointAngles getTargetAngles() const;

    // Set callback for real-time monitoring
    void setStateCallback(StateCallback cb);

    // Get the execution history of the robot (actual joints tracked)
    std::vector<Waypoint> getExecutionHistory() const;

private:
    void run();

    double loop_period_ms_;
    std::atomic<bool> is_running_{false};
    std::atomic<bool> is_finished_{false};
    std::thread worker_thread_;

    std::vector<Waypoint> trajectory_;
    size_t current_step_ = 0;

    JointAngles current_angles_;
    JointAngles target_angles_;
    mutable std::mutex state_mutex_;

    StateCallback state_cb_ = nullptr;
    std::vector<Waypoint> execution_history_;

    // Controller parameters (Proportional gain and physical joint limits)
    static constexpr double Kp = 15.0; // Proportional controller gain
    static constexpr double MAX_VELOCITY = 2.0; // Max joint velocity in rad/s
};
