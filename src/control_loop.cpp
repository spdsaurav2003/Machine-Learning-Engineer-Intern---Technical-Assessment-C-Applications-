#include "control_loop.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>

ControlLoop::ControlLoop(double loop_rate_hz) {
    loop_period_ms_ = 1000.0 / loop_rate_hz;
}

ControlLoop::~ControlLoop() {
    stop();
}

bool ControlLoop::start(const std::vector<Waypoint>& trajectory) {
    if (trajectory.empty()) {
        std::cerr << "[ControlLoop] Error: Cannot start with an empty trajectory.\n";
        return false;
    }

    stop(); // Ensure any existing thread is stopped

    trajectory_ = trajectory;
    current_step_ = 0;
    is_running_ = true;
    is_finished_ = false;
    execution_history_.clear();

    // Initialize robot joints to the start of the trajectory
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        current_angles_ = trajectory_.front().angles;
        target_angles_ = current_angles_;
    }

    worker_thread_ = std::thread(&ControlLoop::run, this);
    return true;
}

void ControlLoop::stop() {
    is_running_ = false;
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

bool ControlLoop::isFinished() const {
    return is_finished_;
}

JointAngles ControlLoop::getCurrentAngles() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return current_angles_;
}

JointAngles ControlLoop::getTargetAngles() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return target_angles_;
}

void ControlLoop::setStateCallback(StateCallback cb) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    state_cb_ = cb;
}

std::vector<Waypoint> ControlLoop::getExecutionHistory() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return execution_history_;
}

void ControlLoop::run() {
    double dt = loop_period_ms_ / 1000.0;
    auto next_cycle_time = std::chrono::steady_clock::now();

    while (is_running_) {
        next_cycle_time += std::chrono::milliseconds(static_cast<int>(loop_period_ms_));

        Waypoint target_wp;
        JointAngles local_current;
        StateCallback local_cb = nullptr;

        // 1. Check if trajectory is complete
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (current_step_ >= trajectory_.size()) {
                is_finished_ = true;
                break;
            }
            target_wp = trajectory_[current_step_];
            target_angles_ = target_wp.angles;
            local_current = current_angles_;
            local_cb = state_cb_;
        }

        // 2. Proportional Control with Velocity Limits for each joint
        auto step_joint = [&](double current, double target, double& vel_out) -> double {
            double error = target - current;
            double cmd_vel = Kp * error;
            // Clamp velocity
            cmd_vel = std::clamp(cmd_vel, -MAX_VELOCITY, MAX_VELOCITY);
            vel_out = cmd_vel;
            return current + cmd_vel * dt;
        };

        JointAngles next_angles;
        JointAngles current_vels;

        next_angles.theta1 = step_joint(local_current.theta1, target_wp.angles.theta1, current_vels.theta1);
        next_angles.theta2 = step_joint(local_current.theta2, target_wp.angles.theta2, current_vels.theta2);
        next_angles.theta3 = step_joint(local_current.theta3, target_wp.angles.theta3, current_vels.theta3);
        next_angles.is_valid = true;
        current_vels.is_valid = true;

        // 3. Update state and record history
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            current_angles_ = next_angles;

            Waypoint actual_wp;
            actual_wp.angles = next_angles;
            actual_wp.velocities = current_vels;
            actual_wp.time = current_step_ * dt;
            execution_history_.push_back(actual_wp);
        }

        // 4. Trigger callback for external logging
        if (local_cb) {
            local_cb(next_angles, target_wp.angles, current_step_ * dt);
        }

        // 5. Advance step
        current_step_++;

        // 6. Precise timing sleep to ensure <10ms loop rate is maintained
        std::this_thread::sleep_until(next_cycle_time);
    }

    is_finished_ = true;
}
