#include "ml_kinematics.hpp"
#include <iostream>
#include <algorithm>
#include <cmath>

MLKinematics::MLKinematics(const std::string& model_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "MLKinematics"),
      session_options_() {
    
    session_options_.SetIntraOpNumThreads(1);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
#ifdef _WIN32
        // Convert std::string to std::wstring for ONNX Runtime Windows API
        std::wstring model_path_w(model_path.begin(), model_path.end());
        session_ = std::make_unique<Ort::Session>(env_, model_path_w.c_str(), session_options_);
#else
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
#endif
        std::cout << "[MLKinematics] Successfully loaded ONNX model from: " << model_path << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[MLKinematics] Error loading ONNX model: " << e.what() << "\n";
    }

    input_node_names_ = {"input"};
    output_node_names_ = {"output"};
}

std::vector<JointAngles> MLKinematics::inverseKinematics(double x, double y, double z) const {
    if (!session_) {
        std::cerr << "[MLKinematics] Error: Session not initialized.\n";
        return {};
    }

    try {
        // 1. Prepare input tensor
        std::vector<float> input_tensor_values = {
            static_cast<float>(x),
            static_cast<float>(y),
            static_cast<float>(z)
        };
        
        std::vector<int64_t> input_shape = {1, 3}; // Batch size 1, 3 features (x, y, z)
        
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, 
            input_tensor_values.data(), 
            input_tensor_values.size(), 
            input_shape.data(), 
            input_shape.size()
        );

        // 2. Run session
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_node_names_.data(),
            &input_tensor,
            1,
            output_node_names_.data(),
            1
        );

        // 3. Extract output joint angles (theta1, theta2, theta3)
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        
        JointAngles predicted_angles;
        predicted_angles.theta1 = static_cast<double>(output_data[0]);
        predicted_angles.theta2 = static_cast<double>(output_data[1]);
        predicted_angles.theta3 = static_cast<double>(output_data[2]);
        predicted_angles.is_valid = true;

        // 4. Validate physical limits and tracking accuracy
        Kinematics kinematics;
        if (!kinematics.isWithinLimits(predicted_angles)) {
            // Apply soft clamping to minor floating point overflows
            predicted_angles.theta1 = std::clamp(predicted_angles.theta1, -kinematics.JOINT_LIMIT, kinematics.JOINT_LIMIT);
            predicted_angles.theta2 = std::clamp(predicted_angles.theta2, -kinematics.JOINT_LIMIT, kinematics.JOINT_LIMIT);
            predicted_angles.theta3 = std::clamp(predicted_angles.theta3, -kinematics.JOINT_LIMIT, kinematics.JOINT_LIMIT);
        }

        // Final accuracy check: if model output deviates too far, reject
        if (!isPredictionValid(x, y, z, predicted_angles, 0.030)) { // 30mm safety threshold
            predicted_angles.is_valid = false;
            return {}; // Model failed to find a valid coordinate match
        }

        return {predicted_angles};
        
    } catch (const std::exception& e) {
        std::cerr << "[MLKinematics] Inference error: " << e.what() << "\n";
        return {};
    }
}

bool MLKinematics::isPredictionValid(double target_x, double target_y, double target_z, 
                                     const JointAngles& predicted_angles, 
                                     double tolerance_meters) const {
    Kinematics kinematics;
    // Compute Forward Kinematics for the predicted angles
    Eigen::Vector3d pred_xyz = kinematics.forwardKinematics(
        predicted_angles.theta1, 
        predicted_angles.theta2, 
        predicted_angles.theta3
    );

    // Compute Cartesian position error
    double dx = target_x - pred_xyz.x();
    double dy = target_y - pred_xyz.y();
    double dz = target_z - pred_xyz.z();
    double pos_error = std::sqrt(dx*dx + dy*dy + dz*dz);

    return pos_error <= tolerance_meters;
}
