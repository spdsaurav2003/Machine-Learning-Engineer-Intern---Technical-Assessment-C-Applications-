#pragma once
#include <vector>
#include <string>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include "kinematics.hpp"

class MLKinematics {
public:
    // Constructor initializes the ONNX Runtime environment and session
    MLKinematics(const std::string& model_path = "ml/ik_model.onnx");
    ~MLKinematics() = default;

    // ML-based Inverse Kinematics solving
    std::vector<JointAngles> inverseKinematics(double x, double y, double z) const;

    // Validates ML predictions using Forward Kinematics mapping back to Cartesian space
    bool isPredictionValid(double target_x, double target_y, double target_z, 
                           const JointAngles& predicted_angles, 
                           double tolerance_meters = 0.02) const;

private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;

    // Session input and output node names
    std::vector<const char*> input_node_names_;
    std::vector<const char*> output_node_names_;
};
