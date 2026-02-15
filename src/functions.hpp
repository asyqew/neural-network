#pragma once

#include <cmath>
#include <vector>

class ActivationFunctions {
public:
    // Rivative functions
    static float linear (float x);
    static float sigmoid (float x);
    static float tanh (float x);
    static float relu (float x);
    static float soft_plus (float x);
    // Derivative functions
    static float linear_derivative (float x);
    static float sigmoid_derivative (float x);
    static float tanh_derivative (float x);
    static float relu_derivative (float x);
    static float soft_plus_derivative (float x);
    // Apply function to vector
    static std::vector<float> apply (std::vector<float> input, float (*function)(float));
};

class LossFunctions {
public:
    static float mse(std::vector<float> prediction, std::vector<float> target);
};