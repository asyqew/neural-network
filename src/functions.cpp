#include "functions.hpp"

// Rivative functions
float ActivationFunctions::linear (float x) { 
    return x; 
}
float ActivationFunctions::sigmoid (float x) { 
    return 1.0f / (1.0f + std::exp(-x)); 
}
float ActivationFunctions::tanh (float x) { 
    return std::tanh(x); 
}
float ActivationFunctions::relu (float x) { 
    return x > 0.0f ? x : 0.0f; 
}
float ActivationFunctions::soft_plus (float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log(1.0f + std::exp(x));
}
// Derivative functions
float ActivationFunctions::linear_derivative (float x) { 
    return 1.0f; 
}
float ActivationFunctions::sigmoid_derivative (float x) { 
    float s = sigmoid(x);
    return s * (1.0f - s); 
}
float ActivationFunctions::tanh_derivative (float x) { 
    float t = std::tanh(x);
    return 1.0f - t * t; 
}
float ActivationFunctions::relu_derivative (float x) { 
    return x > 0.0f ? 1.0f : 0.0f; 
}
float ActivationFunctions::soft_plus_derivative (float x) {
    return sigmoid(x);
}
// Apply function to vector
std::vector<float> ActivationFunctions::apply(std::vector<float> input, float (*function)(float)) {
    std::vector<float> result(input.size());
    for(size_t i = 0; i < input.size(); ++i) {
        result[i] = function(input[i]);
    }
    return result;
}
// Loss functions
float LossFunctions::mse(std::vector<float> prediction, std::vector<float> target) {
    float loss = 0.0f;
    for (int i = 0; i < target.size(); ++i) {
        float error = prediction[i] - target[i];
        loss += error * error;
    }
    loss *= 0.5f;
    return loss;
}
