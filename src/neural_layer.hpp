#pragma once

#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "functions.hpp"
#include "vector_operations.hpp"

class NeuralLayer {
   public:
    NeuralLayer(unsigned short inputs, unsigned short neurons, const std::string& activation = "sigmoid");
    ~NeuralLayer() = default;

    void forward(std::vector<float>& input);
    void backward(std::vector<float>& e, const float learn_rate);

    void initialize();

    void set_weights(const std::vector<std::vector<float>>& weights);
    void set_biases(const std::vector<float>& biases);
    void set_function(const std::string& function);

    std::vector<std::vector<float>> get_weights() const;
    std::vector<float> get_biases() const;
    std::string get_function() const;
    unsigned short get_neurons() const;

    std::string to_string() const;

    std::vector<float> last_input_;
    std::vector<float> last_z_;       // ДО активации
    std::vector<float> last_output_;  // ПОСЛЕ активации

   private:
    unsigned short neurons_;
    std::vector<std::vector<float>> weights_;
    std::vector<float> biases_;
    std::string function_;
};