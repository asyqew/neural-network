#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "mnist_dataset.hpp"
#include "neural_layer.hpp"

class NeuralNetwork {
   public:
    NeuralNetwork();
    ~NeuralNetwork() = default;

    NeuralNetwork& add_layer(NeuralLayer& layer);
    std::vector<float> predict(const std::vector<float>& input) const;
    void back_propagation(const std::vector<float>& predict, const std::vector<float>& target, const float learn_rate);
    float train(const std::vector<Sample>& samples, float lr, int epochs);
    void save_model(const std::string& filename);
    void load_model(const std::string& filename);

    std::string to_string() const;

   private:
    std::vector<NeuralLayer*> layers_;
};