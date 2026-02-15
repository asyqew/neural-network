#pragma once

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Sample {
    std::vector<float> features;
    std::vector<float> labels;
};

class Dataset {
   public:
    std::vector<Sample> data;

    void load_mnist(const std::string& path, bool train = false);
    const Sample& next();
    bool empty() const;
    size_t size() const;

   private:
    size_t index_ = 0;
};