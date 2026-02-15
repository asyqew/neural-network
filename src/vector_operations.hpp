#pragma once

#include <iomanip>
#include <stdexcept>
#include <vector>

class VectorOperations {
   public:
    // vector ops
    static std::vector<float> add(const std::vector<float>& a, const std::vector<float>& b);

    static std::vector<float> sub(const std::vector<float>& a, const std::vector<float>& b);

    static std::vector<float> hadamard(const std::vector<float>& a, const std::vector<float>& b);

    static std::vector<float> scalar_mul(const std::vector<float>& v, float s);

    static float dot(const std::vector<float>& a, const std::vector<float>& b);

    // matrix ops
    static std::vector<std::vector<float>> sub(const std::vector<std::vector<float>>& a,
                                               const std::vector<std::vector<float>>& b);

    static std::vector<float> matvec(const std::vector<std::vector<float>>& m, const std::vector<float>& v);

    static std::vector<std::vector<float>> outer(const std::vector<float>& a, const std::vector<float>& b);

    static std::vector<std::vector<float>> scalar_mul(const std::vector<std::vector<float>>& m, float s);

    static std::vector<std::vector<float>> transpose(const std::vector<std::vector<float>>& m);

    // utils
    static std::string to_string(const std::vector<float>& v, int precision = 3);
    static std::string to_string(const std::vector<std::vector<float>>& m, int precision = 3);
    static std::string to_img(const std::vector<float>& vector, bool isSoft = false);
};