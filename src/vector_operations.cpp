#include "vector_operations.hpp"

// ---------- helpers ----------
static void check_same_size(size_t a, size_t b) {
    if (a != b)
        throw std::runtime_error("VectorOperations: size mismatch");
}

// ---------- vector ops ----------
std::vector<float> VectorOperations::add(const std::vector<float>& a, const std::vector<float>& b) {
    check_same_size(a.size(), b.size());
    std::vector<float> r(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        r[i] = a[i] + b[i];
    return r;
}

std::vector<float> VectorOperations::sub(const std::vector<float>& a, const std::vector<float>& b) {
    check_same_size(a.size(), b.size());
    std::vector<float> r(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        r[i] = a[i] - b[i];
    return r;
}

std::vector<float> VectorOperations::hadamard(const std::vector<float>& a, const std::vector<float>& b) {
    check_same_size(a.size(), b.size());
    std::vector<float> r(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        r[i] = a[i] * b[i];
    return r;
}

std::vector<float> VectorOperations::scalar_mul(const std::vector<float>& v, float s) {
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = v[i] * s;
    return r;
}

float VectorOperations::dot(const std::vector<float>& a, const std::vector<float>& b) {
    check_same_size(a.size(), b.size());
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        sum += a[i] * b[i];
    return sum;
}

// ---------- matrix ops ----------
std::vector<std::vector<float>> VectorOperations::sub(const std::vector<std::vector<float>>& a,
                                                      const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("Matrix size mismatch");

    std::vector<std::vector<float>> r(a.size());

    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size())
            throw std::runtime_error("Matrix row size mismatch");

        r[i].resize(a[i].size());
        for (size_t j = 0; j < a[i].size(); ++j)
            r[i][j] = a[i][j] - b[i][j];
    }
    return r;
}

std::vector<float> VectorOperations::matvec(const std::vector<std::vector<float>>& m, const std::vector<float>& v) {
    if (m.empty())
        return {};

    size_t cols = m[0].size();
    check_same_size(cols, v.size());

    std::vector<float> r(m.size());
    for (size_t i = 0; i < m.size(); ++i) {
        check_same_size(m[i].size(), cols);
        r[i] = dot(m[i], v);
    }
    return r;
}

std::vector<std::vector<float>> VectorOperations::outer(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<std::vector<float>> r(a.size(), std::vector<float>(b.size()));

    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j)
            r[i][j] = a[i] * b[j];

    return r;
}

std::vector<std::vector<float>> VectorOperations::scalar_mul(const std::vector<std::vector<float>>& m, float s) {
    std::vector<std::vector<float>> r(m.size());

    for (size_t i = 0; i < m.size(); ++i) {
        r[i].resize(m[i].size());
        for (size_t j = 0; j < m[i].size(); ++j) {
            r[i][j] = m[i][j] * s;
        }
    }
    return r;
}

std::vector<std::vector<float>> VectorOperations::transpose(const std::vector<std::vector<float>>& m) {
    if (m.empty())
        return {};

    size_t rows = m.size();
    size_t cols = m[0].size();

    for (const auto& row : m)
        check_same_size(row.size(), cols);

    std::vector<std::vector<float>> t(cols, std::vector<float>(rows));

    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            t[j][i] = m[i][j];

    return t;
}

// ---------- utils ----------
std::string VectorOperations::to_string(const std::vector<float>& v, int precision) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        oss << v[i];
        if (i + 1 < v.size())
            oss << ", ";
    }
    oss << "]";
    return oss.str();
}

std::string VectorOperations::to_string(const std::vector<std::vector<float>>& m, int precision) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < m.size(); ++i) {
        oss << to_string(m[i], precision);
        if (i + 1 < m.size())
            oss << ", ";
    }
    oss << "]";
    return oss.str();
}

std::string VectorOperations::to_img(const std::vector<float>& vector, bool isSoft) {
    // Набор символов для 8 градаций яркости (от тёмного к светлому)
    const char* shadesHard[] = {" .", " .", " .", " .", " .", "..", ".:", "::"};
    const char* shadesSoft[] = {" .", " .", "..", "..", ".:", ".:", "::", "::"};

    std::ostringstream oss;
    oss << "|";
    for (size_t i = 0; i < vector.size(); ++i) {
        // Нормализуем значение в диапазон [0, 7]
        int shade_index = static_cast<int>(vector[i] * 8.0f);
        shade_index = std::min(shade_index, 7);  // Ограничиваем максимум
        shade_index = std::max(shade_index, 0);  // Ограничиваем минимум

        if (isSoft)
            oss << shadesSoft[shade_index];
        else
            oss << shadesHard[shade_index];

        // Перенос строки каждые 28 элементов (предполагаем, что это изображение 28x28)
        if (i % 28 == 27 && i + 1 != vector.size()) {
            oss << "|\n|";
        }
    }
    oss << "|";
    return oss.str();
}
