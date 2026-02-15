#include "neural_layer.hpp"

NeuralLayer::NeuralLayer(unsigned short inputs, unsigned short neurons, const std::string& activation)
    : neurons_(neurons),
      weights_(neurons, std::vector<float>(inputs, 0.0f)),
      biases_(neurons, 0.0f),
      last_output_(neurons, 0.0f),
      last_input_(inputs, 0.0f),
      function_(activation) {}

void NeuralLayer::forward(std::vector<float>& x) {
    last_input_ = x;

    // z = W·x + b
    last_z_ = VectorOperations::matvec(weights_, x);
    last_z_ = VectorOperations::add(last_z_, biases_);

    // a = f(z)
    if (function_ == "relu") {
        last_output_ = ActivationFunctions::apply(last_z_, ActivationFunctions::relu);
    } else if (function_ == "sigmoid") {
        last_output_ = ActivationFunctions::apply(last_z_, ActivationFunctions::sigmoid);
    } else if (function_ == "tanh") {
        last_output_ = ActivationFunctions::apply(last_z_, ActivationFunctions::tanh);
    } else if (function_ == "soft_plus") {
        last_output_ = ActivationFunctions::apply(last_z_, ActivationFunctions::soft_plus);
    } else {
        last_output_ = last_z_;  // linear
    }

    x = last_output_;
}

void NeuralLayer::backward(std::vector<float>& delta, float lr) {
    // δ = δ ⊙ f'(z)
    std::vector<float> act_deriv;

    if (function_ == "relu") {
        act_deriv = ActivationFunctions::apply(last_z_, ActivationFunctions::relu_derivative);
    } else if (function_ == "sigmoid") {
        act_deriv = ActivationFunctions::apply(last_z_, ActivationFunctions::sigmoid_derivative);
    } else if (function_ == "tanh") {
        act_deriv = ActivationFunctions::apply(last_z_, ActivationFunctions::tanh_derivative);
    } else if (function_ == "tanh") {
        act_deriv = ActivationFunctions::apply(last_z_, ActivationFunctions::soft_plus_derivative);
    } else {
        act_deriv = std::vector<float>(delta.size(), 1.0f);  // linear
    }

    std::vector<float> d = VectorOperations::hadamard(delta, act_deriv);

    // сохраняем старые веса!
    auto w_old = weights_;

    // ∂L/∂W = d ⊗ input
    auto grad_w = VectorOperations::outer(d, last_input_);
    auto grad_b = d;

    weights_ = VectorOperations::sub(weights_, VectorOperations::scalar_mul(grad_w, lr));

    biases_ = VectorOperations::sub(biases_, VectorOperations::scalar_mul(grad_b, lr));

    // δ_prev = Wᵀ · d
    delta = VectorOperations::matvec(VectorOperations::transpose(w_old), d);
}

void NeuralLayer::initialize() {
    if (weights_.empty() || biases_.empty()) {
        throw std::runtime_error("Weights or biases not sized correctly");
    }
    const size_t inputs = weights_[0].size();
    const size_t neurons = weights_.size();

    // Инициализация генератора случайных чисел
    static std::random_device rd;
    static std::mt19937 gen(rd());

    // Выбираем диапазон в зависимости от функции активации
    float a = 0.0f;

    if (function_ == "sigmoid" || function_ == "tanh") {
        // Xavier/Glorot: a = sqrt(6 / (in + out))
        a = std::sqrt(6.0f / (inputs + neurons));
        std::uniform_real_distribution<float> dist(-a, a);
        for (auto& row : weights_) {
            for (auto& w : row) {
                w = dist(gen);
            }
        }
    } else if (function_ == "relu") {
        // He initialization: a = sqrt(2 / in)
        a = std::sqrt(2.0f / inputs);
        std::uniform_real_distribution<float> dist(-a, a);
        for (auto& row : weights_) {
            for (auto& w : row) {
                w = dist(gen);
            }
        }
    } else if (function_ == "linear" || function_ == "identity") {
        // Малые случайные значения около нуля
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (auto& row : weights_) {
            for (auto& w : row) {
                w = dist(gen);
            }
        }
    } else {
        // По умолчанию — Xavier
        a = std::sqrt(6.0f / (inputs + neurons));
        std::uniform_real_distribution<float> dist(-a, a);
        for (auto& row : weights_) {
            for (auto& w : row) {
                w = dist(gen);
            }
        }
    }

    // Инициализация смещений — небольшие случайные значения
    std::uniform_real_distribution<float> bias_dist(-0.1f, 0.1f);
    for (auto& b : biases_) {
        b = bias_dist(gen);
    }
}

void NeuralLayer::set_weights(const std::vector<std::vector<float>>& weights) { weights_ = weights; }

void NeuralLayer::set_biases(const std::vector<float>& biases) { biases_ = biases; }

void NeuralLayer::set_function(const std::string& function) { function_ = function; }

std::vector<std::vector<float>> NeuralLayer::get_weights() const { return weights_; }

std::vector<float> NeuralLayer::get_biases() const { return biases_; }

std::string NeuralLayer::get_function() const { return function_; }

unsigned short NeuralLayer::get_neurons() const { return neurons_; }

std::string NeuralLayer::to_string() const {
    std::ostringstream oss;
    oss << "NeuralLayer {\n";
    oss << "  amount: " << neurons_ << "\n";

    // Выводим weights
    oss << "  weights: [";
    for (size_t i = 0; i < weights_.size(); ++i) {
        if (i > 0)
            oss << ",\n            ";
        oss << "[";
        for (size_t j = 0; j < weights_[i].size(); ++j) {
            if (j > 0)
                oss << ", ";
            oss << std::fixed << std::setprecision(4) << weights_[i][j];
        }
        oss << "]";
    }
    oss << "]\n";

    // Выводим biases
    oss << "  biases: [";
    for (size_t i = 0; i < biases_.size(); ++i) {
        if (i > 0)
            oss << ", ";
        oss << std::fixed << std::setprecision(4) << biases_[i];
    }
    oss << "]\n";
    oss << "}";

    return oss.str();
}
