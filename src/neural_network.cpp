#include "neural_network.hpp"

NeuralNetwork::NeuralNetwork() : layers_(0) {}

NeuralNetwork& NeuralNetwork::add_layer(NeuralLayer& layer) {
    layers_.push_back(&layer);
    return *this;
}

std::vector<float> NeuralNetwork::predict(const std::vector<float>& input) const {
    auto output = input;
    for (const auto& layer : layers_) {
        layer->forward(output);
    }
    return output;
}

void NeuralNetwork::back_propagation(const std::vector<float>& pred, const std::vector<float>& target, float lr) {
    std::vector<float> delta = VectorOperations::sub(pred, target);  // dL/da (MSE)

    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
        (*it)->backward(delta, lr);
    }
}

float NeuralNetwork::train(const std::vector<Sample>& samples, float lr, int epochs) {
    if (layers_.empty()) {
        throw std::runtime_error("NeuralNetwork: no layers");
    }

    const size_t total = samples.size();
    const int progress_interval = std::max(total / 20, static_cast<size_t>(1));  // ~20 точек на прогресс-бар
    float last_loss = 0.0f;

    std::cout << "Start training...\n";
    std::cout << "Train on " << total << " samples, epochs: " << epochs << ", lr: " << lr << "\n\n";

    for (int epoch = 1; epoch - 1 < epochs; ++epoch) {
        float epoch_loss = 0.0f;
        int correct = 0;

        std::cout << "Epoch " << epoch << " [";
        for (size_t i = 0; i <= 20; ++i) {
            std::cout << " ";
        }
        std::cout << "]    \rEpoch " << epoch << " [";  // Подготовка прогресс-бара

        for (size_t i = 0; i < total; ++i) {
            const auto& sample = samples[i];
            auto output = predict(sample.features);

            if (output.size() != sample.labels.size()) {
                throw std::runtime_error("NeuralNetwork: output size != labels size");
            }

            // Loss
            float sample_loss = LossFunctions::mse(output, sample.labels);
            epoch_loss += sample_loss;

            // Accuracy: считаем как "аргмакс совпал?"
            auto pred_label = std::distance(output.begin(), std::max_element(output.begin(), output.end()));
            auto true_label =
                std::distance(sample.labels.begin(), std::max_element(sample.labels.begin(), sample.labels.end()));

            if (pred_label == true_label) {
                ++correct;
            }

            // Backprop
            back_propagation(output, sample.labels, lr);

            // Прогресс-бар: рисуем точки
            if (i % progress_interval == 0) {
                std::cout << "8";
                std::cout.flush();
            }
        }

        // Финализация строки
        std::cout << "\r";

        last_loss = epoch_loss / total;
        float accuracy = static_cast<float>(correct) / total;

        // Вывод метрик
        std::printf("Epoch %d | Loss: %.6f | Accuracy: %.2f%%\n", epoch, last_loss, accuracy * 100.0f);
    }

    std::cout << "Training complete. Final loss: " << last_loss << "\n";
    return last_loss;
}

void NeuralNetwork::save_model(const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file for writing: " + filename);
    }

    // Сигнатура: "NNET" — чтобы отличать от других файлов
    const char signature[] = "NNET";
    file.write(signature, 4);

    // Версия формата (на будущее)
    uint32_t version = 1;
    file.write(reinterpret_cast<const char*>(&version), sizeof(version));

    // Число слоёв
    uint32_t layer_count = static_cast<uint32_t>(layers_.size());
    file.write(reinterpret_cast<const char*>(&layer_count), sizeof(layer_count));

    // Сохраняем каждый слой
    for (const auto* layer : layers_) {
        // Тип активации — строка до 32 символов
        std::string activation = layer->get_function();
        if (activation.size() > 31)
            activation = activation.substr(0, 31);
        char act_buf[32] = {};
        std::memcpy(act_buf, activation.data(), activation.size());
        act_buf[31] = '\0';  // гарантируем завершение строки
        file.write(act_buf, 32);

        // Параметры слоя
        uint32_t inputs = static_cast<uint32_t>(layer->last_input_.size());
        uint32_t neurons = static_cast<uint32_t>(layer->get_neurons());
        file.write(reinterpret_cast<const char*>(&inputs), sizeof(inputs));
        file.write(reinterpret_cast<const char*>(&neurons), sizeof(neurons));

        const auto& weights = layer->get_weights();
        const auto& biases = layer->get_biases();

        if (weights.size() != neurons || biases.size() != neurons)
            throw std::runtime_error("Layer size mismatch");

        // Веса: матрица [neurons][inputs]
        for (size_t i = 0; i < neurons; ++i) {
            for (size_t j = 0; j < inputs; ++j) {
                float w = weights[i][j];
                file.write(reinterpret_cast<const char*>(&w), sizeof(w));
            }
        }

        // Смещения: вектор [neurons]
        for (size_t i = 0; i < neurons; ++i) {
            float b = biases[i];
            file.write(reinterpret_cast<const char*>(&b), sizeof(b));
        }
        if (!file) {
            throw std::runtime_error("Error writing layer to file: " + filename);
        }
    }

    if (!file) {
        throw std::runtime_error("Error writing model to file: " + filename);
    } else
        std::cout << "File written.";
}

void NeuralNetwork::load_model(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file for reading: " + filename);
    }

    // Проверка сигнатуры
    char signature[4];
    file.read(signature, 4);
    if (!file || std::string(signature, 4) != "NNET") {
        throw std::runtime_error("Invalid model file: missing or corrupt signature (expected 'NNET')");
    }

    // Проверка версии
    uint32_t version;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!file) {
        throw std::runtime_error("Error reading model version");
    }

    if (version != 1) {
        throw std::runtime_error("Unsupported model version: " + std::to_string(version));
    }

    // Очистка текущих слоёв
    for (auto* layer : layers_) {
        delete layer;
    }
    layers_.clear();

    // Чтение числа слоёв
    uint32_t layer_count;
    file.read(reinterpret_cast<char*>(&layer_count), sizeof(layer_count));
    if (!file) {
        throw std::runtime_error("Error reading layer count");
    }

    // Загрузка каждого слоя
    for (uint32_t i = 0; i < layer_count; ++i) {
        // Активация
        char act_buf[32];
        file.read(act_buf, 32);
        if (!file) {
            throw std::runtime_error("Error reading activation function for layer " + std::to_string(i));
        }
        std::string activation(act_buf);

        // Параметры слоя
        uint32_t inputs, neurons;
        file.read(reinterpret_cast<char*>(&inputs), sizeof(inputs));
        file.read(reinterpret_cast<char*>(&neurons), sizeof(neurons));

        if (!file) {
            throw std::runtime_error("Error reading layer dimensions for layer " + std::to_string(i));
        }

        // Создаём слой
        NeuralLayer* layer =
            new NeuralLayer(static_cast<unsigned short>(inputs), static_cast<unsigned short>(neurons), activation);

        std::vector<std::vector<float>> weights(neurons, std::vector<float>(inputs, 0.0f));
        // Загружаем веса: [neurons][inputs]
        for (size_t i = 0; i < neurons; ++i) {
            for (size_t j = 0; j < inputs; ++j) {
                float w;
                file.read(reinterpret_cast<char*>(&w), sizeof(w));
                if (!file) {
                    throw std::runtime_error("Error reading weight at layer " + std::to_string(i) + ", neuron " +
                                             std::to_string(i) + ", input " + std::to_string(j));
                }
                weights[i][j] = w;
            }
        }
        layer->set_weights(weights);

        std::vector<float> biases(neurons, 0.0f);
        // Загружаем смещения: [neurons]
        for (size_t i = 0; i < neurons; ++i) {
            float b;
            file.read(reinterpret_cast<char*>(&b), sizeof(b));
            if (!file) {
                throw std::runtime_error("Error reading bias for neuron " + std::to_string(i) + " in layer " +
                                         std::to_string(i));
            }
            biases[i] = b;
        }
        layer->set_biases(biases);

        // Добавляем слой в сеть
        layers_.push_back(layer);
    }

    // Проверка, что файл полностью прочитан (необязательно, но полезно)
    if (!file.eof()) {
        // Можно игнорировать, если есть padding
        // Или выдать предупреждение, если важно
    }
}

std::string NeuralNetwork::to_string() const {
    if (layers_.size() == 0) {
        return "NeuralNetwork has not layers.";
    }

    std::ostringstream oss;
    oss << "NeuralNetwork {\n";

    for (const auto& layer : layers_) {
        oss << layer->to_string() << ",\n";
    }

    oss << "}";

    return oss.str();
}
