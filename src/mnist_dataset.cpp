#include "mnist_dataset.hpp"

uint32_t read_int(std::ifstream& file) {
    uint32_t value = 0;
    file.read(reinterpret_cast<char*>(&value), 4);
    return ((value & 0xFF) << 24) | ((value & 0xFF00) << 8) | ((value & 0xFF0000) >> 8) | ((value >> 24) & 0xFF);
}

void Dataset::load_mnist(const std::string& path, bool train) {
    const std::string img_file = path + (train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte");
    const std::string lbl_file = path + (train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte");

    std::ifstream images_file(img_file, std::ios::binary);
    std::ifstream labels_file(lbl_file, std::ios::binary);

    if (!images_file.is_open()) {
        throw std::runtime_error("Couldn't open the image file:" + img_file);
    }
    if (!labels_file.is_open()) {
        throw std::runtime_error("Couldn't open the image file:" + lbl_file);
    }

    // Headers
    uint32_t magic_img = read_int(images_file);
    uint32_t num_images = read_int(images_file);
    uint32_t rows = read_int(images_file);
    uint32_t cols = read_int(images_file);

    uint32_t magic_lbl = read_int(labels_file);
    uint32_t num_labels = read_int(labels_file);

    // Validates
    if (magic_img != 2051 || magic_lbl != 2049) {
        throw std::runtime_error("Incorrect MNIST format: incorrect magic");
    }
    if (num_images != num_labels) {
        throw std::runtime_error("The number of images and labels does not match");
    }

    data.clear();
    data.reserve(num_images);

    for (size_t i = 0; i < num_images; ++i) {
        Sample sample;
        sample.features.resize(rows * cols);
        sample.labels.resize(10, 0.0f);  // one-hot метка

        std::vector<unsigned char> buffer(784);
        images_file.read(reinterpret_cast<char*>(buffer.data()), 784);
        for (int i = 0; i < 784; ++i) {
            sample.features[i] = static_cast<float>(buffer[i]) / 255.0f;
        }

        // Читаем метку
        unsigned char label;
        labels_file.read(reinterpret_cast<char*>(&label), 1);

        if (label >= 10) {
            throw std::runtime_error("Некорректная метка");
        }
        sample.labels[label] = 1.0f;  // one-hot encoding

        data.push_back(std::move(sample));
    }

    images_file.close();
    labels_file.close();
    index_ = 0;
}

const Sample& Dataset::next() {
    if (index_ >= data.size()) {
        throw std::out_of_range("Dataset exhausted");
    }
    return data[index_++];
}

bool Dataset::empty() const { return index_ >= data.size(); }

size_t Dataset::size() const { return data.size(); }
