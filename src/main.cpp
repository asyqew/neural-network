#include <clixxi/app.hpp>
#include <iostream>
#include <map>
#include <vector>

#include "bmp_opener.hpp"
#include "mnist_dataset.hpp"
#include "neural_layer.hpp"
#include "neural_network.hpp"

#define APP_NAME "neuralnet"
#define APP_DESC "App for training and predict by models of neural network."
#define APP_VERS "0.1.0"

int main(int argc, char* argv[]) {
    Clixxi::App app(APP_NAME, APP_DESC, APP_VERS);

    app.command("train", "Train the model on the MNIST dataset or custom images.")
        .option("mnist", "Path to MNIST dataset.")
        .option("save", "Path to save model.")
        .run([](const Clixxi::Context& context) {
            NeuralNetwork net;

            std::string str;

            NeuralLayer layer1(784, 32, "relu");
            layer1.initialize();
            NeuralLayer layer2(32, 16, "relu");
            layer2.initialize();
            NeuralLayer layer3(16, 10, "sigmoid");
            layer3.initialize();

            net.add_layer(layer1).add_layer(layer2).add_layer(layer3);

            Dataset dataset;
            dataset.load_mnist(context.get_option<std::string>("mnist"), true);

            net.train(dataset.data, 0.01, 3);

            net.save_model(context.get_option<std::string>("save"));
        });

    app.command("mnist").option("path", "Path to MNIST dataset.").run([](const Clixxi::Context& context) {
        Dataset dataset;
        dataset.load_mnist(context.get_option<std::string>("path"), true);
        Sample sample = dataset.next();
        // std::cout << " 0  1  2  3  4  5  6  7  8  9\n";
        // std::cout << VectorOperations::to_string(sample.labels, 0) << "\n";
        // std::cout << VectorOperations::to_img(sample.features);
        sample = dataset.next();
        std::cout << "\n 0  1  2  3  4  5  6  7  8  9\n";
        std::cout << VectorOperations::to_string(sample.labels, 0) << "\n";
        std::cout << VectorOperations::to_img(sample.features);
    });

    app.command("predict")
        .option("model", "Path to neural model.")
        .option("mnist", "Path to MNIST dataset file.")
        .option("bmp", "Path to BMP image.")
        .option("at", "Number of image from MNIST dataset.")
        .run([](const Clixxi::Context& context) {
            if (!context.has_option("mnist") && !context.has_option("bmp")) {
                std::cerr << "Path to mnist or bmp files not set!";
                return;
            }

            NeuralNetwork net;
            net.load_model(context.get_option<std::string>("model"));
            if (context.has_option("mnist")) {
                Dataset dataset;
                dataset.load_mnist(context.get_option<std::string>("mnist"));

                Sample sample = dataset.next();
                sample = dataset.data.at(context.get_option<int>("at", 0));

                std::cout << VectorOperations::to_img(sample.features) << "\n";
                std::vector<float> predict = net.predict(sample.features);
                size_t i_max = 0;
                for (size_t i = 1; i < predict.size(); ++i) {
                    if (predict[i] > predict[i_max])
                        i_max = i;
                }
                std::cout << "\nIt is: " << i_max;
                std::cout << "\n  0     1     2     3     4     5     6     7     8     9\n";
                std::cout << VectorOperations::to_string(predict, 2);

            } else if (context.has_option("bmp")) {
                std::vector<float> sample = open_img(context.get_option<std::string>("bmp"));
                std::cout << VectorOperations::to_img(sample) << "\n";
                std::vector<float> predict = net.predict(sample);
                size_t i_max = 0;
                for (size_t i = 1; i < predict.size(); ++i) {
                    if (predict[i] > predict[i_max])
                        i_max = i;
                }
                std::cout << "\nIt is: " << i_max;
                std::cout << "\n  0     1     2     3     4     5     6     7     8     9\n";
                std::cout << VectorOperations::to_string(predict, 2);
            }
        });

    try {
        app.run(argc, argv);
    } catch (const Clixxi::Exception& e) {
        Clixxi::error << e.what() << std::endl;
        return 1;
    }
    return 0;
}