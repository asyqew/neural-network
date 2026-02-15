# Minimal version CMake
cmake_minimum_required(VERSION 3.10)

# Setting project name and lenguage C++
project(NeuralNetwork)

# Setting C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(external/clixxi)

# Make executable from main.cpp
add_executable(neuralnet 
    src/main.cpp 
    src/mnist_dataset.hpp
    src/mnist_dataset.cpp
    src/functions.hpp 
    src/functions.cpp
    src/vector_operations.hpp
    src/vector_operations.cpp
    src/neural_layer.hpp
    src/neural_layer.cpp
    src/neural_network.hpp
    src/neural_network.cpp
    src/bmp_opener.hpp
    )

target_link_libraries(neuralnet PRIVATE clixxi)