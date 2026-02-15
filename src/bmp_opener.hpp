#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#pragma pack(push, 1)

struct BMPFileHeader {
    uint16_t bfType;  // 'BM'
    uint32_t bfSize;
    uint16_t bfReserved1;
    uint16_t bfReserved2;
    uint32_t bfOffBits;
};

struct BMPInfoHeader {
    uint32_t biSize;
    int32_t biWidth;
    int32_t biHeight;
    uint16_t biPlanes;
    uint16_t biBitCount;
    uint32_t biCompression;
    uint32_t biSizeImage;
    int32_t biXPelsPerMeter;
    int32_t biYPelsPerMeter;
    uint32_t biClrUsed;
    uint32_t biClrImportant;
};

#pragma pack(pop)

std::vector<float> open_img(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open BMP file: " + path);
    }

    BMPFileHeader fileHeader{};
    BMPInfoHeader infoHeader{};

    file.read(reinterpret_cast<char*>(&fileHeader), sizeof(fileHeader));
    file.read(reinterpret_cast<char*>(&infoHeader), sizeof(infoHeader));

    if (!file) {
        throw std::runtime_error("Failed to read BMP headers");
    }

    // Проверка сигнатуры 'BM'
    if (fileHeader.bfType != 0x4D42) {
        throw std::runtime_error("Not a BMP file");
    }

    // Проверка формата
    if (infoHeader.biCompression != 0) {
        throw std::runtime_error("Compressed BMP not supported");
    }

    if (infoHeader.biWidth != 28 || std::abs(infoHeader.biHeight) != 28) {
        throw std::runtime_error("BMP must be 28x28 pixels");
    }

    if (infoHeader.biBitCount != 24 && infoHeader.biBitCount != 8) {
        throw std::runtime_error("Only 24-bit or 8-bit BMP supported");
    }

    // BMP хранится снизу вверх, если height > 0
    bool bottomUp = infoHeader.biHeight > 0;

    const int width = 28;
    const int height = 28;

    // Смещение к пиксельным данным
    file.seekg(fileHeader.bfOffBits, std::ios::beg);

    // Выравнивание строк по 4 байта
    const int bytesPerPixel = infoHeader.biBitCount / 8;
    const int rowSize = ((width * bytesPerPixel + 3) / 4) * 4;

    std::vector<float> result(width * height);

    std::vector<unsigned char> row(rowSize);

    for (int y = 0; y < height; ++y) {
        int dstY = bottomUp ? (height - 1 - y) : y;

        file.read(reinterpret_cast<char*>(row.data()), rowSize);
        if (!file) {
            throw std::runtime_error("Failed to read BMP pixel data");
        }

        for (int x = 0; x < width; ++x) {
            unsigned char value = 0;

            if (infoHeader.biBitCount == 24) {
                unsigned char b = row[x * 3 + 0];
                unsigned char g = row[x * 3 + 1];
                unsigned char r = row[x * 3 + 2];

                // Преобразуем в оттенок серого по стандартной формуле
                value = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
            } else {
                // 8-bit grayscale
                value = row[x];
            }

            result[dstY * width + x] = value / 255.0f;
        }
    }

    return result;
}
