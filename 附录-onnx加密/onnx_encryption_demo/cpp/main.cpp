#include <onnxruntime_cxx_api.h>
#include <openssl/evp.h>
#include <openssl/crypto.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::array<unsigned char, 8> kMagic = {'O','N','N','X','E','N','C','1'};
constexpr unsigned char kVersion = 1;
constexpr std::size_t kHeaderSize = 9;
constexpr std::size_t kNonceSize = 12;
constexpr std::size_t kTagSize = 16;

std::vector<unsigned char> ReadFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open encrypted model: " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

std::vector<unsigned char> ParseHexKey(const char* hex) {
    if (!hex || std::string(hex).size() != 64)
        throw std::runtime_error("MODEL_DEK_HEX must contain exactly 64 hex characters");
    std::vector<unsigned char> key(32);
    for (std::size_t i = 0; i < key.size(); ++i) {
        const std::string byte(hex + 2 * i, 2);
        char* end = nullptr;
        const long value = std::strtol(byte.c_str(), &end, 16);
        if (!end || *end != '\0') throw std::runtime_error("MODEL_DEK_HEX is not valid hex");
        key[i] = static_cast<unsigned char>(value);
    }
    return key;
}

std::vector<unsigned char> DecryptAes256Gcm(
    const std::vector<unsigned char>& file, const std::vector<unsigned char>& key) {
    if (file.size() < kHeaderSize + kNonceSize + kTagSize)
        throw std::runtime_error("Encrypted model is too short");
    if (!std::equal(kMagic.begin(), kMagic.end(), file.begin()) || file[8] != kVersion)
        throw std::runtime_error("Invalid model header or unsupported version");

    const unsigned char* nonce = file.data() + kHeaderSize;
    const unsigned char* ciphertext = nonce + kNonceSize;
    const std::size_t ciphertext_size = file.size() - kHeaderSize - kNonceSize - kTagSize;
    const unsigned char* tag = file.data() + file.size() - kTagSize;

    EVP_CIPHER_CTX* raw = EVP_CIPHER_CTX_new();
    if (!raw) throw std::runtime_error("EVP_CIPHER_CTX_new failed");
    struct CtxGuard { EVP_CIPHER_CTX* p; ~CtxGuard() { EVP_CIPHER_CTX_free(p); } } guard{raw};

    if (EVP_DecryptInit_ex(raw, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1 ||
        EVP_CIPHER_CTX_ctrl(raw, EVP_CTRL_GCM_SET_IVLEN, kNonceSize, nullptr) != 1 ||
        EVP_DecryptInit_ex(raw, nullptr, nullptr, key.data(), nonce) != 1)
        throw std::runtime_error("AES-GCM initialization failed");

    int out_len = 0;
    // AAD is exactly the 9-byte MAGIC + VERSION header.
    if (EVP_DecryptUpdate(raw, nullptr, &out_len, file.data(), kHeaderSize) != 1)
        throw std::runtime_error("AES-GCM AAD processing failed");

    std::vector<unsigned char> plaintext(ciphertext_size);
    int plaintext_len = 0;
    if (ciphertext_size > 0 && EVP_DecryptUpdate(raw, plaintext.data(), &plaintext_len,
            ciphertext, static_cast<int>(ciphertext_size)) != 1)
        throw std::runtime_error("AES-GCM decryption failed");

    std::array<unsigned char, kTagSize> tag_copy{};
    std::copy(tag, tag + kTagSize, tag_copy.begin());
    if (EVP_CIPHER_CTX_ctrl(raw, EVP_CTRL_GCM_SET_TAG, kTagSize, tag_copy.data()) != 1)
        throw std::runtime_error("AES-GCM tag setup failed");

    int final_len = 0;
    if (EVP_DecryptFinal_ex(raw, plaintext.data() + plaintext_len, &final_len) != 1) {
        OPENSSL_cleanse(plaintext.data(), plaintext.size());
        throw std::runtime_error("Authentication failed: wrong key or modified file");
    }
    plaintext.resize(static_cast<std::size_t>(plaintext_len + final_len));
    return plaintext;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string encrypted_path = argc > 1 ? argv[1] : "model.onnx.enc";
        auto key = ParseHexKey(std::getenv("MODEL_DEK_HEX"));
        const auto encrypted = ReadFile(encrypted_path);
        auto model_bytes = DecryptAes256Gcm(encrypted, key);

        // The decrypted model is passed directly from memory to ONNX Runtime.
        // No plaintext .onnx temporary file is created.
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "encrypted-onnx-demo");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        Ort::Session session(env, model_bytes.data(), model_bytes.size(), options);

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto output_name = session.GetOutputNameAllocated(0, allocator);
        const std::array<int64_t, 2> shape = {1, 3};
        std::array<float, 3> input = {1.0f, 2.0f, 3.0f};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                       shape.data(), shape.size());
        const char* input_names[] = {input_name.get()};
        const char* output_names[] = {output_name.get()};
        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1,
                                   output_names, 1);
        const float* result = outputs.front().GetTensorData<float>();
        std::cout << "Inference output: ";
        for (int i = 0; i < 3; ++i) std::cout << result[i] << (i == 2 ? '\n' : ' ');
        std::cout << "Expected: 3 5 7\n";

        OPENSSL_cleanse(model_bytes.data(), model_bytes.size());
        OPENSSL_cleanse(key.data(), key.size());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
