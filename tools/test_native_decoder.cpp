// Standalone host C++17 parity and microbenchmark harness for NativeYoloDecoder.h.
// Compile example (GCC/Clang):
//   g++ -std=c++17 -O3 -fno-fast-math -Wall -Wextra -Werror tools/test_native_decoder.cpp -o test_native_decoder
// Compile example (MSVC):
//   cl /std:c++17 /O2 /EHsc /W4 /fp:precise tools/test_native_decoder.cpp

#include "../app/src/main/cpp/NativeYoloDecoder.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fydnn::native_decoder;

struct RefBox {
    float left;
    float top;
    float right;
    float bottom;
    float score;
    int cls;
};

static uint32_t floatBits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void fail(const std::string& msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
}

// -----------------------------------------------------------------------------
// Reference naive decoder mirroring BaselineYoloDecoder.java bit-for-bit
// -----------------------------------------------------------------------------

static void refCheckProbability(float p) {
    if (!std::isfinite(p) || p < -0.01f || p > 1.01f) {
        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
    }
}

static float refClamp(float x, int limit) {
    return std::max(0.0f, std::min(x, static_cast<float>(limit)));
}

static float refIou(const RefBox& a, const RefBox& b) {
    float iw = std::max(0.0f, std::min(a.right, b.right) - std::max(a.left, b.left));
    float ih = std::max(0.0f, std::min(a.bottom, b.bottom) - std::max(a.top, b.top));
    float inter = iw * ih;
    float areaA = (a.right - a.left) * (a.bottom - a.top);
    float areaB = (b.right - b.left) * (b.bottom - b.top);
    float uni = areaA + areaB - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

static float refGet(const DecodeParams& p, size_t idx) {
    switch (p.dtype) {
        case DataType::FLOAT32:
            return static_cast<const float*>(p.data)[idx];
        case DataType::INT8:
            return static_cast<float>(static_cast<int>(static_cast<const int8_t*>(p.data)[idx]) - p.zeroPoint) * p.scale;
        case DataType::UINT8:
            return static_cast<float>(static_cast<int>(static_cast<const uint8_t*>(p.data)[idx]) - p.zeroPoint) * p.scale;
    }
    throw std::invalid_argument("Unsupported dtype");
}

static float refAt(const DecodeParams& p, int n, int c, int count, int channels) {
    size_t idx = (p.layout == Layout::ROWS)
            ? (static_cast<size_t>(n) * static_cast<size_t>(channels) + static_cast<size_t>(c))
            : (static_cast<size_t>(c) * static_cast<size_t>(count) + static_cast<size_t>(n));
    return refGet(p, idx);
}

static std::vector<RefBox> referenceDecode(const DecodeParams& p) {
    if (p.data == nullptr) throw std::invalid_argument("Null tensor data");
    if (p.dtype != DataType::FLOAT32 && (!(p.scale > 0.0f) || !std::isfinite(p.scale))) {
        throw std::invalid_argument("Invalid quantization scale");
    }
    int s1 = 0, s2 = 0;
    if (p.rank == 4 && p.shape[0] == 1) {
        if (p.shape[1] == 1) {
            s1 = p.shape[2];
            s2 = p.shape[3];
        } else if (p.shape[3] == 1) {
            s1 = p.shape[1];
            s2 = p.shape[2];
        } else {
            throw std::invalid_argument("Expected [1,N,C]/[1,C,N], optionally padded to rank 4");
        }
    } else if (p.rank == 3 && p.shape[0] == 1) {
        s1 = p.shape[1];
        s2 = p.shape[2];
    } else {
        throw std::invalid_argument("Expected [1,N,C]/[1,C,N], optionally padded to rank 4");
    }

    if (p.classCount <= 0) throw std::invalid_argument("Class count must be positive");
    int channels = (p.family == Family::YOLO26_END2END)
            ? 6
            : p.classCount + (p.family == Family::YOLOV5 ? 5 : 4);
    int actualChannels = (p.layout == Layout::ROWS) ? s2 : s1;
    int count = (p.layout == Layout::ROWS) ? s1 : s2;
    if (actualChannels != channels || count <= 0
            || static_cast<size_t>(count) * static_cast<size_t>(channels) != p.dataElements) {
        throw std::invalid_argument("Output shape does not match selected family/layout/classes");
    }

    float sx = static_cast<float>(p.originalWidth) / static_cast<float>(p.resizedWidth);
    float sy = static_cast<float>(p.originalHeight) / static_cast<float>(p.resizedHeight);

    if (p.family == Family::YOLO26_END2END) {
        std::vector<RefBox> boxes;
        for (int i = 0; i < count; ++i) {
            float score = refAt(p, i, 4, count, 6);
            refCheckProbability(score);
            if (score < p.confidence) continue;
            float label = refAt(p, i, 5, count, 6);
            if (!std::isfinite(label)) {
                throw std::invalid_argument("Expected integer YOLO26 class index within class count");
            }
            int cls = static_cast<int>(std::floor(label + 0.5f));
            if (cls < 0 || cls >= p.classCount || std::fabs(label - static_cast<float>(cls)) > 0.001f) {
                throw std::invalid_argument("Expected integer YOLO26 class index within class count");
            }
            float x1 = refAt(p, i, 0, count, 6);
            float y1 = refAt(p, i, 1, count, 6);
            float x2 = refAt(p, i, 2, count, 6);
            float y2 = refAt(p, i, 3, count, 6);
            if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) {
                throw std::invalid_argument("Non-finite YOLO26 box coordinates");
            }
            if (p.normalized) {
                x1 *= static_cast<float>(p.inputWidth);
                x2 *= static_cast<float>(p.inputWidth);
                y1 *= static_cast<float>(p.inputHeight);
                y2 *= static_cast<float>(p.inputHeight);
            }
            x1 = refClamp((x1 - static_cast<float>(p.padX)) * sx, p.originalWidth);
            x2 = refClamp((x2 - static_cast<float>(p.padX)) * sx, p.originalWidth);
            y1 = refClamp((y1 - static_cast<float>(p.padY)) * sy, p.originalHeight);
            y2 = refClamp((y2 - static_cast<float>(p.padY)) * sy, p.originalHeight);
            if (x2 > x1 && y2 > y1) {
                boxes.push_back(RefBox{x1, y1, x2, y2, score, cls});
            }
        }
        std::stable_sort(boxes.begin(), boxes.end(),
                         [](const RefBox& a, const RefBox& b) { return a.score > b.score; });
        if (boxes.size() > 300) boxes.resize(300);
        return boxes;
    }

    std::vector<RefBox> candidates;
    int classOffset = (p.family == Family::YOLOV5) ? 5 : 4;
    for (int i = 0; i < count; ++i) {
        float objectness = (p.family == Family::YOLOV5) ? refAt(p, i, 4, count, channels) : 1.0f;
        refCheckProbability(objectness);
        if (objectness * 1.01f < p.confidence) continue;
        int best = 0;
        float bestScore = -1.0f;
        for (int c = 0; c < p.classCount; ++c) {
            float prob = refAt(p, i, classOffset + c, count, channels);
            refCheckProbability(prob);
            if (prob > bestScore) {
                bestScore = prob;
                best = c;
            }
        }
        float score = objectness * bestScore;
        if (score < p.confidence) continue;
        float cx = refAt(p, i, 0, count, channels);
        float cy = refAt(p, i, 1, count, channels);
        float w = refAt(p, i, 2, count, channels);
        float h = refAt(p, i, 3, count, channels);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) {
            throw std::invalid_argument("Non-finite model output");
        }
        if (p.normalized) {
            cx *= static_cast<float>(p.inputWidth);
            w *= static_cast<float>(p.inputWidth);
            cy *= static_cast<float>(p.inputHeight);
            h *= static_cast<float>(p.inputHeight);
        }
        if (w <= 0.0f || h <= 0.0f) continue;
        float x1 = refClamp((cx - w / 2.0f - static_cast<float>(p.padX)) * sx, p.originalWidth);
        float y1 = refClamp((cy - h / 2.0f - static_cast<float>(p.padY)) * sy, p.originalHeight);
        float x2 = refClamp((cx + w / 2.0f - static_cast<float>(p.padX)) * sx, p.originalWidth);
        float y2 = refClamp((cy + h / 2.0f - static_cast<float>(p.padY)) * sy, p.originalHeight);
        if (x2 > x1 && y2 > y1) {
            candidates.push_back(RefBox{x1, y1, x2, y2, score, best});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const RefBox& a, const RefBox& b) { return a.score > b.score; });
    std::vector<RefBox> kept;
    kept.reserve(300);
    for (const auto& cand : candidates) {
        bool suppressed = false;
        for (const auto& prev : kept) {
            if (prev.cls == cand.cls && refIou(prev, cand) > p.iouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(cand);
        if (kept.size() == 300) break;
    }
    return kept;
}

static DecodeParams makeParams(const void* data, size_t elements, int count, int channels,
                               DataType dtype, float scale, int zeroPoint,
                               Family family, Layout layout, int classCount,
                               bool normalized, int rank = 3) {
    DecodeParams p{};
    p.data = data;
    p.dataElements = elements;
    p.rank = rank;
    if (rank == 4) {
        p.shape[0] = 1;
        p.shape[1] = 1;
        p.shape[2] = (layout == Layout::ROWS) ? count : channels;
        p.shape[3] = (layout == Layout::ROWS) ? channels : count;
    } else {
        p.shape[0] = 1;
        p.shape[1] = (layout == Layout::ROWS) ? count : channels;
        p.shape[2] = (layout == Layout::ROWS) ? channels : count;
        p.shape[3] = 0;
    }
    p.dtype = dtype;
    p.scale = scale;
    p.zeroPoint = zeroPoint;
    p.family = family;
    p.layout = layout;
    p.classCount = classCount;
    p.normalized = normalized;
    p.inputWidth = 320;
    p.inputHeight = 320;
    p.originalWidth = 1280;
    p.originalHeight = 721;
    p.resizedWidth = 320;
    p.resizedHeight = 180;
    p.padX = 0;
    p.padY = 70;
    p.confidence = 0.25f;
    p.iouThreshold = 0.45f;
    return p;
}

static void assertBitExact(Workspace& ws, const DecodeParams& p, const std::string& label) {
    auto expected = referenceDecode(p);
    std::vector<float> outBoxes(300 * 6, -999.0f);
    DecodeResult res = ws.decode(p, outBoxes.data());
    if (res.retained != static_cast<int>(expected.size())) {
        fail(label + ": retained count mismatch expected=" + std::to_string(expected.size())
             + " actual=" + std::to_string(res.retained));
    }
    for (int i = 0; i < res.retained; ++i) {
        const RefBox& e = expected[static_cast<size_t>(i)];
        float aLeft = outBoxes[i * 6 + 0];
        float aTop = outBoxes[i * 6 + 1];
        float aRight = outBoxes[i * 6 + 2];
        float aBottom = outBoxes[i * 6 + 3];
        float aScore = outBoxes[i * 6 + 4];
        int aCls = static_cast<int>(outBoxes[i * 6 + 5]);
        bool exact = (aCls == e.cls)
                && (floatBits(aScore) == floatBits(e.score))
                && (floatBits(aLeft) == floatBits(e.left))
                && (floatBits(aTop) == floatBits(e.top))
                && (floatBits(aRight) == floatBits(e.right))
                && (floatBits(aBottom) == floatBits(e.bottom));
        if (!exact) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s: box %d mismatch exp=(%.8f,%.8f,%.8f,%.8f score=%.8f cls=%d) "
                          "act=(%.8f,%.8f,%.8f,%.8f score=%.8f cls=%d)",
                          label.c_str(), i,
                          e.left, e.top, e.right, e.bottom, e.score, e.cls,
                          aLeft, aTop, aRight, aBottom, aScore, aCls);
            fail(buf);
        }
    }
}

static void expectInvalidArg(Workspace& ws, const DecodeParams& p, const std::string& label) {
    // Sanity-check that the reference decoder also rejects this input.
    bool refThrew = false;
    try {
        (void)referenceDecode(p);
    } catch (const std::invalid_argument&) {
        refThrew = true;
    }
    if (!refThrew) {
        fail(label + ": test bug - referenceDecode accepted input expected to fail");
    }

    std::vector<float> outBoxes(300 * 6, 0.0f);
    bool threw = false;
    try {
        (void)ws.decode(p, outBoxes.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::exception& e) {
        fail(label + ": threw unexpected exception type: " + e.what());
    }
    if (!threw) {
        fail(label + ": expected std::invalid_argument but decode succeeded");
    }
}

template <typename T>
static std::vector<T> toLayout(const std::vector<T>& rowMajor, int count, int channels, Layout layout) {
    if (layout == Layout::ROWS) return rowMajor;
    std::vector<T> out(rowMajor.size());
    for (int n = 0; n < count; ++n) {
        for (int c = 0; c < channels; ++c) {
            out[static_cast<size_t>(c) * count + n] = rowMajor[static_cast<size_t>(n) * channels + c];
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Test 1: Exhaustive parity matrix across families, layouts, dtypes, SIMD tails
// -----------------------------------------------------------------------------

static void testRandomizedParityMatrix() {
    Workspace ws;
    std::mt19937 rng(620419u);
    std::uniform_real_distribution<float> coordDist(0.08f, 0.90f);
    std::uniform_real_distribution<float> probDist(0.0f, 1.0f);

    const Family families[] = {Family::YOLOV5, Family::YOLOV8, Family::YOLO26};
    const Layout layouts[] = {Layout::ROWS, Layout::CHANNELS};
    const int counts[] = {1, 15, 16, 17, 37, 2100, 6300};

    int casesRun = 0;
    for (Family family : families) {
        const bool v5 = (family == Family::YOLOV5);
        for (int count : counts) {
            std::vector<int> classList = (count >= 2100)
                    ? std::vector<int>{80}
                    : std::vector<int>{1, 2, 80};
            for (int classes : classList) {
                int channels = classes + (v5 ? 5 : 4);
                int classOffset = v5 ? 5 : 4;
                size_t total = static_cast<size_t>(count) * channels;
                std::vector<float> rows(total);
                for (int n = 0; n < count; ++n) {
                    size_t base = static_cast<size_t>(n) * channels;
                    rows[base + 0] = coordDist(rng);
                    rows[base + 1] = coordDist(rng);
                    rows[base + 2] = 0.05f + coordDist(rng) * 0.35f;
                    rows[base + 3] = 0.05f + coordDist(rng) * 0.35f;
                    bool hot = (count <= 37) ? (n % 2 == 0) : (n % (count / 30 + 1) == 0);
                    if (v5) {
                        rows[base + 4] = hot ? (0.40f + 0.59f * probDist(rng)) : (0.15f * probDist(rng));
                    }
                    int hotClass = hot ? (n % classes) : -1;
                    for (int c = 0; c < classes; ++c) {
                        if (c == hotClass) {
                            rows[base + classOffset + c] = std::round((0.30f + 0.70f * probDist(rng)) * 100.0f) / 100.0f;
                        } else {
                            float p = (count <= 37) ? probDist(rng) : (0.18f * probDist(rng));
                            rows[base + classOffset + c] = std::round(p * 100.0f) / 100.0f;
                        }
                    }
                }

                // Quantized representations:
                // 1) All-valid scale 1/255 (tests full 256-entry fast path)
                // 2) Wide scale 0.005 (values up to 1.275, tests range-checked path)
                std::vector<int8_t> rowsI8Full(total), rowsI8Wide(total);
                std::vector<uint8_t> rowsU8Full(total), rowsU8Wide(total);
                for (size_t i = 0; i < total; ++i) {
                    int qFull = std::max(0, std::min(255, static_cast<int>(std::lround(rows[i] * 255.0f))));
                    rowsI8Full[i] = static_cast<int8_t>(qFull - 128);
                    rowsU8Full[i] = static_cast<uint8_t>(qFull);

                    int qWide = std::max(0, std::min(200, static_cast<int>(std::lround(rows[i] / 0.005f))));
                    rowsI8Wide[i] = static_cast<int8_t>(qWide - 128);
                    rowsU8Wide[i] = static_cast<uint8_t>(qWide);
                }

                for (Layout layout : layouts) {
                    int rank = (count == 16 || count == 2100) ? 4 : 3;
                    std::string prefix = "fam=" + std::to_string(static_cast<int>(family))
                            + " lay=" + std::to_string(static_cast<int>(layout))
                            + " n=" + std::to_string(count)
                            + " cls=" + std::to_string(classes);

                    auto fp = toLayout(rows, count, channels, layout);
                    assertBitExact(ws, makeParams(fp.data(), fp.size(), count, channels,
                            DataType::FLOAT32, 0.0f, 0, family, layout, classes, true, rank),
                            prefix + " fp32");

                    auto i8f = toLayout(rowsI8Full, count, channels, layout);
                    assertBitExact(ws, makeParams(i8f.data(), i8f.size(), count, channels,
                            DataType::INT8, 1.0f / 255.0f, -128, family, layout, classes, true, rank),
                            prefix + " int8_full");

                    auto u8f = toLayout(rowsU8Full, count, channels, layout);
                    assertBitExact(ws, makeParams(u8f.data(), u8f.size(), count, channels,
                            DataType::UINT8, 1.0f / 255.0f, 0, family, layout, classes, true, rank),
                            prefix + " uint8_full");

                    auto i8w = toLayout(rowsI8Wide, count, channels, layout);
                    assertBitExact(ws, makeParams(i8w.data(), i8w.size(), count, channels,
                            DataType::INT8, 0.005f, -128, family, layout, classes, true, rank),
                            prefix + " int8_wide");

                    auto u8w = toLayout(rowsU8Wide, count, channels, layout);
                    assertBitExact(ws, makeParams(u8w.data(), u8w.size(), count, channels,
                            DataType::UINT8, 0.005f, 0, family, layout, classes, true, rank),
                            prefix + " uint8_wide");

                    casesRun += 5;
                }
            }
        }
    }
    std::printf("[PASS] Randomized parity matrix (%d cases across families/layouts/dtypes/tails)\n", casesRun);
}

// -----------------------------------------------------------------------------
// Test 2: YOLO26_END2END (ROWS & CHANNELS, normalized & pixel, invalid class)
// -----------------------------------------------------------------------------

static void testYolo26EndToEnd() {
    Workspace ws;
    std::mt19937 rng(262626u);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (bool normalized : {true, false}) {
        for (int count : {1, 15, 16, 17, 300, 350}) {
            std::vector<float> rows(static_cast<size_t>(count) * 6);
            float scale = normalized ? 1.0f : 320.0f;
            for (int i = 0; i < count; ++i) {
                float x1 = (0.05f + 0.40f * dist(rng)) * scale;
                float y1 = (0.05f + 0.40f * dist(rng)) * scale;
                float x2 = x1 + (0.05f + 0.30f * dist(rng)) * scale;
                float y2 = y1 + (0.05f + 0.30f * dist(rng)) * scale;
                float score = (i % 5 == 0) ? 0.10f : (0.25f + static_cast<float>(i % 70) * 0.01f);
                int cls = i % 80;
                rows[i * 6 + 0] = x1;
                rows[i * 6 + 1] = y1;
                rows[i * 6 + 2] = x2;
                rows[i * 6 + 3] = y2;
                rows[i * 6 + 4] = score;
                rows[i * 6 + 5] = static_cast<float>(cls);
            }
            for (Layout layout : {Layout::ROWS, Layout::CHANNELS}) {
                auto data = toLayout(rows, count, 6, layout);
                auto p = makeParams(data.data(), data.size(), count, 6, DataType::FLOAT32,
                                    0.0f, 0, Family::YOLO26_END2END, layout, 80, normalized, 3);
                assertBitExact(ws, p, "e2e norm=" + std::to_string(normalized)
                        + " n=" + std::to_string(count) + " lay=" + std::to_string(static_cast<int>(layout)));
            }
        }
    }

    // Invalid class indices (non-integer, negative, >= classCount, NaN, Inf) must throw std::invalid_argument.
    const float badLabels[] = {0.8f, 1.005f, -1.0f, 80.0f,
                               std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity()};
    for (Layout layout : {Layout::ROWS, Layout::CHANNELS}) {
        for (float badLabel : badLabels) {
            std::vector<float> rows = {0.2f, 0.2f, 0.8f, 0.8f, 0.9f, badLabel};
            auto data = toLayout(rows, 1, 6, layout);
            auto p = makeParams(data.data(), data.size(), 1, 6, DataType::FLOAT32,
                                0.0f, 0, Family::YOLO26_END2END, layout, 80, true, 3);
            expectInvalidArg(ws, p, "e2e bad label");
        }
        // Non-finite coordinate must also throw.
        std::vector<float> badCoord = {0.2f, std::numeric_limits<float>::quiet_NaN(), 0.8f, 0.8f, 0.9f, 3.0f};
        auto data = toLayout(badCoord, 1, 6, layout);
        auto p = makeParams(data.data(), data.size(), 1, 6, DataType::FLOAT32,
                            0.0f, 0, Family::YOLO26_END2END, layout, 80, true, 3);
        expectInvalidArg(ws, p, "e2e bad coord");
    }
    std::printf("[PASS] YOLO26_END2END parity & validation tests\n");
}

// -----------------------------------------------------------------------------
// Test 3: Late NaN / Inf / out-of-range FP32, INT8, UINT8 rejection
// -----------------------------------------------------------------------------

static void testInvalidValueRejection() {
    Workspace ws;
    const float badFloats[] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            -0.02f,
            1.02f
    };

    // Test SIMD boundary counts (1, 15, 16, 17, 33) with bad value at very last anchor & class.
    for (int count : {1, 15, 16, 17, 33}) {
        int classes = 4;
        for (Family family : {Family::YOLOV5, Family::YOLOV8, Family::YOLO26}) {
            int channels = classes + (family == Family::YOLOV5 ? 5 : 4);
            for (Layout layout : {Layout::ROWS, Layout::CHANNELS}) {
                for (float bad : badFloats) {
                    std::vector<float> rows(static_cast<size_t>(count) * channels, 0.5f);
                    rows[static_cast<size_t>(count - 1) * channels + (channels - 1)] = bad;
                    auto data = toLayout(rows, count, channels, layout);
                    auto p = makeParams(data.data(), data.size(), count, channels, DataType::FLOAT32,
                                        0.0f, 0, family, layout, classes, true, 3);
                    expectInvalidArg(ws, p, "fp32 late bad prob");

                    if (family == Family::YOLOV5) {
                        std::vector<float> badObj(static_cast<size_t>(count) * channels, 0.5f);
                        badObj[static_cast<size_t>(count - 1) * channels + 4] = bad;
                        auto objData = toLayout(badObj, count, channels, layout);
                        auto pObj = makeParams(objData.data(), objData.size(), count, channels, DataType::FLOAT32,
                                               0.0f, 0, family, layout, classes, true, 3);
                        expectInvalidArg(ws, pObj, "fp32 late bad objectness");
                    }
                }

                // Out-of-range INT8 byte (scale=0.02, zero=-100 => -49 gives 1.02 > 1.01; -128 gives -0.56 < -0.01).
                for (int8_t badI8 : {static_cast<int8_t>(-49), static_cast<int8_t>(-128)}) {
                    std::vector<int8_t> rows(static_cast<size_t>(count) * channels, static_cast<int8_t>(-75));
                    rows[static_cast<size_t>(count - 1) * channels + (channels - 1)] = badI8;
                    auto data = toLayout(rows, count, channels, layout);
                    auto p = makeParams(data.data(), data.size(), count, channels, DataType::INT8,
                                        0.02f, -100, family, layout, classes, true, 3);
                    expectInvalidArg(ws, p, "int8 late bad prob");

                    if (family == Family::YOLOV5) {
                        std::vector<int8_t> badObj(static_cast<size_t>(count) * channels, static_cast<int8_t>(-75));
                        badObj[static_cast<size_t>(count - 1) * channels + 4] = badI8;
                        auto objData = toLayout(badObj, count, channels, layout);
                        auto pObj = makeParams(objData.data(), objData.size(), count, channels, DataType::INT8,
                                               0.02f, -100, family, layout, classes, true, 3);
                        expectInvalidArg(ws, pObj, "int8 late bad objectness");
                    }
                }

                // Out-of-range UINT8 byte (scale=0.02, zero=20 => 71 gives 1.02 > 1.01; 0 gives -0.40 < -0.01).
                for (uint8_t badU8 : {static_cast<uint8_t>(71), static_cast<uint8_t>(0)}) {
                    std::vector<uint8_t> rows(static_cast<size_t>(count) * channels, static_cast<uint8_t>(45));
                    rows[static_cast<size_t>(count - 1) * channels + (channels - 1)] = badU8;
                    auto data = toLayout(rows, count, channels, layout);
                    auto p = makeParams(data.data(), data.size(), count, channels, DataType::UINT8,
                                        0.02f, 20, family, layout, classes, true, 3);
                    expectInvalidArg(ws, p, "uint8 late bad prob");

                    if (family == Family::YOLOV5) {
                        std::vector<uint8_t> badObj(static_cast<size_t>(count) * channels, static_cast<uint8_t>(45));
                        badObj[static_cast<size_t>(count - 1) * channels + 4] = badU8;
                        auto objData = toLayout(badObj, count, channels, layout);
                        auto pObj = makeParams(objData.data(), objData.size(), count, channels, DataType::UINT8,
                                               0.02f, 20, family, layout, classes, true, 3);
                        expectInvalidArg(ws, pObj, "uint8 late bad objectness");
                    }
                }
            }
        }
    }

    // Invalid shape / scale / classCount checks.
    std::vector<float> dummy(6, 0.5f);
    auto badClass = makeParams(dummy.data(), dummy.size(), 1, 6, DataType::FLOAT32, 0.0f, 0,
                               Family::YOLOV8, Layout::ROWS, 0, true, 3);
    expectInvalidArg(ws, badClass, "zero classCount");

    std::vector<int8_t> dummyI8(6, 0);
    auto badScale = makeParams(dummyI8.data(), dummyI8.size(), 1, 6, DataType::INT8, 0.0f, 0,
                               Family::YOLOV8, Layout::ROWS, 2, true, 3);
    expectInvalidArg(ws, badScale, "zero quant scale");

    auto badCount = makeParams(dummy.data(), dummy.size() - 1, 1, 6, DataType::FLOAT32, 0.0f, 0,
                               Family::YOLOV8, Layout::ROWS, 2, true, 3);
    expectInvalidArg(ws, badCount, "mismatched dataElements");

    std::printf("[PASS] Invalid FP32/INT8/UINT8 & metadata rejection tests\n");
}

// -----------------------------------------------------------------------------
// Test 4: Exact score tie-breaking & 300-box cap
// -----------------------------------------------------------------------------

static void testTieBreakingAnd300BoxLimit() {
    Workspace ws;
    int count = 600, classes = 2, channels = 6;
    std::vector<float> rows(static_cast<size_t>(count) * channels, 0.0f);
    for (int n = 0; n < count; ++n) {
        size_t k = static_cast<size_t>(n) * channels;
        rows[k + 0] = (static_cast<float>(n % 30) + 0.5f) / 30.0f;
        rows[k + 1] = (static_cast<float>(n / 30) + 0.5f) / 20.0f;
        rows[k + 2] = 0.01f;
        rows[k + 3] = 0.01f;
        rows[k + 4] = 0.25f;
        rows[k + 5] = 0.25f;
    }
    for (Layout layout : {Layout::ROWS, Layout::CHANNELS}) {
        auto data = toLayout(rows, count, channels, layout);
        auto p = makeParams(data.data(), data.size(), count, channels, DataType::FLOAT32,
                            0.0f, 0, Family::YOLOV8, layout, classes, true, 3);
        assertBitExact(ws, p, "ties-300-fp32");

        std::vector<int8_t> raw(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            raw[i] = static_cast<int8_t>(std::max(0, std::min(255, static_cast<int>(std::lround(data[i] * 255.0f)))) - 128);
        }
        auto pI8 = makeParams(raw.data(), raw.size(), count, channels, DataType::INT8,
                              1.0f / 255.0f, -128, Family::YOLOV8, layout, classes, true, 3);
        assertBitExact(ws, pI8, "ties-300-int8");
    }
    std::printf("[PASS] Tie-breaking and 300-box cap tests\n");
}

// -----------------------------------------------------------------------------
// Benchmark: Realistic YOLOv8/26 [1, 84, 2100] and YOLOv5 [1, 6300, 85]
// -----------------------------------------------------------------------------

static void runBenchmarkCase(const char* name, Family family, Layout layout,
                             int count, int classes, DataType dtype, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    bool v5 = (family == Family::YOLOV5);
    int channels = classes + (v5 ? 5 : 4);
    int classOffset = v5 ? 5 : 4;
    size_t total = static_cast<size_t>(count) * channels;

    std::vector<float> rows(total);
    for (int n = 0; n < count; ++n) {
        size_t base = static_cast<size_t>(n) * channels;
        rows[base + 0] = 0.08f + 0.84f * u(rng);
        rows[base + 1] = 0.08f + 0.84f * u(rng);
        rows[base + 2] = 0.05f + 0.25f * u(rng);
        rows[base + 3] = 0.05f + 0.25f * u(rng);
        bool active = (n % (count / 36) == 0);
        if (v5) {
            rows[base + 4] = active ? (0.55f + 0.42f * u(rng)) : (0.12f * u(rng));
        }
        int hotCls = active ? (n % 10) : -1;
        for (int c = 0; c < classes; ++c) {
            rows[base + classOffset + c] = (c == hotCls) ? (0.55f + 0.43f * u(rng)) : (0.08f * u(rng));
        }
    }

    auto fpLayout = toLayout(rows, count, channels, layout);
    std::vector<int8_t> i8Layout;
    DecodeParams p{};
    if (dtype == DataType::INT8) {
        i8Layout.resize(total);
        for (size_t i = 0; i < total; ++i) {
            i8Layout[i] = static_cast<int8_t>(
                    std::max(0, std::min(255, static_cast<int>(std::lround(fpLayout[i] * 255.0f)))) - 128);
        }
        p = makeParams(i8Layout.data(), i8Layout.size(), count, channels, DataType::INT8,
                       1.0f / 255.0f, -128, family, layout, classes, true, 3);
    } else {
        p = makeParams(fpLayout.data(), fpLayout.size(), count, channels, DataType::FLOAT32,
                       0.0f, 0, family, layout, classes, true, 3);
    }

    Workspace ws;
    assertBitExact(ws, p, name);

    std::vector<float> outBoxes(300 * 6);
    const int warmup = 20;
    const int iters = 200;
    volatile int sink = 0;

    for (int i = 0; i < warmup; ++i) {
        sink += ws.decode(p, outBoxes.data()).retained;
    }

    using Clock = std::chrono::steady_clock;
    double bestOptUs = 1e30, sumOptUs = 0.0;
    DecodeResult lastRes{};
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        lastRes = ws.decode(p, outBoxes.data());
        auto t1 = Clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        sumOptUs += us;
        if (us < bestOptUs) bestOptUs = us;
        sink += lastRes.retained;
    }

    const int refIters = 50;
    double sumRefUs = 0.0;
    for (int i = 0; i < refIters; ++i) {
        auto t0 = Clock::now();
        auto r = referenceDecode(p);
        auto t1 = Clock::now();
        sumRefUs += std::chrono::duration<double, std::micro>(t1 - t0).count();
        sink += static_cast<int>(r.size());
    }

    double avgOptUs = sumOptUs / iters;
    double avgRefUs = sumRefUs / refIters;
    double speedup = avgOptUs > 0.0 ? avgRefUs / avgOptUs : 0.0;
    std::printf("[Bench] %-28s opt_avg=%8.2f us (min=%7.2f us) | ref_avg=%9.2f us | speedup=%5.2fx | boxes=%d cand=%d cmp=%d\n",
                name, avgOptUs, bestOptUs, avgRefUs, speedup,
                lastRes.retained, lastRes.candidates, lastRes.comparisons);
    (void)sink;
}

} // namespace

int main() {
    testRandomizedParityMatrix();
    testYolo26EndToEnd();
    testInvalidValueRejection();
    testTieBreakingAnd300BoxLimit();

    std::printf("\n--- Host C++17 Decoder Microbenchmark ---\n");
    runBenchmarkCase("YOLOv8 [1,84,2100] INT8", Family::YOLOV8, Layout::CHANNELS, 2100, 80, DataType::INT8, 101u);
    runBenchmarkCase("YOLOv8 [1,84,2100] FP32", Family::YOLOV8, Layout::CHANNELS, 2100, 80, DataType::FLOAT32, 102u);
    runBenchmarkCase("YOLOv5 [1,6300,85] INT8", Family::YOLOV5, Layout::ROWS, 6300, 80, DataType::INT8, 103u);
    runBenchmarkCase("YOLOv5 [1,6300,85] FP32", Family::YOLOV5, Layout::ROWS, 6300, 80, DataType::FLOAT32, 104u);

    std::printf("\nALL NATIVE DECODER TESTS PASSED\n");
    return 0;
}
