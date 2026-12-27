#ifndef FYDNN_NATIVE_YOLO_DECODER_H
#define FYDNN_NATIVE_YOLO_DECODER_H

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Preserve exact IEEE-754 single-precision rounding (no FMA contraction) for 0-ULP Java parity.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace fydnn::native_decoder {

enum class Family : int { YOLOV5 = 0, YOLOV8 = 1, YOLO26 = 2, YOLO26_END2END = 3 };
enum class Layout : int { ROWS = 0, CHANNELS = 1 };
enum class DataType : int { FLOAT32 = 0, INT8 = 1, UINT8 = 2 };

struct DecodeParams {
    const void* data;
    size_t dataElements;
    int shape[4];
    int rank;
    DataType dtype;
    float scale;
    int zeroPoint;
    Family family;
    Layout layout;
    int classCount;
    bool normalized;
    int inputWidth;
    int inputHeight;
    int originalWidth;
    int originalHeight;
    int resizedWidth;
    int resizedHeight;
    int padX;
    int padY;
    float confidence;
    float iouThreshold;
};

struct DecodeResult {
    int retained;
    int candidates;
    int comparisons;
    double scanMs;
    double nmsMs;
};

class Workspace {
public:
    static constexpr int kMaxBoxes = 300;

    DecodeResult decode(const DecodeParams& params, float* outBoxes /* capacity >= 300*6 */) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();

        if (params.data == nullptr) {
            throw std::invalid_argument("Output data pointer is null");
        }
        if (outBoxes == nullptr) {
            throw std::invalid_argument("Output box buffer is null");
        }
        if (params.classCount <= 0) {
            throw std::invalid_argument("Class count must be positive");
        }
        if (params.resizedWidth <= 0 || params.resizedHeight <= 0) {
            throw std::invalid_argument("Resized dimensions must be positive");
        }

        const int familyInt = static_cast<int>(params.family);
        if (familyInt < 0 || familyInt > 3) {
            throw std::invalid_argument("Unsupported YOLO family");
        }
        const int layoutInt = static_cast<int>(params.layout);
        if (layoutInt < 0 || layoutInt > 1) {
            throw std::invalid_argument("Unsupported YOLO layout");
        }
        const int dtypeInt = static_cast<int>(params.dtype);
        if (dtypeInt < 0 || dtypeInt > 2) {
            throw std::invalid_argument("Unsupported output data type");
        }
        if (params.dtype != DataType::FLOAT32) {
            if (!(params.scale > 0.0f) || !std::isfinite(params.scale)) {
                throw std::invalid_argument("Invalid quantization scale");
            }
        }

        int d1 = 0;
        int d2 = 0;
        decodedShape(params.shape, params.rank, d1, d2);

        const int channels = outputChannels(params.family, params.classCount);
        const int actualChannels = (params.layout == Layout::ROWS) ? d2 : d1;
        const int count = (params.layout == Layout::ROWS) ? d1 : d2;
        if (actualChannels != channels || count <= 0 ||
            static_cast<size_t>(count) * static_cast<size_t>(channels) != params.dataElements) {
            throw std::invalid_argument("Output shape does not match selected family/layout/classes");
        }

        if (params.dtype != DataType::FLOAT32) {
            prepareQuantization(params.dtype, params.scale, params.zeroPoint);
        }

        if (params.family == Family::YOLO26_END2END) {
            ensureCapacity(count, params.classCount);
            const int retained = decodeEndToEnd(params, count, outBoxes);
            const auto done = Clock::now();
            return DecodeResult{
                retained,
                retained,
                0,
                elapsedMs(start, done),
                0.0,
            };
        }

        ensureCapacity(count, params.classCount);

        const int classOffset = (params.family == Family::YOLOV5) ? 5 : 4;
        const bool v5 = (params.family == Family::YOLOV5);
        const float sx = static_cast<float>(params.originalWidth) / static_cast<float>(params.resizedWidth);
        const float sy = static_cast<float>(params.originalHeight) / static_cast<float>(params.resizedHeight);

        int candidates = 0;
        if (params.layout == Layout::CHANNELS) {
            candidates = scanChannelsAndExtract(params, count, channels, classOffset, v5, sx, sy);
        } else {
            candidates = scanRowsAndExtract(params, count, channels, classOffset, v5, sx, sy);
        }

        const auto scanned = Clock::now();

        std::sort(order_.begin(), order_.begin() + candidates);
        std::fill_n(classHeads_.data(), params.classCount, -1);

        int retained = 0;
        int comparisons = 0;
        const float iouThreshold = params.iouThreshold;
        const bool suppressZeroIou = (0.0f > iouThreshold);

        for (int n = 0; n < candidates; ++n) {
            const int candidate = static_cast<int>(order_[n] & 0xffffffffull);
            const int cls = label_[candidate];
            const float lCand = left_[candidate];
            const float tCand = top_[candidate];
            const float rCand = right_[candidate];
            const float bCand = bottom_[candidate];
            const float areaCand = area_[candidate];
            bool suppressed = false;

            for (int slot = classHeads_[cls]; slot != -1; slot = nextKept_[slot]) {
                const int previous = kept_[slot];
                ++comparisons;
                const float iw = std::min(right_[previous], rCand) - std::max(left_[previous], lCand);
                const float ih = std::min(bottom_[previous], bCand) - std::max(top_[previous], tCand);
                if (iw <= 0.0f || ih <= 0.0f) {
                    if (suppressZeroIou) {
                        suppressed = true;
                        break;
                    }
                    continue;
                }
                const float intersection = iw * ih;
                const float unionArea = area_[previous] + areaCand - intersection;
                if ((unionArea > 0.0f ? (intersection / unionArea) : 0.0f) > iouThreshold) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) {
                kept_[retained] = candidate;
                nextKept_[retained] = classHeads_[cls];
                classHeads_[cls] = retained;
                if (++retained == kMaxBoxes) {
                    break;
                }
            }
        }

        for (int n = 0; n < retained; ++n) {
            const int idx = kept_[n];
            float* dst = outBoxes + static_cast<size_t>(n) * 6u;
            dst[0] = left_[idx];
            dst[1] = top_[idx];
            dst[2] = right_[idx];
            dst[3] = bottom_[idx];
            dst[4] = score_[idx];
            dst[5] = static_cast<float>(label_[idx]);
        }

        const auto finished = Clock::now();
        return DecodeResult{
            retained,
            candidates,
            comparisons,
            elapsedMs(start, scanned),
            elapsedMs(scanned, finished),
        };
    }

private:
    static constexpr float kMinProb = -0.01f;
    static constexpr float kMaxProb = 1.01f;

    std::vector<float> bestScore_;
    std::vector<float> objectness_;
    std::vector<int32_t> bestClass_;
    std::vector<int8_t> bestRawS8_;
    std::vector<uint8_t> bestRawU8_;
    std::vector<uint8_t> bestClassU8_;
    std::vector<uint16_t> bestClassU16_;
    std::vector<int32_t> activeIdx_;

    std::vector<float> left_;
    std::vector<float> top_;
    std::vector<float> right_;
    std::vector<float> bottom_;
    std::vector<float> area_;
    std::vector<float> score_;
    std::vector<int32_t> label_;
    std::vector<uint64_t> order_;
    std::vector<int32_t> classHeads_;
    std::array<int32_t, kMaxBoxes> kept_{};
    std::array<int32_t, kMaxBoxes> nextKept_{};

    std::array<float, 256> quantLut_{};
    bool quantReady_ = false;
    DataType quantDtype_ = DataType::FLOAT32;
    float quantScale_ = 0.0f;
    int quantZero_ = 0;
    bool lutStrictlyIncreasing_ = false;
    bool allValidProb_ = false;
    int minValidIdx_ = 256;
    int maxValidIdx_ = -1;

    static double elapsedMs(std::chrono::steady_clock::time_point a,
                            std::chrono::steady_clock::time_point b) noexcept {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    static int outputChannels(Family family, int classes) noexcept {
        return (family == Family::YOLO26_END2END)
                   ? 6
                   : (classes + ((family == Family::YOLOV5) ? 5 : 4));
    }

    static void decodedShape(const int shape[4], int rank, int& d1, int& d2) {
        if (rank == 4 && shape[0] == 1) {
            if (shape[1] == 1) {
                d1 = shape[2];
                d2 = shape[3];
                return;
            }
            if (shape[3] == 1) {
                d1 = shape[1];
                d2 = shape[2];
                return;
            }
        }
        if (rank == 3 && shape[0] == 1) {
            d1 = shape[1];
            d2 = shape[2];
            return;
        }
        throw std::invalid_argument("Expected [1,N,C]/[1,C,N], optionally padded to rank 4");
    }

    static inline void checkProbability(float p) {
        if (!(p >= kMinProb && p <= kMaxProb)) {
            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
        }
    }

    static inline float clampCoord(float x, int limit) noexcept {
        const float lim = static_cast<float>(limit);
        const float m = (x < lim) ? x : lim;
        return (m > 0.0f) ? m : 0.0f;
    }

    static inline uint64_t makeOrderKey(float confidenceScore, int candidateIndex) noexcept {
        uint32_t bits = 0;
        std::memcpy(&bits, &confidenceScore, sizeof(bits));
        const int32_t sbits = static_cast<int32_t>(bits);
        const uint32_t mask = (sbits < 0) ? 0x7fffffffu : 0u;
        const uint32_t sortable = bits ^ mask;
        // Flip sign bit of ~sortable so unsigned uint64_t ascending sort equals Java's signed long sort:
        // descending float score (including +0.0f before -0.0f), ascending candidate index for ties.
        const uint32_t hi = (~sortable) ^ 0x80000000u;
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint32_t>(candidateIndex);
    }

    void ensureCapacity(int count, int classes) {
        const size_t n = static_cast<size_t>(count);
        if (bestScore_.size() < n) {
            bestScore_.resize(n);
            objectness_.resize(n);
            bestClass_.resize(n);
            bestRawS8_.resize(n);
            bestRawU8_.resize(n);
            bestClassU8_.resize(n);
            bestClassU16_.resize(n);
            activeIdx_.resize(n);
            left_.resize(n);
            top_.resize(n);
            right_.resize(n);
            bottom_.resize(n);
            area_.resize(n);
            score_.resize(n);
            label_.resize(n);
            order_.resize(n);
        }
        if (classHeads_.size() < static_cast<size_t>(classes)) {
            classHeads_.resize(static_cast<size_t>(classes));
        }
    }

    void prepareQuantization(DataType dtype, float scale, int zeroPoint) {
        if (quantReady_ && quantDtype_ == dtype && quantScale_ == scale && quantZero_ == zeroPoint) {
            return;
        }
        quantReady_ = true;
        quantDtype_ = dtype;
        quantScale_ = scale;
        quantZero_ = zeroPoint;
        const bool isUnsigned = (dtype == DataType::UINT8);
        minValidIdx_ = 256;
        maxValidIdx_ = -1;
        lutStrictlyIncreasing_ = true;
        for (int q = 0; q < 256; ++q) {
            const int signedQ = isUnsigned ? q : (q - 128);
            const float v = static_cast<float>(signedQ - zeroPoint) * scale;
            quantLut_[q] = v;
            if (q > 0 && !(v > quantLut_[q - 1])) {
                lutStrictlyIncreasing_ = false;
            }
            if (v >= kMinProb && v <= kMaxProb) {
                if (minValidIdx_ == 256) {
                    minValidIdx_ = q;
                }
                maxValidIdx_ = q;
            }
        }
        allValidProb_ = (minValidIdx_ == 0 && maxValidIdx_ == 255);
    }

    inline float readValue(const DecodeParams& params, size_t index) const noexcept {
        if (params.dtype == DataType::FLOAT32) {
            return static_cast<const float*>(params.data)[index];
        }
        if (params.dtype == DataType::UINT8) {
            return quantLut_[static_cast<const uint8_t*>(params.data)[index]];
        }
        return quantLut_[static_cast<int>(static_cast<const int8_t*>(params.data)[index]) + 128];
    }

    inline void pushCandidate(const DecodeParams& params, int anchorIndex, int channels, int count,
                              float confidenceScore, int cls, float sx, float sy, int& candidates) {
        const size_t base = (params.layout == Layout::ROWS)
                                ? static_cast<size_t>(anchorIndex) * static_cast<size_t>(channels)
                                : static_cast<size_t>(anchorIndex);
        const size_t step = (params.layout == Layout::ROWS) ? 1u : static_cast<size_t>(count);

        float cx = readValue(params, base);
        float cy = readValue(params, base + step);
        float w = readValue(params, base + 2u * step);
        float h = readValue(params, base + 3u * step);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) {
            throw std::invalid_argument("Non-finite model output");
        }
        if (params.normalized) {
            cx *= static_cast<float>(params.inputWidth);
            w *= static_cast<float>(params.inputWidth);
            cy *= static_cast<float>(params.inputHeight);
            h *= static_cast<float>(params.inputHeight);
        }
        if (w <= 0.0f || h <= 0.0f) {
            return;
        }
        const float x1 = clampCoord((cx - w / 2.0f - static_cast<float>(params.padX)) * sx, params.originalWidth);
        const float y1 = clampCoord((cy - h / 2.0f - static_cast<float>(params.padY)) * sy, params.originalHeight);
        const float x2 = clampCoord((cx + w / 2.0f - static_cast<float>(params.padX)) * sx, params.originalWidth);
        const float y2 = clampCoord((cy + h / 2.0f - static_cast<float>(params.padY)) * sy, params.originalHeight);
        if (x2 <= x1 || y2 <= y1) {
            return;
        }
        left_[candidates] = x1;
        top_[candidates] = y1;
        right_[candidates] = x2;
        bottom_[candidates] = y2;
        area_[candidates] = (x2 - x1) * (y2 - y1);
        score_[candidates] = confidenceScore;
        label_[candidates] = cls;
        order_[candidates] = makeOrderKey(confidenceScore, candidates);
        ++candidates;
    }

#if defined(__aarch64__) || defined(__ARM_NEON)
    static inline int8_t horizontalMinS8(int8x16_t v) noexcept {
#if defined(__aarch64__)
        return vminvq_s8(v);
#else
        int8x8_t m = vmin_s8(vget_low_s8(v), vget_high_s8(v));
        m = vpmin_s8(m, m);
        m = vpmin_s8(m, m);
        m = vpmin_s8(m, m);
        return vget_lane_s8(m, 0);
#endif
    }

    static inline int8_t horizontalMaxS8(int8x16_t v) noexcept {
#if defined(__aarch64__)
        return vmaxvq_s8(v);
#else
        int8x8_t m = vmax_s8(vget_low_s8(v), vget_high_s8(v));
        m = vpmax_s8(m, m);
        m = vpmax_s8(m, m);
        m = vpmax_s8(m, m);
        return vget_lane_s8(m, 0);
#endif
    }

    static inline uint8_t horizontalMinU8(uint8x16_t v) noexcept {
#if defined(__aarch64__)
        return vminvq_u8(v);
#else
        uint8x8_t m = vmin_u8(vget_low_u8(v), vget_high_u8(v));
        m = vpmin_u8(m, m);
        m = vpmin_u8(m, m);
        m = vpmin_u8(m, m);
        return vget_lane_u8(m, 0);
#endif
    }

    static inline uint8_t horizontalMaxU8(uint8x16_t v) noexcept {
#if defined(__aarch64__)
        return vmaxvq_u8(v);
#else
        uint8x8_t m = vmax_u8(vget_low_u8(v), vget_high_u8(v));
        m = vpmax_u8(m, m);
        m = vpmax_u8(m, m);
        m = vpmax_u8(m, m);
        return vget_lane_u8(m, 0);
#endif
    }

    static inline uint32_t horizontalMinU32(uint32x4_t v) noexcept {
#if defined(__aarch64__)
        return vminvq_u32(v);
#else
        uint32x2_t m = vmin_u32(vget_low_u32(v), vget_high_u32(v));
        m = vpmin_u32(m, m);
        return vget_lane_u32(m, 0);
#endif
    }
#endif

    // Contiguous full-plane FLOAT32 CHANNELS scan over all [0, count) anchors.
    void scanFloatChannelsFull(const float* data, int count, int classOffset, int classCount) {
        const float* plane0 = data + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
        float* bestOut = bestScore_.data();
        int32_t* clsOut = bestClass_.data();
        std::fill_n(clsOut, count, 0);

#if defined(__aarch64__) || defined(__ARM_NEON)
        const float32x4_t vNeg01 = vdupq_n_f32(kMinProb);
        const float32x4_t vPos101 = vdupq_n_f32(kMaxProb);
        {
            uint32x4_t vAllOk = vdupq_n_u32(0xffffffffu);
            int i = 0;
            for (; i + 4 <= count; i += 4) {
                const float32x4_t v = vld1q_f32(plane0 + i);
                vAllOk = vandq_u32(vAllOk, vandq_u32(vcgeq_f32(v, vNeg01), vcleq_f32(v, vPos101)));
                vst1q_f32(bestOut + i, v);
            }
            if (horizontalMinU32(vAllOk) == 0u) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
            for (; i < count; ++i) {
                const float p = plane0[i];
                checkProbability(p);
                bestOut[i] = p;
            }
        }
        for (int c = 1; c < classCount; ++c) {
            const float* plane = data + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
            const int32x4_t vCls = vdupq_n_s32(c);
            uint32x4_t vAllOk = vdupq_n_u32(0xffffffffu);
            int i = 0;
            for (; i + 4 <= count; i += 4) {
                const float32x4_t v = vld1q_f32(plane + i);
                vAllOk = vandq_u32(vAllOk, vandq_u32(vcgeq_f32(v, vNeg01), vcleq_f32(v, vPos101)));
                const float32x4_t cur = vld1q_f32(bestOut + i);
                const uint32x4_t gt = vcgtq_f32(v, cur);
                vst1q_f32(bestOut + i, vbslq_f32(gt, v, cur));
                const int32x4_t curCls = vld1q_s32(clsOut + i);
                vst1q_s32(clsOut + i, vbslq_s32(gt, vCls, curCls));
            }
            if (horizontalMinU32(vAllOk) == 0u) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
            for (; i < count; ++i) {
                const float p = plane[i];
                checkProbability(p);
                if (p > bestOut[i]) {
                    bestOut[i] = p;
                    clsOut[i] = c;
                }
            }
        }
#else
        for (int i = 0; i < count; ++i) {
            const float p = plane0[i];
            checkProbability(p);
            bestOut[i] = p;
        }
        for (int c = 1; c < classCount; ++c) {
            const float* plane = data + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
            for (int i = 0; i < count; ++i) {
                const float p = plane[i];
                checkProbability(p);
                if (p > bestOut[i]) {
                    bestOut[i] = p;
                    clsOut[i] = c;
                }
            }
        }
#endif
    }

    // Contiguous full-plane INT8 CHANNELS scan over all [0, count) anchors.
    // Populates bestRawS8_ and either bestClassU8_ (classCount <= 256),
    // bestClassU16_ (classCount <= 65536), or bestClass_ (> 65536).
    void scanInt8ChannelsFull(const int8_t* raw, int count, int classOffset, int classCount) {
        if (minValidIdx_ > maxValidIdx_) {
            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
        }
        const int8_t minValid = static_cast<int8_t>(minValidIdx_ - 128);
        const int8_t maxValid = static_cast<int8_t>(maxValidIdx_ - 128);
        const int8_t* plane0 = raw + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
        int8_t* bestOut = bestRawS8_.data();

        // Plane 0: copy and validate range.
        if (allValidProb_) {
            std::memcpy(bestOut, plane0, static_cast<size_t>(count));
        } else {
            int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
            int8x16_t vMin = vdupq_n_s8(127);
            int8x16_t vMax = vdupq_n_s8(-128);
            for (; i + 16 <= count; i += 16) {
                const int8x16_t v = vld1q_s8(plane0 + i);
                vMin = vminq_s8(vMin, v);
                vMax = vmaxq_s8(vMax, v);
                vst1q_s8(bestOut + i, v);
            }
            if (horizontalMinS8(vMin) < minValid || horizontalMaxS8(vMax) > maxValid) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
#endif
            for (; i < count; ++i) {
                const int8_t v = plane0[i];
                if (v < minValid || v > maxValid) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                bestOut[i] = v;
            }
        }

        if (classCount <= 256) {
            uint8_t* clsOut = bestClassU8_.data();
            std::memset(clsOut, 0, static_cast<size_t>(count));
            for (int c = 1; c < classCount; ++c) {
                const int8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                const uint8x16_t vCls = vdupq_n_u8(static_cast<uint8_t>(c));
                if (allValidProb_) {
                    for (; i + 16 <= count; i += 16) {
                        const int8x16_t v = vld1q_s8(plane + i);
                        const int8x16_t cur = vld1q_s8(bestOut + i);
                        const uint8x16_t gt = vcgtq_s8(v, cur);
                        vst1q_s8(bestOut + i, vmaxq_s8(v, cur));
                        const uint8x16_t curCls = vld1q_u8(clsOut + i);
                        vst1q_u8(clsOut + i, vbslq_u8(gt, vCls, curCls));
                    }
                } else {
                    int8x16_t vMin = vdupq_n_s8(127);
                    int8x16_t vMax = vdupq_n_s8(-128);
                    for (; i + 16 <= count; i += 16) {
                        const int8x16_t v = vld1q_s8(plane + i);
                        vMin = vminq_s8(vMin, v);
                        vMax = vmaxq_s8(vMax, v);
                        const int8x16_t cur = vld1q_s8(bestOut + i);
                        const uint8x16_t gt = vcgtq_s8(v, cur);
                        vst1q_s8(bestOut + i, vmaxq_s8(v, cur));
                        const uint8x16_t curCls = vld1q_u8(clsOut + i);
                        vst1q_u8(clsOut + i, vbslq_u8(gt, vCls, curCls));
                    }
                    if (horizontalMinS8(vMin) < minValid || horizontalMaxS8(vMax) > maxValid) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                }
#endif
                for (; i < count; ++i) {
                    const int8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = static_cast<uint8_t>(c);
                    }
                }
            }
        } else if (classCount <= 65536) {
            uint16_t* clsOut = bestClassU16_.data();
            std::fill_n(clsOut, count, static_cast<uint16_t>(0));
            for (int c = 1; c < classCount; ++c) {
                const int8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                const uint16x8_t vCls = vdupq_n_u16(static_cast<uint16_t>(c));
                int8x16_t vMin = vdupq_n_s8(127);
                int8x16_t vMax = vdupq_n_s8(-128);
                for (; i + 16 <= count; i += 16) {
                    const int8x16_t v = vld1q_s8(plane + i);
                    if (!allValidProb_) {
                        vMin = vminq_s8(vMin, v);
                        vMax = vmaxq_s8(vMax, v);
                    }
                    const int8x16_t cur = vld1q_s8(bestOut + i);
                    const uint8x16_t gt = vcgtq_s8(v, cur);
                    vst1q_s8(bestOut + i, vmaxq_s8(v, cur));
                    const uint16x8_t gtLo = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_low_u8(gt))));
                    const uint16x8_t gtHi = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_high_u8(gt))));
                    vst1q_u16(clsOut + i, vbslq_u16(gtLo, vCls, vld1q_u16(clsOut + i)));
                    vst1q_u16(clsOut + i + 8, vbslq_u16(gtHi, vCls, vld1q_u16(clsOut + i + 8)));
                }
                if (!allValidProb_ && (horizontalMinS8(vMin) < minValid || horizontalMaxS8(vMax) > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
#endif
                for (; i < count; ++i) {
                    const int8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = static_cast<uint16_t>(c);
                    }
                }
            }
        } else {
            int32_t* clsOut = bestClass_.data();
            std::fill_n(clsOut, count, 0);
            for (int c = 1; c < classCount; ++c) {
                const int8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int i = 0; i < count; ++i) {
                    const int8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = c;
                    }
                }
            }
        }
    }

    // Contiguous full-plane UINT8 CHANNELS scan over all [0, count) anchors.
    void scanUint8ChannelsFull(const uint8_t* raw, int count, int classOffset, int classCount) {
        if (minValidIdx_ > maxValidIdx_) {
            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
        }
        const uint8_t minValid = static_cast<uint8_t>(minValidIdx_);
        const uint8_t maxValid = static_cast<uint8_t>(maxValidIdx_);
        const uint8_t* plane0 = raw + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
        uint8_t* bestOut = bestRawU8_.data();

        if (allValidProb_) {
            std::memcpy(bestOut, plane0, static_cast<size_t>(count));
        } else {
            int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
            uint8x16_t vMin = vdupq_n_u8(255);
            uint8x16_t vMax = vdupq_n_u8(0);
            for (; i + 16 <= count; i += 16) {
                const uint8x16_t v = vld1q_u8(plane0 + i);
                vMin = vminq_u8(vMin, v);
                vMax = vmaxq_u8(vMax, v);
                vst1q_u8(bestOut + i, v);
            }
            if (horizontalMinU8(vMin) < minValid || horizontalMaxU8(vMax) > maxValid) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
#endif
            for (; i < count; ++i) {
                const uint8_t v = plane0[i];
                if (v < minValid || v > maxValid) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                bestOut[i] = v;
            }
        }

        if (classCount <= 256) {
            uint8_t* clsOut = bestClassU8_.data();
            std::memset(clsOut, 0, static_cast<size_t>(count));
            for (int c = 1; c < classCount; ++c) {
                const uint8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                const uint8x16_t vCls = vdupq_n_u8(static_cast<uint8_t>(c));
                if (allValidProb_) {
                    for (; i + 16 <= count; i += 16) {
                        const uint8x16_t v = vld1q_u8(plane + i);
                        const uint8x16_t cur = vld1q_u8(bestOut + i);
                        const uint8x16_t gt = vcgtq_u8(v, cur);
                        vst1q_u8(bestOut + i, vmaxq_u8(v, cur));
                        const uint8x16_t curCls = vld1q_u8(clsOut + i);
                        vst1q_u8(clsOut + i, vbslq_u8(gt, vCls, curCls));
                    }
                } else {
                    uint8x16_t vMin = vdupq_n_u8(255);
                    uint8x16_t vMax = vdupq_n_u8(0);
                    for (; i + 16 <= count; i += 16) {
                        const uint8x16_t v = vld1q_u8(plane + i);
                        vMin = vminq_u8(vMin, v);
                        vMax = vmaxq_u8(vMax, v);
                        const uint8x16_t cur = vld1q_u8(bestOut + i);
                        const uint8x16_t gt = vcgtq_u8(v, cur);
                        vst1q_u8(bestOut + i, vmaxq_u8(v, cur));
                        const uint8x16_t curCls = vld1q_u8(clsOut + i);
                        vst1q_u8(clsOut + i, vbslq_u8(gt, vCls, curCls));
                    }
                    if (horizontalMinU8(vMin) < minValid || horizontalMaxU8(vMax) > maxValid) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                }
#endif
                for (; i < count; ++i) {
                    const uint8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = static_cast<uint8_t>(c);
                    }
                }
            }
        } else if (classCount <= 65536) {
            uint16_t* clsOut = bestClassU16_.data();
            std::fill_n(clsOut, count, static_cast<uint16_t>(0));
            for (int c = 1; c < classCount; ++c) {
                const uint8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                int i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                const uint16x8_t vCls = vdupq_n_u16(static_cast<uint16_t>(c));
                uint8x16_t vMin = vdupq_n_u8(255);
                uint8x16_t vMax = vdupq_n_u8(0);
                for (; i + 16 <= count; i += 16) {
                    const uint8x16_t v = vld1q_u8(plane + i);
                    if (!allValidProb_) {
                        vMin = vminq_u8(vMin, v);
                        vMax = vmaxq_u8(vMax, v);
                    }
                    const uint8x16_t cur = vld1q_u8(bestOut + i);
                    const uint8x16_t gt = vcgtq_u8(v, cur);
                    vst1q_u8(bestOut + i, vmaxq_u8(v, cur));
                    const uint16x8_t gtLo = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_low_u8(gt))));
                    const uint16x8_t gtHi = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_high_u8(gt))));
                    vst1q_u16(clsOut + i, vbslq_u16(gtLo, vCls, vld1q_u16(clsOut + i)));
                    vst1q_u16(clsOut + i + 8, vbslq_u16(gtHi, vCls, vld1q_u16(clsOut + i + 8)));
                }
                if (!allValidProb_ && (horizontalMinU8(vMin) < minValid || horizontalMaxU8(vMax) > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
#endif
                for (; i < count; ++i) {
                    const uint8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = static_cast<uint16_t>(c);
                    }
                }
            }
        } else {
            int32_t* clsOut = bestClass_.data();
            std::fill_n(clsOut, count, 0);
            for (int c = 1; c < classCount; ++c) {
                const uint8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int i = 0; i < count; ++i) {
                    const uint8_t v = plane[i];
                    if (!allValidProb_ && (v < minValid || v > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (v > bestOut[i]) {
                        bestOut[i] = v;
                        clsOut[i] = c;
                    }
                }
            }
        }
    }

    int bestClassAt(int index, int classCount) const noexcept {
        if (classCount <= 256) return static_cast<int>(bestClassU8_[index]);
        if (classCount <= 65536) return static_cast<int>(bestClassU16_[index]);
        return bestClass_[index];
    }

    int scanChannelsAndExtract(const DecodeParams& params, int count, int channels,
                               int classOffset, bool v5, float sx, float sy) {
        const int classCount = params.classCount;
        const float confidence = params.confidence;
        int candidates = 0;

        if (!v5) {
            if (params.dtype == DataType::FLOAT32) {
                const float* data = static_cast<const float*>(params.data);
                scanFloatChannelsFull(data, count, classOffset, classCount);
                if (1.0f * kMaxProb < confidence) {
                    return 0;
                }
                for (int i = 0; i < count; ++i) {
                    const float confidenceScore = bestScore_[i];
                    if (confidenceScore < confidence) continue;
                    pushCandidate(params, i, channels, count, confidenceScore, bestClass_[i], sx, sy, candidates);
                }
                return candidates;
            }

            if (lutStrictlyIncreasing_) {
                if (params.dtype == DataType::INT8) {
                    scanInt8ChannelsFull(static_cast<const int8_t*>(params.data), count, classOffset, classCount);
                    if (1.0f * kMaxProb < confidence) {
                        return 0;
                    }
                    int minConfIdx = 0;
                    if (std::isfinite(confidence)) {
                        minConfIdx = 256;
                        for (int q = 0; q < 256; ++q) {
                            if (!(quantLut_[q] < confidence)) {
                                minConfIdx = q;
                                break;
                            }
                        }
                        if (minConfIdx == 256) return 0;
                    }
                    const int8_t minConfS8 = static_cast<int8_t>(minConfIdx - 128);
                    const int8_t* bestRaw = bestRawS8_.data();
                    for (int i = 0; i < count; ++i) {
                        if (bestRaw[i] < minConfS8) continue;
                        const float confidenceScore = quantLut_[static_cast<int>(bestRaw[i]) + 128];
                        if (confidenceScore < confidence) continue;
                        pushCandidate(params, i, channels, count, confidenceScore,
                                      bestClassAt(i, classCount), sx, sy, candidates);
                    }
                    return candidates;
                } else {
                    scanUint8ChannelsFull(static_cast<const uint8_t*>(params.data), count, classOffset, classCount);
                    if (1.0f * kMaxProb < confidence) {
                        return 0;
                    }
                    int minConfIdx = 0;
                    if (std::isfinite(confidence)) {
                        minConfIdx = 256;
                        for (int q = 0; q < 256; ++q) {
                            if (!(quantLut_[q] < confidence)) {
                                minConfIdx = q;
                                break;
                            }
                        }
                        if (minConfIdx == 256) return 0;
                    }
                    const uint8_t minConfU8 = static_cast<uint8_t>(minConfIdx);
                    const uint8_t* bestRaw = bestRawU8_.data();
                    for (int i = 0; i < count; ++i) {
                        if (bestRaw[i] < minConfU8) continue;
                        const float confidenceScore = quantLut_[bestRaw[i]];
                        if (confidenceScore < confidence) continue;
                        pushCandidate(params, i, channels, count, confidenceScore,
                                      bestClassAt(i, classCount), sx, sy, candidates);
                    }
                    return candidates;
                }
            }

            // Fallback for degenerate non-strictly-increasing quantization LUT.
            std::fill_n(bestScore_.data(), count, -1.0f);
            std::fill_n(bestClass_.data(), count, 0);
            for (int c = 0; c < classCount; ++c) {
                const size_t base = static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int i = 0; i < count; ++i) {
                    const float p = readValue(params, base + static_cast<size_t>(i));
                    checkProbability(p);
                    if (p > bestScore_[i]) {
                        bestScore_[i] = p;
                        bestClass_[i] = c;
                    }
                }
            }
            if (1.0f * kMaxProb < confidence) return 0;
            for (int i = 0; i < count; ++i) {
                const float confidenceScore = bestScore_[i];
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestClass_[i], sx, sy, candidates);
            }
            return candidates;
        }

        // YOLOv5 CHANNELS path: validate all objectness values and collect surviving anchors.
        int activeCount = 0;
        const size_t objBase = 4u * static_cast<size_t>(count);
        if (params.dtype == DataType::FLOAT32) {
            const float* objPlane = static_cast<const float*>(params.data) + objBase;
            for (int i = 0; i < count; ++i) {
                const float obj = objPlane[i];
                checkProbability(obj);
                objectness_[i] = obj;
                if (!(obj * kMaxProb < confidence)) {
                    activeIdx_[activeCount++] = i;
                }
            }
        } else if (params.dtype == DataType::INT8) {
            if (minValidIdx_ > maxValidIdx_) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
            const int8_t minValid = static_cast<int8_t>(minValidIdx_ - 128);
            const int8_t maxValid = static_cast<int8_t>(maxValidIdx_ - 128);
            const int8_t* objPlane = static_cast<const int8_t*>(params.data) + objBase;
            for (int i = 0; i < count; ++i) {
                const int8_t r = objPlane[i];
                if (!allValidProb_ && (r < minValid || r > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                const float obj = quantLut_[static_cast<int>(r) + 128];
                objectness_[i] = obj;
                if (!(obj * kMaxProb < confidence)) {
                    activeIdx_[activeCount++] = i;
                }
            }
        } else {
            if (minValidIdx_ > maxValidIdx_) {
                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
            }
            const uint8_t minValid = static_cast<uint8_t>(minValidIdx_);
            const uint8_t maxValid = static_cast<uint8_t>(maxValidIdx_);
            const uint8_t* objPlane = static_cast<const uint8_t*>(params.data) + objBase;
            for (int i = 0; i < count; ++i) {
                const uint8_t r = objPlane[i];
                if (!allValidProb_ && (r < minValid || r > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                const float obj = quantLut_[r];
                objectness_[i] = obj;
                if (!(obj * kMaxProb < confidence)) {
                    activeIdx_[activeCount++] = i;
                }
            }
        }

        if (activeCount == 0) {
            return 0;
        }

        // If every anchor survived objectness pruning, use the full contiguous NEON scan.
        if (activeCount == count) {
            if (params.dtype == DataType::FLOAT32) {
                scanFloatChannelsFull(static_cast<const float*>(params.data), count, classOffset, classCount);
                for (int i = 0; i < count; ++i) {
                    const float confidenceScore = objectness_[i] * bestScore_[i];
                    if (confidenceScore < confidence) continue;
                    pushCandidate(params, i, channels, count, confidenceScore, bestClass_[i], sx, sy, candidates);
                }
                return candidates;
            }
            if (lutStrictlyIncreasing_) {
                if (params.dtype == DataType::INT8) {
                    scanInt8ChannelsFull(static_cast<const int8_t*>(params.data), count, classOffset, classCount);
                    for (int i = 0; i < count; ++i) {
                        const float best = quantLut_[static_cast<int>(bestRawS8_[i]) + 128];
                        const float confidenceScore = objectness_[i] * best;
                        if (confidenceScore < confidence) continue;
                        pushCandidate(params, i, channels, count, confidenceScore,
                                      bestClassAt(i, classCount), sx, sy, candidates);
                    }
                    return candidates;
                } else {
                    scanUint8ChannelsFull(static_cast<const uint8_t*>(params.data), count, classOffset, classCount);
                    for (int i = 0; i < count; ++i) {
                        const float best = quantLut_[bestRawU8_[i]];
                        const float confidenceScore = objectness_[i] * best;
                        if (confidenceScore < confidence) continue;
                        pushCandidate(params, i, channels, count, confidenceScore,
                                      bestClassAt(i, classCount), sx, sy, candidates);
                    }
                    return candidates;
                }
            }
        }

        // Sparse scan over surviving YOLOv5 anchors only (exact parity with objectness pruning).
        if (params.dtype == DataType::FLOAT32) {
            const float* data = static_cast<const float*>(params.data);
            const float* plane0 = data + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
            for (int k = 0; k < activeCount; ++k) {
                const float p = plane0[activeIdx_[k]];
                checkProbability(p);
                bestScore_[k] = p;
                bestClass_[k] = 0;
            }
            for (int c = 1; c < classCount; ++c) {
                const float* plane = data + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int k = 0; k < activeCount; ++k) {
                    const float p = plane[activeIdx_[k]];
                    checkProbability(p);
                    if (p > bestScore_[k]) {
                        bestScore_[k] = p;
                        bestClass_[k] = c;
                    }
                }
            }
            for (int k = 0; k < activeCount; ++k) {
                const int i = activeIdx_[k];
                const float confidenceScore = objectness_[i] * bestScore_[k];
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestClass_[k], sx, sy, candidates);
            }
        } else if (lutStrictlyIncreasing_ && params.dtype == DataType::INT8) {
            const int8_t minValid = static_cast<int8_t>(minValidIdx_ - 128);
            const int8_t maxValid = static_cast<int8_t>(maxValidIdx_ - 128);
            const int8_t* raw = static_cast<const int8_t*>(params.data);
            const int8_t* plane0 = raw + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
            for (int k = 0; k < activeCount; ++k) {
                const int8_t r = plane0[activeIdx_[k]];
                if (!allValidProb_ && (r < minValid || r > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                bestRawS8_[k] = r;
                bestClass_[k] = 0;
            }
            for (int c = 1; c < classCount; ++c) {
                const int8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int k = 0; k < activeCount; ++k) {
                    const int8_t r = plane[activeIdx_[k]];
                    if (!allValidProb_ && (r < minValid || r > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (r > bestRawS8_[k]) {
                        bestRawS8_[k] = r;
                        bestClass_[k] = c;
                    }
                }
            }
            for (int k = 0; k < activeCount; ++k) {
                const int i = activeIdx_[k];
                const float confidenceScore = objectness_[i] * quantLut_[static_cast<int>(bestRawS8_[k]) + 128];
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestClass_[k], sx, sy, candidates);
            }
        } else if (lutStrictlyIncreasing_ && params.dtype == DataType::UINT8) {
            const uint8_t minValid = static_cast<uint8_t>(minValidIdx_);
            const uint8_t maxValid = static_cast<uint8_t>(maxValidIdx_);
            const uint8_t* raw = static_cast<const uint8_t*>(params.data);
            const uint8_t* plane0 = raw + static_cast<size_t>(classOffset) * static_cast<size_t>(count);
            for (int k = 0; k < activeCount; ++k) {
                const uint8_t r = plane0[activeIdx_[k]];
                if (!allValidProb_ && (r < minValid || r > maxValid)) {
                    throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                }
                bestRawU8_[k] = r;
                bestClass_[k] = 0;
            }
            for (int c = 1; c < classCount; ++c) {
                const uint8_t* plane = raw + static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int k = 0; k < activeCount; ++k) {
                    const uint8_t r = plane[activeIdx_[k]];
                    if (!allValidProb_ && (r < minValid || r > maxValid)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    if (r > bestRawU8_[k]) {
                        bestRawU8_[k] = r;
                        bestClass_[k] = c;
                    }
                }
            }
            for (int k = 0; k < activeCount; ++k) {
                const int i = activeIdx_[k];
                const float confidenceScore = objectness_[i] * quantLut_[bestRawU8_[k]];
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestClass_[k], sx, sy, candidates);
            }
        } else {
            for (int k = 0; k < activeCount; ++k) {
                bestScore_[k] = -1.0f;
                bestClass_[k] = 0;
            }
            for (int c = 0; c < classCount; ++c) {
                const size_t base = static_cast<size_t>(classOffset + c) * static_cast<size_t>(count);
                for (int k = 0; k < activeCount; ++k) {
                    const float p = readValue(params, base + static_cast<size_t>(activeIdx_[k]));
                    checkProbability(p);
                    if (p > bestScore_[k]) {
                        bestScore_[k] = p;
                        bestClass_[k] = c;
                    }
                }
            }
            for (int k = 0; k < activeCount; ++k) {
                const int i = activeIdx_[k];
                const float confidenceScore = objectness_[i] * bestScore_[k];
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestClass_[k], sx, sy, candidates);
            }
        }
        return candidates;
    }

    int scanRowsAndExtract(const DecodeParams& params, int count, int channels,
                           int classOffset, bool v5, float sx, float sy) {
        const int classCount = params.classCount;
        const float confidence = params.confidence;
        int candidates = 0;

        if (params.dtype == DataType::FLOAT32) {
            const float* data = static_cast<const float*>(params.data);
#if defined(__aarch64__) || defined(__ARM_NEON)
            const float32x4_t vNeg01 = vdupq_n_f32(kMinProb);
            const float32x4_t vPos101 = vdupq_n_f32(kMaxProb);
            static constexpr int32_t kInitIdx[4] = {0, 1, 2, 3};
            const int32x4_t vInitCls = vld1q_s32(kInitIdx);
            const int32x4_t vFour = vdupq_n_s32(4);
#endif
            for (int i = 0; i < count; ++i) {
                const float* row = data + static_cast<size_t>(i) * static_cast<size_t>(channels);
                const float obj = v5 ? row[4] : 1.0f;
                checkProbability(obj);
                if (obj * kMaxProb < confidence) continue;

                const float* clsPtr = row + classOffset;
                float best = -1.0f;
                int bestCls = 0;
                int c = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                if (classCount >= 4) {
                    float32x4_t vBest = vld1q_f32(clsPtr);
                    uint32x4_t vAllOk = vandq_u32(vcgeq_f32(vBest, vNeg01), vcleq_f32(vBest, vPos101));
                    int32x4_t vBestCls = vInitCls;
                    int32x4_t vCls = vaddq_s32(vInitCls, vFour);
                    c = 4;
                    for (; c + 4 <= classCount; c += 4) {
                        const float32x4_t v = vld1q_f32(clsPtr + c);
                        vAllOk = vandq_u32(vAllOk, vandq_u32(vcgeq_f32(v, vNeg01), vcleq_f32(v, vPos101)));
                        const uint32x4_t gt = vcgtq_f32(v, vBest);
                        vBest = vbslq_f32(gt, v, vBest);
                        vBestCls = vbslq_s32(gt, vCls, vBestCls);
                        vCls = vaddq_s32(vCls, vFour);
                    }
                    if (horizontalMinU32(vAllOk) == 0u) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    float bArr[4];
                    int32_t cArr[4];
                    vst1q_f32(bArr, vBest);
                    vst1q_s32(cArr, vBestCls);
                    for (int k = 0; k < 4; ++k) {
                        if (bArr[k] > best || (bArr[k] == best && cArr[k] < bestCls)) {
                            best = bArr[k];
                            bestCls = cArr[k];
                        }
                    }
                }
#endif
                for (; c < classCount; ++c) {
                    const float p = clsPtr[c];
                    checkProbability(p);
                    if (p > best) {
                        best = p;
                        bestCls = c;
                    }
                }
                const float confidenceScore = obj * best;
                if (confidenceScore < confidence) continue;
                pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
            }
            return candidates;
        }

        if (lutStrictlyIncreasing_) {
            int minObjIdx = 0;
            if (v5 && std::isfinite(confidence)) {
                minObjIdx = 256;
                for (int q = 0; q < 256; ++q) {
                    if (!(quantLut_[q] * kMaxProb < confidence)) {
                        minObjIdx = q;
                        break;
                    }
                }
            }

            if (params.dtype == DataType::INT8) {
                if (minValidIdx_ > maxValidIdx_) {
                    if (v5 || !(1.0f * kMaxProb < confidence)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    return 0;
                }
                const int8_t minValid = static_cast<int8_t>(minValidIdx_ - 128);
                const int8_t maxValid = static_cast<int8_t>(maxValidIdx_ - 128);
                const int8_t* data = static_cast<const int8_t*>(params.data);
#if defined(__aarch64__) || defined(__ARM_NEON)
                static constexpr uint8_t kInitU8[16] = {
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
                };
                const uint8x16_t vInitCls = vld1q_u8(kInitU8);
                const uint8x16_t vSixteen = vdupq_n_u8(16);
#endif
                for (int i = 0; i < count; ++i) {
                    const int8_t* row = data + static_cast<size_t>(i) * static_cast<size_t>(channels);
                    float obj = 1.0f;
                    if (v5) {
                        const int8_t rawObj = row[4];
                        if (!allValidProb_ && (rawObj < minValid || rawObj > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        if (std::isfinite(confidence)) {
                            if (static_cast<int>(rawObj) + 128 < minObjIdx) continue;
                        }
                        obj = quantLut_[static_cast<int>(rawObj) + 128];
                        if (obj * kMaxProb < confidence) continue;
                    } else if (1.0f * kMaxProb < confidence) {
                        continue;
                    }

                    const int8_t* clsPtr = row + classOffset;
                    int8_t bestRaw = -128;
                    int bestCls = 0;
                    int c = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                    if (classCount >= 16 && classCount <= 256) {
                        int8x16_t vBest = vld1q_s8(clsPtr);
                        int8x16_t vMin = vBest;
                        int8x16_t vMax = vBest;
                        uint8x16_t vBestCls = vInitCls;
                        uint8x16_t vCls = vaddq_u8(vInitCls, vSixteen);
                        c = 16;
                        for (; c + 16 <= classCount; c += 16) {
                            const int8x16_t v = vld1q_s8(clsPtr + c);
                            if (!allValidProb_) {
                                vMin = vminq_s8(vMin, v);
                                vMax = vmaxq_s8(vMax, v);
                            }
                            const uint8x16_t gt = vcgtq_s8(v, vBest);
                            vBest = vmaxq_s8(v, vBest);
                            vBestCls = vbslq_u8(gt, vCls, vBestCls);
                            vCls = vaddq_u8(vCls, vSixteen);
                        }
                        if (!allValidProb_ &&
                            (horizontalMinS8(vMin) < minValid || horizontalMaxS8(vMax) > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        const int8_t vecMax = horizontalMaxS8(vBest);
                        bool tailWins = false;
                        int8_t tailMax = vecMax;
                        int tailCls = 0;
                        for (; c < classCount; ++c) {
                            const int8_t v = clsPtr[c];
                            if (!allValidProb_ && (v < minValid || v > maxValid)) {
                                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                            }
                            if (v > tailMax) {
                                tailMax = v;
                                tailCls = c;
                                tailWins = true;
                            }
                        }
                        bestRaw = tailWins ? tailMax : vecMax;
                        const float confidenceScore = obj * quantLut_[static_cast<int>(bestRaw) + 128];
                        if (confidenceScore < confidence) continue;
                        if (tailWins) {
                            bestCls = tailCls;
                        } else {
                            int8_t bArr[16];
                            uint8_t cArr[16];
                            vst1q_s8(bArr, vBest);
                            vst1q_u8(cArr, vBestCls);
                            bestCls = 256;
                            for (int k = 0; k < 16; ++k) {
                                if (bArr[k] == vecMax && static_cast<int>(cArr[k]) < bestCls) {
                                    bestCls = static_cast<int>(cArr[k]);
                                }
                            }
                        }
                        pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
                        continue;
                    }
#endif
                    {
                        const int8_t r0 = clsPtr[0];
                        if (!allValidProb_ && (r0 < minValid || r0 > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        bestRaw = r0;
                        bestCls = 0;
                        for (c = 1; c < classCount; ++c) {
                            const int8_t v = clsPtr[c];
                            if (!allValidProb_ && (v < minValid || v > maxValid)) {
                                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                            }
                            if (v > bestRaw) {
                                bestRaw = v;
                                bestCls = c;
                            }
                        }
                    }
                    const float confidenceScore = obj * quantLut_[static_cast<int>(bestRaw) + 128];
                    if (confidenceScore < confidence) continue;
                    pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
                }
                return candidates;
            } else {
                // UINT8 ROWS
                if (minValidIdx_ > maxValidIdx_) {
                    if (v5 || !(1.0f * kMaxProb < confidence)) {
                        throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                    }
                    return 0;
                }
                const uint8_t minValid = static_cast<uint8_t>(minValidIdx_);
                const uint8_t maxValid = static_cast<uint8_t>(maxValidIdx_);
                const uint8_t* data = static_cast<const uint8_t*>(params.data);
#if defined(__aarch64__) || defined(__ARM_NEON)
                static constexpr uint8_t kInitU8[16] = {
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
                };
                const uint8x16_t vInitCls = vld1q_u8(kInitU8);
                const uint8x16_t vSixteen = vdupq_n_u8(16);
#endif
                for (int i = 0; i < count; ++i) {
                    const uint8_t* row = data + static_cast<size_t>(i) * static_cast<size_t>(channels);
                    float obj = 1.0f;
                    if (v5) {
                        const uint8_t rawObj = row[4];
                        if (!allValidProb_ && (rawObj < minValid || rawObj > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        if (std::isfinite(confidence)) {
                            if (static_cast<int>(rawObj) < minObjIdx) continue;
                        }
                        obj = quantLut_[rawObj];
                        if (obj * kMaxProb < confidence) continue;
                    } else if (1.0f * kMaxProb < confidence) {
                        continue;
                    }

                    const uint8_t* clsPtr = row + classOffset;
                    uint8_t bestRaw = 0;
                    int bestCls = 0;
                    int c = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
                    if (classCount >= 16 && classCount <= 256) {
                        uint8x16_t vBest = vld1q_u8(clsPtr);
                        uint8x16_t vMin = vBest;
                        uint8x16_t vMax = vBest;
                        uint8x16_t vBestCls = vInitCls;
                        uint8x16_t vCls = vaddq_u8(vInitCls, vSixteen);
                        c = 16;
                        for (; c + 16 <= classCount; c += 16) {
                            const uint8x16_t v = vld1q_u8(clsPtr + c);
                            if (!allValidProb_) {
                                vMin = vminq_u8(vMin, v);
                                vMax = vmaxq_u8(vMax, v);
                            }
                            const uint8x16_t gt = vcgtq_u8(v, vBest);
                            vBest = vmaxq_u8(v, vBest);
                            vBestCls = vbslq_u8(gt, vCls, vBestCls);
                            vCls = vaddq_u8(vCls, vSixteen);
                        }
                        if (!allValidProb_ &&
                            (horizontalMinU8(vMin) < minValid || horizontalMaxU8(vMax) > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        const uint8_t vecMax = horizontalMaxU8(vBest);
                        bool tailWins = false;
                        uint8_t tailMax = vecMax;
                        int tailCls = 0;
                        for (; c < classCount; ++c) {
                            const uint8_t v = clsPtr[c];
                            if (!allValidProb_ && (v < minValid || v > maxValid)) {
                                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                            }
                            if (v > tailMax) {
                                tailMax = v;
                                tailCls = c;
                                tailWins = true;
                            }
                        }
                        bestRaw = tailWins ? tailMax : vecMax;
                        const float confidenceScore = obj * quantLut_[bestRaw];
                        if (confidenceScore < confidence) continue;
                        if (tailWins) {
                            bestCls = tailCls;
                        } else {
                            uint8_t bArr[16];
                            uint8_t cArr[16];
                            vst1q_u8(bArr, vBest);
                            vst1q_u8(cArr, vBestCls);
                            bestCls = 256;
                            for (int k = 0; k < 16; ++k) {
                                if (bArr[k] == vecMax && static_cast<int>(cArr[k]) < bestCls) {
                                    bestCls = static_cast<int>(cArr[k]);
                                }
                            }
                        }
                        pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
                        continue;
                    }
#endif
                    {
                        const uint8_t r0 = clsPtr[0];
                        if (!allValidProb_ && (r0 < minValid || r0 > maxValid)) {
                            throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                        }
                        bestRaw = r0;
                        bestCls = 0;
                        for (c = 1; c < classCount; ++c) {
                            const uint8_t v = clsPtr[c];
                            if (!allValidProb_ && (v < minValid || v > maxValid)) {
                                throw std::invalid_argument("Expected decoded probabilities; export raw logits with decode");
                            }
                            if (v > bestRaw) {
                                bestRaw = v;
                                bestCls = c;
                            }
                        }
                    }
                    const float confidenceScore = obj * quantLut_[bestRaw];
                    if (confidenceScore < confidence) continue;
                    pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
                }
                return candidates;
            }
        }

        // Degenerate non-strictly-increasing quantization LUT fallback for ROWS.
        for (int i = 0; i < count; ++i) {
            const size_t base = static_cast<size_t>(i) * static_cast<size_t>(channels);
            const float obj = v5 ? readValue(params, base + 4u) : 1.0f;
            checkProbability(obj);
            if (obj * kMaxProb < confidence) continue;
            float best = -1.0f;
            int bestCls = 0;
            for (int c = 0; c < classCount; ++c) {
                const float p = readValue(params, base + static_cast<size_t>(classOffset + c));
                checkProbability(p);
                if (p > best) {
                    best = p;
                    bestCls = c;
                }
            }
            const float confidenceScore = obj * best;
            if (confidenceScore < confidence) continue;
            pushCandidate(params, i, channels, count, confidenceScore, bestCls, sx, sy, candidates);
        }
        return candidates;
    }

    int decodeEndToEnd(const DecodeParams& params, int count, float* outBoxes) {
        const float sx = static_cast<float>(params.originalWidth) / static_cast<float>(params.resizedWidth);
        const float sy = static_cast<float>(params.originalHeight) / static_cast<float>(params.resizedHeight);
        const bool rows = (params.layout == Layout::ROWS);
        auto at = [&](int n, int c) -> float {
            const size_t idx = rows
                                   ? (static_cast<size_t>(n) * 6u + static_cast<size_t>(c))
                                   : (static_cast<size_t>(c) * static_cast<size_t>(count) + static_cast<size_t>(n));
            return readValue(params, idx);
        };

        int nBoxes = 0;
        for (int i = 0; i < count; ++i) {
            const float sc = at(i, 4);
            checkProbability(sc);
            if (sc < params.confidence) continue;

            const float lbl = at(i, 5);
            if (!std::isfinite(lbl) || lbl < -0.5f ||
                lbl >= static_cast<float>(params.classCount) + 0.5f) {
                throw std::invalid_argument("Expected integer YOLO26 class index within class count");
            }
            const int cls = static_cast<int>(std::floor(lbl + 0.5f));
            if (cls < 0 || cls >= params.classCount || std::abs(lbl - static_cast<float>(cls)) > 0.001f) {
                throw std::invalid_argument("Expected integer YOLO26 class index within class count");
            }

            float x1 = at(i, 0);
            float y1 = at(i, 1);
            float x2 = at(i, 2);
            float y2 = at(i, 3);
            if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) {
                throw std::invalid_argument("Non-finite YOLO26 box coordinates");
            }
            if (params.normalized) {
                x1 *= static_cast<float>(params.inputWidth);
                x2 *= static_cast<float>(params.inputWidth);
                y1 *= static_cast<float>(params.inputHeight);
                y2 *= static_cast<float>(params.inputHeight);
            }
            x1 = clampCoord((x1 - static_cast<float>(params.padX)) * sx, params.originalWidth);
            x2 = clampCoord((x2 - static_cast<float>(params.padX)) * sx, params.originalWidth);
            y1 = clampCoord((y1 - static_cast<float>(params.padY)) * sy, params.originalHeight);
            y2 = clampCoord((y2 - static_cast<float>(params.padY)) * sy, params.originalHeight);
            if (x2 > x1 && y2 > y1) {
                left_[nBoxes] = x1;
                top_[nBoxes] = y1;
                right_[nBoxes] = x2;
                bottom_[nBoxes] = y2;
                score_[nBoxes] = sc;
                label_[nBoxes] = cls;
                order_[nBoxes] = makeOrderKey(sc, nBoxes);
                ++nBoxes;
            }
        }

        std::sort(order_.begin(), order_.begin() + nBoxes);
        const int retained = std::min(nBoxes, kMaxBoxes);
        for (int n = 0; n < retained; ++n) {
            const int idx = static_cast<int>(order_[n] & 0xffffffffull);
            float* dst = outBoxes + static_cast<size_t>(n) * 6u;
            dst[0] = left_[idx];
            dst[1] = top_[idx];
            dst[2] = right_[idx];
            dst[3] = bottom_[idx];
            dst[4] = score_[idx];
            dst[5] = static_cast<float>(label_[idx]);
        }
        return retained;
    }
};

}  // namespace fydnn::native_decoder

#endif  // FYDNN_NATIVE_YOLO_DECODER_H
