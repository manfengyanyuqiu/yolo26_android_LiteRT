// AHardwareBuffer/SSBO camera input adapted from Little-Star888/yolo-tflite-android,
// commit 4340236fa088b406215f14bcbf5926a4cb899025 (Apache-2.0).
// See third_party/yolo-tflite-android/NOTICE and LICENSE.
#include <jni.h>
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <unistd.h>
#include <poll.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "NativeYoloDecoder.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kMaxSlots = 2;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void requireArg(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}
void check(LiteRtStatus s, const char* stage) {
    require(s == kLiteRtStatusOk, std::string(stage) + ": LiteRT status " + std::to_string(s));
}
void glCheck(const char* stage) {
    auto e = glGetError();
    require(e == GL_NO_ERROR, std::string(stage) + ": GL error " + std::to_string(e));
}
void javaError(JNIEnv* env, const std::exception& error,
               const char* className = "java/lang/IllegalStateException") {
    if (env->ExceptionCheck()) return;
    jclass cls = env->FindClass(className);
    if (cls != nullptr) env->ThrowNew(cls, error.what());
}

struct Fd {
    int value;
    explicit Fd(int value) : value(value) {}
    ~Fd() { if (value >= 0) close(value); }
    void wait() {
        if (value < 0) return; // Only constructor's CPU-filled self-check has no fence.
        pollfd p{value, POLLIN, 0};
        int result;
        do { result = poll(&p, 1, 3000); } while (result < 0 && errno == EINTR);
        require(result > 0 && (p.revents & POLLIN) && !(p.revents & (POLLERR | POLLNVAL)),
                "GPU input fence failed or timed out");
    }
};

struct Utf {
    JNIEnv* env;
    jstring string;
    const char* text;
    Utf(JNIEnv* env, jstring string)
        : env(env), string(string), text(env->GetStringUTFChars(string, nullptr)) {
        require(text != nullptr, "String allocation failed");
    }
    ~Utf() { env->ReleaseStringUTFChars(string, text); }
};

struct TensorLock {
    LiteRtTensorBuffer buffer = nullptr;
    void* ptr = nullptr;
    TensorLock(LiteRtTensorBuffer buf, LiteRtTensorBufferLockMode mode, const char* stage)
        : buffer(buf) {
        check(LiteRtLockTensorBuffer(buffer, &ptr, mode), stage);
    }
    ~TensorLock() noexcept {
        if (buffer != nullptr) {
            (void)LiteRtUnlockTensorBuffer(buffer);
        }
    }
    void unlock(const char* stage) {
        if (buffer != nullptr) {
            LiteRtTensorBuffer b = buffer;
            buffer = nullptr;
            check(LiteRtUnlockTensorBuffer(b), stage);
        }
    }
    TensorLock(const TensorLock&) = delete;
    TensorLock& operator=(const TensorLock&) = delete;
};

size_t elements(const LiteRtRankedTensorType& type) {
    size_t n = 1;
    for (unsigned i = 0; i < type.layout.rank; i++) {
        int d = type.layout.dimensions[i];
        require(d > 0 && n <= size_t(std::numeric_limits<int>::max()) / size_t(d),
                "Invalid fixed tensor dimensions");
        n *= size_t(d);
    }
    return n;
}

// Zero-barrier 128-bit uvec4 coalesced compute shaders for Mali-G1-Ultra MC12.
// FLOAT32 (width % 4 == 0): 1 thread processes 4 horizontal pixels (12 floats = 3 uvec4s),
// 1 texelFetch per pixel, zero shared memory/barriers, exact 0-ULP lookup[256] matching Java.
constexpr const char* kFloat32Uvec4ShaderSource = R"(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64, local_size_y = 1) in;
layout(std430, binding = 0) writeonly buffer Output { uvec4 data[]; };
uniform highp sampler2D image;
uniform int width;
uniform int height;
uniform int lookup[256];
uvec3 toRgbBits(vec3 c) {
    ivec3 q = clamp(ivec3(floor(c * 255.0 + 0.5)), 0, 255);
    return uvec3(uint(lookup[q.r]), uint(lookup[q.g]), uint(lookup[q.b]));
}
void main() {
    int groupsX = width >> 2;
    int idx = int(gl_GlobalInvocationID.x);
    int total = groupsX * height;
    if (idx >= total) return;
    int y = idx / groupsX;
    int gx = idx - y * groupsX;
    int x0 = gx << 2;
    int ty = height - 1 - y;
    uvec3 p0 = toRgbBits(texelFetch(image, ivec2(x0,     ty), 0).rgb);
    uvec3 p1 = toRgbBits(texelFetch(image, ivec2(x0 + 1, ty), 0).rgb);
    uvec3 p2 = toRgbBits(texelFetch(image, ivec2(x0 + 2, ty), 0).rgb);
    uvec3 p3 = toRgbBits(texelFetch(image, ivec2(x0 + 3, ty), 0).rgb);
    int base = idx * 3;
    data[base]     = uvec4(p0.r, p0.g, p0.b, p1.r);
    data[base + 1] = uvec4(p1.g, p1.b, p2.r, p2.g);
    data[base + 2] = uvec4(p2.b, p3.r, p3.g, p3.b);
}
)";

// Fallback 2D per-pixel float32 shader for width % 4 != 0.
constexpr const char* kFloat32FallbackShaderSource = R"(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) writeonly buffer Output { uint data[]; };
uniform highp sampler2D image;
uniform int width;
uniform int height;
uniform int lookup[256];
void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= width || y >= height) return;
    vec3 c = texelFetch(image, ivec2(x, height - 1 - y), 0).rgb;
    int base = (y * width + x) * 3;
    data[base]     = uint(lookup[clamp(int(floor(c.r * 255.0 + 0.5)), 0, 255)]);
    data[base + 1] = uint(lookup[clamp(int(floor(c.g * 255.0 + 0.5)), 0, 255)]);
    data[base + 2] = uint(lookup[clamp(int(floor(c.b * 255.0 + 0.5)), 0, 255)]);
}
)";

// Zero-barrier 128-bit uvec4 coalesced quantized shader for width % 16 == 0 (all YOLO 32x sizes).
// 1 thread processes 16 horizontal pixels -> 48 bytes -> 3 uvec4s (12 packed uints),
// 1 texelFetch per pixel, zero shared memory/barriers, exact lookup[256] quantization.
constexpr const char* kQuantUvec4ShaderSource = R"(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64, local_size_y = 1) in;
layout(std430, binding = 0) writeonly buffer Output { uvec4 data[]; };
uniform highp sampler2D image;
uniform int width;
uniform int height;
uniform int lookup[256];
uvec3 qrgb(ivec2 coord) {
    vec3 c = texelFetch(image, coord, 0).rgb;
    ivec3 q = clamp(ivec3(floor(c * 255.0 + 0.5)), 0, 255);
    return uvec3(uint(lookup[q.r]) & 255u, uint(lookup[q.g]) & 255u, uint(lookup[q.b]) & 255u);
}
void main() {
    int groupsX = width >> 4;
    int idx = int(gl_GlobalInvocationID.x);
    int total = groupsX * height;
    if (idx >= total) return;
    int y = idx / groupsX;
    int gx = idx - y * groupsX;
    int x0 = gx << 4;
    int ty = height - 1 - y;
    uvec3 p0  = qrgb(ivec2(x0,      ty)); uvec3 p1  = qrgb(ivec2(x0 + 1,  ty));
    uvec3 p2  = qrgb(ivec2(x0 + 2,  ty)); uvec3 p3  = qrgb(ivec2(x0 + 3,  ty));
    uvec3 p4  = qrgb(ivec2(x0 + 4,  ty)); uvec3 p5  = qrgb(ivec2(x0 + 5,  ty));
    uvec3 p6  = qrgb(ivec2(x0 + 6,  ty)); uvec3 p7  = qrgb(ivec2(x0 + 7,  ty));
    uvec3 p8  = qrgb(ivec2(x0 + 8,  ty)); uvec3 p9  = qrgb(ivec2(x0 + 9,  ty));
    uvec3 p10 = qrgb(ivec2(x0 + 10, ty)); uvec3 p11 = qrgb(ivec2(x0 + 11, ty));
    uvec3 p12 = qrgb(ivec2(x0 + 12, ty)); uvec3 p13 = qrgb(ivec2(x0 + 13, ty));
    uvec3 p14 = qrgb(ivec2(x0 + 14, ty)); uvec3 p15 = qrgb(ivec2(x0 + 15, ty));
    int base = idx * 3;
    data[base] = uvec4(
        p0.r | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u),
        p1.g | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u),
        p2.b | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u),
        p4.r | (p4.g << 8u) | (p4.b << 16u) | (p5.r << 24u));
    data[base + 1] = uvec4(
        p5.g | (p5.b << 8u) | (p6.r << 16u) | (p6.g << 24u),
        p6.b | (p7.r << 8u) | (p7.g << 16u) | (p7.b << 24u),
        p8.r | (p8.g << 8u) | (p8.b << 16u) | (p9.r << 24u),
        p9.g | (p9.b << 8u) | (p10.r << 16u) | (p10.g << 24u));
    data[base + 2] = uvec4(
        p10.b | (p11.r << 8u) | (p11.g << 16u) | (p11.b << 24u),
        p12.r | (p12.g << 8u) | (p12.b << 16u) | (p13.r << 24u),
        p13.g | (p13.b << 8u) | (p14.r << 16u) | (p14.g << 24u),
        p14.b | (p15.r << 8u) | (p15.g << 16u) | (p15.b << 24u));
}
)";

// Fallback 1D packed-word shader for quantized inputs with width % 4 != 0.
constexpr const char* kQuant1DFallbackShaderSource = R"(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64) in;
layout(std430, binding = 0) writeonly buffer Output { uint data[]; };
uniform highp sampler2D image;
uniform int width;
uniform int height;
uniform int lookup[256];
uint channel(int n) {
    int pixel = n / 3;
    vec3 c = texelFetch(image, ivec2(pixel % width, height - 1 - pixel / width), 0).rgb;
    int v = int(floor(c[n % 3] * 255.0 + 0.5));
    return uint(lookup[clamp(v, 0, 255)]) & 255u;
}
void main() {
    int i = int(gl_GlobalInvocationID.x);
    int count = width * height * 3;
    if (i * 4 >= count) return;
    uint packed = 0u;
    for (int j = 0; j < 4; j++) {
        if (i * 4 + j < count) packed |= channel(i * 4 + j) << uint(j * 8);
    }
    data[i] = packed;
}
)";

// Single-pass fused OES letterbox + rotate + 128-bit uvec4 quantized compute shader (width % 16 == 0).
// Samples camera/screen HardwareBuffer directly via samplerExternalOES, skips texture fetches on letterbox pad pixels,
// and eliminates the intermediate 320x320 RGBA FBO pass completely.
constexpr const char* kExtQuantUvec4ShaderSource = R"(#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
precision highp int;
layout(local_size_x = 64, local_size_y = 1) in;
layout(std430, binding = 0) writeonly buffer Output { uvec4 data[]; };
uniform samplerExternalOES extImage;
uniform int width;
uniform int height;
uniform int padX;
uniform int padY;
uniform int rectW;
uniform int rectH;
uniform int rotation;
uniform uint padVal;
uniform int lookup[256];
uvec3 sampleQuant(int x, int y) {
    if (x < padX || x >= padX + rectW || y < padY || y >= padY + rectH) {
        return uvec3(padVal);
    }
    float u = (float(x - padX) + 0.5) / float(rectW);
    float v = (float(y - padY) + 0.5) / float(rectH);
    vec2 uv;
    if (rotation == 90) {
        uv = vec2(v, 1.0 - u);
    } else if (rotation == 180) {
        uv = vec2(1.0 - u, 1.0 - v);
    } else if (rotation == 270) {
        uv = vec2(1.0 - v, u);
    } else {
        uv = vec2(u, v);
    }
    vec3 c = texture(extImage, uv).rgb;
    ivec3 q = clamp(ivec3(floor(c * 255.0 + 0.5)), 0, 255);
    return uvec3(uint(lookup[q.r]) & 255u, uint(lookup[q.g]) & 255u, uint(lookup[q.b]) & 255u);
}
void main() {
    int groupsX = width >> 4;
    int idx = int(gl_GlobalInvocationID.x);
    int total = groupsX * height;
    if (idx >= total) return;
    int y = idx / groupsX;
    int gx = idx - y * groupsX;
    int x0 = gx << 4;
    uvec3 p0  = sampleQuant(x0,      y); uvec3 p1  = sampleQuant(x0 + 1,  y);
    uvec3 p2  = sampleQuant(x0 + 2,  y); uvec3 p3  = sampleQuant(x0 + 3,  y);
    uvec3 p4  = sampleQuant(x0 + 4,  y); uvec3 p5  = sampleQuant(x0 + 5,  y);
    uvec3 p6  = sampleQuant(x0 + 6,  y); uvec3 p7  = sampleQuant(x0 + 7,  y);
    uvec3 p8  = sampleQuant(x0 + 8,  y); uvec3 p9  = sampleQuant(x0 + 9,  y);
    uvec3 p10 = sampleQuant(x0 + 10, y); uvec3 p11 = sampleQuant(x0 + 11, y);
    uvec3 p12 = sampleQuant(x0 + 12, y); uvec3 p13 = sampleQuant(x0 + 13, y);
    uvec3 p14 = sampleQuant(x0 + 14, y); uvec3 p15 = sampleQuant(x0 + 15, y);
    int base = idx * 3;
    data[base] = uvec4(
        p0.r | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u),
        p1.g | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u),
        p2.b | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u),
        p4.r | (p4.g << 8u) | (p4.b << 16u) | (p5.r << 24u));
    data[base + 1] = uvec4(
        p5.g | (p5.b << 8u) | (p6.r << 16u) | (p6.g << 24u),
        p6.b | (p7.r << 8u) | (p7.g << 16u) | (p7.b << 24u),
        p8.r | (p8.g << 8u) | (p8.b << 16u) | (p9.r << 24u),
        p9.g | (p9.b << 8u) | (p10.r << 16u) | (p10.g << 24u));
    data[base + 2] = uvec4(
        p10.b | (p11.r << 8u) | (p11.g << 16u) | (p11.b << 24u),
        p12.r | (p12.g << 8u) | (p12.b << 16u) | (p13.r << 24u),
        p13.g | (p13.b << 8u) | (p14.r << 16u) | (p14.g << 24u),
        p14.b | (p15.r << 8u) | (p15.g << 16u) | (p15.b << 24u));
}
)";

// Single-pass fused OES letterbox + rotate + 128-bit uvec4 float32 compute shader (width % 4 == 0).
constexpr const char* kExtFloat32Uvec4ShaderSource = R"(#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
precision highp int;
layout(local_size_x = 64, local_size_y = 1) in;
layout(std430, binding = 0) writeonly buffer Output { uvec4 data[]; };
uniform samplerExternalOES extImage;
uniform int width;
uniform int height;
uniform int padX;
uniform int padY;
uniform int rectW;
uniform int rectH;
uniform int rotation;
uniform uint padVal;
uniform int lookup[256];
uvec3 sampleBits(int x, int y) {
    if (x < padX || x >= padX + rectW || y < padY || y >= padY + rectH) {
        return uvec3(padVal);
    }
    float u = (float(x - padX) + 0.5) / float(rectW);
    float v = (float(y - padY) + 0.5) / float(rectH);
    vec2 uv;
    if (rotation == 90) {
        uv = vec2(v, 1.0 - u);
    } else if (rotation == 180) {
        uv = vec2(1.0 - u, 1.0 - v);
    } else if (rotation == 270) {
        uv = vec2(1.0 - v, u);
    } else {
        uv = vec2(u, v);
    }
    vec3 c = texture(extImage, uv).rgb;
    ivec3 q = clamp(ivec3(floor(c * 255.0 + 0.5)), 0, 255);
    return uvec3(uint(lookup[q.r]), uint(lookup[q.g]), uint(lookup[q.b]));
}
void main() {
    int groupsX = width >> 2;
    int idx = int(gl_GlobalInvocationID.x);
    int total = groupsX * height;
    if (idx >= total) return;
    int y = idx / groupsX;
    int gx = idx - y * groupsX;
    int x0 = gx << 2;
    uvec3 p0 = sampleBits(x0,     y);
    uvec3 p1 = sampleBits(x0 + 1, y);
    uvec3 p2 = sampleBits(x0 + 2, y);
    uvec3 p3 = sampleBits(x0 + 3, y);
    int base = idx * 3;
    data[base]     = uvec4(p0.r, p0.g, p0.b, p1.r);
    data[base + 1] = uvec4(p1.g, p1.b, p2.r, p2.g);
    data[base + 2] = uvec4(p2.b, p3.r, p3.g, p3.b);
}
)";

struct Session {
    LiteRtEnvironment env = nullptr;
    LiteRtModel model = nullptr;
    LiteRtOptions options = nullptr;
    LiteRtCompiledModel compiled = nullptr;
    LiteRtTensorBuffer inputs[kMaxSlots]{};
    LiteRtTensorBuffer output = nullptr;
    LiteRtRankedTensorType inputType{}, outputType{};
    LiteRtQuantizationPerTensor outputQuant{};
    AHardwareBuffer* ahbs[kMaxSlots]{};
    int slotCount = 1;
    size_t inputSize = 0, outputCount = 0, outputBytes = 0;
    std::string libDir;
    GLuint ssbo[kMaxSlots]{};
    GLuint program = 0;
    GLuint extProgram = 0;
    GLint extLocPadX = -1, extLocPadY = -1, extLocRectW = -1, extLocRectH = -1, extLocRot = -1;
    GLuint dispatchX = 0, dispatchY = 0;
    GLuint extDispatchX = 0;
    EGLDisplay eglDisplay = EGL_NO_DISPLAY;
    PFNEGLCREATESYNCKHRPROC eglCreateSyncKhr = nullptr;
    PFNEGLDESTROYSYNCKHRPROC eglDestroySyncKhr = nullptr;
    PFNEGLDUPNATIVEFENCEFDANDROIDPROC eglDupNativeFenceFdAndroid = nullptr;
    int width = 0, height = 0;
    bool floatInput = false;
    std::vector<uint8_t> cachedOutput;
    fydnn::native_decoder::Workspace decoderWorkspace;

    ~Session() {
        // GL objects are released by the renderer, never from this worker thread.
        if (output) LiteRtDestroyTensorBuffer(output);
        for (int i = 0; i < kMaxSlots; ++i) {
            if (inputs[i]) LiteRtDestroyTensorBuffer(inputs[i]);
            if (ahbs[i]) AHardwareBuffer_release(ahbs[i]);
        }
        if (compiled) LiteRtDestroyCompiledModel(compiled);
        if (options) LiteRtDestroyOptions(options);
        if (model) LiteRtDestroyModel(model);
        if (env) LiteRtDestroyEnvironment(env);
    }

    void validateSlot(int slot) const {
        requireArg(slot >= 0 && slot < slotCount, "Invalid camera input slot");
    }

    void init(const char* path, const char* libraries, int requestedSlots) {
        requireArg(requestedSlots == 1 || requestedSlots == 2, "Camera buffer slots must be 1 or 2");
        slotCount = requestedSlots;
        libDir = libraries;
        LiteRtEnvOption opts[2]{};
        opts[0].tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
        opts[1].tag = kLiteRtEnvOptionTagDispatchLibraryDir;
        for (auto& option : opts) {
            option.value.type = kLiteRtAnyTypeString;
            option.value.str_value = libDir.c_str();
        }
        check(LiteRtCreateEnvironment(2, opts, &env), "camera environment");
        check(LiteRtCreateModelFromFile(env, path, &model), "camera model");
        LiteRtSignature signature;
        LiteRtTensor tensor;
        LiteRtParamIndex count;
        check(LiteRtGetModelSignature(model, 0, &signature), "model signature");
        check(LiteRtGetNumSignatureInputs(signature, &count), "input count");
        require(count == 1, "Expected one camera input");
        check(LiteRtGetNumSignatureOutputs(signature, &count), "output count");
        require(count == 1, "Expected one camera output");
        check(LiteRtGetSignatureInputTensorByIndex(signature, 0, &tensor), "input tensor");
        check(LiteRtGetRankedTensorType(tensor, &inputType), "input type");
        require(inputType.layout.rank == 4 && inputType.layout.dimensions[0] == 1 &&
                    inputType.layout.dimensions[3] == 3,
                "Expected NHWC RGB camera input");
        floatInput = (inputType.element_type == kLiteRtElementTypeFloat32);
        require(floatInput || inputType.element_type == kLiteRtElementTypeInt8 ||
                    inputType.element_type == kLiteRtElementTypeUInt8,
                "Unsupported camera input dtype");
        height = inputType.layout.dimensions[1];
        width = inputType.layout.dimensions[2];
        LiteRtQuantizationPerTensor quant{};
        if (!floatInput) {
            check(LiteRtGetPerTensorQuantization(tensor, &quant), "input quantization");
            require(quant.scale > 0.0f && std::isfinite(quant.scale), "Invalid input quantization scale");
        }
        check(LiteRtGetSignatureOutputTensorByIndex(signature, 0, &tensor), "output tensor");
        check(LiteRtGetRankedTensorType(tensor, &outputType), "output type");
        require(outputType.element_type == kLiteRtElementTypeFloat32 ||
                    outputType.element_type == kLiteRtElementTypeInt8 ||
                    outputType.element_type == kLiteRtElementTypeUInt8,
                "Unsupported output dtype");
        if (outputType.element_type != kLiteRtElementTypeFloat32) {
            check(LiteRtGetPerTensorQuantization(tensor, &outputQuant), "output quantization");
            require(outputQuant.scale > 0.0f && std::isfinite(outputQuant.scale),
                    "Invalid output quantization scale");
            require(outputQuant.zero_point >= std::numeric_limits<int>::min() &&
                        outputQuant.zero_point <= std::numeric_limits<int>::max(),
                    "Invalid output quantization zero point");
        }
        outputCount = elements(outputType);
        outputBytes = outputCount * (outputType.element_type == kLiteRtElementTypeFloat32 ? 4u : 1u);
        cachedOutput.resize(outputBytes);

        check(LiteRtCreateOptions(&options), "camera options");
        check(LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorNpu),
              "camera NPU-only option");
        check(LiteRtCreateCompiledModel(env, model, options, &compiled), "camera NPU compilation");
        // Best-effort high-priority Neuron scheduling hint; ignore unsupported status.
        (void)LiteRtCompiledModelSetDispatchAnnotation(compiled, 0, "priority", "high");

        LiteRtTensorBufferRequirements req;
        check(LiteRtGetCompiledModelInputBufferRequirements(compiled, 0, 0, &req), "input requirements");
        int numTypes;
        check(LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(req, &numTypes),
              "input buffer types");
        bool supportsAhb = false;
        for (int i = 0; i < numTypes; i++) {
            LiteRtTensorBufferType type;
            check(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(req, i, &type),
                  "input buffer type");
            supportsAhb |= (type == kLiteRtTensorBufferTypeAhwb);
        }
        require(supportsAhb, "Neuron does not accept shared AHardwareBuffer input");
        int numStrides;
        const uint32_t* strides;
        check(LiteRtGetTensorBufferRequirementsStrides(req, &numStrides, &strides), "input strides");
        if (numStrides) {
            require(numStrides == int(inputType.layout.rank), "Unexpected camera input strides");
            uint32_t stride = 1;
            for (int i = numStrides - 1; i >= 0; i--) {
                require(strides[i] == stride, "Camera input requires non-dense packing");
                stride *= uint32_t(inputType.layout.dimensions[i]);
            }
        }
        check(LiteRtGetTensorBufferRequirementsBufferSize(req, &inputSize), "input allocation size");
        size_t logical = elements(inputType) * (floatInput ? 4u : 1u);
        require(inputSize >= logical && inputSize <= size_t(std::numeric_limits<int>::max() - 3),
                "Invalid shared input allocation size");

        AHardwareBuffer_Desc desc{};
        desc.width = uint32_t((inputSize + 3u) & ~size_t(3u));
        desc.height = 1;
        desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
        desc.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER |
                     AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY |
                     AHARDWAREBUFFER_USAGE_CPU_READ_RARELY;
        for (int i = 0; i < slotCount; ++i) {
            require(AHardwareBuffer_allocate(&desc, &ahbs[i]) == 0,
                    "Shared camera input allocation failed");
            check(LiteRtCreateTensorBufferFromAhwb(env, &inputType, ahbs[i], 0, nullptr, &inputs[i]),
                  "import shared camera input");
        }

        check(LiteRtGetCompiledModelOutputBufferRequirements(compiled, 0, 0, &req), "output requirements");
        check(LiteRtCreateManagedTensorBufferFromRequirements(env, &outputType, req, &output),
              "camera output allocation");

        {
            TensorLock inputLock(inputs[0], kLiteRtTensorBufferLockModeWrite, "self-check input lock");
            if (floatInput) {
                auto values = static_cast<float*>(inputLock.ptr);
                const size_t n = elements(inputType);
                for (size_t i = 0; i < n; i++) values[i] = 114.0f / 255.0f;
            } else {
                int low = (inputType.element_type == kLiteRtElementTypeInt8) ? -128 : 0;
                int value = std::max(
                    low, std::min(low + 255,
                                  int(std::floor((114.0f / 255.0f) / quant.scale + 0.5f)) +
                                      int(quant.zero_point)));
                std::memset(inputLock.ptr, value & 255, logical);
            }
            inputLock.unlock("self-check input unlock");
        }

        check(LiteRtRunCompiledModel(compiled, 0, 1, &inputs[0], 1, &output),
              "camera NPU first execution");

        bool valid = true;
        {
            TensorLock outputLock(output, kLiteRtTensorBufferLockModeRead, "self-check output lock");
            if (outputType.element_type == kLiteRtElementTypeFloat32) {
                const auto values = static_cast<const float*>(outputLock.ptr);
                for (size_t i = 0; i < outputCount; i++) valid &= std::isfinite(values[i]);
            }
            outputLock.unlock("self-check output unlock");
        }
        require(valid, "Non-finite camera NPU self-check output");
    }

    void releaseGl(bool checkError) {
        // Only cleanup waits for the GL queue; production frames use native fences.
        glFinish();
        if (program) {
            glDeleteProgram(program);
            program = 0;
        }
        if (extProgram) {
            glDeleteProgram(extProgram);
            extProgram = 0;
        }
        extLocPadX = extLocPadY = extLocRectW = extLocRectH = extLocRot = -1;
        extDispatchX = 0;
        for (int i = 0; i < kMaxSlots; ++i) {
            if (ssbo[i]) {
                glDeleteBuffers(1, &ssbo[i]);
                ssbo[i] = 0;
            }
        }
        dispatchX = 0;
        dispatchY = 0;
        eglDisplay = EGL_NO_DISPLAY;
        eglCreateSyncKhr = nullptr;
        eglDestroySyncKhr = nullptr;
        eglDupNativeFenceFdAndroid = nullptr;
        if (checkError) {
            glCheck("camera GL release");
        }
    }

    void createGl(JNIEnv* jni, int w, int h, bool floats, jintArray lut) {
        require(!program && !ssbo[0] && !ssbo[1],
                "Camera GL context was recreated; reopen camera detection");
        require(w == width && h == height && floats == floatInput,
                "Shared camera input metadata mismatch");
        require(lut != nullptr && jni->GetArrayLength(lut) == 256,
                "Expected 256-entry camera lookup table");

        auto getBuffer = reinterpret_cast<PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC>(
            eglGetProcAddress("eglGetNativeClientBufferANDROID"));
        auto storage = reinterpret_cast<PFNGLBUFFERSTORAGEEXTERNALEXTPROC>(
            eglGetProcAddress("glBufferStorageExternalEXT"));
        const char* extensions = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
        require(extensions && std::strstr(extensions, "GL_EXT_external_buffer") &&
                    getBuffer && storage,
                "GPU shared buffer extension unavailable");

        eglCreateSyncKhr = reinterpret_cast<PFNEGLCREATESYNCKHRPROC>(
            eglGetProcAddress("eglCreateSyncKHR"));
        eglDestroySyncKhr = reinterpret_cast<PFNEGLDESTROYSYNCKHRPROC>(
            eglGetProcAddress("eglDestroySyncKHR"));
        eglDupNativeFenceFdAndroid = reinterpret_cast<PFNEGLDUPNATIVEFENCEFDANDROIDPROC>(
            eglGetProcAddress("eglDupNativeFenceFDANDROID"));
        eglDisplay = eglGetCurrentDisplay();
        require(eglCreateSyncKhr && eglDestroySyncKhr && eglDupNativeFenceFdAndroid &&
                    eglDisplay != EGL_NO_DISPLAY,
                "GPU native fence extension unavailable");

        glGenBuffers(slotCount, ssbo);
        const GLsizeiptr alignedSize = static_cast<GLsizeiptr>((inputSize + 3u) & ~size_t(3u));
        for (int i = 0; i < slotCount; ++i) {
            EGLClientBuffer buffer = getBuffer(ahbs[i]);
            require(buffer != nullptr, "AHardwareBuffer to EGL buffer failed");
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo[i]);
            storage(GL_SHADER_STORAGE_BUFFER, 0, alignedSize, buffer,
                    GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_COHERENT_BIT_EXT |
                        GL_MAP_PERSISTENT_BIT_EXT);
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glCheck("shared SSBO storage");

        const char* source = nullptr;
        if (floatInput) {
            if ((width % 4) == 0) {
                source = kFloat32Uvec4ShaderSource;
                const int total = (width / 4) * height;
                dispatchX = static_cast<GLuint>((total + 63) / 64);
                dispatchY = 1;
            } else {
                source = kFloat32FallbackShaderSource;
                dispatchX = static_cast<GLuint>((width + 7) / 8);
                dispatchY = static_cast<GLuint>((height + 7) / 8);
            }
        } else if ((width % 16) == 0) {
            source = kQuantUvec4ShaderSource;
            const int total = (width / 16) * height;
            dispatchX = static_cast<GLuint>((total + 63) / 64);
            dispatchY = 1;
        } else {
            source = kQuant1DFallbackShaderSource;
            const int words = (width * height * 3 + 3) / 4;
            dispatchX = static_cast<GLuint>((words + 63) / 64);
            dispatchY = 1;
        }

        GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[2048]{};
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            glDeleteShader(shader);
            throw std::runtime_error(std::string("Camera compute shader: ") + log);
        }
        program = glCreateProgram();
        glAttachShader(program, shader);
        glLinkProgram(program);
        glDeleteShader(shader);
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[2048]{};
            glGetProgramInfoLog(program, sizeof(log), nullptr, log);
            throw std::runtime_error(std::string("Camera compute program: ") + log);
        }

        jint values[256];
        jni->GetIntArrayRegion(lut, 0, 256, values);
        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "image"), 0);
        glUniform1i(glGetUniformLocation(program, "width"), width);
        glUniform1i(glGetUniformLocation(program, "height"), height);
        glUniform1iv(glGetUniformLocation(program, "lookup[0]"), 256, values);
        glUseProgram(0);
        glCheck("camera compute setup");

        // Best-effort compilation of single-pass fused OES compute shader (zero intermediate FBO).
        const char* extSource = nullptr;
        if (floatInput && (width % 4) == 0) {
            extSource = kExtFloat32Uvec4ShaderSource;
            extDispatchX = static_cast<GLuint>(((width / 4) * height + 63) / 64);
        } else if (!floatInput && (width % 16) == 0) {
            extSource = kExtQuantUvec4ShaderSource;
            extDispatchX = static_cast<GLuint>(((width / 16) * height + 63) / 64);
        }
        if (extSource != nullptr) {
            GLuint extShader = glCreateShader(GL_COMPUTE_SHADER);
            glShaderSource(extShader, 1, &extSource, nullptr);
            glCompileShader(extShader);
            GLint extOk = 0;
            glGetShaderiv(extShader, GL_COMPILE_STATUS, &extOk);
            if (extOk) {
                GLuint prog = glCreateProgram();
                glAttachShader(prog, extShader);
                glLinkProgram(prog);
                glGetProgramiv(prog, GL_LINK_STATUS, &extOk);
                if (extOk) {
                    extProgram = prog;
                    glUseProgram(extProgram);
                    glUniform1i(glGetUniformLocation(extProgram, "extImage"), 0);
                    glUniform1i(glGetUniformLocation(extProgram, "width"), width);
                    glUniform1i(glGetUniformLocation(extProgram, "height"), height);
                    glUniform1ui(glGetUniformLocation(extProgram, "padVal"),
                                 floatInput ? static_cast<GLuint>(values[114])
                                            : (static_cast<GLuint>(values[114]) & 255u));
                    glUniform1iv(glGetUniformLocation(extProgram, "lookup[0]"), 256, values);
                    extLocPadX = glGetUniformLocation(extProgram, "padX");
                    extLocPadY = glGetUniformLocation(extProgram, "padY");
                    extLocRectW = glGetUniformLocation(extProgram, "rectW");
                    extLocRectH = glGetUniformLocation(extProgram, "rectH");
                    extLocRot = glGetUniformLocation(extProgram, "rotation");
                    glUseProgram(0);
                } else {
                    glDeleteProgram(prog);
                }
            }
            glDeleteShader(extShader);
            // Clear any non-fatal GL error from optional extension probe.
            while (glGetError() != GL_NO_ERROR) {}
        }
    }

    int submitExternalSlot(int slot, int oesTexture, int padX, int padY, int rectW, int rectH, int rotation) {
        validateSlot(slot);
        require(ssbo[slot] && extProgram && eglCreateSyncKhr && eglDestroySyncKhr &&
                    eglDupNativeFenceFdAndroid && eglDisplay != EGL_NO_DISPLAY,
                "Fused external OES compute is not ready");
        glUseProgram(extProgram);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, static_cast<GLuint>(oesTexture));
        glUniform1i(extLocPadX, padX);
        glUniform1i(extLocPadY, padY);
        glUniform1i(extLocRectW, rectW);
        glUniform1i(extLocRectH, rectH);
        glUniform1i(extLocRot, rotation);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo[slot]);
        glDispatchCompute(extDispatchX, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
        glUseProgram(0);
        EGLSyncKHR sync = eglCreateSyncKhr(eglDisplay, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
        require(sync != EGL_NO_SYNC_KHR, "GPU native fence creation failed");
        glFlush();
        int fd = eglDupNativeFenceFdAndroid(eglDisplay, sync);
        eglDestroySyncKhr(eglDisplay, sync);
        require(fd >= 0, "GPU native fence export failed");
        return fd;
    }

    int submitSlot(int slot, int texture) {
        validateSlot(slot);
        require(ssbo[slot] && program && eglCreateSyncKhr && eglDestroySyncKhr &&
                    eglDupNativeFenceFdAndroid && eglDisplay != EGL_NO_DISPLAY,
                "Shared camera GL input is not ready");
        glUseProgram(program);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(texture));
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo[slot]);
        glDispatchCompute(dispatchX, dispatchY, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
        glUseProgram(0);
        // Avoid synchronous glGetError() stall on the hot per-frame submit path;
        // strictly validate the native sync fence creation and fd export instead.
        EGLSyncKHR sync = eglCreateSyncKhr(eglDisplay, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
        require(sync != EGL_NO_SYNC_KHR, "GPU native fence creation failed");
        glFlush();
        int fd = eglDupNativeFenceFdAndroid(eglDisplay, sync);
        eglDestroySyncKhr(eglDisplay, sync);
        require(fd >= 0, "GPU native fence export failed");
        return fd;
    }

    fydnn::native_decoder::DataType outputDataType() const {
        if (outputType.element_type == kLiteRtElementTypeFloat32) {
            return fydnn::native_decoder::DataType::FLOAT32;
        }
        if (outputType.element_type == kLiteRtElementTypeInt8) {
            return fydnn::native_decoder::DataType::INT8;
        }
        if (outputType.element_type == kLiteRtElementTypeUInt8) {
            return fydnn::native_decoder::DataType::UINT8;
        }
        throw std::invalid_argument("Unsupported output dtype");
    }
};

Session* session(jlong handle) {
    require(handle != 0, "Camera session is closed");
    return reinterpret_cast<Session*>(handle);
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL Java_com_fydnn_dimensity_NativeCameraSession_create(
    JNIEnv* env, jclass, jstring path, jstring libs, jint bufferSlots) {
    try {
        Utf p(env, path), l(env, libs);
        auto s = std::make_unique<Session>();
        s->init(p.text, l.text, bufferSlots);
        return reinterpret_cast<jlong>(s.release());
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return 0;
    } catch (const std::exception& e) {
        javaError(env, e);
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_createGl(
    JNIEnv* env, jclass, jlong handle, jint w, jint h, jboolean floats, jintArray lut) {
    try {
        auto s = session(handle);
        try {
            s->createGl(env, w, h, floats, lut);
        } catch (...) {
            s->releaseGl(false);
            throw;
        }
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
    } catch (const std::exception& e) {
        javaError(env, e);
    }
}

extern "C" JNIEXPORT jint JNICALL Java_com_fydnn_dimensity_NativeCameraSession_submitSlot(
    JNIEnv* env, jclass, jlong handle, jint slot, jint texture) {
    try {
        return session(handle)->submitSlot(slot, texture);
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return -1;
    } catch (const std::exception& e) {
        javaError(env, e);
        return -1;
    }
}

extern "C" JNIEXPORT jboolean JNICALL Java_com_fydnn_dimensity_NativeCameraSession_hasExternalCompute(
    JNIEnv*, jclass, jlong handle) {
    if (handle == 0) return JNI_FALSE;
    return reinterpret_cast<Session*>(handle)->extProgram != 0 ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jint JNICALL Java_com_fydnn_dimensity_NativeCameraSession_submitExternalSlot(
    JNIEnv* env, jclass, jlong handle, jint slot, jint oesTexture,
    jint padX, jint padY, jint rectW, jint rectH, jint rotation) {
    try {
        return session(handle)->submitExternalSlot(slot, oesTexture, padX, padY, rectW, rectH, rotation);
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return -1;
    } catch (const std::exception& e) {
        javaError(env, e);
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_releaseGl(
    JNIEnv* env, jclass, jlong handle) {
    try {
        session(handle)->releaseGl(true);
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
    } catch (const std::exception& e) {
        javaError(env, e);
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_runSlot(
    JNIEnv* env, jclass, jlong handle, jint slot, jint fence,
    jfloatArray floats, jbyteArray bytes, jdoubleArray timings) {
    Fd fd(fence);
    try {
        auto s = session(handle);
        s->validateSlot(slot);
        require(timings != nullptr && env->GetArrayLength(timings) >= 3,
                "Camera timings buffer too small");
        auto start = Clock::now();
        fd.wait();
        auto ready = Clock::now();
        check(LiteRtRunCompiledModel(s->compiled, 0, 1, &s->inputs[slot], 1, &s->output),
              "shared-input NPU execution");
        auto ran = Clock::now();
        bool isFloat = (s->outputType.element_type == kLiteRtElementTypeFloat32);
        require((isFloat && floats != nullptr && size_t(env->GetArrayLength(floats)) == s->outputCount) ||
                    (!isFloat && bytes != nullptr && size_t(env->GetArrayLength(bytes)) == s->outputCount),
                "Camera output buffer mismatch");
        {
            TensorLock lock(s->output, kLiteRtTensorBufferLockModeRead, "camera output lock");
            if (isFloat) {
                env->SetFloatArrayRegion(floats, 0, jsize(s->outputCount),
                                         static_cast<const float*>(lock.ptr));
            } else {
                env->SetByteArrayRegion(bytes, 0, jsize(s->outputCount),
                                        static_cast<const jbyte*>(lock.ptr));
            }
            lock.unlock("camera output unlock");
        }
        double data[3]{ms(start, ready), ms(ready, ran), ms(ran, Clock::now())};
        env->SetDoubleArrayRegion(timings, 0, 3, data);
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
    } catch (const std::exception& e) {
        javaError(env, e);
    }
}

extern "C" JNIEXPORT jint JNICALL Java_com_fydnn_dimensity_NativeCameraSession_runAndDecodeSlot(
    JNIEnv* env, jclass, jlong handle, jint slot, jint fence,
    jint familyOrdinal, jint layoutOrdinal, jint classes, jboolean normalized,
    jint inputWidth, jint inputHeight, jfloat confidence, jfloat iouThreshold,
    jfloatArray outBoxes, jintArray outStats, jdoubleArray timings) {
    Fd fd(fence);
    try {
        auto s = session(handle);
        s->validateSlot(slot);
        requireArg(familyOrdinal >= 0 && familyOrdinal <= 3, "Invalid YOLO family ordinal");
        requireArg(layoutOrdinal >= 0 && layoutOrdinal <= 1, "Invalid YOLO layout ordinal");
        require(outBoxes != nullptr &&
                    env->GetArrayLength(outBoxes) >= fydnn::native_decoder::Workspace::kMaxBoxes * 6,
                "Decoded box buffer too small");
        require(outStats != nullptr && env->GetArrayLength(outStats) >= 3,
                "Decode stats buffer too small");
        require(timings != nullptr && env->GetArrayLength(timings) >= 6,
                "Camera timings buffer too small");

        auto start = Clock::now();
        fd.wait();
        auto ready = Clock::now();
        check(LiteRtRunCompiledModel(s->compiled, 0, 1, &s->inputs[slot], 1, &s->output),
              "shared-input NPU execution");
        auto ran = Clock::now();

        float localBoxes[fydnn::native_decoder::Workspace::kMaxBoxes * 6];
        fydnn::native_decoder::DecodeResult decoded{};
        Clock::time_point copied;
        Clock::time_point decodedAt;
        {
            // Stream-copy once from uncached NPU DMA-BUF into L1/L2-cached RAM before NEON decode,
            // avoiding 10-20x uncached interconnect stall while still skipping JNI array copies.
            TensorLock lock(s->output, kLiteRtTensorBufferLockModeRead, "camera output lock");
            std::memcpy(s->cachedOutput.data(), lock.ptr, s->outputBytes);
            lock.unlock("camera output unlock");
        }
        copied = Clock::now();

        fydnn::native_decoder::DecodeParams params{};
        params.data = s->cachedOutput.data();
        params.dataElements = s->outputCount;
        params.rank = static_cast<int>(s->outputType.layout.rank);
        for (int i = 0; i < 4; ++i) {
            params.shape[i] = (i < params.rank) ? s->outputType.layout.dimensions[i] : 0;
        }
        params.dtype = s->outputDataType();
        params.scale = s->outputQuant.scale;
        params.zeroPoint = static_cast<int>(s->outputQuant.zero_point);
        params.family = static_cast<fydnn::native_decoder::Family>(familyOrdinal);
        params.layout = static_cast<fydnn::native_decoder::Layout>(layoutOrdinal);
        params.classCount = classes;
        params.normalized = (normalized != JNI_FALSE);
        params.inputWidth = inputWidth;
        params.inputHeight = inputHeight;
        params.originalWidth = inputWidth;
        params.originalHeight = inputHeight;
        params.resizedWidth = inputWidth;
        params.resizedHeight = inputHeight;
        params.padX = 0;
        params.padY = 0;
        params.confidence = confidence;
        params.iouThreshold = iouThreshold;

        decoded = s->decoderWorkspace.decode(params, localBoxes);
        decodedAt = Clock::now();

        if (decoded.retained > 0) {
            env->SetFloatArrayRegion(outBoxes, 0, decoded.retained * 6, localBoxes);
        }
        jint stats[3]{decoded.retained, decoded.candidates, decoded.comparisons};
        env->SetIntArrayRegion(outStats, 0, 3, stats);
        auto done = Clock::now();

        double timingValues[6]{
            ms(start, ready),
            ms(ready, ran),
            ms(ran, copied) + ms(decodedAt, done),
            ms(copied, decodedAt),
            decoded.scanMs,
            decoded.nmsMs,
        };
        env->SetDoubleArrayRegion(timings, 0, 6, timingValues);
        return decoded.retained;
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return 0;
    } catch (const std::exception& e) {
        javaError(env, e);
        return 0;
    }
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_com_fydnn_dimensity_NativeCameraSession_snapshotSlot(
    JNIEnv* env, jclass, jlong handle, jint slot, jint fence) {
    Fd fd(fence);
    try {
        auto s = session(handle);
        s->validateSlot(slot);
        fd.wait();
        size_t count = elements(s->inputType) * (s->floatInput ? 4u : 1u);
        jbyteArray result = env->NewByteArray(jsize(count));
        require(result != nullptr, "Snapshot allocation failed");
        {
            TensorLock lock(s->inputs[slot], kLiteRtTensorBufferLockModeRead,
                            "camera input diagnostic lock");
            env->SetByteArrayRegion(result, 0, jsize(count), static_cast<const jbyte*>(lock.ptr));
            lock.unlock("camera input diagnostic unlock");
        }
        return result;
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return nullptr;
    } catch (const std::exception& e) {
        javaError(env, e);
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_discardFence(
    JNIEnv*, jclass, jint fd) {
    if (fd >= 0) close(fd);
}

extern "C" JNIEXPORT jlong JNICALL Java_com_fydnn_dimensity_NativeCameraSession_bindHardwareBuffer(
    JNIEnv* env, jclass, jint oesTextureId, jobject hardwareBufferObj) {
    try {
        requireArg(hardwareBufferObj != nullptr, "HardwareBuffer is null");
        AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, hardwareBufferObj);
        require(ahb != nullptr, "AHardwareBuffer_fromHardwareBuffer returned null");

        static auto pGetNativeClientBuffer = reinterpret_cast<PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC>(
            eglGetProcAddress("eglGetNativeClientBufferANDROID"));
        static auto pCreateImage = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(
            eglGetProcAddress("eglCreateImageKHR"));
        static auto pImageTargetTexture = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
            eglGetProcAddress("glEGLImageTargetTexture2DOES"));
        require(pGetNativeClientBuffer != nullptr && pCreateImage != nullptr && pImageTargetTexture != nullptr,
                "EGL_ANDROID_image_native_buffer / GL_OES_EGL_image_external unavailable");

        EGLDisplay display = eglGetCurrentDisplay();
        require(display != EGL_NO_DISPLAY, "No current EGL display");
        EGLClientBuffer clientBuffer = pGetNativeClientBuffer(ahb);
        require(clientBuffer != nullptr, "eglGetNativeClientBufferANDROID failed");

        const EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
        EGLImageKHR image = pCreateImage(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, clientBuffer, attrs);
        require(image != EGL_NO_IMAGE_KHR, "eglCreateImageKHR failed");

        glBindTexture(GL_TEXTURE_EXTERNAL_OES, static_cast<GLuint>(oesTextureId));
        pImageTargetTexture(GL_TEXTURE_EXTERNAL_OES, image);
        return reinterpret_cast<jlong>(image);
    } catch (const std::invalid_argument& e) {
        javaError(env, e, "java/lang/IllegalArgumentException");
        return 0;
    } catch (const std::exception& e) {
        javaError(env, e);
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_destroyEglImage(
    JNIEnv*, jclass, jlong imageHandle) {
    if (imageHandle == 0) return;
    static auto pDestroyImage = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(
        eglGetProcAddress("eglDestroyImageKHR"));
    EGLDisplay display = eglGetCurrentDisplay();
    if (pDestroyImage != nullptr && display != EGL_NO_DISPLAY) {
        pDestroyImage(display, reinterpret_cast<EGLImageKHR>(imageHandle));
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_fydnn_dimensity_NativeCameraSession_destroy(
    JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<Session*>(handle);
}
