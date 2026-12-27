package com.fydnn.dimensity;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Arrays;

/** Single decoded output only; raw multi-head output must be decoded at export. */
public final class YoloDecoder {
    public enum Family { YOLOV5, YOLOV8, YOLO26, YOLO26_END2END }
    public enum Layout { ROWS, CHANNELS }
    public record Box(float left, float top, float right, float bottom, float score, int cls) {}
    public static int outputChannels(Family family, int classes) {
        if (classes <= 0) throw new IllegalArgumentException("Class count must be positive");
        return family == Family.YOLO26_END2END ? 6 : classes + (family == Family.YOLOV5 ? 5 : 4);
    }
    /** Quantized output stays in its compact readback array; dequantize only accessed elements. */
    public static final class Values {
        private final float[] floats;
        private final byte[] bytes;
        private final float scale;
        private final int zero;
        private final boolean unsigned;
        private Values(float[] floats, byte[] bytes, float scale, int zero, boolean unsigned) {
            this.floats=floats; this.bytes=bytes; this.scale=scale; this.zero=zero; this.unsigned=unsigned;
        }
        public static Values floats(float[] data) { return new Values(data,null,0,0,false); }
        public static Values quantized(byte[] data, float scale, int zero, boolean unsigned) {
            if (!(scale > 0) || !Float.isFinite(scale)) throw new IllegalArgumentException("Invalid quantization scale");
            return new Values(null,data,scale,zero,unsigned);
        }
        int length() { return floats != null ? floats.length : bytes.length; }
        float get(int i) { return floats != null ? floats[i] : ((unsigned ? bytes[i]&255 : bytes[i])-zero)*scale; }
    }
    public static int[] decodedShape(int[] shape) {
        if (shape.length == 4 && shape[0] == 1) {
            if (shape[1] == 1) return new int[]{1, shape[2], shape[3]};
            if (shape[3] == 1) return new int[]{1, shape[1], shape[2]};
        }
        if (shape.length == 3 && shape[0] == 1) return shape.clone();
        throw new IllegalArgumentException("Expected [1,N,C]/[1,C,N], optionally padded to rank 4");
    }
    public static List<Box> decode(float[] data, int[] shape, Family family, Layout layout,
            int classCount, boolean normalized, int inputWidth, int inputHeight,
            int originalWidth, int originalHeight, int resizedWidth, int resizedHeight,
            int padX, int padY, float confidence, float iouThreshold) {
        return decode(Values.floats(data),shape,family,layout,classCount,normalized,inputWidth,inputHeight,
                originalWidth,originalHeight,resizedWidth,resizedHeight,padX,padY,confidence,iouThreshold);
    }
    public static List<Box> decode(Values data, int[] shape, Family family, Layout layout,
            int classCount, boolean normalized, int inputWidth, int inputHeight,
            int originalWidth, int originalHeight, int resizedWidth, int resizedHeight,
            int padX, int padY, float confidence, float iouThreshold) {
        return new Workspace().decode(data,shape,family,layout,classCount,normalized,inputWidth,inputHeight,
                originalWidth,originalHeight,resizedWidth,resizedHeight,padX,padY,confidence,iouThreshold);
    }
    /** One workspace per serial detector; mutable scratch never escapes to the renderer. */
    public static final class Workspace {
        private float[] bestScore = new float[0], objectness = new float[0], left = new float[0], top = new float[0],
                right = new float[0], bottom = new float[0], area = new float[0], score = new float[0];
        private int[] bestClass = new int[0], bestRaw = new int[0], active = new int[0], label = new int[0];
        private final int[] kept = new int[300], nextKept = new int[300];
        private int[] classHeads = new int[0];
        private long[] order = new long[0];
        private final float[] quantized = new float[256];
        private float quantScale;
        private int quantZero;
        private boolean quantUnsigned;
        private boolean quantAllValidProb;
        private boolean quantStrictlyIncreasing;
        private int quantMinValidRaw, quantMaxValidRaw;
        private double scanMs, nmsMs;
        private int candidateCount, comparisonCount;
        public double scanMs() { return scanMs; }
        public double nmsMs() { return nmsMs; }
        public int candidates() { return candidateCount; }
        public int comparisons() { return comparisonCount; }
        private void capacity(int count, int classes) {
            if (bestScore.length < count) {
                bestScore = new float[count]; objectness = new float[count];
                bestClass = new int[count]; bestRaw = new int[count]; active = new int[count];
                left = new float[count]; top = new float[count]; right = new float[count]; bottom = new float[count];
                area = new float[count]; score = new float[count]; label = new int[count]; order = new long[count];
            }
            if (classHeads.length < classes) classHeads = new int[classes];
        }
        private void quantization(Values data) {
            if (data.bytes == null || (quantScale == data.scale && quantZero == data.zero && quantUnsigned == data.unsigned)) return;
            quantScale = data.scale; quantZero = data.zero; quantUnsigned = data.unsigned;
            final float[] lut = quantized;
            int minRaw = Integer.MAX_VALUE, maxRaw = Integer.MIN_VALUE;
            boolean strict = true;
            if (quantUnsigned) {
                for (int q = 0; q < 256; q++) {
                    float v = (q - quantZero) * quantScale;
                    lut[q] = v;
                    if (q > 0 && !(v > lut[q - 1])) strict = false;
                    if (v >= -0.01f && v <= 1.01f) {
                        if (q < minRaw) minRaw = q;
                        if (q > maxRaw) maxRaw = q;
                    }
                }
            } else {
                for (int idx = 0; idx < 256; idx++) {
                    int q = idx - 128;
                    float v = (q - quantZero) * quantScale;
                    lut[idx] = v;
                    if (idx > 0 && !(v > lut[idx - 1])) strict = false;
                    if (v >= -0.01f && v <= 1.01f) {
                        if (q < minRaw) minRaw = q;
                        if (q > maxRaw) maxRaw = q;
                    }
                }
            }
            quantStrictlyIncreasing = strict;
            quantMinValidRaw = minRaw;
            quantMaxValidRaw = maxRaw;
            quantAllValidProb = strict && lut[0] >= -0.01f && lut[255] <= 1.01f;
        }
        private int minScoreRaw(float confidence) {
            if (Float.isNaN(confidence)) return Integer.MIN_VALUE;
            final float[] lut = quantized;
            final int offset = quantUnsigned ? 0 : -128;
            for (int idx = 0; idx < 256; idx++) {
                if (!(lut[idx] < confidence)) return idx + offset;
            }
            return Integer.MAX_VALUE;
        }
        private int minObjectnessRaw(float confidence) {
            if (Float.isNaN(confidence)) return Integer.MIN_VALUE;
            final float[] lut = quantized;
            final int offset = quantUnsigned ? 0 : -128;
            for (int idx = 0; idx < 256; idx++) {
                if (!(lut[idx] * 1.01f < confidence)) return idx + offset;
            }
            return Integer.MAX_VALUE;
        }
        private int addCandidate(float cx, float cy, float w, float h, float confidenceScore, int cls,
                                 boolean normalized, int inputWidth, int inputHeight,
                                 int originalWidth, int originalHeight, int padX, int padY,
                                 float sx, float sy, int candidates) {
            if (!Float.isFinite(cx) || !Float.isFinite(cy) || !Float.isFinite(w) || !Float.isFinite(h))
                throw new IllegalArgumentException("Non-finite model output");
            if (normalized) { cx *= inputWidth; w *= inputWidth; cy *= inputHeight; h *= inputHeight; }
            if (w <= 0f || h <= 0f) return candidates;
            float x1 = clamp((cx - w / 2f - padX) * sx, originalWidth);
            float y1 = clamp((cy - h / 2f - padY) * sy, originalHeight);
            float x2 = clamp((cx + w / 2f - padX) * sx, originalWidth);
            float y2 = clamp((cy + h / 2f - padY) * sy, originalHeight);
            if (!(x2 > x1 && y2 > y1)) return candidates;
            left[candidates] = x1; top[candidates] = y1; right[candidates] = x2; bottom[candidates] = y2;
            area[candidates] = (x2 - x1) * (y2 - y1);
            score[candidates] = confidenceScore; label[candidates] = cls;
            int bits = Float.floatToIntBits(confidenceScore), sortable = bits ^ ((bits >> 31) & 0x7fffffff);
            // JDK primitive sort, descending score and stable original index for ties.
            order[candidates] = ((long) ~sortable << 32) | (candidates & 0xffffffffL);
            return candidates + 1;
        }
        private int scanChannelsQuantizedNoObj(byte[] raw, int count, int classCount, float confidence,
                                               boolean normalized, int inputWidth, int inputHeight,
                                               int originalWidth, int originalHeight, int padX, int padY,
                                               float sx, float sy) {
            if (1.01f < confidence) return 0;
            final int[] bestRaw = this.bestRaw, bestClass = this.bestClass;
            final float[] lut = this.quantized;
            final boolean unsigned = quantUnsigned, allValid = quantAllValidProb;
            final int minValid = quantMinValidRaw, maxValid = quantMaxValidRaw;
            final int base0 = 4 * count;
            // Class planes are contiguous. Scan raw integers directly; dequantize only surviving anchors.
            if (!unsigned) {
                if (allValid) {
                    for (int i = 0; i < count; i++) { bestRaw[i] = raw[base0 + i]; bestClass[i] = 0; }
                    for (int c = 1; c < classCount; c++) {
                        int base = (4 + c) * count;
                        for (int i = 0; i < count; i++) {
                            int q = raw[base + i];
                            if (q > bestRaw[i]) { bestRaw[i] = q; bestClass[i] = c; }
                        }
                    }
                } else {
                    for (int i = 0; i < count; i++) {
                        int q = raw[base0 + i];
                        if (q < minValid || q > maxValid) throwInvalidProbability();
                        bestRaw[i] = q; bestClass[i] = 0;
                    }
                    for (int c = 1; c < classCount; c++) {
                        int base = (4 + c) * count;
                        for (int i = 0; i < count; i++) {
                            int q = raw[base + i];
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestRaw[i]) { bestRaw[i] = q; bestClass[i] = c; }
                        }
                    }
                }
            } else {
                if (allValid) {
                    for (int i = 0; i < count; i++) { bestRaw[i] = raw[base0 + i] & 0xFF; bestClass[i] = 0; }
                    for (int c = 1; c < classCount; c++) {
                        int base = (4 + c) * count;
                        for (int i = 0; i < count; i++) {
                            int q = raw[base + i] & 0xFF;
                            if (q > bestRaw[i]) { bestRaw[i] = q; bestClass[i] = c; }
                        }
                    }
                } else {
                    for (int i = 0; i < count; i++) {
                        int q = raw[base0 + i] & 0xFF;
                        if (q < minValid || q > maxValid) throwInvalidProbability();
                        bestRaw[i] = q; bestClass[i] = 0;
                    }
                    for (int c = 1; c < classCount; c++) {
                        int base = (4 + c) * count;
                        for (int i = 0; i < count; i++) {
                            int q = raw[base + i] & 0xFF;
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestRaw[i]) { bestRaw[i] = q; bestClass[i] = c; }
                        }
                    }
                }
            }
            final int minScore = minScoreRaw(confidence);
            final int count2 = count * 2, count3 = count * 3;
            int candidates = 0;
            if (!unsigned) {
                for (int i = 0; i < count; i++) {
                    int q = bestRaw[i];
                    if (q < minScore) continue;
                    candidates = addCandidate(
                            lut[raw[i] + 128], lut[raw[i + count] + 128],
                            lut[raw[i + count2] + 128], lut[raw[i + count3] + 128],
                            lut[q + 128], bestClass[i], normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            } else {
                for (int i = 0; i < count; i++) {
                    int q = bestRaw[i];
                    if (q < minScore) continue;
                    candidates = addCandidate(
                            lut[raw[i] & 0xFF], lut[raw[i + count] & 0xFF],
                            lut[raw[i + count2] & 0xFF], lut[raw[i + count3] & 0xFF],
                            lut[q], bestClass[i], normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            }
            return candidates;
        }
        private int scanChannelsQuantizedV5(byte[] raw, int count, int classCount, float confidence,
                                            boolean normalized, int inputWidth, int inputHeight,
                                            int originalWidth, int originalHeight, int padX, int padY,
                                            float sx, float sy) {
            final int[] bestRaw = this.bestRaw, bestClass = this.bestClass, active = this.active;
            final float[] objectness = this.objectness, lut = this.quantized;
            final boolean unsigned = quantUnsigned, allValid = quantAllValidProb;
            final int minValid = quantMinValidRaw, maxValid = quantMaxValidRaw;
            final int minObj = minObjectnessRaw(confidence);
            final int objBase = 4 * count, base0 = 5 * count;
            int activeCount = 0;
            if (!unsigned) {
                for (int i = 0; i < count; i++) {
                    int q = raw[objBase + i];
                    if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                    if (q >= minObj) { objectness[activeCount] = lut[q + 128]; active[activeCount++] = i; }
                }
                if (activeCount == 0) return 0;
                for (int a = 0; a < activeCount; a++) {
                    int q = raw[base0 + active[a]];
                    if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                    bestRaw[a] = q; bestClass[a] = 0;
                }
                for (int c = 1; c < classCount; c++) {
                    int base = (5 + c) * count;
                    for (int a = 0; a < activeCount; a++) {
                        int q = raw[base + active[a]];
                        if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                        if (q > bestRaw[a]) { bestRaw[a] = q; bestClass[a] = c; }
                    }
                }
            } else {
                for (int i = 0; i < count; i++) {
                    int q = raw[objBase + i] & 0xFF;
                    if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                    if (q >= minObj) { objectness[activeCount] = lut[q]; active[activeCount++] = i; }
                }
                if (activeCount == 0) return 0;
                for (int a = 0; a < activeCount; a++) {
                    int q = raw[base0 + active[a]] & 0xFF;
                    if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                    bestRaw[a] = q; bestClass[a] = 0;
                }
                for (int c = 1; c < classCount; c++) {
                    int base = (5 + c) * count;
                    for (int a = 0; a < activeCount; a++) {
                        int q = raw[base + active[a]] & 0xFF;
                        if (!allValid && (q < minValid || q > maxValid)) throwInvalidProbability();
                        if (q > bestRaw[a]) { bestRaw[a] = q; bestClass[a] = c; }
                    }
                }
            }
            final int count2 = count * 2, count3 = count * 3;
            int candidates = 0;
            if (!unsigned) {
                for (int a = 0; a < activeCount; a++) {
                    float confidenceScore = objectness[a] * lut[bestRaw[a] + 128];
                    if (confidenceScore < confidence) continue;
                    int i = active[a];
                    candidates = addCandidate(
                            lut[raw[i] + 128], lut[raw[i + count] + 128],
                            lut[raw[i + count2] + 128], lut[raw[i + count3] + 128],
                            confidenceScore, bestClass[a], normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            } else {
                for (int a = 0; a < activeCount; a++) {
                    float confidenceScore = objectness[a] * lut[bestRaw[a]];
                    if (confidenceScore < confidence) continue;
                    int i = active[a];
                    candidates = addCandidate(
                            lut[raw[i] & 0xFF], lut[raw[i + count] & 0xFF],
                            lut[raw[i + count2] & 0xFF], lut[raw[i + count3] & 0xFF],
                            confidenceScore, bestClass[a], normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            }
            return candidates;
        }
        private int scanChannelsFloatNoObj(float[] values, int count, int classCount, float confidence,
                                           boolean normalized, int inputWidth, int inputHeight,
                                           int originalWidth, int originalHeight, int padX, int padY,
                                           float sx, float sy) {
            if (1.01f < confidence) return 0;
            final float[] bestScore = this.bestScore;
            final int[] bestClass = this.bestClass;
            final int base0 = 4 * count;
            for (int i = 0; i < count; i++) {
                float p = values[base0 + i];
                if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                bestScore[i] = p; bestClass[i] = 0;
            }
            for (int c = 1; c < classCount; c++) {
                int base = (4 + c) * count;
                for (int i = 0; i < count; i++) {
                    float p = values[base + i];
                    if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                    if (p > bestScore[i]) { bestScore[i] = p; bestClass[i] = c; }
                }
            }
            final int count2 = count * 2, count3 = count * 3;
            int candidates = 0;
            for (int i = 0; i < count; i++) {
                float confidenceScore = bestScore[i];
                if (confidenceScore < confidence) continue;
                candidates = addCandidate(values[i], values[i + count], values[i + count2], values[i + count3],
                        confidenceScore, bestClass[i], normalized, inputWidth, inputHeight,
                        originalWidth, originalHeight, padX, padY, sx, sy, candidates);
            }
            return candidates;
        }
        private int scanChannelsFloatV5(float[] values, int count, int classCount, float confidence,
                                        boolean normalized, int inputWidth, int inputHeight,
                                        int originalWidth, int originalHeight, int padX, int padY,
                                        float sx, float sy) {
            final float[] objectness = this.objectness, bestScore = this.bestScore;
            final int[] bestClass = this.bestClass, active = this.active;
            final int objBase = 4 * count, base0 = 5 * count;
            int activeCount = 0;
            for (int i = 0; i < count; i++) {
                float obj = values[objBase + i];
                if (!(obj >= -0.01f && obj <= 1.01f)) throwInvalidProbability();
                if (!(obj * 1.01f < confidence)) { objectness[activeCount] = obj; active[activeCount++] = i; }
            }
            if (activeCount == 0) return 0;
            for (int a = 0; a < activeCount; a++) {
                float p = values[base0 + active[a]];
                if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                bestScore[a] = p; bestClass[a] = 0;
            }
            for (int c = 1; c < classCount; c++) {
                int base = (5 + c) * count;
                for (int a = 0; a < activeCount; a++) {
                    float p = values[base + active[a]];
                    if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                    if (p > bestScore[a]) { bestScore[a] = p; bestClass[a] = c; }
                }
            }
            final int count2 = count * 2, count3 = count * 3;
            int candidates = 0;
            for (int a = 0; a < activeCount; a++) {
                float confidenceScore = objectness[a] * bestScore[a];
                if (confidenceScore < confidence) continue;
                int i = active[a];
                candidates = addCandidate(values[i], values[i + count], values[i + count2], values[i + count3],
                        confidenceScore, bestClass[a], normalized, inputWidth, inputHeight,
                        originalWidth, originalHeight, padX, padY, sx, sy, candidates);
            }
            return candidates;
        }
        private int scanRowsQuantizedV5(byte[] raw, int count, int channels, int classCount, float confidence,
                                        boolean normalized, int inputWidth, int inputHeight,
                                        int originalWidth, int originalHeight, int padX, int padY,
                                        float sx, float sy) {
            final float[] lut = this.quantized;
            final boolean unsigned = quantUnsigned, allValid = quantAllValidProb;
            final int minValid = quantMinValidRaw, maxValid = quantMaxValidRaw;
            final int minObj = minObjectnessRaw(confidence);
            int candidates = 0;
            if (!unsigned) {
                for (int i = 0; i < count; i++) {
                    int base = i * channels;
                    int qObj = raw[base + 4];
                    if (!allValid && (qObj < minValid || qObj > maxValid)) throwInvalidProbability();
                    if (qObj < minObj) continue;
                    int clsBase = base + 5;
                    int bestQ = raw[clsBase];
                    if (!allValid && (bestQ < minValid || bestQ > maxValid)) throwInvalidProbability();
                    int bestC = 0;
                    if (allValid) {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c];
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    } else {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c];
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    }
                    float confidenceScore = lut[qObj + 128] * lut[bestQ + 128];
                    if (confidenceScore < confidence) continue;
                    candidates = addCandidate(
                            lut[raw[base] + 128], lut[raw[base + 1] + 128],
                            lut[raw[base + 2] + 128], lut[raw[base + 3] + 128],
                            confidenceScore, bestC, normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            } else {
                for (int i = 0; i < count; i++) {
                    int base = i * channels;
                    int qObj = raw[base + 4] & 0xFF;
                    if (!allValid && (qObj < minValid || qObj > maxValid)) throwInvalidProbability();
                    if (qObj < minObj) continue;
                    int clsBase = base + 5;
                    int bestQ = raw[clsBase] & 0xFF;
                    if (!allValid && (bestQ < minValid || bestQ > maxValid)) throwInvalidProbability();
                    int bestC = 0;
                    if (allValid) {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c] & 0xFF;
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    } else {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c] & 0xFF;
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    }
                    float confidenceScore = lut[qObj] * lut[bestQ];
                    if (confidenceScore < confidence) continue;
                    candidates = addCandidate(
                            lut[raw[base] & 0xFF], lut[raw[base + 1] & 0xFF],
                            lut[raw[base + 2] & 0xFF], lut[raw[base + 3] & 0xFF],
                            confidenceScore, bestC, normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            }
            return candidates;
        }
        private int scanRowsQuantizedNoObj(byte[] raw, int count, int channels, int classCount, float confidence,
                                           boolean normalized, int inputWidth, int inputHeight,
                                           int originalWidth, int originalHeight, int padX, int padY,
                                           float sx, float sy) {
            if (1.01f < confidence) return 0;
            final float[] lut = this.quantized;
            final boolean unsigned = quantUnsigned, allValid = quantAllValidProb;
            final int minValid = quantMinValidRaw, maxValid = quantMaxValidRaw;
            final int minScore = minScoreRaw(confidence);
            int candidates = 0;
            if (!unsigned) {
                for (int i = 0; i < count; i++) {
                    int base = i * channels;
                    int clsBase = base + 4;
                    int bestQ = raw[clsBase];
                    if (!allValid && (bestQ < minValid || bestQ > maxValid)) throwInvalidProbability();
                    int bestC = 0;
                    if (allValid) {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c];
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    } else {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c];
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    }
                    if (bestQ < minScore) continue;
                    candidates = addCandidate(
                            lut[raw[base] + 128], lut[raw[base + 1] + 128],
                            lut[raw[base + 2] + 128], lut[raw[base + 3] + 128],
                            lut[bestQ + 128], bestC, normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            } else {
                for (int i = 0; i < count; i++) {
                    int base = i * channels;
                    int clsBase = base + 4;
                    int bestQ = raw[clsBase] & 0xFF;
                    if (!allValid && (bestQ < minValid || bestQ > maxValid)) throwInvalidProbability();
                    int bestC = 0;
                    if (allValid) {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c] & 0xFF;
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    } else {
                        for (int c = 1; c < classCount; c++) {
                            int q = raw[clsBase + c] & 0xFF;
                            if (q < minValid || q > maxValid) throwInvalidProbability();
                            if (q > bestQ) { bestQ = q; bestC = c; }
                        }
                    }
                    if (bestQ < minScore) continue;
                    candidates = addCandidate(
                            lut[raw[base] & 0xFF], lut[raw[base + 1] & 0xFF],
                            lut[raw[base + 2] & 0xFF], lut[raw[base + 3] & 0xFF],
                            lut[bestQ], bestC, normalized, inputWidth, inputHeight,
                            originalWidth, originalHeight, padX, padY, sx, sy, candidates);
                }
            }
            return candidates;
        }
        private int scanRowsFloatV5(float[] values, int count, int channels, int classCount, float confidence,
                                    boolean normalized, int inputWidth, int inputHeight,
                                    int originalWidth, int originalHeight, int padX, int padY,
                                    float sx, float sy) {
            int candidates = 0;
            for (int i = 0; i < count; i++) {
                int base = i * channels;
                float obj = values[base + 4];
                if (!(obj >= -0.01f && obj <= 1.01f)) throwInvalidProbability();
                if (obj * 1.01f < confidence) continue;
                int clsBase = base + 5;
                float best = values[clsBase];
                if (!(best >= -0.01f && best <= 1.01f)) throwInvalidProbability();
                int bestC = 0;
                for (int c = 1; c < classCount; c++) {
                    float p = values[clsBase + c];
                    if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                    if (p > best) { best = p; bestC = c; }
                }
                float confidenceScore = obj * best;
                if (confidenceScore < confidence) continue;
                candidates = addCandidate(values[base], values[base + 1], values[base + 2], values[base + 3],
                        confidenceScore, bestC, normalized, inputWidth, inputHeight,
                        originalWidth, originalHeight, padX, padY, sx, sy, candidates);
            }
            return candidates;
        }
        private int scanRowsFloatNoObj(float[] values, int count, int channels, int classCount, float confidence,
                                       boolean normalized, int inputWidth, int inputHeight,
                                       int originalWidth, int originalHeight, int padX, int padY,
                                       float sx, float sy) {
            if (1.01f < confidence) return 0;
            int candidates = 0;
            for (int i = 0; i < count; i++) {
                int base = i * channels;
                int clsBase = base + 4;
                float best = values[clsBase];
                if (!(best >= -0.01f && best <= 1.01f)) throwInvalidProbability();
                int bestC = 0;
                for (int c = 1; c < classCount; c++) {
                    float p = values[clsBase + c];
                    if (!(p >= -0.01f && p <= 1.01f)) throwInvalidProbability();
                    if (p > best) { best = p; bestC = c; }
                }
                if (best < confidence) continue;
                candidates = addCandidate(values[base], values[base + 1], values[base + 2], values[base + 3],
                        best, bestC, normalized, inputWidth, inputHeight,
                        originalWidth, originalHeight, padX, padY, sx, sy, candidates);
            }
            return candidates;
        }
        private int scanQuantizedFallback(byte[] raw, Layout layout, boolean v5, int count, int channels,
                                          int classCount, float confidence, boolean normalized,
                                          int inputWidth, int inputHeight, int originalWidth, int originalHeight,
                                          int padX, int padY, float sx, float sy) {
            final float[] lut = this.quantized;
            final boolean unsigned = quantUnsigned;
            final int classOffset = v5 ? 5 : 4;
            int candidates = 0;
            for (int i = 0; i < count; i++) {
                int base = layout == Layout.ROWS ? i * channels : i;
                int step = layout == Layout.ROWS ? 1 : count;
                float obj = v5 ? lut[unsigned ? raw[base + 4 * step] & 0xFF : raw[base + 4 * step] + 128] : 1f;
                probability(obj);
                if (obj * 1.01f < confidence) continue;
                float best = -1f;
                int bestC = 0;
                for (int c = 0; c < classCount; c++) {
                    int idx = base + (classOffset + c) * step;
                    float p = lut[unsigned ? raw[idx] & 0xFF : raw[idx] + 128];
                    probability(p);
                    if (p > best) { best = p; bestC = c; }
                }
                float confidenceScore = obj * best;
                if (confidenceScore < confidence) continue;
                float cx = lut[unsigned ? raw[base] & 0xFF : raw[base] + 128];
                float cy = lut[unsigned ? raw[base + step] & 0xFF : raw[base + step] + 128];
                float w = lut[unsigned ? raw[base + 2 * step] & 0xFF : raw[base + 2 * step] + 128];
                float h = lut[unsigned ? raw[base + 3 * step] & 0xFF : raw[base + 3 * step] + 128];
                candidates = addCandidate(cx, cy, w, h, confidenceScore, bestC, normalized,
                        inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy, candidates);
            }
            return candidates;
        }
        public List<Box> decode(Values data, int[] shape, Family family, Layout layout, int classCount,
                boolean normalized, int inputWidth, int inputHeight, int originalWidth, int originalHeight,
                int resizedWidth, int resizedHeight, int padX, int padY, float confidence, float iouThreshold) {
            long start = System.nanoTime();
            shape = decodedShape(shape);
            if (shape.length != 3 || shape[0] != 1 || classCount <= 0)
                throw new IllegalArgumentException("Expected [1,N,C] or [1,C,N] and positive class count");
            int channels = outputChannels(family, classCount);
            int actualChannels = layout == Layout.ROWS ? shape[2] : shape[1];
            int count = layout == Layout.ROWS ? shape[1] : shape[2];
            if (actualChannels != channels || count <= 0 || (long) count * channels != data.length())
                throw new IllegalArgumentException("Output shape does not match selected family/layout/classes");
            if (family == Family.YOLO26_END2END) {
                var boxes = endToEnd(data, layout, count, classCount, normalized, inputWidth, inputHeight,
                        originalWidth, originalHeight, resizedWidth, resizedHeight, padX, padY, confidence);
                scanMs = (System.nanoTime() - start) / 1e6; nmsMs = 0; candidateCount = boxes.size(); comparisonCount = 0;
                return boxes;
            }
            capacity(count, classCount); quantization(data);
            final boolean v5 = family == Family.YOLOV5;
            final float sx = (float) originalWidth / resizedWidth, sy = (float) originalHeight / resizedHeight;
            final int candidates;
            if (data.bytes != null) {
                if (!quantStrictlyIncreasing) {
                    candidates = scanQuantizedFallback(data.bytes, layout, v5, count, channels, classCount,
                            confidence, normalized, inputWidth, inputHeight, originalWidth, originalHeight,
                            padX, padY, sx, sy);
                } else if (layout == Layout.CHANNELS) {
                    candidates = v5
                            ? scanChannelsQuantizedV5(data.bytes, count, classCount, confidence, normalized,
                                    inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy)
                            : scanChannelsQuantizedNoObj(data.bytes, count, classCount, confidence, normalized,
                                    inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy);
                } else {
                    candidates = v5
                            ? scanRowsQuantizedV5(data.bytes, count, channels, classCount, confidence, normalized,
                                    inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy)
                            : scanRowsQuantizedNoObj(data.bytes, count, channels, classCount, confidence, normalized,
                                    inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy);
                }
            } else if (layout == Layout.CHANNELS) {
                candidates = v5
                        ? scanChannelsFloatV5(data.floats, count, classCount, confidence, normalized,
                                inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy)
                        : scanChannelsFloatNoObj(data.floats, count, classCount, confidence, normalized,
                                inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy);
            } else {
                candidates = v5
                        ? scanRowsFloatV5(data.floats, count, channels, classCount, confidence, normalized,
                                inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy)
                        : scanRowsFloatNoObj(data.floats, count, channels, classCount, confidence, normalized,
                                inputWidth, inputHeight, originalWidth, originalHeight, padX, padY, sx, sy);
            }
            long scanned = System.nanoTime();
            if (candidates == 0) {
                scanMs = (scanned - start) / 1e6; nmsMs = (System.nanoTime() - scanned) / 1e6;
                candidateCount = 0; comparisonCount = 0;
                return new ArrayList<>(0);
            }
            final float[] left = this.left, top = this.top, right = this.right, bottom = this.bottom, area = this.area;
            final float[] score = this.score;
            final int[] label = this.label, kept = this.kept, nextKept = this.nextKept, classHeads = this.classHeads;
            final long[] order = this.order;
            Arrays.sort(order, 0, candidates); Arrays.fill(classHeads, 0, classCount, -1);
            int retained = 0, comparisons = 0;
            final boolean nonNegativeIou = iouThreshold >= 0f;
            for (int n = 0; n < candidates; n++) {
                int candidate = (int) order[n], cls = label[candidate];
                int slot = classHeads[cls];
                boolean suppressed = false;
                if (slot != -1) {
                    float lCand = left[candidate], tCand = top[candidate];
                    float rCand = right[candidate], bCand = bottom[candidate];
                    float areaCand = area[candidate];
                    if (nonNegativeIou) {
                        for (; slot != -1; slot = nextKept[slot]) {
                            int previous = kept[slot]; comparisons++;
                            float iw = Math.min(right[previous], rCand) - Math.max(left[previous], lCand);
                            if (iw <= 0f) continue;
                            float ih = Math.min(bottom[previous], bCand) - Math.max(top[previous], tCand);
                            if (ih <= 0f) continue;
                            float intersection = iw * ih;
                            float union = area[previous] + areaCand - intersection;
                            if ((union > 0f ? intersection / union : 0f) > iouThreshold) { suppressed = true; break; }
                        }
                    } else {
                        for (; slot != -1; slot = nextKept[slot]) {
                            int previous = kept[slot]; comparisons++;
                            float iw = Math.max(0f, Math.min(right[previous], rCand) - Math.max(left[previous], lCand));
                            float ih = Math.max(0f, Math.min(bottom[previous], bCand) - Math.max(top[previous], tCand));
                            float intersection = iw * ih;
                            float union = area[previous] + areaCand - intersection;
                            if ((union > 0f ? intersection / union : 0f) > iouThreshold) { suppressed = true; break; }
                        }
                    }
                }
                if (!suppressed) {
                    kept[retained] = candidate; nextKept[retained] = classHeads[cls]; classHeads[cls] = retained;
                    if (++retained == 300) break;
                }
            }
            List<Box> result = new ArrayList<>(retained);
            for (int n = 0; n < retained; n++) {
                int i = kept[n]; result.add(new Box(left[i], top[i], right[i], bottom[i], score[i], label[i]));
            }
            scanMs = (scanned - start) / 1e6; nmsMs = (System.nanoTime() - scanned) / 1e6;
            candidateCount = candidates; comparisonCount = comparisons; return result;
        }
    }

    private static void throwInvalidProbability() {
        throw new IllegalArgumentException("Expected decoded probabilities; export raw logits with decode");
    }

    /** YOLO26 one-to-one output is xyxy, score, class-id; no objectness or second NMS. */
    private static List<Box> endToEnd(Values data, Layout layout, int count, int classes,
            boolean normalized, int inputWidth, int inputHeight, int originalWidth, int originalHeight,
            int resizedWidth, int resizedHeight, int padX, int padY, float confidence) {
        List<Box> boxes = new ArrayList<>();
        float sx = (float) originalWidth / resizedWidth, sy = (float) originalHeight / resizedHeight;
        for (int i = 0; i < count; i++) {
            float score = at(data, i, 4, count, 6, layout);
            probability(score);
            if (score < confidence) continue;
            float label = at(data, i, 5, count, 6, layout);
            int cls = Math.round(label);
            if (!Float.isFinite(label) || cls < 0 || cls >= classes || Math.abs(label - cls) > .001f)
                throw new IllegalArgumentException("Expected integer YOLO26 class index within class count");
            float x1 = at(data, i, 0, count, 6, layout), y1 = at(data, i, 1, count, 6, layout);
            float x2 = at(data, i, 2, count, 6, layout), y2 = at(data, i, 3, count, 6, layout);
            if (!Float.isFinite(x1) || !Float.isFinite(y1) || !Float.isFinite(x2) || !Float.isFinite(y2))
                throw new IllegalArgumentException("Non-finite YOLO26 box coordinates");
            if (normalized) { x1 *= inputWidth; x2 *= inputWidth; y1 *= inputHeight; y2 *= inputHeight; }
            x1 = clamp((x1 - padX) * sx, originalWidth); x2 = clamp((x2 - padX) * sx, originalWidth);
            y1 = clamp((y1 - padY) * sy, originalHeight); y2 = clamp((y2 - padY) * sy, originalHeight);
            if (x2 > x1 && y2 > y1) boxes.add(new Box(x1, y1, x2, y2, score, cls));
        }
        boxes.sort(Comparator.comparingDouble(Box::score).reversed());
        return boxes.size() > 300 ? new ArrayList<>(boxes.subList(0, 300)) : boxes;
    }
    private static float at(Values d, int n, int c, int count, int channels, Layout layout) {
        return d.get(layout == Layout.ROWS ? n * channels + c : c * count + n);
    }
    private static void probability(float p) {
        // Ordered comparisons also reject NaN and infinities without Float.isFinite's extra call chain.
        if (!(p >= -0.01f && p <= 1.01f))
            throw new IllegalArgumentException("Expected decoded probabilities; export raw logits with decode");
    }
    private static float clamp(float x, int limit) { return Math.max(0, Math.min(x, limit)); }
    private static float iou(Box a, Box b) {
        float intersection = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left))
                * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
        float union = (a.right - a.left) * (a.bottom - a.top)
                + (b.right - b.left) * (b.bottom - b.top) - intersection;
        return union > 0 ? intersection / union : 0;
    }
}
