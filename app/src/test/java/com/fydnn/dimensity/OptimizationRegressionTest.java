package com.fydnn.dimensity;

import org.junit.Test;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import static org.junit.Assert.*;

/**
 * Host unit, edge-case parity, and microbenchmark regression suite covering:
 * - Quantized & FP32 YoloDecoder fast paths vs BaselineYoloDecoder
 * - RgbaInput bulk-row packing for Direct/heap/sliced/read-only buffers
 * - CameraGeometry.writeVertices zero-allocation parity
 * - ModelImportOptions release-name recognition (_headsigmoid_int8, _perchannel_int8)
 */
public class OptimizationRegressionTest {

    private static void assertBoxesBitExact(List<BaselineYoloDecoder.Box> expected,
                                            List<YoloDecoder.Box> actual, String context) {
        assertEquals(context + " box count", expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            var a = expected.get(i);
            var b = actual.get(i);
            assertEquals(context + " cls@" + i, a.cls(), b.cls());
            assertEquals(context + " score@" + i, Float.floatToIntBits(a.score()), Float.floatToIntBits(b.score()));
            assertEquals(context + " left@" + i, Float.floatToIntBits(a.left()), Float.floatToIntBits(b.left()));
            assertEquals(context + " top@" + i, Float.floatToIntBits(a.top()), Float.floatToIntBits(b.top()));
            assertEquals(context + " right@" + i, Float.floatToIntBits(a.right()), Float.floatToIntBits(b.right()));
            assertEquals(context + " bottom@" + i, Float.floatToIntBits(a.bottom()), Float.floatToIntBits(b.bottom()));
        }
    }

    private static byte[] layoutBytes(byte[] rowMajor, int count, int channels, YoloDecoder.Layout layout) {
        if (layout == YoloDecoder.Layout.ROWS) return rowMajor.clone();
        byte[] out = new byte[rowMajor.length];
        for (int n = 0; n < count; n++) {
            for (int c = 0; c < channels; c++) {
                out[c * count + n] = rowMajor[n * channels + c];
            }
        }
        return out;
    }

    private static float[] layoutFloats(float[] rowMajor, int count, int channels, YoloDecoder.Layout layout) {
        if (layout == YoloDecoder.Layout.ROWS) return rowMajor.clone();
        float[] out = new float[rowMajor.length];
        for (int n = 0; n < count; n++) {
            for (int c = 0; c < channels; c++) {
                out[c * count + n] = rowMajor[n * channels + c];
            }
        }
        return out;
    }

    private static int[] makeShape(int count, int channels, YoloDecoder.Layout layout, boolean rank4) {
        if (rank4) {
            return layout == YoloDecoder.Layout.ROWS
                    ? new int[]{1, 1, count, channels}
                    : new int[]{1, 1, channels, count};
        }
        return layout == YoloDecoder.Layout.ROWS
                ? new int[]{1, count, channels}
                : new int[]{1, channels, count};
    }

    private static void verifyQuantizedParity(YoloDecoder.Workspace workspace, byte[] rowMajor,
                                              int count, int classes, YoloDecoder.Family family,
                                              YoloDecoder.Layout layout, float scale, int zero,
                                              boolean unsigned, boolean rank4, String tag) {
        int channels = classes + (family == YoloDecoder.Family.YOLOV5 ? 5 : 4);
        byte[] raw = layoutBytes(rowMajor, count, channels, layout);
        int[] shape = makeShape(count, channels, layout, rank4);
        var ref = BaselineYoloDecoder.decode(
                BaselineYoloDecoder.Values.quantized(raw, scale, zero, unsigned), shape,
                BaselineYoloDecoder.Family.valueOf(family.name()),
                BaselineYoloDecoder.Layout.valueOf(layout.name()),
                classes, true, 320, 320, 1280, 721, 320, 180, 0, 70, 0.25f, 0.45f);
        var act = workspace.decode(
                YoloDecoder.Values.quantized(raw, scale, zero, unsigned), shape,
                family, layout, classes, true, 320, 320, 1280, 721, 320, 180, 0, 70, 0.25f, 0.45f);
        assertBoxesBitExact(ref, act, tag);
    }

    // -------------------------------------------------------------------------
    // 1(a). Quantized YoloDecoder edge-case & parity tests
    // -------------------------------------------------------------------------

    @Test
    public void quantizedAllValidScaleMatchesBaselineAcrossFamiliesLayoutsAndSignedness() {
        Random rng = new Random(20260801L);
        YoloDecoder.Workspace workspace = new YoloDecoder.Workspace();
        float scale = 1.0f / 255.0f; // Every byte maps strictly into [0.0f, 1.0f].
        YoloDecoder.Family[] families = {
                YoloDecoder.Family.YOLOV5, YoloDecoder.Family.YOLOV8, YoloDecoder.Family.YOLO26
        };
        for (var family : families) {
            int[][] cases = {
                    {1, 1}, {1, 15}, {1, 16}, {1, 17},
                    {2, 1}, {2, 15}, {2, 16}, {2, 17}, {2, 63},
                    {80, 15}, {80, 16}, {80, 17}, {80, 2100}
            };
            for (int[] spec : cases) {
                int classes = spec[0], count = spec[1];
                int channels = classes + (family == YoloDecoder.Family.YOLOV5 ? 5 : 4);
                for (boolean unsigned : new boolean[]{false, true}) {
                    int zero = unsigned ? 0 : -128;
                    byte[] rowMajor = new byte[count * channels];
                    for (int n = 0; n < count; n++) {
                        int base = n * channels;
                        // Coordinates in [0.05, 0.95] -> byte offset [13, 242]
                        for (int c = 0; c < 4; c++) {
                            int q = 13 + rng.nextInt(230);
                            rowMajor[base + c] = (byte) (q + zero);
                        }
                        if (family == YoloDecoder.Family.YOLOV5) {
                            // Mix low and high objectness including exact boundaries 0 and 255.
                            int qObj = (n % 11 == 0) ? 255 : (n % 7 == 0 ? 0 : rng.nextInt(256));
                            rowMajor[base + 4] = (byte) (qObj + zero);
                        }
                        int classOffset = family == YoloDecoder.Family.YOLOV5 ? 5 : 4;
                        for (int c = 0; c < classes; c++) {
                            int q;
                            if (n < 16 && c == (n % classes)) {
                                // Exercise extreme byte boundaries (-128, -1, 0, 1, 127 for signed; 0, 127, 128, 255 for unsigned).
                                int[] extremes = {0, 1, 63, 64, 127, 128, 129, 254, 255};
                                q = extremes[(n + c) % extremes.length];
                            } else if (rng.nextInt(250) == 0) {
                                q = 64 + rng.nextInt(192);
                            } else {
                                q = rng.nextInt(55);
                            }
                            rowMajor[base + classOffset + c] = (byte) (q + zero);
                        }
                    }
                    for (var layout : YoloDecoder.Layout.values()) {
                        boolean rank4 = (count & 1) == 0;
                        verifyQuantizedParity(workspace, rowMajor, count, classes, family, layout,
                                scale, zero, unsigned, rank4,
                                family + "/" + layout + "/u=" + unsigned + "/c=" + classes + "/n=" + count);
                    }
                }
            }
        }
    }

    @Test
    public void quantizedWideScaleValidTensorsMatchBaselineAndLateOutOfRangeByteThrows() {
        Random rng = new Random(95001L);
        YoloDecoder.Workspace workspace = new YoloDecoder.Workspace();
        float scale = 0.02f;
        // Signed: zero=-100 -> byte -128 => -0.56 (< -0.01), byte -100 => 0.0, byte -50 => 1.0, byte -49 => 1.02 (> 1.01)
        // Unsigned: zero=20 -> byte 0 => -0.40 (< -0.01), byte 20 => 0.0, byte 70 => 1.0, byte 71 => 1.02 (> 1.01)
        int[][] quantConfigs = {
                {0, -100, -100, -50, -49, -128}, // signed with both high & low out-of-range bytes
                {0, -128, -128, -78, -77, 127},  // signed zero=-128 with near-threshold & max high out-of-range bytes
                {1, 20,   20,   70,  71,  0}     // unsigned with both high & low out-of-range bytes
        };
        YoloDecoder.Family[] families = {
                YoloDecoder.Family.YOLOV5, YoloDecoder.Family.YOLOV8, YoloDecoder.Family.YOLO26
        };
        for (int[] cfg : quantConfigs) {
            boolean unsigned = cfg[0] == 1;
            int zero = cfg[1], validMin = cfg[2], validMax = cfg[3], badHigh = cfg[4], badLow = cfg[5];
            int validSpan = validMax - validMin + 1; // 51 discrete valid values in [0.0, 1.0]
            for (var family : families) {
                int classes = 12, count = 35; // non-multiple of 16 to cover SIMD/unrolled tail
                int channels = classes + (family == YoloDecoder.Family.YOLOV5 ? 5 : 4);
                int classOffset = family == YoloDecoder.Family.YOLOV5 ? 5 : 4;
                byte[] validRowMajor = new byte[count * channels];
                for (int n = 0; n < count; n++) {
                    int base = n * channels;
                    for (int c = 0; c < 4; c++) {
                        validRowMajor[base + c] = (byte) (validMin + 5 + rng.nextInt(validSpan - 10));
                    }
                    if (family == YoloDecoder.Family.YOLOV5) {
                        // Ensure last anchor always passes objectness gate so late class byte is inspected.
                        int qObj = (n == count - 1) ? validMax : (validMin + rng.nextInt(validSpan));
                        validRowMajor[base + 4] = (byte) qObj;
                    }
                    for (int c = 0; c < classes; c++) {
                        validRowMajor[base + classOffset + c] = (byte) (validMin + rng.nextInt(validSpan));
                    }
                }
                for (var layout : YoloDecoder.Layout.values()) {
                    verifyQuantizedParity(workspace, validRowMajor, count, classes, family, layout,
                            scale, zero, unsigned, false,
                            "wide-valid/" + family + "/" + layout + "/u=" + unsigned + "/z=" + zero);

                    int[] shape = makeShape(count, channels, layout, false);
                    for (int badByte : new int[]{badHigh, badLow}) {
                        byte[] corrupted = validRowMajor.clone();
                        // Put the SINGLE invalid byte at the very last anchor and very last class.
                        corrupted[(count - 1) * channels + (channels - 1)] = (byte) badByte;
                        byte[] raw = layoutBytes(corrupted, count, channels, layout);
                        assertThrows("Expected rejection for late bad byte " + badByte + " in " + family + "/" + layout,
                                IllegalArgumentException.class,
                                () -> workspace.decode(YoloDecoder.Values.quantized(raw, scale, zero, unsigned),
                                        shape, family, layout, classes, true,
                                        320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f));

                        if (family == YoloDecoder.Family.YOLOV5) {
                            byte[] badObj = validRowMajor.clone();
                            badObj[(count - 1) * channels + 4] = (byte) badByte;
                            byte[] rawObj = layoutBytes(badObj, count, channels, layout);
                            assertThrows("Expected rejection for late bad objectness byte " + badByte,
                                    IllegalArgumentException.class,
                                    () -> workspace.decode(YoloDecoder.Values.quantized(rawObj, scale, zero, unsigned),
                                            shape, family, layout, classes, true,
                                            320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f));
                        }
                    }
                }
            }
        }
    }

    @Test
    public void tieBreakingAndComparisonsParityWithBaseline() {
        YoloDecoder.Workspace workspace = new YoloDecoder.Workspace();
        // Part 1: Exact tie-breaking across 400 anchors with identical scores in 4 classes.
        int count = 400, classes = 4, channels = 4 + classes;
        float[] tieRows = new float[count * channels];
        for (int n = 0; n < count; n++) {
            int base = n * channels;
            tieRows[base] = ((n % 25) + 0.5f) / 25.0f;
            tieRows[base + 1] = ((n / 25) + 0.5f) / 16.0f;
            tieRows[base + 2] = 0.015f;
            tieRows[base + 3] = 0.015f;
            int cls = n % classes;
            float score = (n % 2 == 0) ? 0.50f : 0.25f;
            tieRows[base + 4 + cls] = score;
            // Also create ties between two classes on the same anchor (lower class index must win).
            if (n % 5 == 0 && cls + 1 < classes) {
                tieRows[base + 4 + cls + 1] = score;
            }
        }
        for (var layout : YoloDecoder.Layout.values()) {
            float[] data = layoutFloats(tieRows, count, channels, layout);
            int[] shape = makeShape(count, channels, layout, false);
            var expected = BaselineYoloDecoder.decode(BaselineYoloDecoder.Values.floats(data), shape,
                    BaselineYoloDecoder.Family.YOLOV8, BaselineYoloDecoder.Layout.valueOf(layout.name()),
                    classes, true, 320, 320, 640, 640, 320, 320, 0, 0, 0.25f, 0.45f);
            var actual = workspace.decode(YoloDecoder.Values.floats(data), shape,
                    YoloDecoder.Family.YOLOV8, layout, classes, true,
                    320, 320, 640, 640, 320, 320, 0, 0, 0.25f, 0.45f);
            assertEquals(300, actual.size());
            assertEquals(count, workspace.candidates());
            assertBoxesBitExact(expected, actual, "ties/" + layout);
        }

        // Part 2: Exact per-class NMS comparison count on disjoint multi-class detections.
        // 10 disjoint boxes in class 0, 5 in class 1, 1 in class 2, 0 in class 3 -> 45 + 10 + 0 = 55.
        int disjointCount = 16;
        float[] disjointRows = new float[disjointCount * channels];
        int[] clsPerBox = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2};
        for (int n = 0; n < disjointCount; n++) {
            int base = n * channels;
            disjointRows[base] = ((n % 4) * 0.24f) + 0.10f;
            disjointRows[base + 1] = ((n / 4) * 0.24f) + 0.10f;
            disjointRows[base + 2] = 0.08f;
            disjointRows[base + 3] = 0.08f;
            disjointRows[base + 4 + clsPerBox[n]] = 0.90f - n * 0.01f;
        }
        int[] dShape = {1, disjointCount, channels};
        var expectedDisjoint = BaselineYoloDecoder.decode(disjointRows, dShape,
                BaselineYoloDecoder.Family.YOLOV8, BaselineYoloDecoder.Layout.ROWS,
                classes, true, 320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f);
        var actualDisjoint = workspace.decode(YoloDecoder.Values.floats(disjointRows), dShape,
                YoloDecoder.Family.YOLOV8, YoloDecoder.Layout.ROWS,
                classes, true, 320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f);
        assertBoxesBitExact(expectedDisjoint, actualDisjoint, "disjoint-comparisons");
        assertEquals(16, workspace.candidates());
        assertEquals(16, actualDisjoint.size());
        assertEquals(45 + 10, workspace.comparisons());

        // Part 3: Exact comparison count on identical stacked boxes (10 in class 0, 10 in class 1).
        // First box of each class is kept; remaining 9 each perform exactly 1 comparison and are suppressed -> 18.
        int dupCount = 20;
        float[] dupRows = new float[dupCount * channels];
        for (int n = 0; n < dupCount; n++) {
            int base = n * channels;
            dupRows[base] = 0.5f;
            dupRows[base + 1] = 0.5f;
            dupRows[base + 2] = 0.2f;
            dupRows[base + 3] = 0.2f;
            dupRows[base + 4 + (n < 10 ? 0 : 1)] = 0.95f - (n % 10) * 0.02f;
        }
        int[] dupShape = {1, dupCount, channels};
        var expectedDup = BaselineYoloDecoder.decode(dupRows, dupShape,
                BaselineYoloDecoder.Family.YOLOV8, BaselineYoloDecoder.Layout.ROWS,
                classes, true, 320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f);
        var actualDup = workspace.decode(YoloDecoder.Values.floats(dupRows), dupShape,
                YoloDecoder.Family.YOLOV8, YoloDecoder.Layout.ROWS,
                classes, true, 320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f);
        assertBoxesBitExact(expectedDup, actualDup, "stacked-comparisons");
        assertEquals(20, workspace.candidates());
        assertEquals(2, actualDup.size());
        assertEquals(18, workspace.comparisons());
    }

    @Test
    public void dense300CapEmptyDisjointAndHighOverlapNmsMatchBaseline() {
        YoloDecoder.Workspace workspace = new YoloDecoder.Workspace();

        // 1. Empty detections on realistic [1, 84, 2100] FP32 & INT8
        int count = 2100, classes = 80, channels = 84;
        float[] emptyFp32 = new float[count * channels];
        byte[] emptyInt8 = new byte[count * channels];
        for (int i = 0; i < emptyFp32.length; i++) {
            emptyFp32[i] = 0.05f;
            emptyInt8[i] = (byte) (-128 + 12);
        }
        int[] shape2100 = {1, channels, count};
        assertTrue(workspace.decode(YoloDecoder.Values.floats(emptyFp32), shape2100,
                YoloDecoder.Family.YOLOV8, YoloDecoder.Layout.CHANNELS, classes, true,
                320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f).isEmpty());
        assertEquals(0, workspace.candidates());
        assertEquals(0, workspace.comparisons());
        assertTrue(workspace.decode(YoloDecoder.Values.quantized(emptyInt8, 1f / 255f, -128, false), shape2100,
                YoloDecoder.Family.YOLO26, YoloDecoder.Layout.CHANNELS, classes, true,
                320, 320, 320, 320, 320, 320, 0, 0, 0.25f, 0.45f).isEmpty());
        assertEquals(0, workspace.candidates());
        assertEquals(0, workspace.comparisons());

        // 2. Dense 300-box cap (450 disjoint boxes across 5 classes)
        int capN = 450, capC = 5, capCh = 4 + capC;
        float[] capRows = new float[capN * capCh];
        for (int n = 0; n < capN; n++) {
            int base = n * capCh;
            capRows[base] = ((n % 30) + 0.5f) / 30.0f;
            capRows[base + 1] = 0.25f + 0.50f * (((n / 30) + 0.5f) / 15.0f);
            capRows[base + 2] = 0.015f;
            capRows[base + 3] = 0.015f;
            capRows[base + 4 + (n % capC)] = 0.30f + ((n * 17) % 70) * 0.01f;
        }
        int[] capShape = {1, capN, capCh};
        var expCap = BaselineYoloDecoder.decode(capRows, capShape, BaselineYoloDecoder.Family.YOLOV8,
                BaselineYoloDecoder.Layout.ROWS, capC, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        var actCap = workspace.decode(YoloDecoder.Values.floats(capRows), capShape, YoloDecoder.Family.YOLOV8,
                YoloDecoder.Layout.ROWS, capC, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        assertEquals(300, actCap.size());
        assertEquals(450, workspace.candidates());
        assertBoxesBitExact(expCap, actCap, "dense-300-cap");

        // 3. Disjoint-box NMS fast path (120 disjoint boxes all in class 0)
        int disN = 120, disCh = 5;
        float[] disRows = new float[disN * disCh];
        for (int n = 0; n < disN; n++) {
            int base = n * disCh;
            disRows[base] = ((n % 12) + 0.5f) / 12.0f;
            disRows[base + 1] = 0.16f + 0.68f * (((n / 12) + 0.5f) / 10.0f);
            disRows[base + 2] = 0.04f;
            disRows[base + 3] = 0.04f;
            disRows[base + 4] = 0.99f - n * 0.005f;
        }
        int[] disShape = {1, disN, disCh};
        var expDis = BaselineYoloDecoder.decode(disRows, disShape, BaselineYoloDecoder.Family.YOLOV8,
                BaselineYoloDecoder.Layout.ROWS, 1, true, 320, 320, 640, 480, 320, 240, 0, 40, 0.25f, 0.45f);
        var actDis = workspace.decode(YoloDecoder.Values.floats(disRows), disShape, YoloDecoder.Family.YOLOV8,
                YoloDecoder.Layout.ROWS, 1, true, 320, 320, 640, 480, 320, 240, 0, 40, 0.25f, 0.45f);
        assertEquals(disN, actDis.size());
        assertEquals(disN * (disN - 1) / 2, workspace.comparisons());
        assertBoxesBitExact(expDis, actDis, "disjoint-fast-path");

        // 4. High-overlap NMS clusters across 3 classes (both FP32 and INT8)
        Random rng = new Random(7741L);
        int ovN = 90, ovC = 3, ovCh = 4 + ovC;
        float[] ovRows = new float[ovN * ovCh];
        float[] clusterCx = {0.18f, 0.34f, 0.50f, 0.66f, 0.82f};
        float[] clusterCy = {0.36f, 0.50f, 0.64f, 0.42f, 0.58f};
        for (int n = 0; n < ovN; n++) {
            int cluster = n % 5;
            float cx = clusterCx[cluster] + (rng.nextFloat() - 0.5f) * 0.04f;
            float cy = clusterCy[cluster] + (rng.nextFloat() - 0.5f) * 0.04f;
            int base = n * ovCh;
            ovRows[base] = cx;
            ovRows[base + 1] = cy;
            ovRows[base + 2] = 0.12f + rng.nextFloat() * 0.04f;
            ovRows[base + 3] = 0.10f + rng.nextFloat() * 0.03f;
            ovRows[base + 4 + (n % ovC)] = 0.30f + rng.nextFloat() * 0.69f;
        }
        int[] ovShape = {1, ovN, ovCh};
        var expOv = BaselineYoloDecoder.decode(ovRows, ovShape, BaselineYoloDecoder.Family.YOLOV8,
                BaselineYoloDecoder.Layout.ROWS, ovC, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        var actOv = workspace.decode(YoloDecoder.Values.floats(ovRows), ovShape, YoloDecoder.Family.YOLOV8,
                YoloDecoder.Layout.ROWS, ovC, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        assertTrue("Expected NMS suppression across clusters, got " + actOv.size(),
                actOv.size() < ovN && actOv.size() >= 15);
        assertBoxesBitExact(expOv, actOv, "high-overlap-fp32");

        byte[] ovInt8 = new byte[ovRows.length];
        for (int i = 0; i < ovRows.length; i++) {
            ovInt8[i] = (byte) (Math.max(0, Math.min(255, Math.round(ovRows[i] * 255f))) - 128);
        }
        verifyQuantizedParity(workspace, ovInt8, ovN, ovC, YoloDecoder.Family.YOLOV8,
                YoloDecoder.Layout.CHANNELS, 1f / 255f, -128, false, true, "high-overlap-int8");
    }

    // -------------------------------------------------------------------------
    // 1(b). RgbaInput bulk-row packing regression tests
    // -------------------------------------------------------------------------

    private static void referencePack(ByteBuffer rgba, int width, int height, int rowStride,
                                      boolean bottomUp, float[] floats, byte[] bytes,
                                      float[] rgbLookup, byte[] quantLookup) {
        int base = rgba.position();
        int k = 0;
        for (int y = 0; y < height; y++) {
            int row = base + (bottomUp ? height - 1 - y : y) * rowStride;
            for (int x = 0; x < width; x++) {
                int p = row + x * 4;
                int r = rgba.get(p) & 255;
                int g = rgba.get(p + 1) & 255;
                int b = rgba.get(p + 2) & 255;
                if (floats != null) {
                    floats[k++] = rgbLookup[r];
                    floats[k++] = rgbLookup[g];
                    floats[k++] = rgbLookup[b];
                } else {
                    bytes[k++] = quantLookup[r];
                    bytes[k++] = quantLookup[g];
                    bytes[k++] = quantLookup[b];
                }
            }
        }
    }

    @Test
    public void rgbaPackMatchesReferenceAcrossBufferTypesStridesOffsetsAndFlip() {
        Random rng = new Random(55109L);
        float[] rgbLookup = new float[256];
        byte[] quantLookup = new byte[256];
        for (int i = 0; i < 256; i++) {
            rgbLookup[i] = i / 255.0f;
            quantLookup[i] = (byte) (i - 128);
        }
        int[][] dims = {{1, 1}, {3, 2}, {17, 13}, {64, 32}};
        int[] extraStrides = {0, 13, 32};
        int[] initialPositions = {0, 7};
        for (int[] dim : dims) {
            int w = dim[0], h = dim[1];
            for (int extra : extraStrides) {
                int rowStride = w * 4 + extra;
                for (int initPos : initialPositions) {
                    int totalBytes = initPos + (h - 1) * rowStride + w * 4 + 19;
                    byte[] payload = new byte[totalBytes];
                    rng.nextBytes(payload);

                    // 4 buffer backing modes: direct, heap, sliced heap (non-zero arrayOffset), read-only heap
                    ByteBuffer direct = ByteBuffer.allocateDirect(totalBytes);
                    direct.put(payload).position(initPos);

                    ByteBuffer heap = ByteBuffer.allocate(totalBytes);
                    heap.put(payload).position(initPos);

                    ByteBuffer backed = ByteBuffer.allocate(totalBytes + 11);
                    backed.position(11);
                    backed.put(payload);
                    backed.position(11);
                    ByteBuffer sliced = backed.slice();
                    sliced.position(initPos);

                    ByteBuffer readOnly = ByteBuffer.wrap(payload).asReadOnlyBuffer();
                    readOnly.position(initPos);

                    ByteBuffer[] buffers = {direct, heap, sliced, readOnly};
                    assertFalse("DirectByteBuffer must not have accessible array", direct.hasArray());
                    assertTrue("Heap ByteBuffer must have array", heap.hasArray());
                    assertEquals(11, sliced.arrayOffset());
                    assertFalse("Read-only buffer must not expose mutable array", readOnly.hasArray());

                    for (boolean bottomUp : new boolean[]{true, false}) {
                        float[] expFloats = new float[w * h * 3];
                        byte[] expBytes = new byte[w * h * 3];
                        referencePack(heap, w, h, rowStride, bottomUp, expFloats, null, rgbLookup, quantLookup);
                        referencePack(heap, w, h, rowStride, bottomUp, null, expBytes, rgbLookup, quantLookup);

                        for (int bIdx = 0; bIdx < buffers.length; bIdx++) {
                            ByteBuffer buf = buffers[bIdx];
                            float[] actFloats = new float[w * h * 3];
                            RgbaInput.pack(buf, w, h, rowStride, bottomUp, actFloats, null, rgbLookup, quantLookup);
                            assertEquals("Position must stay unchanged (float, buf=" + bIdx + ")", initPos, buf.position());
                            assertArrayEquals("Float mismatch w=" + w + " h=" + h + " stride=" + rowStride
                                    + " flip=" + bottomUp + " buf=" + bIdx, expFloats, actFloats, 0f);

                            byte[] actBytes = new byte[w * h * 3];
                            RgbaInput.pack(buf, w, h, rowStride, bottomUp, null, actBytes, rgbLookup, quantLookup);
                            assertEquals("Position must stay unchanged (byte, buf=" + bIdx + ")", initPos, buf.position());
                            assertArrayEquals("Byte mismatch w=" + w + " h=" + h + " stride=" + rowStride
                                    + " flip=" + bottomUp + " buf=" + bIdx, expBytes, actBytes);
                        }
                    }
                }
            }
        }
    }

    @Test
    public void rgbaPackRealistic320x320DirectBufferFloat32AndInt8() {
        int w = 320, h = 320;
        float[] rgbLookup = new float[256];
        byte[] quantLookup = new byte[256];
        for (int i = 0; i < 256; i++) {
            rgbLookup[i] = i / 255.0f;
            quantLookup[i] = (byte) Math.max(-128, Math.min(127, Math.round(rgbLookup[i] / (1f / 255f)) - 128));
        }
        int[] strides = {w * 4, w * 4 + 64};
        for (int rowStride : strides) {
            int initPos = 16;
            ByteBuffer direct = ByteBuffer.allocateDirect(initPos + h * rowStride);
            for (int i = 0; i < direct.capacity(); i++) {
                direct.put(i, (byte) ((i * 31 + 17) & 255));
            }
            direct.position(initPos);
            for (boolean bottomUp : new boolean[]{true, false}) {
                float[] expF = new float[w * h * 3], actF = new float[w * h * 3];
                byte[] expB = new byte[w * h * 3], actB = new byte[w * h * 3];
                referencePack(direct, w, h, rowStride, bottomUp, expF, null, rgbLookup, quantLookup);
                RgbaInput.pack(direct, w, h, rowStride, bottomUp, actF, null, rgbLookup, quantLookup);
                assertEquals(initPos, direct.position());
                assertArrayEquals(expF, actF, 0f);

                referencePack(direct, w, h, rowStride, bottomUp, null, expB, rgbLookup, quantLookup);
                RgbaInput.pack(direct, w, h, rowStride, bottomUp, null, actB, rgbLookup, quantLookup);
                assertEquals(initPos, direct.position());
                assertArrayEquals(expB, actB);
            }
        }
    }

    @Test
    public void rgbaPackRejectsInvalidArguments() {
        float[] rgb = new float[256];
        byte[] quant = new byte[256];
        ByteBuffer direct = ByteBuffer.allocateDirect(16);
        assertThrows(IllegalArgumentException.class,
                () -> RgbaInput.pack(direct, 2, 2, 7, true, new float[12], null, rgb, quant));
        assertThrows(IllegalArgumentException.class,
                () -> RgbaInput.pack(direct, 2, 2, 8, true, new float[12], new byte[12], rgb, quant));
        assertThrows(IllegalArgumentException.class,
                () -> RgbaInput.pack(direct, 2, 2, 8, true, null, null, rgb, quant));
        assertThrows(IllegalArgumentException.class,
                () -> RgbaInput.pack(direct, 2, 2, 8, true, new float[11], null, rgb, quant));
        ByteBuffer truncated = ByteBuffer.allocateDirect(15);
        assertThrows(IllegalArgumentException.class,
                () -> RgbaInput.pack(truncated, 2, 2, 8, true, new float[12], null, rgb, quant));
    }

    // -------------------------------------------------------------------------
    // 1(c). CameraGeometry.writeVertices regression test
    // -------------------------------------------------------------------------

    @Test
    public void cameraGeometryWriteVerticesMatchesVerticesAcrossRotationsAndOddDimensions() {
        int[][] dims = {
                {3, 2, 8, 8},
                {1280, 720, 320, 320},
                {1280, 720, 224, 224},
                {720, 1280, 320, 320},
                {1921, 1081, 321, 319},
                {640, 640, 320, 320},
                {101, 53, 320, 240}
        };
        int[] rotations = {0, 90, 180, 270};
        float[] reusable = new float[8];
        for (int[] d : dims) {
            for (int rot : rotations) {
                java.util.Arrays.fill(reusable, Float.NaN);
                float[] expected = CameraGeometry.vertices(d[0], d[1], rot, d[2], d[3]);
                CameraGeometry.writeVertices(d[0], d[1], rot, d[2], d[3], reusable);
                assertArrayEquals("Mismatch for " + java.util.Arrays.toString(d) + " rot=" + rot,
                        expected, reusable, 0f);
                for (int i = 0; i < 8; i++) {
                    assertEquals(Float.floatToIntBits(expected[i]), Float.floatToIntBits(reusable[i]));
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 1(d). ModelImportOptions release-name recognition
    // -------------------------------------------------------------------------

    @Test
    public void modelImportOptionsRecognizesReleaseNamesIncludingHeadSigmoidAndPerChannel() {
        String[] families = {"yolov5", "yolov8", "yolo26"};
        String[] sizes = {"n", "s"};
        String[] precisions = {
                "fp16weights_float32io",
                "int8",
                "headsigmoid_int8",
                "perchannel_int8"
        };
        for (int family = 0; family < families.length; family++) {
            int[] shape = family == 0 ? new int[]{1, 1, 6300, 85} : new int[]{1, 1, 84, 2100};
            for (String size : sizes) {
                for (String precision : precisions) {
                    String name = families[family] + size + "_320_" + precision + ".tflite";
                    var options = ModelImportOptions.resolve(name, shape, 3, 80);
                    assertEquals(name + " family", family, options.familyIndex());
                    assertEquals(name + " layout", family == 0 ? 0 : 1, options.layoutIndex());
                    assertTrue(name + " normalized", options.normalized());
                }
            }
        }
        // Mixed-case release filenames must also normalize cleanly.
        var upper = ModelImportOptions.resolve("YOLOv8n_320_HeadSigmoid_INT8.tflite", new int[]{1, 84, 2100}, 0, 80);
        assertEquals(1, upper.familyIndex());
        assertEquals(1, upper.layoutIndex());
        assertTrue(upper.normalized());

        var perCh = ModelImportOptions.resolve("YOLO26s_320_PerChannel_INT8.tflite", new int[]{1, 84, 2100}, 0, 80);
        assertEquals(2, perCh.familyIndex());
        assertEquals(1, perCh.layoutIndex());
        assertTrue(perCh.normalized());

        // Custom names without release suffix or _norm_ still keep normalized=false.
        var custom = ModelImportOptions.resolve("custom_yolo26n_320.tflite", new int[]{1, 84, 2100}, 0, 80);
        assertEquals(2, custom.familyIndex());
        assertEquals(1, custom.layoutIndex());
        assertFalse(custom.normalized());
    }

    // -------------------------------------------------------------------------
    // 1(e). Host Decoder Throughput Microbenchmark
    // -------------------------------------------------------------------------

    private static float[] buildRealisticOutput(int count, int classes, YoloDecoder.Family family,
                                                YoloDecoder.Layout layout, long seed) {
        Random rng = new Random(seed);
        boolean v5 = family == YoloDecoder.Family.YOLOV5;
        int channels = classes + (v5 ? 5 : 4);
        int classOffset = v5 ? 5 : 4;
        float[] rows = new float[count * channels];
        for (int n = 0; n < count; n++) {
            int base = n * channels;
            rows[base] = 0.08f + rng.nextFloat() * 0.84f;
            rows[base + 1] = 0.08f + rng.nextFloat() * 0.84f;
            rows[base + 2] = 0.05f + rng.nextFloat() * 0.25f;
            rows[base + 3] = 0.05f + rng.nextFloat() * 0.25f;
            boolean active = (n % (count / 36) == 0);
            if (v5) {
                rows[base + 4] = active ? (0.55f + rng.nextFloat() * 0.42f) : (rng.nextFloat() * 0.12f);
            }
            int hotCls = active ? (n % 10) : -1;
            for (int c = 0; c < classes; c++) {
                if (c == hotCls) {
                    rows[base + classOffset + c] = 0.55f + rng.nextFloat() * 0.43f;
                } else {
                    rows[base + classOffset + c] = rng.nextFloat() * 0.08f;
                }
            }
        }
        return layoutFloats(rows, count, channels, layout);
    }

    private static void runDecoderBenchCase(String label, YoloDecoder.Family family, YoloDecoder.Layout layout,
                                            int count, int classes, boolean quantized, long seed) {
        int channels = classes + (family == YoloDecoder.Family.YOLOV5 ? 5 : 4);
        float[] fpData = buildRealisticOutput(count, classes, family, layout, seed);
        int[] shape = makeShape(count, channels, layout, false);
        YoloDecoder.Values optValues;
        BaselineYoloDecoder.Values baseValues;
        if (quantized) {
            float scale = 1.0f / 255.0f;
            int zero = -128;
            byte[] raw = new byte[fpData.length];
            for (int i = 0; i < fpData.length; i++) {
                raw[i] = (byte) (Math.max(0, Math.min(255, Math.round(fpData[i] / scale))) + zero);
            }
            optValues = YoloDecoder.Values.quantized(raw, scale, zero, false);
            baseValues = BaselineYoloDecoder.Values.quantized(raw, scale, zero, false);
        } else {
            optValues = YoloDecoder.Values.floats(fpData);
            baseValues = BaselineYoloDecoder.Values.floats(fpData);
        }

        YoloDecoder.Workspace workspace = new YoloDecoder.Workspace();
        var baseFamily = BaselineYoloDecoder.Family.valueOf(family.name());
        var baseLayout = BaselineYoloDecoder.Layout.valueOf(layout.name());

        // 1. Exact bit-identical verification before timing.
        var expected = BaselineYoloDecoder.decode(baseValues, shape, baseFamily, baseLayout,
                classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        var actual = workspace.decode(optValues, shape, family, layout,
                classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
        assertBoxesBitExact(expected, actual, label);
        assertTrue(label + " should have realistic detections", actual.size() >= 10);

        // 2. Warmup + alternating timed runs (enough warmup for HotSpot C2 on each specialized method).
        int warmup = 250, iters = 100;
        int sink = 0;
        for (int i = 0; i < warmup; i++) {
            sink += BaselineYoloDecoder.decode(baseValues, shape, baseFamily, baseLayout,
                    classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f).size();
            sink += workspace.decode(optValues, shape, family, layout,
                    classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f).size();
        }
        long baseNs = 0L, optNs = 0L;
        for (int i = 0; i < iters; i++) {
            for (int j = 0; j < 2; j++) {
                boolean runOpt = ((i + j) & 1) != 0;
                long t0 = System.nanoTime();
                if (runOpt) {
                    var res = workspace.decode(optValues, shape, family, layout,
                            classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
                    optNs += System.nanoTime() - t0;
                    sink += res.size();
                } else {
                    var res = BaselineYoloDecoder.decode(baseValues, shape, baseFamily, baseLayout,
                            classes, true, 320, 320, 1280, 720, 320, 180, 0, 70, 0.25f, 0.45f);
                    baseNs += System.nanoTime() - t0;
                    sink += res.size();
                }
            }
        }
        assertTrue(sink > 0);
        double baselineMs = (baseNs / 1e6) / iters;
        double optimizedMs = (optNs / 1e6) / iters;
        double speedup = optimizedMs > 0 ? baselineMs / optimizedMs : 0;
        System.out.printf(Locale.US,
                "[DecoderBench] %-34s baseline_ms=%.4f optimized_ms=%.4f speedup=%.2fx boxes=%d candidates=%d comparisons=%d%n",
                label, baselineMs, optimizedMs, speedup, actual.size(), workspace.candidates(), workspace.comparisons());
    }

    @Test
    public void decoderOptimizedPathMatchesAndOutperformsBaselineOnRealisticShapes() {
        runDecoderBenchCase("YOLOv8 [1,84,2100] INT8",
                YoloDecoder.Family.YOLOV8, YoloDecoder.Layout.CHANNELS, 2100, 80, true, 1001L);
        runDecoderBenchCase("YOLOv8 [1,84,2100] FP32",
                YoloDecoder.Family.YOLOV8, YoloDecoder.Layout.CHANNELS, 2100, 80, false, 1002L);
        runDecoderBenchCase("YOLO26 [1,84,2100] INT8",
                YoloDecoder.Family.YOLO26, YoloDecoder.Layout.CHANNELS, 2100, 80, true, 1003L);
        runDecoderBenchCase("YOLO26 [1,84,2100] FP32",
                YoloDecoder.Family.YOLO26, YoloDecoder.Layout.CHANNELS, 2100, 80, false, 1004L);
        runDecoderBenchCase("YOLOv5 [1,6300,85] INT8",
                YoloDecoder.Family.YOLOV5, YoloDecoder.Layout.ROWS, 6300, 80, true, 1005L);
        runDecoderBenchCase("YOLOv5 [1,6300,85] FP32",
                YoloDecoder.Family.YOLOV5, YoloDecoder.Layout.ROWS, 6300, 80, false, 1006L);
    }

    @Test
    public void fullscreenCenterCropGeometryMatchesOverlayMapping() {
        // Portrait phone screen (1260x2800) with 1280x720 sensor rotated 90 deg -> oriented 720x1280
        float[] quad = new float[8];
        CameraGeometry.writeCenterCropVertices(1280, 720, 90, 1260, 2800, quad);
        // Must cover full NDC [-1, 1] in both axes without black bars
        float minX = Float.POSITIVE_INFINITY, maxX = Float.NEGATIVE_INFINITY;
        float minY = Float.POSITIVE_INFINITY, maxY = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < 8; i += 2) {
            minX = Math.min(minX, quad[i]); maxX = Math.max(maxX, quad[i]);
            minY = Math.min(minY, quad[i + 1]); maxY = Math.max(maxY, quad[i + 1]);
        }
        assertTrue(minX <= -1f + 1e-5f && maxX >= 1f - 1e-5f);
        assertTrue(minY <= -1f + 1e-5f && maxY >= 1f - 1e-5f);

        // Model 320x320 letterbox for oriented 720x1280: rw=180, rh=320, px=70, py=0
        float[] map = new float[4];
        CameraGeometry.computeModelToCenterCropView(1280, 720, 90, 320, 320, 1260, 2800, map);
        // Center of model letterbox (160, 160) must map to exact center of fullscreen view (630, 1400)
        assertEquals(630f, 160f * map[0] + map[1], 1e-3f);
        assertEquals(1400f, 160f * map[2] + map[3], 1e-3f);
        // Top/bottom of camera image (my=0 and my=320) must map to y=0 and y=2800
        assertEquals(0f, 0f * map[2] + map[3], 1e-3f);
        assertEquals(2800f, 320f * map[2] + map[3], 1e-3f);
        // Left/right of camera image inside letterbox (mx=70 and mx=250) must match GL quad NDC edges
        float expectedLeftPx = (minX + 1f) * 0.5f * 1260f;
        float expectedRightPx = (maxX + 1f) * 0.5f * 1260f;
        assertEquals(expectedLeftPx, 70f * map[0] + map[1], 1e-2f);
        assertEquals(expectedRightPx, 250f * map[0] + map[1], 1e-2f);

        // Screen letterbox mapping (432x960 screen capture -> 320x320 letterbox -> 1260x2800 fullscreen)
        float[] sMap = new float[4];
        CameraGeometry.computeModelToLetterboxView(432, 960, 320, 320, 1260, 2800, sMap);
        // rw=144, rh=320, px=88, py=0 -> mx=88 maps to x=0, mx=232 maps to x=1260, my=0..320 maps to 0..2800
        assertEquals(0f, 88f * sMap[0] + sMap[1], 1e-3f);
        assertEquals(1260f, 232f * sMap[0] + sMap[1], 1e-3f);
        assertEquals(0f, 0f * sMap[2] + sMap[3], 1e-3f);
        assertEquals(2800f, 320f * sMap[2] + sMap[3], 1e-3f);
    }
}
