package com.fydnn.dimensity;

/** NPU C API session with 1 or 2 persistent GPU-writable AHardwareBuffer inputs.
 * GL methods belong to the renderer; run/runAndDecode/close belong to the serial inference worker.
 * The renderer must release GL resources before the worker closes this session. */
final class NativeCameraSession implements AutoCloseable {
    static { System.loadLibrary("camera_input"); }
    private long handle;
    final float[] floats;
    final byte[] bytes;
    final double[] timings = new double[6]; // fence wait, NPU, copy/lock overhead, decode, scan, NMS
    final float[] decodedBoxes = new float[300 * 6];
    final int[] decodeStats = new int[3]; // retained, candidates, comparisons
    private final int slots;

    NativeCameraSession(String model, String libraries, int outputElements, boolean floatOutput) {
        this(model, libraries, outputElements, floatOutput, 1);
    }

    NativeCameraSession(String model, String libraries, int outputElements, boolean floatOutput, int bufferSlots) {
        if (bufferSlots != 1 && bufferSlots != 2) {
            throw new IllegalArgumentException("Camera buffer slots must be 1 or 2");
        }
        this.slots = bufferSlots;
        floats = floatOutput ? new float[outputElements] : null;
        bytes = floatOutput ? null : new byte[outputElements];
        handle = create(model, libraries, bufferSlots);
    }

    int bufferSlots() { return slots; }
    void createGl(int width, int height, boolean floatInput, int[] lookup) {
        createGl(handle, width, height, floatInput, lookup);
    }
    int submit(int texture) { return submitSlot(0, texture); }
    int submitSlot(int slot, int texture) { return submitSlot(handle, slot, texture); }
    boolean hasExternalCompute() { return hasExternalCompute(handle); }
    int submitExternalSlot(int slot, int oesTexture, int padX, int padY, int rectW, int rectH, int rotation) {
        return submitExternalSlot(handle, slot, oesTexture, padX, padY, rectW, rectH, rotation);
    }
    void releaseGl() { releaseGl(handle); }
    void run(int fence) { runSlot(0, fence); }
    void runSlot(int slot, int fence) { runSlot(handle, slot, fence, floats, bytes, timings); }
    int runAndDecodeSlot(int slot, int fence, int familyOrdinal, int layoutOrdinal, int classes,
                         boolean normalized, int inputWidth, int inputHeight,
                         float confidence, float iouThreshold) {
        return runAndDecodeSlot(handle, slot, fence, familyOrdinal, layoutOrdinal, classes,
                normalized, inputWidth, inputHeight, confidence, iouThreshold,
                decodedBoxes, decodeStats, timings);
    }
    // Diagnostics use the same buffers as production, after GPU completion.
    byte[] snapshot(int fence) { return snapshotSlot(0, fence); }
    byte[] snapshotSlot(int slot, int fence) { return snapshotSlot(handle, slot, fence); }
    @Override public void close() { if (handle != 0) { destroy(handle); handle = 0; } }
    static native void discardFence(int fd);
    static native long bindHardwareBuffer(int oesTextureId, android.hardware.HardwareBuffer buffer);
    static native void destroyEglImage(long eglImageHandle);

    private static native long create(String path, String libraries, int bufferSlots);
    private static native void createGl(long handle, int width, int height, boolean floats, int[] lookup);
    private static native int submitSlot(long handle, int slot, int texture);
    private static native boolean hasExternalCompute(long handle);
    private static native int submitExternalSlot(long handle, int slot, int oesTexture,
                                                 int padX, int padY, int rectW, int rectH, int rotation);
    private static native void releaseGl(long handle);
    private static native void runSlot(long handle, int slot, int fence, float[] floats, byte[] bytes, double[] timings);
    private static native int runAndDecodeSlot(long handle, int slot, int fence,
                                               int familyOrdinal, int layoutOrdinal, int classes, boolean normalized,
                                               int inputWidth, int inputHeight, float confidence, float iouThreshold,
                                               float[] outBoxes, int[] outStats, double[] timings);
    private static native byte[] snapshotSlot(long handle, int slot, int fence);
    private static native void destroy(long handle);
}
