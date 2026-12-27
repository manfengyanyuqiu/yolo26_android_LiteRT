package com.fydnn.dimensity;

import java.nio.ByteBuffer;

/** Packs an already resized/letterboxed RGBA frame, including OpenGL bottom-up readback. */
final class RgbaInput {
    private static final ThreadLocal<byte[]> ROW_BUFFER = new ThreadLocal<>();

    static void pack(ByteBuffer rgba, int width, int height, int rowStride, boolean bottomUp,
                     float[] floats, byte[] bytes, float[] rgbLookup, byte[] quantLookup) {
        if (width <= 0 || height <= 0 || rowStride < (long) width * 4
                || rgba.remaining() < (long) (height - 1) * rowStride + (long) width * 4
                || (floats == null) == (bytes == null)
                || (floats != null ? floats.length : bytes.length) != (long) width * height * 3)
            throw new IllegalArgumentException("Invalid RGBA input buffer");
        int base = rgba.position();
        int rowBytes = width * 4;
        if (rgba.hasArray()) {
            packFromArray(rgba.array(), rgba.arrayOffset() + base, rowBytes, height, rowStride,
                    bottomUp, floats, bytes, rgbLookup, quantLookup);
            return;
        }
        byte[] rowBuf = ROW_BUFFER.get();
        if (rowBuf == null || rowBuf.length < rowBytes) {
            rowBuf = new byte[rowBytes];
            ROW_BUFFER.set(rowBuf);
        }
        try {
            int k = 0;
            if (floats != null) {
                for (int y = 0; y < height; y++) {
                    int row = base + (bottomUp ? height - 1 - y : y) * rowStride;
                    rgba.position(row);
                    rgba.get(rowBuf, 0, rowBytes);
                    for (int p = 0; p < rowBytes; p += 4) {
                        floats[k] = rgbLookup[rowBuf[p] & 255];
                        floats[k + 1] = rgbLookup[rowBuf[p + 1] & 255];
                        floats[k + 2] = rgbLookup[rowBuf[p + 2] & 255];
                        k += 3;
                    }
                }
            } else {
                for (int y = 0; y < height; y++) {
                    int row = base + (bottomUp ? height - 1 - y : y) * rowStride;
                    rgba.position(row);
                    rgba.get(rowBuf, 0, rowBytes);
                    for (int p = 0; p < rowBytes; p += 4) {
                        bytes[k] = quantLookup[rowBuf[p] & 255];
                        bytes[k + 1] = quantLookup[rowBuf[p + 1] & 255];
                        bytes[k + 2] = quantLookup[rowBuf[p + 2] & 255];
                        k += 3;
                    }
                }
            }
        } finally {
            rgba.position(base);
        }
    }

    private static void packFromArray(byte[] src, int baseOffset, int rowBytes, int height, int rowStride,
                                      boolean bottomUp, float[] floats, byte[] bytes,
                                      float[] rgbLookup, byte[] quantLookup) {
        int k = 0;
        if (floats != null) {
            for (int y = 0; y < height; y++) {
                int row = baseOffset + (bottomUp ? height - 1 - y : y) * rowStride;
                int end = row + rowBytes;
                for (int p = row; p < end; p += 4) {
                    floats[k] = rgbLookup[src[p] & 255];
                    floats[k + 1] = rgbLookup[src[p + 1] & 255];
                    floats[k + 2] = rgbLookup[src[p + 2] & 255];
                    k += 3;
                }
            }
        } else {
            for (int y = 0; y < height; y++) {
                int row = baseOffset + (bottomUp ? height - 1 - y : y) * rowStride;
                int end = row + rowBytes;
                for (int p = row; p < end; p += 4) {
                    bytes[k] = quantLookup[src[p] & 255];
                    bytes[k + 1] = quantLookup[src[p + 1] & 255];
                    bytes[k + 2] = quantLookup[src[p + 2] & 255];
                    k += 3;
                }
            }
        }
    }
    private RgbaInput() {}
}
