package com.fydnn.dimensity;

/** Clockwise sensor rotation followed by the same integer letterbox used for model input. */
public final class CameraGeometry {
    public static float[] vertices(int sourceWidth, int sourceHeight, int rotation, int targetWidth, int targetHeight) {
        float[] out = new float[8];
        writeVertices(sourceWidth, sourceHeight, rotation, targetWidth, targetHeight, out);
        return out;
    }

    static void writeVertices(int sourceWidth, int sourceHeight, int rotation,
                              int targetWidth, int targetHeight, float[] out) {
        if (out == null || out.length < 8
                || sourceWidth <= 0 || sourceHeight <= 0 || targetWidth <= 0 || targetHeight <= 0
                || (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270))
            throw new IllegalArgumentException("Invalid camera geometry");
        int ow = rotation % 180 == 0 ? sourceWidth : sourceHeight;
        int oh = rotation % 180 == 0 ? sourceHeight : sourceWidth;
        float scale = Math.min((float)targetWidth / ow, (float)targetHeight / oh);
        int rw = Math.max(1, Math.round(ow * scale)), rh = Math.max(1, Math.round(oh * scale));
        int px = (targetWidth-rw)/2, py = (targetHeight-rh)/2;
        float cx = (2f*px+rw)/targetWidth-1f, cy = 1f-(2f*py+rh)/targetHeight;
        writeRotatedQuad(rotation, cx, cy, (float) rw / targetWidth, (float) rh / targetHeight, out);
    }

    /** Fullscreen center-crop quad (no bars, preserves aspect ratio) for display preview. */
    static void writeCenterCropVertices(int sourceWidth, int sourceHeight, int rotation,
                                        int viewWidth, int viewHeight, float[] out) {
        if (out == null || out.length < 8
                || sourceWidth <= 0 || sourceHeight <= 0 || viewWidth <= 0 || viewHeight <= 0
                || (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270))
            throw new IllegalArgumentException("Invalid camera geometry");
        int ow = rotation % 180 == 0 ? sourceWidth : sourceHeight;
        int oh = rotation % 180 == 0 ? sourceHeight : sourceWidth;
        float scale = Math.max((float) viewWidth / ow, (float) viewHeight / oh);
        float vw = ow * scale, vh = oh * scale;
        writeRotatedQuad(rotation, 0f, 0f, vw / viewWidth, vh / viewHeight, out);
    }

    /** Linear mapping parameters [scaleX, offsetX, scaleY, offsetY] from model letterbox px to center-crop view px. */
    static void computeModelToCenterCropView(int sourceWidth, int sourceHeight, int rotation,
                                             int modelWidth, int modelHeight,
                                             int viewWidth, int viewHeight, float[] out) {
        int ow = rotation % 180 == 0 ? sourceWidth : sourceHeight;
        int oh = rotation % 180 == 0 ? sourceHeight : sourceWidth;
        float modelScale = Math.min((float) modelWidth / ow, (float) modelHeight / oh);
        int rw = Math.max(1, Math.round(ow * modelScale));
        int rh = Math.max(1, Math.round(oh * modelScale));
        int px = (modelWidth - rw) / 2;
        int py = (modelHeight - rh) / 2;
        float viewScale = Math.max((float) viewWidth / ow, (float) viewHeight / oh);
        float vw = ow * viewScale, vh = oh * viewScale;
        float ox = (viewWidth - vw) * 0.5f;
        float oy = (viewHeight - vh) * 0.5f;
        float sx = vw / rw, sy = vh / rh;
        out[0] = sx;
        out[1] = ox - px * sx;
        out[2] = sy;
        out[3] = oy - py * sy;
    }

    /** Linear mapping [scaleX, offsetX, scaleY, offsetY] from model letterbox px to full screen view px (no crop). */
    static void computeModelToLetterboxView(int sourceWidth, int sourceHeight,
                                            int modelWidth, int modelHeight,
                                            int viewWidth, int viewHeight, float[] out) {
        float modelScale = Math.min((float) modelWidth / sourceWidth, (float) modelHeight / sourceHeight);
        int rw = Math.max(1, Math.round(sourceWidth * modelScale));
        int rh = Math.max(1, Math.round(sourceHeight * modelScale));
        int px = (modelWidth - rw) / 2;
        int py = (modelHeight - rh) / 2;
        float sx = (float) viewWidth / rw;
        float sy = (float) viewHeight / rh;
        out[0] = sx;
        out[1] = -px * sx;
        out[2] = sy;
        out[3] = -py * sy;
    }

    private static void writeRotatedQuad(int rotation, float cx, float cy, float halfW, float halfH, float[] out) {
        out[0] = -1f; out[1] = -1f;
        out[2] =  1f; out[3] = -1f;
        out[4] = -1f; out[5] =  1f;
        out[6] =  1f; out[7] =  1f;
        for (int i=0; i<8; i+=2) {
            float x = out[i], y = out[i+1];
            float rx = rotation == 0 ? x : rotation == 90 ? y : rotation == 180 ? -x : -y;
            float ry = rotation == 0 ? y : rotation == 90 ? -x : rotation == 180 ? -y : x;
            out[i] = cx + rx * halfW;
            out[i+1] = cy + ry * halfH;
        }
    }
    private CameraGeometry() {}
}
