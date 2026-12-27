package com.fydnn.dimensity;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.View;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

/** Boxes use the same rotated/letterboxed model canvas as the GPU preview. */
final class DetectionOverlay extends View {
    private static final String[] EMPTY_LABELS = new String[0];
    private record Frame(List<YoloDecoder.Box> boxes, String[] labels, int width, int height, long completedNs) {}
    private final AtomicReference<Frame> frame = new AtomicReference<>();
    private final float[] mapping = new float[4];
    private volatile int sourceWidth, sourceHeight, sourceRotation;
    private volatile boolean centerCropMode = true;
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint labelBgPaint = new Paint();
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float textAscent, textDescent, textPadX, textPadY, labelGap, minBaseline;

    DetectionOverlay(Context context) {
        super(context);
        float density = getResources().getDisplayMetrics().density;
        boxPaint.setColor(Color.GREEN);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(2f * density);
        labelBgPaint.setColor(Color.argb(160, 0, 0, 0));
        labelBgPaint.setStyle(Paint.Style.FILL);
        textPaint.setColor(Color.WHITE);
        textPaint.setStyle(Paint.Style.FILL);
        textPaint.setTextSize(13f * density);
        Paint.FontMetrics metrics = textPaint.getFontMetrics();
        textAscent = metrics.ascent;
        textDescent = metrics.descent;
        textPadX = 3f * density;
        textPadY = 2f * density;
        labelGap = textDescent + textPadY + density;
        minBaseline = -textAscent + textPadY;
    }

    void setCenterCropSource(int width, int height, int rotation) {
        sourceWidth = width;
        sourceHeight = height;
        sourceRotation = rotation;
        centerCropMode = true;
        postInvalidateOnAnimation();
    }

    void setLetterboxSource(int width, int height) {
        sourceWidth = width;
        sourceHeight = height;
        sourceRotation = 0;
        centerCropMode = false;
        postInvalidateOnAnimation();
    }

    void update(List<YoloDecoder.Box> boxes, int width, int height) {
        int size = boxes.size();
        String[] labels;
        if (size == 0) {
            labels = EMPTY_LABELS;
        } else {
            labels = new String[size];
            StringBuilder sb = new StringBuilder(16);
            for (int i = 0; i < size; i++) {
                YoloDecoder.Box box = boxes.get(i);
                labels[i] = formatLabel(sb, box.cls(), box.score());
            }
        }
        frame.set(new Frame(boxes, labels, width, height, System.nanoTime()));
        postInvalidateOnAnimation();
    }

    boolean hasActiveFrame() { return frame.get() != null; }

    void clear() {
        frame.set(null);
        postInvalidateOnAnimation();
    }

    private static String formatLabel(StringBuilder sb, int cls, float score) {
        sb.setLength(0);
        sb.append(cls).append(' ');
        if (!Float.isFinite(score)) return sb.append(score).toString();
        int hundredths = Math.round(score * 100f);
        if (hundredths < 0) {
            sb.append('-');
            hundredths = -hundredths;
        }
        int whole = hundredths / 100;
        int frac = hundredths % 100;
        sb.append(whole).append('.')
                .append((char) ('0' + (frac / 10)))
                .append((char) ('0' + (frac % 10)));
        return sb.toString();
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        Frame current = frame.get();
        if (current == null) return;
        if (System.nanoTime() - current.completedNs > 500_000_000L) {
            frame.compareAndSet(current, null);
            return;
        }
        float sx, ox, sy, oy;
        int sw = sourceWidth, sh = sourceHeight;
        if (sw > 0 && sh > 0) {
            if (centerCropMode) {
                CameraGeometry.computeModelToCenterCropView(
                        sw, sh, sourceRotation, current.width, current.height, getWidth(), getHeight(), mapping);
            } else {
                CameraGeometry.computeModelToLetterboxView(
                        sw, sh, current.width, current.height, getWidth(), getHeight(), mapping);
            }
            sx = mapping[0]; ox = mapping[1]; sy = mapping[2]; oy = mapping[3];
        } else {
            sx = (float) getWidth() / current.width; ox = 0f;
            sy = (float) getHeight() / current.height; oy = 0f;
        }
        List<YoloDecoder.Box> boxes = current.boxes;
        String[] labels = current.labels;
        for (int i = 0, size = boxes.size(); i < size; i++) {
            YoloDecoder.Box box = boxes.get(i);
            float left = box.left() * sx + ox, top = box.top() * sy + oy;
            float right = box.right() * sx + ox, bottom = box.bottom() * sy + oy;
            canvas.drawRect(left, top, right, bottom, boxPaint);
            String label = labels[i];
            float textWidth = textPaint.measureText(label);
            float baseline = Math.max(minBaseline, top - labelGap);
            float labelLeft = Math.max(0f, Math.min(left, getWidth() - textWidth - textPadX * 2f));
            canvas.drawRect(labelLeft, baseline + textAscent - textPadY,
                    labelLeft + textWidth + textPadX * 2f, baseline + textDescent + textPadY, labelBgPaint);
            canvas.drawText(label, labelLeft + textPadX, baseline, textPaint);
        }
    }
}
