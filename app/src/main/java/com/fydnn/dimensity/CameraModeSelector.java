package com.fydnn.dimensity;

import java.util.Comparator;
import java.util.List;

/** Selects fixed high-speed camera modes (prefers 240 FPS when available, or fixed 120 FPS). */
public final class CameraModeSelector {
    public record Mode(String cameraId, int width, int height, int sensorRotation,
                       boolean highSpeed, int minFps, int maxFps, long minFrameDurationNs) {}
    public static Mode select(List<Mode> modes) {
        return selectFixedFps(modes, 120);
    }
    /** Prefers fixed 240 FPS high-speed mode when advertised, falling back to fixed 120 FPS. */
    public static Mode selectPreferredHighSpeed(List<Mode> modes) {
        return modes.stream().filter(m -> m.width > 0 && m.height > 0 && m.highSpeed
                        && m.minFps == 240 && m.maxFps == 240)
                .min(Comparator.<Mode>comparingLong(m -> (long)m.width * m.height)
                        .thenComparing(Mode::cameraId))
                .orElseGet(() -> selectFixedFps(modes, 120));
    }
    private static Mode selectFixedFps(List<Mode> modes, int targetFps) {
        long maxDurNs = Math.round(1_000_000_000.0 / targetFps) + 1L;
        return modes.stream().filter(m -> m.width > 0 && m.height > 0
                        && m.minFps == targetFps && m.maxFps == targetFps
                        && (m.highSpeed || m.minFrameDurationNs == 0 || m.minFrameDurationNs <= maxDurNs))
                .min(Comparator.<Mode>comparingInt(m -> m.highSpeed ? 0 : 1)
                        .thenComparingLong(m -> (long)m.width * m.height)
                        .thenComparing(Mode::cameraId))
                .orElseThrow(() -> new IllegalStateException(
                        "后置相机未公开可用的固定 " + targetFps + " FPS 模式。可见 FPS 范围：" + modes.stream()
                                .map(m -> m.cameraId+":"+(m.highSpeed?"高速":"普通")+"["+m.minFps+","+m.maxFps+"]")
                                .distinct().limit(24).collect(java.util.stream.Collectors.toList())));
    }
    private CameraModeSelector() {}
}
