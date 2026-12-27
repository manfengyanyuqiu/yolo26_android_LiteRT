package com.fydnn.dimensity;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.graphics.SurfaceTexture;
import android.hardware.HardwareBuffer;
import android.hardware.SyncFence;
import android.hardware.camera2.*;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.util.Range;
import android.util.Size;
import android.view.Surface;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** Android Camera2 constrained-high-speed API, fixed 120 FPS with session parameters and optional zero-copy ImageReader. */
final class Camera2Source implements AutoCloseable {
    interface Listener {
        void onMode(CameraModeSelector.Mode mode);
        void onCapture(long sensorTimestampNs);
        default void onHighSpeedImage(Image image) { image.close(); }
        default void onCaptureMetadata(long frameNumber,long timestampNs,Long durationNs,Long exposureNs,Range<Integer> fps) {}
        void onError(String message);
    }
    private record SelectedMode(CameraModeSelector.Mode mode, CameraCharacteristics characteristics) {}
    private final Context context;
    private final Listener listener;
    private final boolean useHighSpeedImageReader;
    private final HandlerThread thread = new HandlerThread("fydnn-camera2", Process.THREAD_PRIORITY_URGENT_DISPLAY);
    private final Handler handler;
    private HandlerThread imageThread;
    private ImageReader highSpeedReader;
    private CameraDevice device;
    private CameraCaptureSession session;
    private Surface output;
    private boolean opening;
    private volatile boolean closed;
    private final AtomicBoolean closeRequested=new AtomicBoolean();

    Camera2Source(Context context, Listener listener) {
        this(context, listener, true);
    }

    Camera2Source(Context context, Listener listener, boolean useHighSpeedImageReader) {
        this.context=context; this.listener=listener;
        this.useHighSpeedImageReader=useHighSpeedImageReader;
        thread.start(); handler=new Handler(thread.getLooper());
    }

    void start(SurfaceTexture texture) {
        handler.post(() -> {
            if (closed) { release(); return; }
            try {
                if (context.checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
                    throw new SecurityException("请先授予相机权限");
                CameraManager manager=context.getSystemService(CameraManager.class);
                SelectedMode selected=findMode(manager);
                CameraModeSelector.Mode mode=selected.mode();
                texture.setDefaultBufferSize(mode.width(),mode.height());
                output=new Surface(texture);
                listener.onMode(mode);
                opening=true;
                manager.openCamera(mode.cameraId(),new CameraDevice.StateCallback() {
                    @Override public void onOpened(CameraDevice camera) {
                        opening=false; device=camera;
                        if (closed) { camera.close(); return; }
                        configure(camera,mode,selected.characteristics());
                    }
                    @Override public void onDisconnected(CameraDevice camera) {
                        if (!closed) listener.onError("相机连接中断");
                        closed=true; camera.close();
                    }
                    @Override public void onError(CameraDevice camera,int error) {
                        if (!closed) listener.onError("Camera2 打开失败，错误码 " + error);
                        closed=true; camera.close();
                    }
                    @Override public void onClosed(CameraDevice camera) { release(); }
                },handler);
            } catch (Exception e) {
                opening=false; fail("高速相机启动失败："+e);
            }
        });
    }

    private static SelectedMode findMode(CameraManager manager) throws CameraAccessException {
        List<CameraModeSelector.Mode> modes=new ArrayList<>();
        Map<String,CameraCharacteristics> characteristicsById=new HashMap<>();
        for (String id:manager.getCameraIdList()) {
            CameraCharacteristics c=manager.getCameraCharacteristics(id);
            Integer facing=c.get(CameraCharacteristics.LENS_FACING);
            if (facing == null || facing != CameraCharacteristics.LENS_FACING_BACK) continue;
            StreamConfigurationMap map=c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            Integer rotation=c.get(CameraCharacteristics.SENSOR_ORIENTATION);
            if (map == null || rotation == null) continue;
            characteristicsById.put(id,c);
            int[] caps=c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
            boolean high=caps != null && Arrays.stream(caps).anyMatch(
                    v -> v==CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_CONSTRAINED_HIGH_SPEED_VIDEO);
            if (high) for (Size size:map.getHighSpeedVideoSizes())
                for (Range<Integer> range:map.getHighSpeedVideoFpsRangesFor(size))
                    modes.add(new CameraModeSelector.Mode(id,size.getWidth(),size.getHeight(),rotation,true,
                            range.getLower(),range.getUpper(),0));
            Range<Integer>[] ranges=c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            Size[] sizes=map.getOutputSizes(SurfaceTexture.class);
            if (ranges != null && sizes != null) for (Range<Integer> range:ranges)
                for (Size size:sizes) {
                    long duration=map.getOutputMinFrameDuration(SurfaceTexture.class,size);
                    modes.add(new CameraModeSelector.Mode(id,size.getWidth(),size.getHeight(),rotation,false,
                            range.getLower(),range.getUpper(),duration));
                }
        }
        CameraModeSelector.Mode mode=CameraModeSelector.selectPreferredHighSpeed(modes);
        return new SelectedMode(mode,characteristicsById.get(mode.cameraId()));
    }

    private static boolean contains(int[] values,int target) {
        if (values == null) return false;
        for (int value:values) if (value == target) return true;
        return false;
    }

    private static void applyLowLatencySettings(CaptureRequest.Builder builder,CameraCharacteristics c) {
        if (c == null) return;
        if (contains(c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES),
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO))
            builder.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
        if (contains(c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES),
                CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO))
            builder.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO);
        if (contains(c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES),
                CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF))
            builder.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        if (contains(c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION),
                CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF))
            builder.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        int[] nrModes=c.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES);
        if (contains(nrModes,CaptureRequest.NOISE_REDUCTION_MODE_FAST))
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE,CaptureRequest.NOISE_REDUCTION_MODE_FAST);
        else if (contains(nrModes,CaptureRequest.NOISE_REDUCTION_MODE_OFF))
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE,CaptureRequest.NOISE_REDUCTION_MODE_OFF);
        int[] edgeModes=c.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES);
        if (contains(edgeModes,CaptureRequest.EDGE_MODE_FAST))
            builder.set(CaptureRequest.EDGE_MODE,CaptureRequest.EDGE_MODE_FAST);
        else if (contains(edgeModes,CaptureRequest.EDGE_MODE_OFF))
            builder.set(CaptureRequest.EDGE_MODE,CaptureRequest.EDGE_MODE_OFF);
        if (contains(c.get(CameraCharacteristics.HOT_PIXEL_AVAILABLE_HOT_PIXEL_MODES),
                CaptureRequest.HOT_PIXEL_MODE_FAST))
            builder.set(CaptureRequest.HOT_PIXEL_MODE,CaptureRequest.HOT_PIXEL_MODE_FAST);
        if (contains(c.get(CameraCharacteristics.COLOR_CORRECTION_AVAILABLE_ABERRATION_MODES),
                CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_FAST))
            builder.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
                    CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_FAST);
    }

    private void configure(CameraDevice camera,CameraModeSelector.Mode mode,CameraCharacteristics characteristics) {
        try {
            List<Surface> targets=new ArrayList<>(2);
            targets.add(output);
            if (mode.highSpeed() && useHighSpeedImageReader) {
                imageThread=new HandlerThread("fydnn-camera2-hs",Process.THREAD_PRIORITY_URGENT_DISPLAY);
                imageThread.start();
                Handler imgHandler=new Handler(imageThread.getLooper());
                int maxImages=mode.maxFps()>=240 ? 24 : 16;
                highSpeedReader=ImageReader.newInstance(mode.width(),mode.height(),
                        ImageFormat.PRIVATE,maxImages,
                        HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE);
                highSpeedReader.setOnImageAvailableListener(reader -> {
                    while (true) {
                        Image img;
                        try { img=reader.acquireNextImage(); }
                        catch (Throwable ignored) { break; }
                        if (img==null) break;
                        if (closed) { img.close(); continue; }
                        // Wait for ISP producer fence before GPU samples the HardwareBuffer (eliminates AFBC flicker/tearing).
                        if (Build.VERSION.SDK_INT >= 33) {
                            try (SyncFence fence = img.getFence()) {
                                if (fence.isValid()) fence.await(Duration.ofMillis(16));
                            } catch (Throwable ignored) {}
                        }
                        if (closed) img.close();
                        else listener.onHighSpeedImage(img);
                    }
                },imgHandler);
                targets.add(highSpeedReader.getSurface());
            }
            Range<Integer> targetFps=new Range<>(mode.minFps(),mode.maxFps());
            List<OutputConfiguration> outputs=new ArrayList<>(targets.size());
            for (Surface s:targets) outputs.add(new OutputConfiguration(s));
            SessionConfiguration config=new SessionConfiguration(
                    mode.highSpeed()?SessionConfiguration.SESSION_HIGH_SPEED:SessionConfiguration.SESSION_REGULAR,
                    outputs,handler::post,new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession configured) {
                    if (closed) { configured.close(); return; }
                    session=configured;
                    try {
                        CaptureRequest.Builder builder=camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
                        for (Surface s:targets) builder.addTarget(s);
                        builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,targetFps);
                        builder.set(CaptureRequest.CONTROL_MODE,CaptureRequest.CONTROL_MODE_AUTO);
                        applyLowLatencySettings(builder,characteristics);
                        if (mode.highSpeed()) {
                            CameraConstrainedHighSpeedCaptureSession high=(CameraConstrainedHighSpeedCaptureSession)configured;
                            high.setRepeatingBurst(high.createHighSpeedRequestList(builder.build()),captureCallback,handler);
                        } else configured.setRepeatingRequest(builder.build(),captureCallback,handler);
                    } catch (Exception e) { fail("固定 "+mode.maxFps()+" FPS 请求失败："+e); }
                }
                @Override public void onConfigureFailed(CameraCaptureSession failed) {
                    failed.close(); fail("Camera2 拒绝 "+mode.maxFps()+" FPS 会话配置（未降低帧率）");
                }
            });
            // MediaTek SMVR HAL requires CONTROL_AE_TARGET_FPS_RANGE in session parameters at configureStreams time
            // to select the true 120/240 FPS sensor mode instead of falling back to 30 FPS.
            CaptureRequest.Builder sessionParams=camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            sessionParams.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,targetFps);
            sessionParams.set(CaptureRequest.CONTROL_MODE,CaptureRequest.CONTROL_MODE_AUTO);
            applyLowLatencySettings(sessionParams,characteristics);
            config.setSessionParameters(sessionParams.build());
            camera.createCaptureSession(config);
        } catch (Exception e) { fail(mode.maxFps()+" FPS 会话创建失败："+e); }
    }

    private final CameraCaptureSession.CaptureCallback captureCallback=new CameraCaptureSession.CaptureCallback() {
        @Override public void onCaptureCompleted(CameraCaptureSession session,CaptureRequest request,TotalCaptureResult result) {
            Long time=result.get(CaptureResult.SENSOR_TIMESTAMP);
            if (!closed && time != null) {
                listener.onCapture(time);
                listener.onCaptureMetadata(result.getFrameNumber(),time,result.get(CaptureResult.SENSOR_FRAME_DURATION),
                        result.get(CaptureResult.SENSOR_EXPOSURE_TIME),result.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE));
            }
        }
        @Override public void onCaptureFailed(CameraCaptureSession session,CaptureRequest request,CaptureFailure failure) {
            if (!closed) fail("Camera2 采集失败，reason="+failure.getReason());
        }
    };

    private void fail(String message) {
        if (!closed) listener.onError(message);
        close();
    }
    @Override public void close() {
        if (!closeRequested.compareAndSet(false,true)) return;
        closed=true;
        handler.post(() -> {
            if (session != null) { session.close(); session=null; }
            if (device != null) { device.close(); device=null; }
            else if (!opening) release();
        });
    }
    private void release() {
        if (highSpeedReader != null) {
            highSpeedReader.setOnImageAvailableListener(null,null);
            highSpeedReader.close();
            highSpeedReader=null;
        }
        if (imageThread != null) { imageThread.quitSafely(); imageThread=null; }
        if (output != null) { output.release(); output=null; }
        thread.quitSafely();
    }
}
