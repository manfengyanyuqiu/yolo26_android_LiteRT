package com.fydnn.dimensity;

import android.app.Instrumentation;
import android.graphics.ImageFormat;
import android.graphics.SurfaceTexture;
import android.hardware.HardwareBuffer;
import android.hardware.camera2.*;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaCodec;
import android.media.MediaFormat;
import android.opengl.*;
import android.os.*;
import android.util.Range;
import android.view.Surface;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/** Measures actual camera timestamps without NPU, swap/vsync or UI-frame pacing. */
final class CameraCaptureDeviceCheck {
    static void run(Instrumentation test,Bundle args,PrintWriter report) throws Exception {
        if ("true".equals(args.getString("probeHighSpeed"))) {
            probeHighSpeedModes(test, report);
            return;
        }
        if ("v2".equals(args.getString("probeHighSpeed"))) {
            probeHighSpeedV2(test, report);
            return;
        }
        if ("240".equals(args.getString("probeHighSpeed"))) {
            probe240Fps(test, report);
            return;
        }
        EGLDisplay display=EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        if(!EGL14.eglInitialize(display,new int[2],0,new int[2],0)) throw new AssertionError("EGL init");
        EGLConfig[] configs=new EGLConfig[1];int[] n=new int[1];
        if(!EGL14.eglChooseConfig(display,new int[]{EGL14.EGL_RENDERABLE_TYPE,0x40,EGL14.EGL_SURFACE_TYPE,EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE,8,EGL14.EGL_GREEN_SIZE,8,EGL14.EGL_BLUE_SIZE,8,EGL14.EGL_NONE},0,configs,0,1,n,0) || n[0]==0)
            throw new AssertionError("EGL config");
        EGLContext context=EGL14.eglCreateContext(display,configs[0],EGL14.EGL_NO_CONTEXT,new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION,3,EGL14.EGL_NONE},0);
        EGLSurface surface=EGL14.eglCreatePbufferSurface(display,configs[0],new int[]{EGL14.EGL_WIDTH,1,EGL14.EGL_HEIGHT,1,EGL14.EGL_NONE},0);
        if(!EGL14.eglMakeCurrent(display,surface,surface,context))throw new AssertionError("EGL current");
        int[] texture=new int[2];GLES20.glGenTextures(2,texture,0);
        HandlerThread callbacks=new HandlerThread("camera-test-frames");callbacks.start();
        Semaphore frames=new Semaphore(0);ArrayList<Long> timestamps=new ArrayList<>();
        AtomicReference<String> error=new AtomicReference<>();
        AtomicReference<Image> pendingHs=new AtomicReference<>();
        AtomicInteger hsArrived=new AtomicInteger();
        AtomicLong hsArrivedFirst=new AtomicLong(), hsArrivedLast=new AtomicLong();
        SurfaceTexture st = new SurfaceTexture(texture[0]);
        Image inFlightImg=null; HardwareBuffer inFlightHw=null; long inFlightEgl=0;
        try {
            st.setOnFrameAvailableListener(t->frames.release(),new Handler(callbacks.getLooper()));
            try(Camera2Source camera=new Camera2Source(test.getTargetContext(),new Camera2Source.Listener() {
                @Override public void onMode(CameraModeSelector.Mode mode) {synchronized(report){report.println("mode="+mode);report.flush();}}
                @Override public void onCapture(long timestamp) {synchronized(timestamps){timestamps.add(timestamp);}}
                @Override public void onHighSpeedImage(Image image) {
                    long ts=image.getTimestamp();
                    hsArrivedFirst.compareAndSet(0,ts);
                    hsArrivedLast.set(ts);
                    hsArrived.incrementAndGet();
                    Image prev=pendingHs.getAndSet(image);
                    if(prev!=null) prev.close();
                    frames.release();
                }
                @Override public void onError(String message) {error.set(message);frames.release();}
                @Override public void onCaptureMetadata(long frame,long ts,Long duration,Long exposure,Range<Integer> fps) {
                    synchronized(timestamps){if(timestamps.size()<=8 || timestamps.size()%120==0) synchronized(report){
                        report.println("capture frame="+frame+" ts="+ts+" duration="+duration+" exposure="+exposure+" range="+fps);report.flush();}}
                }
            },true)) {
                camera.start(st);long first=0,last=0,hsFirst=0,hsLast=0,started=System.nanoTime();int consumed=0,hsBound=0;
                long deadline=started+TimeUnit.SECONDS.toNanos(Integer.parseInt(args.getString("seconds","6")));
                while(System.nanoTime()<deadline && error.get()==null) {
                    if(!frames.tryAcquire(500,TimeUnit.MILLISECONDS))continue;
                    frames.drainPermits();
                    st.updateTexImage();long timestamp=st.getTimestamp();
                    if(timestamp!=0 && timestamp!=last) {
                        if(consumed==0) {
                            float[] m=new float[16]; st.getTransformMatrix(m);
                            report.println("st_transform_matrix="+Arrays.toString(m)); report.flush();
                        }
                        last=timestamp; if(first==0)first=timestamp; consumed++;
                    }
                    Image hs=pendingHs.getAndSet(null);
                    if(hs!=null) {
                        HardwareBuffer hw=hs.getHardwareBuffer();
                        if(hw!=null) {
                            long eglImg=NativeCameraSession.bindHardwareBuffer(texture[1],hw);
                            if(inFlightEgl!=0) NativeCameraSession.destroyEglImage(inFlightEgl);
                            if(inFlightHw!=null) inFlightHw.close();
                            if(inFlightImg!=null) inFlightImg.close();
                            inFlightEgl=eglImg; inFlightHw=hw; inFlightImg=hs;
                            long hts=hs.getTimestamp();
                            if(hts!=0 && hts!=hsLast) { if(hsFirst==0)hsFirst=hts; hsLast=hts; hsBound++; }
                        } else {
                            hs.close();
                        }
                    }
                }
                if(error.get()!=null)throw new AssertionError(error.get());
                int ha=hsArrived.get();
                double haFps=ha>1?(ha-1)*1e9/(hsArrivedLast.get()-hsArrivedFirst.get()):0;
                double hbFps=hsBound>1?(hsBound-1)*1e9/(hsLast-hsFirst):0;
                synchronized(timestamps){
                    report.printf(Locale.US,"capture_callbacks=%d; callback_timestamp_fps=%.3f; preview_consumed=%d; preview_fps=%.3f; hs_arrived=%d; hs_arrived_fps=%.3f; hs_egl_bound=%d; hs_egl_bound_fps=%.3f%n",
                            timestamps.size(),timestamps.size()>1?(timestamps.size()-1)*1e9/(timestamps.get(timestamps.size()-1)-timestamps.get(0)):0,
                            consumed,consumed>1?(consumed-1)*1e9/(last-first):0,
                            ha,haFps,hsBound,hbFps);
                }
                report.println("capture-only PASS");report.flush();
            }
        } finally {
            Image rem=pendingHs.getAndSet(null); if(rem!=null) rem.close();
            if(inFlightEgl!=0) NativeCameraSession.destroyEglImage(inFlightEgl);
            if(inFlightHw!=null) inFlightHw.close();
            if(inFlightImg!=null) inFlightImg.close();
            st.setOnFrameAvailableListener(null);
            st.release();
            callbacks.quitSafely();GLES20.glDeleteTextures(2,texture,0);
            EGL14.eglMakeCurrent(display,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_CONTEXT);
            EGL14.eglDestroySurface(display,surface);EGL14.eglDestroyContext(display,context);EGL14.eglTerminate(display);
        }
    }

    private static void probeHighSpeedModes(Instrumentation test, PrintWriter report) throws Exception {
        CameraManager mgr = test.getTargetContext().getSystemService(CameraManager.class);
        CameraCharacteristics c = mgr.getCameraCharacteristics("0");
        for (CameraCharacteristics.Key<?> k : c.getKeys()) {
            String n = k.getName();
            if (n.contains("smvr") || n.contains("Smvr") || n.contains("highSpeed") || n.contains("Fps") || n.contains("fps")) {
                Object v = c.get(k);
                String s = (v instanceof int[] a) ? Arrays.toString(a) : (v instanceof Object[] o) ? Arrays.toString(o) : String.valueOf(v);
                report.println("KEY " + n + " = " + s);
            }
        }
        report.flush();

        // Prepare EGL + dummy SurfaceTexture for preview tests
        EGLDisplay display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        EGL14.eglInitialize(display, new int[2], 0, new int[2], 0);
        EGLConfig[] configs = new EGLConfig[1]; int[] num = new int[1];
        EGL14.eglChooseConfig(display, new int[]{EGL14.EGL_RENDERABLE_TYPE, 0x40, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_NONE}, 0, configs, 0, 1, num, 0);
        EGLContext ctx = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        EGLSurface pbuf = EGL14.eglCreatePbufferSurface(display, configs[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(display, pbuf, pbuf, ctx);
        int[] tex = new int[1]; GLES20.glGenTextures(1, tex, 0);

        try {
            // A: ImageReader PRIVATE with USAGE_VIDEO_ENCODE | USAGE_GPU_SAMPLED_IMAGE (sole surface, HIGH_SPEED 120)
            runOneProbe(mgr, report, "A_IR_PRIV_VID_GPU_HS120", true, new Range<>(120, 120), false, tex[0],
                    ImageFormat.PRIVATE, HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE, false);
            // B: SurfaceTexture + ImageReader PRIVATE (USAGE_VIDEO_ENCODE | USAGE_GPU_SAMPLED_IMAGE), HIGH_SPEED 120
            runOneProbe(mgr, report, "B_ST_PLUS_IR_PRIV_VID_GPU_HS120", true, new Range<>(120, 120), true, tex[0],
                    ImageFormat.PRIVATE, HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE, false);
            // C: SurfaceTexture + ImageReader YUV_420_888 (USAGE_VIDEO_ENCODE | USAGE_GPU_SAMPLED_IMAGE), HIGH_SPEED 120
            runOneProbe(mgr, report, "C_ST_PLUS_IR_YUV_VID_GPU_HS120", true, new Range<>(120, 120), true, tex[0],
                    ImageFormat.YUV_420_888, HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE, false);
            // D: Sole ImageReader PRIVATE with USAGE_VIDEO_ENCODE only, HIGH_SPEED 120
            runOneProbe(mgr, report, "D_IR_PRIV_VID_ONLY_HS120", true, new Range<>(120, 120), false, tex[0],
                    ImageFormat.PRIVATE, HardwareBuffer.USAGE_VIDEO_ENCODE, false);
            // E: SurfaceTexture + MediaCodec persistent input surface, HIGH_SPEED 120
            runOneProbe(mgr, report, "E_ST_PLUS_MEDIACODEC_HS120", true, new Range<>(120, 120), true, tex[0],
                    0, 0, true);
            // F: Regular session 60 FPS with SurfaceTexture (control)
            runOneProbe(mgr, report, "F_ST_REGULAR_60", false, new Range<>(60, 60), true, tex[0],
                    0, 0, false);
            // G: HIGH_SPEED 120 with [30, 120] range + ImageReader PRIVATE VIDEO_ENCODE|GPU
            runOneProbe(mgr, report, "G_IR_PRIV_VID_GPU_HS_30_120", true, new Range<>(30, 120), false, tex[0],
                    ImageFormat.PRIVATE, HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE, false);
        } finally {
            GLES20.glDeleteTextures(1, tex, 0);
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            EGL14.eglDestroySurface(display, pbuf); EGL14.eglDestroyContext(display, ctx); EGL14.eglTerminate(display);
        }
        report.println("PROBE_DONE"); report.flush();
    }

    @SuppressWarnings("unchecked")
    private static void probeHighSpeedV2(Instrumentation test, PrintWriter report) throws Exception {
        CameraManager mgr = test.getTargetContext().getSystemService(CameraManager.class);
        report.println("CAMERA_IDS=" + Arrays.toString(mgr.getCameraIdList()));
        CameraCharacteristics c = mgr.getCameraCharacteristics("0");
        CaptureRequest.Key<int[]> smvrKey = null;
        CaptureRequest.Key<int[]> smvrV2Key = null;
        List<CaptureRequest.Key<?>> skeys = c.getAvailableSessionKeys();
        if (skeys != null) {
            for (CaptureRequest.Key<?> k : skeys) {
                String n = k.getName();
                String nl = n.toLowerCase(Locale.ROOT);
                if (nl.contains("smvr") || nl.contains("fps") || nl.contains("high") || nl.contains("speed")
                        || nl.contains("slow") || nl.contains("video") || nl.contains("vivo") || nl.contains("record")) {
                    report.println("SKEY " + n);
                }
                if (n.equals("com.mediatek.smvrfeature.smvrMode")) smvrKey = (CaptureRequest.Key<int[]>) k;
                if (n.equals("com.mediatek.smvrfeature.smvrV2Mode")) smvrV2Key = (CaptureRequest.Key<int[]>) k;
            }
        }
        List<CaptureRequest.Key<?>> rkeys = c.getAvailableCaptureRequestKeys();
        if (rkeys != null) {
            for (CaptureRequest.Key<?> k : rkeys) {
                String n = k.getName();
                String nl = n.toLowerCase(Locale.ROOT);
                if (nl.contains("smvr") || nl.contains("highspeed") || nl.contains("slowmo") || nl.contains("fps")) {
                    report.println("RKEY " + n);
                }
                if (smvrKey == null && n.equals("com.mediatek.smvrfeature.smvrMode")) smvrKey = (CaptureRequest.Key<int[]>) k;
                if (smvrV2Key == null && n.equals("com.mediatek.smvrfeature.smvrV2Mode")) smvrV2Key = (CaptureRequest.Key<int[]>) k;
            }
        }
        report.println("FOUND smvrKey=" + smvrKey + " smvrV2Key=" + smvrV2Key);
        report.flush();

        EGLDisplay display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        EGL14.eglInitialize(display, new int[2], 0, new int[2], 0);
        EGLConfig[] configs = new EGLConfig[1]; int[] num = new int[1];
        EGL14.eglChooseConfig(display, new int[]{EGL14.EGL_RENDERABLE_TYPE, 0x40, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_NONE}, 0, configs, 0, 1, num, 0);
        EGLContext ctx = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        EGLSurface pbuf = EGL14.eglCreatePbufferSurface(display, configs[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(display, pbuf, pbuf, ctx);
        int[] tex = new int[1]; GLES20.glGenTextures(1, tex, 0);
        long vidGpu = HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE;
        try {
            // H1: HS120 + setSessionParameters([120,120]) + IR sole
            runProbeV2(mgr, report, "H1_HS120_SP_IR_SOLE", true, new Range<>(120, 120), false, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, null, null);
            // H2: HS120 + setSessionParameters([120,120]) + ST + IR
            runProbeV2(mgr, report, "H2_HS120_SP_ST_IR", true, new Range<>(120, 120), true, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, null, null);
            // H3: HS120 + SP + MANUAL AE_OFF (dur=8.33ms, exp=4ms) + IR sole
            runProbeV2(mgr, report, "H3_HS120_SP_MANUAL_IR", true, new Range<>(120, 120), false, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, true, 8_333_333L, 4_000_000L, null, null);
            // H4: REGULAR [60,60] + setSessionParameters([60,60]) + ST
            runProbeV2(mgr, report, "H4_REG60_SP_ST", false, new Range<>(60, 60), true, tex[0],
                    0, 0, true, false, 0, 0, null, null);
            // H5: REGULAR [60,60] + SP + MANUAL AE_OFF (dur=16.66ms, exp=8ms) + ST
            runProbeV2(mgr, report, "H5_REG60_SP_MANUAL_ST", false, new Range<>(60, 60), true, tex[0],
                    0, 0, true, true, 16_666_666L, 8_000_000L, null, null);
            // H6: REGULAR + SP(smvrKey=[120, 4]) + IR sole
            if (smvrKey != null) {
                runProbeV2(mgr, report, "H6_REG_SMVR_120_4_IR", false, new Range<>(30, 120), false, tex[0],
                        ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, smvrKey, new int[]{120, 4});
                runProbeV2(mgr, report, "H7_HS120_SMVR_120_4_IR", true, new Range<>(120, 120), false, tex[0],
                        ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, smvrKey, new int[]{120, 4});
            }
            if (smvrV2Key != null) {
                runProbeV2(mgr, report, "H8_REG_SMVRV2_60_120_2_ST_IR", false, new Range<>(60, 120), true, tex[0],
                        ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, smvrV2Key, new int[]{60, 120, 2});
                runProbeV2(mgr, report, "H9_HS120_SMVRV2_60_120_2_ST_IR", true, new Range<>(120, 120), true, tex[0],
                        ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, smvrV2Key, new int[]{60, 120, 2});
            }
        } finally {
            GLES20.glDeleteTextures(1, tex, 0);
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            EGL14.eglDestroySurface(display, pbuf); EGL14.eglDestroyContext(display, ctx); EGL14.eglTerminate(display);
        }
        report.println("PROBE_V2_DONE"); report.flush();
    }

    private static void probe240Fps(Instrumentation test, PrintWriter report) throws Exception {
        CameraManager mgr = test.getTargetContext().getSystemService(CameraManager.class);
        CameraCharacteristics c = mgr.getCameraCharacteristics("0");
        android.hardware.camera2.params.StreamConfigurationMap map =
                c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map != null) {
            for (android.util.Size sz : map.getHighSpeedVideoSizes()) {
                report.println("HS_SIZE " + sz + " -> " + Arrays.toString(map.getHighSpeedVideoFpsRangesFor(sz)));
            }
        }
        report.flush();

        EGLDisplay display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        EGL14.eglInitialize(display, new int[2], 0, new int[2], 0);
        EGLConfig[] configs = new EGLConfig[1]; int[] num = new int[1];
        EGL14.eglChooseConfig(display, new int[]{EGL14.EGL_RENDERABLE_TYPE, 0x40, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_NONE}, 0, configs, 0, 1, num, 0);
        EGLContext ctx = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        EGLSurface pbuf = EGL14.eglCreatePbufferSurface(display, configs[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(display, pbuf, pbuf, ctx);
        int[] tex = new int[1]; GLES20.glGenTextures(1, tex, 0);
        long vidGpu = HardwareBuffer.USAGE_VIDEO_ENCODE | HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE;
        try {
            runProbeV2(mgr, report, "P1_HS240_SP_ST_IR", true, new Range<>(240, 240), true, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, null, null);
            runProbeV2(mgr, report, "P2_HS240_SP_IR_SOLE", true, new Range<>(240, 240), false, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, null, null);
            runProbeV2(mgr, report, "P3_HS_30_240_SP_ST_IR", true, new Range<>(30, 240), true, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, false, 0, 0, null, null);
            runProbeV2(mgr, report, "P4_HS240_MANUAL_ST_IR", true, new Range<>(240, 240), true, tex[0],
                    ImageFormat.PRIVATE, vidGpu, true, true, 4_166_666L, 3_500_000L, null, null);
        } finally {
            GLES20.glDeleteTextures(1, tex, 0);
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            EGL14.eglDestroySurface(display, pbuf); EGL14.eglDestroyContext(display, ctx); EGL14.eglTerminate(display);
        }
        report.println("PROBE_240_DONE"); report.flush();
    }

    private static void runProbeV2(CameraManager mgr, PrintWriter report, String tag,
            boolean highSpeed, Range<Integer> fpsRange, boolean useSt, int texId,
            int irFormat, long irUsage, boolean setSessionParams, boolean manualExposure,
            long frameDurNs, long expNs, CaptureRequest.Key<int[]> vendorKey, int[] vendorVal) {
        HandlerThread camThread = new HandlerThread("probe-cam2"); camThread.start();
        Handler camH = new Handler(camThread.getLooper());
        HandlerThread imgThread = new HandlerThread("probe-img2"); imgThread.start();
        Handler imgH = new Handler(imgThread.getLooper());
        SurfaceTexture st = null; Surface stSurface = null;
        ImageReader ir = null;
        CameraDevice[] devRef = new CameraDevice[1];
        CameraCaptureSession[] sesRef = new CameraCaptureSession[1];
        try {
            List<Surface> targets = new ArrayList<>();
            Semaphore stFrames = new Semaphore(0);
            if (useSt) {
                st = new SurfaceTexture(texId);
                st.setDefaultBufferSize(1280, 720);
                st.setOnFrameAvailableListener(t -> stFrames.release(), imgH);
                stSurface = new Surface(st);
                targets.add(stSurface);
            }
            AtomicInteger irCount = new AtomicInteger();
            AtomicLong irFirst = new AtomicLong(), irLast = new AtomicLong();
            if (irFormat != 0) {
                ir = ImageReader.newInstance(1280, 720, irFormat, 24, irUsage);
                ir.setOnImageAvailableListener(reader -> {
                    while (true) {
                        Image img;
                        try { img = reader.acquireNextImage(); } catch (Throwable ignored) { break; }
                        if (img == null) break;
                        try {
                            long ts = img.getTimestamp();
                            irFirst.compareAndSet(0, ts);
                            irLast.set(ts);
                            irCount.incrementAndGet();
                        } finally { img.close(); }
                    }
                }, imgH);
                targets.add(ir.getSurface());
            }
            CountDownLatch opened = new CountDownLatch(1);
            AtomicReference<String> err = new AtomicReference<>();
            mgr.openCamera("0", new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) { devRef[0] = d; opened.countDown(); }
                @Override public void onDisconnected(CameraDevice d) { err.set("disconnected"); opened.countDown(); }
                @Override public void onError(CameraDevice d, int e) { err.set("openErr=" + e); opened.countDown(); }
            }, camH);
            if (!opened.await(5, TimeUnit.SECONDS) || devRef[0] == null) {
                report.println(tag + ": OPEN_FAIL " + err.get()); report.flush(); return;
            }
            List<OutputConfiguration> outs = new ArrayList<>();
            for (Surface s : targets) outs.add(new OutputConfiguration(s));
            CountDownLatch configured = new CountDownLatch(1);
            SessionConfiguration sc = new SessionConfiguration(
                    highSpeed ? SessionConfiguration.SESSION_HIGH_SPEED : SessionConfiguration.SESSION_REGULAR,
                    outs, camH::post, new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession s) { sesRef[0] = s; configured.countDown(); }
                @Override public void onConfigureFailed(CameraCaptureSession s) { err.set("configFailed"); configured.countDown(); }
            });
            if (setSessionParams) {
                CaptureRequest.Builder sp = devRef[0].createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
                sp.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange);
                if (vendorKey != null && vendorVal != null) sp.set(vendorKey, vendorVal);
                sc.setSessionParameters(sp.build());
            }
            devRef[0].createCaptureSession(sc);
            if (!configured.await(5, TimeUnit.SECONDS) || sesRef[0] == null) {
                report.println(tag + ": CONFIG_FAIL " + err.get()); report.flush(); return;
            }
            ArrayList<Long> cbTs = new ArrayList<>();
            AtomicReference<String> firstMeta = new AtomicReference<>("");
            CaptureRequest.Builder b = devRef[0].createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            for (Surface s : targets) b.addTarget(s);
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange);
            b.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_OFF);
            if (vendorKey != null && vendorVal != null) b.set(vendorKey, vendorVal);
            if (manualExposure) {
                b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDurNs);
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, expNs);
                b.set(CaptureRequest.SENSOR_SENSITIVITY, 800);
            } else {
                b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            }
            CameraCaptureSession.CaptureCallback cb = new CameraCaptureSession.CaptureCallback() {
                @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult res) {
                    Long ts = res.get(CaptureResult.SENSOR_TIMESTAMP);
                    if (ts != null) synchronized (cbTs) {
                        cbTs.add(ts);
                        if (cbTs.size() == 2) {
                            firstMeta.set("dur=" + res.get(CaptureResult.SENSOR_FRAME_DURATION)
                                    + " exp=" + res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                                    + " rng=" + res.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE)
                                    + " dtMs=" + String.format(Locale.US, "%.2f", (cbTs.get(1) - cbTs.get(0)) / 1e6));
                        }
                    }
                }
            };
            int listSize = 1;
            if (highSpeed) {
                CameraConstrainedHighSpeedCaptureSession hs = (CameraConstrainedHighSpeedCaptureSession) sesRef[0];
                List<CaptureRequest> reqs = hs.createHighSpeedRequestList(b.build());
                listSize = reqs.size();
                hs.setRepeatingBurst(reqs, cb, camH);
            } else {
                sesRef[0].setRepeatingRequest(b.build(), cb, camH);
            }
            long stFirst = 0, stLast = 0; int stCount = 0;
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (System.nanoTime() < deadline) {
                if (useSt) {
                    if (stFrames.tryAcquire(100, TimeUnit.MILLISECONDS)) {
                        stFrames.drainPermits();
                        st.updateTexImage();
                        long ts = st.getTimestamp();
                        if (ts != 0 && ts != stLast) {
                            if (stFirst == 0) stFirst = ts;
                            stLast = ts; stCount++;
                        }
                    }
                } else {
                    Thread.sleep(50);
                }
            }
            double cbFps; int cbN;
            synchronized (cbTs) {
                cbN = cbTs.size();
                cbFps = cbN > 1 ? (cbN - 1) * 1e9 / (cbTs.get(cbN - 1) - cbTs.get(0)) : 0;
            }
            double stFps = stCount > 1 ? (stCount - 1) * 1e9 / (stLast - stFirst) : 0;
            int irN = irCount.get();
            double irFps = irN > 1 ? (irN - 1) * 1e9 / (irLast.get() - irFirst.get()) : 0;
            report.printf(Locale.US, "%s: reqList=%d cb=%d(%.2f FPS) st=%d(%.2f FPS) ir=%d(%.2f FPS) [%s]%n",
                    tag, listSize, cbN, cbFps, stCount, stFps, irN, irFps, firstMeta.get());
            report.flush();
        } catch (Throwable t) {
            report.println(tag + ": EXC " + t); report.flush();
        } finally {
            try { if (sesRef[0] != null) sesRef[0].close(); } catch (Throwable ignored) {}
            try { if (devRef[0] != null) devRef[0].close(); } catch (Throwable ignored) {}
            try { if (ir != null) ir.close(); } catch (Throwable ignored) {}
            try { if (stSurface != null) stSurface.release(); } catch (Throwable ignored) {}
            try { if (st != null) { st.setOnFrameAvailableListener(null); st.release(); } } catch (Throwable ignored) {}
            camThread.quitSafely(); imgThread.quitSafely();
            try { Thread.sleep(200); } catch (InterruptedException ignored) {}
        }
    }

    private static void runOneProbe(CameraManager mgr, PrintWriter report, String tag,
            boolean highSpeed, Range<Integer> fpsRange, boolean useSt, int texId,
            int irFormat, long irUsage, boolean useCodec) {
        HandlerThread camThread = new HandlerThread("probe-cam"); camThread.start();
        Handler camH = new Handler(camThread.getLooper());
        HandlerThread imgThread = new HandlerThread("probe-img"); imgThread.start();
        Handler imgH = new Handler(imgThread.getLooper());
        SurfaceTexture st = null; Surface stSurface = null;
        ImageReader ir = null;
        MediaCodec codec = null; Surface codecSurface = null;
        CameraDevice[] devRef = new CameraDevice[1];
        CameraCaptureSession[] sesRef = new CameraCaptureSession[1];
        try {
            List<Surface> targets = new ArrayList<>();
            Semaphore stFrames = new Semaphore(0);
            if (useSt) {
                st = new SurfaceTexture(texId);
                st.setDefaultBufferSize(1280, 720);
                st.setOnFrameAvailableListener(t -> stFrames.release(), imgH);
                stSurface = new Surface(st);
                targets.add(stSurface);
            }
            AtomicInteger irCount = new AtomicInteger();
            AtomicLong irFirst = new AtomicLong(), irLast = new AtomicLong();
            if (irFormat != 0) {
                ir = ImageReader.newInstance(1280, 720, irFormat, 12, irUsage);
                ir.setOnImageAvailableListener(reader -> {
                    try (Image img = reader.acquireNextImage()) {
                        if (img != null) {
                            long ts = img.getTimestamp();
                            irFirst.compareAndSet(0, ts);
                            irLast.set(ts);
                            irCount.incrementAndGet();
                        }
                    } catch (Throwable ignored) {}
                }, imgH);
                targets.add(ir.getSurface());
            }
            AtomicInteger codecCount = new AtomicInteger();
            AtomicLong codecFirst = new AtomicLong(), codecLast = new AtomicLong();
            if (useCodec) {
                codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
                MediaFormat fmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, 1280, 720);
                fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, android.media.MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
                fmt.setInteger(MediaFormat.KEY_BIT_RATE, 12_000_000);
                fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 120);
                fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
                codec.setCallback(new MediaCodec.Callback() {
                    @Override public void onInputBufferAvailable(MediaCodec m, int i) {}
                    @Override public void onOutputBufferAvailable(MediaCodec m, int i, MediaCodec.BufferInfo info) {
                        if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            long ts = info.presentationTimeUs * 1000L;
                            codecFirst.compareAndSet(0, ts);
                            codecLast.set(ts);
                            codecCount.incrementAndGet();
                        }
                        try { m.releaseOutputBuffer(i, false); } catch (Throwable ignored) {}
                    }
                    @Override public void onError(MediaCodec m, MediaCodec.CodecException e) {}
                    @Override public void onOutputFormatChanged(MediaCodec m, MediaFormat f) {}
                }, imgH);
                codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
                codecSurface = codec.createInputSurface();
                codec.start();
                targets.add(codecSurface);
            }

            CountDownLatch opened = new CountDownLatch(1);
            AtomicReference<String> err = new AtomicReference<>();
            mgr.openCamera("0", new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) { devRef[0] = d; opened.countDown(); }
                @Override public void onDisconnected(CameraDevice d) { err.set("disconnected"); opened.countDown(); }
                @Override public void onError(CameraDevice d, int e) { err.set("openErr=" + e); opened.countDown(); }
            }, camH);
            if (!opened.await(5, TimeUnit.SECONDS) || devRef[0] == null) {
                report.println(tag + ": OPEN_FAIL " + err.get()); report.flush(); return;
            }
            List<OutputConfiguration> outs = new ArrayList<>();
            for (Surface s : targets) outs.add(new OutputConfiguration(s));
            CountDownLatch configured = new CountDownLatch(1);
            SessionConfiguration sc = new SessionConfiguration(
                    highSpeed ? SessionConfiguration.SESSION_HIGH_SPEED : SessionConfiguration.SESSION_REGULAR,
                    outs, camH::post, new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession s) { sesRef[0] = s; configured.countDown(); }
                @Override public void onConfigureFailed(CameraCaptureSession s) { err.set("configFailed"); configured.countDown(); }
            });
            devRef[0].createCaptureSession(sc);
            if (!configured.await(5, TimeUnit.SECONDS) || sesRef[0] == null) {
                report.println(tag + ": CONFIG_FAIL " + err.get()); report.flush(); return;
            }

            ArrayList<Long> cbTs = new ArrayList<>();
            AtomicReference<String> firstMeta = new AtomicReference<>("");
            CaptureRequest.Builder b = devRef[0].createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            for (Surface s : targets) b.addTarget(s);
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange);
            b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
            b.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_OFF);
            CameraCaptureSession.CaptureCallback cb = new CameraCaptureSession.CaptureCallback() {
                @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult res) {
                    Long ts = res.get(CaptureResult.SENSOR_TIMESTAMP);
                    if (ts != null) synchronized (cbTs) {
                        cbTs.add(ts);
                        if (cbTs.size() == 2) {
                            firstMeta.set("dur=" + res.get(CaptureResult.SENSOR_FRAME_DURATION)
                                    + " exp=" + res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                                    + " rng=" + res.get(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE)
                                    + " dtMs=" + String.format(Locale.US, "%.2f", (cbTs.get(1) - cbTs.get(0)) / 1e6));
                        }
                    }
                }
            };
            int listSize = 1;
            if (highSpeed) {
                CameraConstrainedHighSpeedCaptureSession hs = (CameraConstrainedHighSpeedCaptureSession) sesRef[0];
                List<CaptureRequest> reqs = hs.createHighSpeedRequestList(b.build());
                listSize = reqs.size();
                hs.setRepeatingBurst(reqs, cb, camH);
            } else {
                sesRef[0].setRepeatingRequest(b.build(), cb, camH);
            }

            long stFirst = 0, stLast = 0; int stCount = 0;
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (System.nanoTime() < deadline) {
                if (useSt) {
                    if (stFrames.tryAcquire(100, TimeUnit.MILLISECONDS)) {
                        stFrames.drainPermits();
                        st.updateTexImage();
                        long ts = st.getTimestamp();
                        if (ts != 0 && ts != stLast) {
                            if (stFirst == 0) stFirst = ts;
                            stLast = ts; stCount++;
                        }
                    }
                } else {
                    Thread.sleep(50);
                }
            }
            double cbFps; int cbN;
            synchronized (cbTs) {
                cbN = cbTs.size();
                cbFps = cbN > 1 ? (cbN - 1) * 1e9 / (cbTs.get(cbN - 1) - cbTs.get(0)) : 0;
            }
            double stFps = stCount > 1 ? (stCount - 1) * 1e9 / (stLast - stFirst) : 0;
            int irN = irCount.get();
            double irFps = irN > 1 ? (irN - 1) * 1e9 / (irLast.get() - irFirst.get()) : 0;
            int cN = codecCount.get();
            double cFps = cN > 1 ? (cN - 1) * 1e9 / (codecLast.get() - codecFirst.get()) : 0;
            report.printf(Locale.US, "%s: reqList=%d cb=%d(%.2f FPS) st=%d(%.2f FPS) ir=%d(%.2f FPS) codec=%d(%.2f FPS) [%s]%n",
                    tag, listSize, cbN, cbFps, stCount, stFps, irN, irFps, cN, cFps, firstMeta.get());
            report.flush();
        } catch (Throwable t) {
            report.println(tag + ": EXC " + t); report.flush();
        } finally {
            try { if (sesRef[0] != null) sesRef[0].close(); } catch (Throwable ignored) {}
            try { if (devRef[0] != null) devRef[0].close(); } catch (Throwable ignored) {}
            try { if (codec != null) { codec.stop(); codec.release(); } } catch (Throwable ignored) {}
            try { if (codecSurface != null) codecSurface.release(); } catch (Throwable ignored) {}
            try { if (ir != null) ir.close(); } catch (Throwable ignored) {}
            try { if (stSurface != null) stSurface.release(); } catch (Throwable ignored) {}
            try { if (st != null) { st.setOnFrameAvailableListener(null); st.release(); } } catch (Throwable ignored) {}
            camThread.quitSafely(); imgThread.quitSafely();
            try { Thread.sleep(200); } catch (InterruptedException ignored) {}
        }
    }
}
