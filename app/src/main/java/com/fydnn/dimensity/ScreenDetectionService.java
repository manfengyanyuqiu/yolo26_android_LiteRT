package com.fydnn.dimensity;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.hardware.HardwareBuffer;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.Process;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.TextView;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Foreground MediaProjection service that captures the current phone screen via zero-copy
 * HardwareBuffer -> Offscreen EGL 3.1 fused OES compute shader -> 2-slot MediaTek Neuron NPU,
 * and draws real-time floating detection boxes over other apps.
 */
public final class ScreenDetectionService extends Service {
    static final String ACTION_START = "com.fydnn.dimensity.SCREEN_START";
    static final String ACTION_STOP = "com.fydnn.dimensity.SCREEN_STOP";
    static final String EXTRA_RESULT_CODE = "resultCode";
    static final String EXTRA_RESULT_DATA = "resultData";
    static volatile boolean running;

    private static final String CHANNEL_ID = "fydnn-screen-detect";
    private static final int NOTIF_ID = 9500;
    private static final int BUFFER_SLOTS = 2;
    private static final int MAX_CAPTURE_LONG_EDGE = 960;
    private static final int RING_SIZE = 3;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private ExecutorService inference;
    private WindowManager windowManager;
    private DetectionOverlay overlay;
    private TextView statusPill;
    private MediaProjection projection;
    private VirtualDisplay virtualDisplay;
    private ImageReader imageReader;
    private HandlerThread captureThread;
    private Thread gpuThread;
    private NpuDetector detector;
    private volatile boolean stopped;
    private final AtomicReference<Image> pendingImage = new AtomicReference<>();
    private final Semaphore gpuSignal = new Semaphore(0);
    private final FrameRateMeter captureRate = new FrameRateMeter();
    private final FrameRateMeter detectionRate = new FrameRateMeter();
    private volatile double npuMs, decodeMs, totalMs;
    private volatile int boxCount;
    private int screenW, screenH, captureW, captureH;

    @SuppressWarnings("deprecation")
    private static Intent getParcelableIntent(Intent intent, String key) {
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            return intent.getParcelableExtra(key, Intent.class);
        }
        return intent.getParcelableExtra(key);
    }

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null || ACTION_STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (running) {
            stopSelf();
            return START_NOT_STICKY;
        }
        running = true;
        stopped = false;
        createNotificationChannel();
        startForeground(NOTIF_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);

        int resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0);
        Intent resultData = getParcelableIntent(intent, EXTRA_RESULT_DATA);
        String modelPath = intent.getStringExtra("model");
        int familyIdx = intent.getIntExtra("family", 0);
        int layoutIdx = intent.getIntExtra("layout", 0);
        int classes = intent.getIntExtra("classes", 80);
        boolean normalized = intent.getBooleanExtra("normalized", false);
        if (resultData == null || modelPath == null) {
            stopSelf();
            return START_NOT_STICKY;
        }

        windowManager = getSystemService(WindowManager.class);
        Rect bounds = windowManager.getCurrentWindowMetrics().getBounds();
        screenW = Math.max(2, bounds.width());
        screenH = Math.max(2, bounds.height());
        float scale = Math.min(1f, (float) MAX_CAPTURE_LONG_EDGE / Math.max(screenW, screenH));
        captureW = Math.max(2, Math.round(screenW * scale) & ~1);
        captureH = Math.max(2, Math.round(screenH * scale) & ~1);
        int dpi = getResources().getDisplayMetrics().densityDpi;

        attachOverlays();

        MediaProjectionManager mpm = getSystemService(MediaProjectionManager.class);
        projection = mpm.getMediaProjection(resultCode, resultData);
        if (projection == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() {
                ui.post(() -> stopSelf());
            }
        }, ui);

        inference = Executors.newSingleThreadExecutor();
        inference.execute(() -> {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY);
            try {
                if (stopped) return;
                NpuDetector loaded = new NpuDetector(this, new File(modelPath),
                        YoloDecoder.Family.values()[familyIdx],
                        YoloDecoder.Layout.values()[layoutIdx],
                        classes, normalized, true, BUFFER_SLOTS);
                if (stopped) {
                    loaded.close();
                    return;
                }
                detector = loaded;
                ui.post(() -> {
                    if (!stopped) startScreenPipeline(loaded, dpi);
                });
            } catch (Throwable t) {
                ui.post(() -> {
                    if (statusPill != null) statusPill.setText("NPU加载失败：" + t.getMessage());
                    ui.postDelayed(this::stopSelf, 2500);
                });
            }
        });
        return START_NOT_STICKY;
    }

    private void attachOverlays() {
        overlay = new DetectionOverlay(this);
        overlay.setLetterboxSource(captureW, captureH);
        WindowManager.LayoutParams overlayParams = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                        | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT);
        overlayParams.gravity = Gravity.TOP | Gravity.START;
        windowManager.addView(overlay, overlayParams);

        float density = getResources().getDisplayMetrics().density;
        int pad = Math.round(8 * density);
        statusPill = new TextView(this);
        statusPill.setTextColor(Color.WHITE);
        statusPill.setTextSize(12);
        statusPill.setBackgroundColor(0xAA000000);
        statusPill.setPadding(pad, pad / 2, pad, pad / 2);
        statusPill.setText("正在编译 NPU 模型… (点此停止)");
        statusPill.setOnClickListener(v -> stopSelf());
        WindowManager.LayoutParams pillParams = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT);
        pillParams.gravity = Gravity.TOP | Gravity.END;
        pillParams.x = Math.round(10 * density);
        pillParams.y = Math.round(40 * density);
        windowManager.addView(statusPill, pillParams);
    }

    private void startScreenPipeline(NpuDetector loaded, int dpi) {
        NativeCameraSession sharedInput = loaded.cameraInput();
        int slots = Math.max(1, Math.min(30, sharedInput.bufferSlots()));
        AtomicInteger freeSlots = new AtomicInteger((1 << slots) - 1);

        captureThread = new HandlerThread("fydnn-screen-cap", Process.THREAD_PRIORITY_URGENT_DISPLAY);
        captureThread.start();
        Handler capHandler = new Handler(captureThread.getLooper());
        imageReader = ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 6,
                HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE);
        imageReader.setOnImageAvailableListener(reader -> {
            while (!stopped) {
                Image img;
                try { img = reader.acquireNextImage(); }
                catch (Throwable ignored) { break; }
                if (img == null) break;
                captureRate.add(img.getTimestamp());
                Image prev = pendingImage.getAndSet(img);
                if (prev != null) prev.close();
                gpuSignal.release();
            }
        }, capHandler);

        virtualDisplay = projection.createVirtualDisplay(
                "fydnn-screen-npu", captureW, captureH, dpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                imageReader.getSurface(), null, capHandler);

        gpuThread = new Thread(() -> runGpuLoop(loaded, sharedInput, freeSlots, slots), "fydnn-screen-gpu");
        gpuThread.start();
        ui.post(updatePill);
    }

    private void runGpuLoop(NpuDetector loaded, NativeCameraSession sharedInput,
                            AtomicInteger freeSlots, int slots) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY);
        EGLDisplay display = EGL14.EGL_NO_DISPLAY;
        EGLContext context = EGL14.EGL_NO_CONTEXT;
        EGLSurface surface = EGL14.EGL_NO_SURFACE;
        int oesTex = 0, program = 0, fbo = 0, colorTex = 0, posVbo = 0, uvVbo = 0;
        boolean inputGlCreated = false;
        Image[] ringImgs = new Image[RING_SIZE];
        HardwareBuffer[] ringHws = new HardwareBuffer[RING_SIZE];
        long[] ringEgls = new long[RING_SIZE];
        int ringIdx = 0;
        try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
            if (!EGL14.eglInitialize(display, new int[2], 0, new int[2], 0))
                throw new IllegalStateException("Screen EGL init failed");
            EGLConfig[] configs = new EGLConfig[1];
            int[] num = new int[1];
            if (!EGL14.eglChooseConfig(display, new int[]{
                    EGL14.EGL_RENDERABLE_TYPE, 0x40,
                    EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_NONE}, 0, configs, 0, 1, num, 0) || num[0] == 0)
                throw new IllegalStateException("Screen EGL config failed");
            context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
                    new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
            surface = EGL14.eglCreatePbufferSurface(display, configs[0],
                    new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
            if (!EGL14.eglMakeCurrent(display, surface, surface, context))
                throw new IllegalStateException("Screen eglMakeCurrent failed");

            int[] texIds = new int[2];
            GLES20.glGenTextures(2, texIds, 0);
            oesTex = texIds[0];
            colorTex = texIds[1];
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
            setTexParams(GLES11Ext.GL_TEXTURE_EXTERNAL_OES);

            int mw = loaded.width, mh = loaded.height;
            sharedInput.createGl(mw, mh, loaded.cameraFloatInput(), loaded.cameraLookup());
            inputGlCreated = true;
            boolean useFusedExt = sharedInput.hasExternalCompute();

            float modelScale = Math.min((float) mw / captureW, (float) mh / captureH);
            int rectW = Math.max(1, Math.round(captureW * modelScale));
            int rectH = Math.max(1, Math.round(captureH * modelScale));
            int padX = (mw - rectW) / 2;
            int padY = (mh - rectH) / 2;

            int posLoc = -1, uvLoc = -1, sampLoc = -1;
            if (!useFusedExt) {
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, colorTex);
                setTexParams(GLES20.GL_TEXTURE_2D);
                GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, mw, mh, 0,
                        GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
                int[] fbos = new int[1];
                GLES20.glGenFramebuffers(1, fbos, 0);
                fbo = fbos[0];
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
                GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                        GLES20.GL_TEXTURE_2D, colorTex, 0);
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);

                program = createFallbackProgram();
                posLoc = GLES20.glGetAttribLocation(program, "aPosition");
                uvLoc = GLES20.glGetAttribLocation(program, "aTexCoord");
                sampLoc = GLES20.glGetUniformLocation(program, "uCamera");
                float[] verts = CameraGeometry.vertices(captureW, captureH, 0, mw, mh);
                FloatBuffer vb = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                vb.put(verts).position(0);
                FloatBuffer tb = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
                tb.put(new float[]{0, 1, 1, 1, 0, 0, 1, 0}).position(0);
                int[] vbos = new int[2];
                GLES20.glGenBuffers(2, vbos, 0);
                posVbo = vbos[0];
                uvVbo = vbos[1];
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, posVbo);
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, vb, GLES20.GL_STATIC_DRAW);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, uvVbo);
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, tb, GLES20.GL_STATIC_DRAW);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
            }

            while (!stopped) {
                if (!gpuSignal.tryAcquire(50, TimeUnit.MILLISECONDS)) continue;
                gpuSignal.drainPermits();
                if (stopped) break;
                Image img = pendingImage.getAndSet(null);
                if (img == null) continue;
                int slot = acquireSlot(freeSlots);
                if (slot < 0) {
                    img.close();
                    continue;
                }
                HardwareBuffer hw = img.getHardwareBuffer();
                if (hw == null) {
                    img.close();
                    releaseSlot(freeSlots, slot, slots);
                    continue;
                }
                long start = System.nanoTime();
                int acquired = slot;
                try {
                    GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                    long eglImg = NativeCameraSession.bindHardwareBuffer(oesTex, hw);
                    int idx = ringIdx;
                    ringIdx = (ringIdx + 1) % RING_SIZE;
                    if (ringEgls[idx] != 0) NativeCameraSession.destroyEglImage(ringEgls[idx]);
                    if (ringHws[idx] != null) ringHws[idx].close();
                    if (ringImgs[idx] != null) ringImgs[idx].close();
                    ringImgs[idx] = img;
                    ringHws[idx] = hw;
                    ringEgls[idx] = eglImg;
                    img = null;
                    hw = null;

                    int fence;
                    if (useFusedExt) {
                        fence = sharedInput.submitExternalSlot(slot, oesTex, padX, padY, rectW, rectH, 0);
                    } else {
                        GLES20.glUseProgram(program);
                        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex);
                        GLES20.glUniform1i(sampLoc, 0);
                        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, posVbo);
                        GLES20.glEnableVertexAttribArray(posLoc);
                        GLES20.glVertexAttribPointer(posLoc, 2, GLES20.GL_FLOAT, false, 0, 0);
                        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, uvVbo);
                        GLES20.glEnableVertexAttribArray(uvLoc);
                        GLES20.glVertexAttribPointer(uvLoc, 2, GLES20.GL_FLOAT, false, 0, 0);
                        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
                        GLES20.glClearColor(114 / 255f, 114 / 255f, 114 / 255f, 1f);
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
                        GLES20.glViewport(0, 0, mw, mh);
                        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
                        fence = sharedInput.submitSlot(slot, colorTex);
                    }

                    final int submittedSlot = slot;
                    final int submittedFence = fence;
                    acquired = -1;
                    inference.execute(() -> {
                        boolean consumed = false;
                        try {
                            if (stopped || detector == null) return;
                            consumed = true;
                            NpuDetector.Result res = detector.detectSharedCameraFast(submittedSlot, submittedFence);
                            if (stopped) return;
                            long now = System.nanoTime();
                            detectionRate.add(now, now);
                            npuMs = res.inferenceMs() + res.readbackMs();
                            decodeMs = res.postprocessMs();
                            totalMs = (now - start) / 1e6;
                            boxCount = res.boxes().size();
                            DetectionOverlay ov = overlay;
                            if (ov != null) ov.update(res.boxes(), mw, mh);
                        } catch (Throwable ignored) {
                        } finally {
                            if (!consumed) NativeCameraSession.discardFence(submittedFence);
                            releaseSlot(freeSlots, submittedSlot, slots);
                        }
                    });
                } finally {
                    if (hw != null) hw.close();
                    if (img != null) img.close();
                    if (acquired >= 0) releaseSlot(freeSlots, acquired, slots);
                }
            }
        } catch (Throwable t) {
            ui.post(() -> {
                if (statusPill != null) statusPill.setText("屏幕检测异常：" + t.getMessage());
            });
        } finally {
            Image rem = pendingImage.getAndSet(null);
            if (rem != null) rem.close();
            for (int i = 0; i < RING_SIZE; i++) {
                if (ringEgls[i] != 0) NativeCameraSession.destroyEglImage(ringEgls[i]);
                if (ringHws[i] != null) ringHws[i].close();
                if (ringImgs[i] != null) ringImgs[i].close();
            }
            if (inputGlCreated) {
                try { sharedInput.releaseGl(); } catch (Throwable ignored) {}
            }
            if (fbo != 0) GLES20.glDeleteFramebuffers(1, new int[]{fbo}, 0);
            if (oesTex != 0 || colorTex != 0) GLES20.glDeleteTextures(2, new int[]{oesTex, colorTex}, 0);
            if (posVbo != 0 || uvVbo != 0) GLES20.glDeleteBuffers(2, new int[]{posVbo, uvVbo}, 0);
            if (program != 0) GLES20.glDeleteProgram(program);
            if (display != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
                if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context);
                EGL14.eglTerminate(display);
            }
        }
    }

    private final Runnable updatePill = new Runnable() {
        @Override public void run() {
            if (stopped || statusPill == null) return;
            statusPill.setText(String.format(Locale.US,
                    "屏幕 %.0f / 检测 %.1f FPS · %d框\nNPU %.2f / 解码 %.2f / 总 %.2f ms · 点此停止",
                    captureRate.fps(), detectionRate.fps(), boxCount, npuMs, decodeMs, totalMs));
            if (overlay != null && overlay.hasActiveFrame()) overlay.invalidate();
            ui.postDelayed(this, 400);
        }
    };

    private static int acquireSlot(AtomicInteger freeSlots) {
        while (true) {
            int mask = freeSlots.get();
            if (mask == 0) return -1;
            int slot = Integer.numberOfTrailingZeros(mask);
            if (freeSlots.compareAndSet(mask, mask & ~(1 << slot))) return slot;
        }
    }

    private static void releaseSlot(AtomicInteger freeSlots, int slot, int slots) {
        if (slot >= 0 && slot < slots) freeSlots.getAndUpdate(m -> m | (1 << slot));
    }

    private static void setTexParams(int target) {
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
    }

    private static int createFallbackProgram() {
        int vs = GLES20.glCreateShader(GLES20.GL_VERTEX_SHADER);
        GLES20.glShaderSource(vs, "attribute vec2 aPosition; attribute vec2 aTexCoord; varying vec2 vUv;"
                + "void main(){ gl_Position=vec4(aPosition,0.0,1.0); vUv=aTexCoord; }");
        GLES20.glCompileShader(vs);
        int fs = GLES20.glCreateShader(GLES20.GL_FRAGMENT_SHADER);
        GLES20.glShaderSource(fs, "#extension GL_OES_EGL_image_external : require\nprecision mediump float;"
                + "uniform samplerExternalOES uCamera; varying vec2 vUv;"
                + "void main(){ gl_FragColor=texture2D(uCamera,vUv); }");
        GLES20.glCompileShader(fs);
        int prog = GLES20.glCreateProgram();
        GLES20.glAttachShader(prog, vs);
        GLES20.glAttachShader(prog, fs);
        GLES20.glLinkProgram(prog);
        GLES20.glDeleteShader(vs);
        GLES20.glDeleteShader(fs);
        return prog;
    }

    private void createNotificationChannel() {
        NotificationChannel ch = new NotificationChannel(CHANNEL_ID, "屏幕实时检测", NotificationManager.IMPORTANCE_LOW);
        getSystemService(NotificationManager.class).createNotificationChannel(ch);
    }

    private Notification buildNotification() {
        Intent stopIntent = new Intent(this, ScreenDetectionService.class).setAction(ACTION_STOP);
        PendingIntent stopPi = PendingIntent.getService(this, 0, stopIntent,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("天玑 NPU 屏幕实时检测运行中")
                .setContentText("点击停止屏幕检测与悬浮框")
                .setSmallIcon(android.R.drawable.ic_menu_view)
                .setContentIntent(stopPi)
                .setOngoing(true)
                .build();
    }

    @Override public void onDestroy() {
        stopped = true;
        running = false;
        ui.removeCallbacks(updatePill);
        gpuSignal.release();
        if (virtualDisplay != null) { virtualDisplay.release(); virtualDisplay = null; }
        if (imageReader != null) {
            imageReader.setOnImageAvailableListener(null, null);
            imageReader.close();
            imageReader = null;
        }
        if (captureThread != null) { captureThread.quitSafely(); captureThread = null; }
        if (projection != null) { projection.stop(); projection = null; }
        if (gpuThread != null) {
            try { gpuThread.join(1500); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            gpuThread = null;
        }
        if (inference != null) {
            ExecutorService exec = inference;
            inference = null;
            exec.execute(() -> {
                if (detector != null) { detector.close(); detector = null; }
            });
            exec.shutdown();
        }
        if (windowManager != null) {
            if (overlay != null) {
                try { windowManager.removeView(overlay); } catch (Throwable ignored) {}
                overlay = null;
            }
            if (statusPill != null) {
                try { windowManager.removeView(statusPill); } catch (Throwable ignored) {}
                statusPill = null;
            }
        }
        super.onDestroy();
    }
}
