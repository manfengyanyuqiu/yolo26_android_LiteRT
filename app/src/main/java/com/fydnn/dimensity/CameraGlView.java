package com.fydnn.dimensity;

import android.content.Context;
import android.graphics.SurfaceTexture;
import android.hardware.HardwareBuffer;
import android.media.Image;
import android.opengl.EGL14;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.view.Surface;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * Fullscreen center-crop camera preview decoupled from a VSync-free offscreen EGL 3.1 thread
 * that feeds 240/120 FPS zero-copy HardwareBuffers directly into the 2-slot NPU pipeline.
 */
final class CameraGlView extends GLSurfaceView {
    interface Listener extends Camera2Source.Listener {
        int acquireSlot();
        void releaseSlot(int slot);
        void onPreviewFrame(long timestampNs);
        void onFrame(int slot, int fence, long startNs, double gpuSubmitMs);
    }

    private static final float[] IMAGE_READER_MATRIX = new float[]{
            1, 0, 0, 0,
            0, -1, 0, 0,
            0, 0, 1, 0,
            0, 1, 0, 1
    };
    private static final int HS_RING_SIZE = 4;

    /** Ref-counted Image + HardwareBuffer shared safely between the display and offscreen NPU EGL contexts. */
    private static final class RefImage {
        final Image image;
        final HardwareBuffer hwBuffer;
        final long timestampNs;
        private final AtomicInteger refs;

        RefImage(Image image, HardwareBuffer hwBuffer, int initialRefs) {
            this.image = image;
            this.hwBuffer = hwBuffer;
            this.timestampNs = image.getTimestamp();
            this.refs = new AtomicInteger(initialRefs);
        }

        void release() {
            if (refs.decrementAndGet() == 0) {
                try { hwBuffer.close(); } catch (Throwable ignored) {}
                try { image.close(); } catch (Throwable ignored) {}
            }
        }
    }

    private final CameraRenderer renderer;

    CameraGlView(Context context, int width, int height, int displayRotation, NativeCameraSession input,
                 boolean floatInput, int[] lookup, Listener listener) {
        super(context);
        setEGLContextClientVersion(3);
        setEGLConfigChooser(8, 8, 8, 8, 0, 0);
        setPreserveEGLContextOnPause(false);
        renderer = new CameraRenderer(context, width, height, displayRotation, input, floatInput, lookup, listener);
        setRenderer(renderer);
        setRenderMode(RENDERMODE_WHEN_DIRTY);
    }

    void stopCamera() { renderer.stop(); }

    void releaseGl() {
        renderer.stop();
        renderer.stopOffscreenWorker(500);
        if (renderer.glCreated && !renderer.glReleased) queueEvent(renderer::releaseDisplayGl);
    }

    void releaseGlSync(long timeoutMs) {
        renderer.stop();
        renderer.stopOffscreenWorker(timeoutMs);
        if (!renderer.glCreated || renderer.glReleased) return;
        CountDownLatch latch = new CountDownLatch(1);
        queueEvent(() -> {
            try { renderer.releaseDisplayGl(); }
            finally { latch.countDown(); }
        });
        try { latch.await(timeoutMs, TimeUnit.MILLISECONDS); }
        catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    /** VSync-free offscreen EGL 3.1 worker for 240 FPS GPU letterbox + compute packing into NPU slots. */
    private final class OffscreenNpuWorker implements Runnable {
        private final int modelWidth, modelHeight, displayRotation;
        private final NativeCameraSession input;
        private final boolean floatInput;
        private final int[] lookup;
        private final Listener listener;
        private final AtomicReference<RefImage> pending = new AtomicReference<>();
        private final Semaphore signal = new Semaphore(0);
        private final RefImage[] inFlightRefs = new RefImage[HS_RING_SIZE];
        private final long[] inFlightEglImages = new long[HS_RING_SIZE];
        private final float[] positionArray = new float[8];
        private final FloatBuffer vertices = floats(new float[8]);
        private final FloatBuffer texCoords = floats(new float[]{0, 0, 1, 0, 0, 1, 1, 1});
        private volatile CameraModeSelector.Mode mode;
        private volatile boolean stopRequested;
        private Thread thread;
        private int inFlightIndex;
        private int cachedSourceW, cachedSourceH, cachedSensorRot = -1;
        private long lastTimestamp;

        OffscreenNpuWorker(int modelWidth, int modelHeight, int displayRotation,
                           NativeCameraSession input, boolean floatInput, int[] lookup, Listener listener) {
            this.modelWidth = modelWidth;
            this.modelHeight = modelHeight;
            this.displayRotation = displayRotation;
            this.input = input;
            this.floatInput = floatInput;
            this.lookup = lookup;
            this.listener = listener;
        }

        void start() {
            stopRequested = false;
            thread = new Thread(this, "fydnn-npu-gpu");
            thread.start();
        }

        void setMode(CameraModeSelector.Mode selected) { mode = selected; }

        void enqueue(RefImage ref) {
            if (stopRequested) {
                ref.release();
                return;
            }
            RefImage prev = pending.getAndSet(ref);
            if (prev != null) prev.release();
            signal.release();
        }

        void stopAndJoin(long timeoutMs) {
            stopRequested = true;
            signal.release();
            Thread t = thread;
            if (t != null && t != Thread.currentThread()) {
                try { t.join(timeoutMs); }
                catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
            thread = null;
            RefImage rem = pending.getAndSet(null);
            if (rem != null) rem.release();
        }

        private void releaseSlot(int idx) {
            if (inFlightEglImages[idx] != 0) {
                NativeCameraSession.destroyEglImage(inFlightEglImages[idx]);
                inFlightEglImages[idx] = 0;
            }
            if (inFlightRefs[idx] != null) {
                inFlightRefs[idx].release();
                inFlightRefs[idx] = null;
            }
        }

        @Override public void run() {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY);
            EGLDisplay display = EGL14.EGL_NO_DISPLAY;
            EGLContext context = EGL14.EGL_NO_CONTEXT;
            EGLSurface surface = EGL14.EGL_NO_SURFACE;
            int program = 0, fbo = 0, colorTex = 0, posVbo = 0, uvVbo = 0;
            int[] hsTextures = new int[HS_RING_SIZE];
            boolean inputGlCreated = false;
            try {
                display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
                if (!EGL14.eglInitialize(display, new int[2], 0, new int[2], 0))
                    throw new IllegalStateException("Offscreen EGL init failed");
                android.opengl.EGLConfig[] configs = new android.opengl.EGLConfig[1];
                int[] num = new int[1];
                if (!EGL14.eglChooseConfig(display, new int[]{
                        EGL14.EGL_RENDERABLE_TYPE, 0x40,
                        EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                        EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8,
                        EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
                        EGL14.EGL_NONE}, 0, configs, 0, 1, num, 0) || num[0] == 0)
                    throw new IllegalStateException("Offscreen EGL config failed");
                context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
                        new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
                surface = EGL14.eglCreatePbufferSurface(display, configs[0],
                        new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
                if (!EGL14.eglMakeCurrent(display, surface, surface, context))
                    throw new IllegalStateException("Offscreen eglMakeCurrent failed");

                program = createProgram();
                int posLoc = GLES20.glGetAttribLocation(program, "aPosition");
                int uvLoc = GLES20.glGetAttribLocation(program, "aTexCoord");
                int matLoc = GLES20.glGetUniformLocation(program, "uTextureMatrix");
                int sampLoc = GLES20.glGetUniformLocation(program, "uCamera");

                int[] vbos = new int[2];
                GLES20.glGenBuffers(2, vbos, 0);
                posVbo = vbos[0];
                uvVbo = vbos[1];
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, posVbo);
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, null, GLES20.GL_DYNAMIC_DRAW);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, uvVbo);
                texCoords.position(0);
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, texCoords, GLES20.GL_STATIC_DRAW);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

                GLES20.glGenTextures(HS_RING_SIZE, hsTextures, 0);
                for (int i = 0; i < HS_RING_SIZE; i++) {
                    GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hsTextures[i]);
                    textureParameters(GLES11Ext.GL_TEXTURE_EXTERNAL_OES);
                }
                int[] cTex = new int[1];
                GLES20.glGenTextures(1, cTex, 0);
                colorTex = cTex[0];
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, colorTex);
                textureParameters(GLES20.GL_TEXTURE_2D);
                GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, modelWidth, modelHeight, 0,
                        GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);

                int[] fbos = new int[1];
                GLES20.glGenFramebuffers(1, fbos, 0);
                fbo = fbos[0];
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
                GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                        GLES20.GL_TEXTURE_2D, colorTex, 0);
                if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE)
                    throw new IllegalStateException("Offscreen model FBO incomplete");
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
                checkGl("offscreen init");

                input.createGl(modelWidth, modelHeight, floatInput, lookup);
                inputGlCreated = true;
                final boolean useFusedExt = input.hasExternalCompute();
                int cachedPadX = 0, cachedPadY = 0, cachedRectW = modelWidth, cachedRectH = modelHeight, cachedRot = 0;

                while (!stopRequested) {
                    if (!signal.tryAcquire(50, TimeUnit.MILLISECONDS)) continue;
                    signal.drainPermits();
                    if (stopRequested) break;
                    RefImage ref = pending.getAndSet(null);
                    if (ref == null) continue;
                    CameraModeSelector.Mode m = mode;
                    if (m == null || ref.timestampNs == 0 || ref.timestampNs == lastTimestamp) {
                        ref.release();
                        continue;
                    }
                    int slot = listener.acquireSlot();
                    if (slot < 0) {
                        ref.release();
                        continue;
                    }
                    lastTimestamp = ref.timestampNs;
                    long start = System.nanoTime();
                    int acquiredSlot = slot;
                    try {
                        if (m.width() != cachedSourceW || m.height() != cachedSourceH || m.sensorRotation() != cachedSensorRot) {
                            int rotation = (m.sensorRotation() - displayRotation + 360) % 360;
                            int ow = rotation % 180 == 0 ? m.width() : m.height();
                            int oh = rotation % 180 == 0 ? m.height() : m.width();
                            float scale = Math.min((float) modelWidth / ow, (float) modelHeight / oh);
                            cachedRectW = Math.max(1, Math.round(ow * scale));
                            cachedRectH = Math.max(1, Math.round(oh * scale));
                            cachedPadX = (modelWidth - cachedRectW) / 2;
                            cachedPadY = (modelHeight - cachedRectH) / 2;
                            cachedRot = rotation;
                            if (!useFusedExt) {
                                CameraGeometry.writeVertices(m.width(), m.height(), rotation, modelWidth, modelHeight, positionArray);
                                vertices.clear();
                                vertices.put(positionArray).flip();
                                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, posVbo);
                                GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, 0, 8 * 4, vertices);
                                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
                            }
                            cachedSourceW = m.width();
                            cachedSourceH = m.height();
                            cachedSensorRot = m.sensorRotation();
                        }

                        int idx = inFlightIndex;
                        inFlightIndex = (inFlightIndex + 1) % HS_RING_SIZE;
                        releaseSlot(idx);
                        int activeHsTex = hsTextures[idx];
                        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                        long eglImg = NativeCameraSession.bindHardwareBuffer(activeHsTex, ref.hwBuffer);
                        inFlightRefs[idx] = ref;
                        inFlightEglImages[idx] = eglImg;
                        ref = null; // Owned by ring now.

                        int fence;
                        if (useFusedExt) {
                            // Single-pass fused OES letterbox + rotate + pack directly into NPU SSBO (zero FBO!).
                            fence = input.submitExternalSlot(slot, activeHsTex, cachedPadX, cachedPadY, cachedRectW, cachedRectH, cachedRot);
                        } else {
                            GLES20.glUseProgram(program);
                            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, activeHsTex);
                            GLES20.glUniform1i(sampLoc, 0);
                            GLES20.glUniformMatrix4fv(matLoc, 1, false, IMAGE_READER_MATRIX, 0);
                            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, posVbo);
                            GLES20.glEnableVertexAttribArray(posLoc);
                            GLES20.glVertexAttribPointer(posLoc, 2, GLES20.GL_FLOAT, false, 0, 0);
                            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, uvVbo);
                            GLES20.glEnableVertexAttribArray(uvLoc);
                            GLES20.glVertexAttribPointer(uvLoc, 2, GLES20.GL_FLOAT, false, 0, 0);
                            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

                            GLES20.glClearColor(114 / 255f, 114 / 255f, 114 / 255f, 1f);
                            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo);
                            GLES20.glViewport(0, 0, modelWidth, modelHeight);
                            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
                            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);

                            fence = input.submitSlot(slot, colorTex);
                        }
                        try {
                            listener.onFrame(slot, fence, start, (System.nanoTime() - start) / 1e6);
                        } catch (RuntimeException e) {
                            NativeCameraSession.discardFence(fence);
                            throw e;
                        }
                        acquiredSlot = -1;
                    } finally {
                        if (ref != null) ref.release();
                        if (acquiredSlot >= 0) listener.releaseSlot(acquiredSlot);
                    }
                }
            } catch (Throwable t) {
                if (!stopRequested) listener.onError("离屏 GPU 管线失败：" + t);
            } finally {
                RefImage rem = pending.getAndSet(null);
                if (rem != null) rem.release();
                for (int i = 0; i < HS_RING_SIZE; i++) releaseSlot(i);
                if (inputGlCreated) {
                    try { input.releaseGl(); } catch (Throwable ignored) {}
                }
                if (fbo != 0) GLES20.glDeleteFramebuffers(1, new int[]{fbo}, 0);
                if (colorTex != 0) GLES20.glDeleteTextures(1, new int[]{colorTex}, 0);
                GLES20.glDeleteTextures(HS_RING_SIZE, hsTextures, 0);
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
    }

    private final class CameraRenderer implements Renderer {
        private final Context context;
        private final int modelWidth, modelHeight, displayRotation;
        private final Listener listener;
        private final float[] textureMatrix = new float[16];
        private final float[] positionArray = new float[8];
        private final FloatBuffer vertices = floats(new float[8]);
        private final FloatBuffer textureCoordinates = floats(new float[]{0, 0, 1, 0, 0, 1, 1, 1});
        private final NativeCameraSession input;
        private final boolean floatInput;
        private final int[] lookup;
        private final AtomicReference<RefImage> pendingDispImage = new AtomicReference<>();
        private final AtomicBoolean stFrameReady = new AtomicBoolean();
        private volatile CameraModeSelector.Mode mode;
        private volatile Camera2Source camera;
        private volatile OffscreenNpuWorker npuWorker;
        private volatile boolean stopped;
        private volatile boolean glCreated;
        private volatile boolean glReleased;
        private HandlerThread frameThread;
        private SurfaceTexture texture;
        private int cameraTexture, program, previewPositionVbo, texCoordVbo;
        private final int[] hsCameraTextures = new int[HS_RING_SIZE];
        private int activeHsTexture;
        private final RefImage[] inFlightRefs = new RefImage[HS_RING_SIZE];
        private final long[] inFlightEglImages = new long[HS_RING_SIZE];
        private int inFlightIndex;
        private int positionLocation, texCoordLocation, matrixLocation, samplerLocation;
        private int viewWidth, viewHeight;
        private int cachedSourceWidth, cachedSourceHeight, cachedSensorRotation = -1, cachedDisplayRotation = -1;
        private int cachedViewWidth, cachedViewHeight;
        private long lastTimestamp;
        private boolean hasHsFrame;
        private boolean hasStFrame;

        CameraRenderer(Context context, int width, int height, int displayRotation, NativeCameraSession input,
                       boolean floatInput, int[] lookup, Listener listener) {
            this.context = context;
            modelWidth = width;
            modelHeight = height;
            this.displayRotation = displayRotation;
            this.listener = listener;
            this.input = input;
            this.floatInput = floatInput;
            this.lookup = lookup;
        }

        @Override public void onSurfaceCreated(GL10 ignored, EGLConfig config) {
            glCreated = true;
            if (stopped) return;
            glReleased = false;
            try {
                program = createProgram();
                positionLocation = GLES20.glGetAttribLocation(program, "aPosition");
                texCoordLocation = GLES20.glGetAttribLocation(program, "aTexCoord");
                matrixLocation = GLES20.glGetUniformLocation(program, "uTextureMatrix");
                samplerLocation = GLES20.glGetUniformLocation(program, "uCamera");
                createVbos();
                int[] ids = new int[1];
                GLES20.glGenTextures(1, ids, 0);
                cameraTexture = ids[0];
                GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTexture);
                textureParameters(GLES11Ext.GL_TEXTURE_EXTERNAL_OES);
                GLES20.glGenTextures(HS_RING_SIZE, hsCameraTextures, 0);
                for (int i = 0; i < HS_RING_SIZE; i++) {
                    GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hsCameraTextures[i]);
                    textureParameters(GLES11Ext.GL_TEXTURE_EXTERNAL_OES);
                }
                activeHsTexture = hsCameraTextures[0];
                if (frameThread != null) frameThread.quitSafely();
                frameThread = new HandlerThread("fydnn-gl-frames", Process.THREAD_PRIORITY_DISPLAY);
                frameThread.start();
                texture = new SurfaceTexture(cameraTexture);
                texture.setOnFrameAvailableListener(t -> {
                    stFrameReady.set(true);
                    CameraModeSelector.Mode m = mode;
                    if (!stopped && (m == null || !m.highSpeed())) requestRender();
                }, new Handler(frameThread.getLooper()));

                OffscreenNpuWorker worker = new OffscreenNpuWorker(
                        modelWidth, modelHeight, displayRotation, input, floatInput, lookup, listener);
                npuWorker = worker;
                worker.start();
                if (stopped) {
                    worker.stopAndJoin(500);
                    return;
                }
                Camera2Source source = new Camera2Source(context, new Camera2Source.Listener() {
                    @Override public void onMode(CameraModeSelector.Mode selected) {
                        mode = selected;
                        worker.setMode(selected);
                        listener.onMode(selected);
                    }
                    @Override public void onCapture(long timestamp) { listener.onCapture(timestamp); }
                    @Override public void onHighSpeedImage(Image image) {
                        if (stopped) {
                            image.close();
                            return;
                        }
                        HardwareBuffer hw = image.getHardwareBuffer();
                        if (hw == null) {
                            image.close();
                            return;
                        }
                        RefImage ref = new RefImage(image, hw, 2);
                        worker.enqueue(ref);
                        RefImage prev = pendingDispImage.getAndSet(ref);
                        if (prev != null) prev.release();
                        requestRender();
                    }
                    @Override public void onError(String message) { if (!stopped) listener.onError(message); }
                }, true);
                camera = source;
                if (stopped) source.close();
                else source.start(texture);
            } catch (RuntimeException e) {
                error("摄像头 OpenGL 初始化失败：" + e);
            }
        }

        @Override public void onSurfaceChanged(GL10 ignored, int width, int height) {
            viewWidth = width;
            viewHeight = height;
            Surface surface = getHolder().getSurface();
            if (surface.isValid()) surface.setFrameRate(120f, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE);
        }

        private void releaseInFlightSlot(int idx) {
            if (inFlightEglImages[idx] != 0) {
                NativeCameraSession.destroyEglImage(inFlightEglImages[idx]);
                inFlightEglImages[idx] = 0;
            }
            if (inFlightRefs[idx] != null) {
                inFlightRefs[idx].release();
                inFlightRefs[idx] = null;
            }
        }

        @Override public void onDrawFrame(GL10 ignored) {
            if (stopped || texture == null || mode == null || viewWidth == 0 || viewHeight == 0) {
                GLES20.glClearColor(0f, 0f, 0f, 1f);
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                return;
            }
            try {
                if (stFrameReady.getAndSet(false)) {
                    texture.updateTexImage();
                    hasStFrame = true;
                }
                int activeTexture;
                float[] activeMatrix;
                if (mode.highSpeed()) {
                    RefImage ref = pendingDispImage.getAndSet(null);
                    if (ref != null) {
                        int idx = inFlightIndex;
                        inFlightIndex = (inFlightIndex + 1) % HS_RING_SIZE;
                        releaseInFlightSlot(idx);
                        int tex = hsCameraTextures[idx];
                        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                        long eglImg = NativeCameraSession.bindHardwareBuffer(tex, ref.hwBuffer);
                        inFlightRefs[idx] = ref;
                        inFlightEglImages[idx] = eglImg;
                        activeHsTexture = tex;
                        hasHsFrame = true;
                        long ts = ref.timestampNs;
                        if (ts != 0 && ts != lastTimestamp) {
                            lastTimestamp = ts;
                            listener.onPreviewFrame(ts);
                        }
                    }
                    if (!hasHsFrame) {
                        GLES20.glClearColor(0f, 0f, 0f, 1f);
                        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                        return;
                    }
                    // Always redraw the bound ring texture so GLSurfaceView's eglSwapBuffers never swaps a stale/blank backbuffer.
                    activeTexture = activeHsTexture;
                    activeMatrix = IMAGE_READER_MATRIX;
                } else {
                    if (!hasStFrame) {
                        GLES20.glClearColor(0f, 0f, 0f, 1f);
                        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                        return;
                    }
                    long ts = texture.getTimestamp();
                    if (ts != 0 && ts != lastTimestamp) {
                        lastTimestamp = ts;
                        listener.onPreviewFrame(ts);
                    }
                    texture.getTransformMatrix(textureMatrix);
                    activeTexture = cameraTexture;
                    activeMatrix = textureMatrix;
                }
                updatePreviewGeometryIfNeeded(mode);

                GLES20.glUseProgram(program);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
                GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, activeTexture);
                GLES20.glUniform1i(samplerLocation, 0);
                GLES20.glUniformMatrix4fv(matrixLocation, 1, false, activeMatrix, 0);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, texCoordVbo);
                GLES20.glEnableVertexAttribArray(texCoordLocation);
                GLES20.glVertexAttribPointer(texCoordLocation, 2, GLES20.GL_FLOAT, false, 0, 0);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, previewPositionVbo);
                GLES20.glEnableVertexAttribArray(positionLocation);
                GLES20.glVertexAttribPointer(positionLocation, 2, GLES20.GL_FLOAT, false, 0, 0);
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
                GLES20.glClearColor(0f, 0f, 0f, 1f);
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
                GLES20.glViewport(0, 0, viewWidth, viewHeight);
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
                GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
            } catch (RuntimeException e) {
                error("摄像头预览渲染失败：" + e);
            }
        }

        private void createVbos() {
            int[] vbos = new int[2];
            GLES20.glGenBuffers(2, vbos, 0);
            previewPositionVbo = vbos[0];
            texCoordVbo = vbos[1];
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, previewPositionVbo);
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, null, GLES20.GL_DYNAMIC_DRAW);
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, texCoordVbo);
            textureCoordinates.position(0);
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, 8 * 4, textureCoordinates, GLES20.GL_STATIC_DRAW);
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
            cachedSourceWidth = 0;
            cachedSourceHeight = 0;
            cachedSensorRotation = -1;
            cachedDisplayRotation = -1;
            cachedViewWidth = 0;
            cachedViewHeight = 0;
            checkGl("create preview VBOs");
        }

        private void updatePreviewGeometryIfNeeded(CameraModeSelector.Mode selected) {
            if (selected.width() == cachedSourceWidth && selected.height() == cachedSourceHeight
                    && selected.sensorRotation() == cachedSensorRotation && displayRotation == cachedDisplayRotation
                    && viewWidth == cachedViewWidth && viewHeight == cachedViewHeight)
                return;
            int rotation = (selected.sensorRotation() - displayRotation + 360) % 360;
            CameraGeometry.writeCenterCropVertices(selected.width(), selected.height(), rotation, viewWidth, viewHeight, positionArray);
            vertices.clear();
            vertices.put(positionArray).flip();
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, previewPositionVbo);
            GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, 0, 8 * 4, vertices);
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
            cachedSourceWidth = selected.width();
            cachedSourceHeight = selected.height();
            cachedSensorRotation = selected.sensorRotation();
            cachedDisplayRotation = displayRotation;
            cachedViewWidth = viewWidth;
            cachedViewHeight = viewHeight;
        }

        private void error(String message) {
            if (!stopped) {
                listener.onError(message);
                stop();
            }
        }

        void stop() {
            stopped = true;
            Camera2Source source = camera;
            if (source != null) source.close();
        }

        void stopOffscreenWorker(long timeoutMs) {
            OffscreenNpuWorker worker = npuWorker;
            if (worker != null) {
                worker.stopAndJoin(timeoutMs);
                npuWorker = null;
            }
        }

        void releaseDisplayGl() {
            stop();
            if (glReleased) return;
            glReleased = true;
            RefImage leftover = pendingDispImage.getAndSet(null);
            if (leftover != null) leftover.release();
            for (int i = 0; i < HS_RING_SIZE; i++) releaseInFlightSlot(i);
            if (texture != null) {
                texture.setOnFrameAvailableListener(null);
                texture.release();
                texture = null;
            }
            if (frameThread != null) {
                frameThread.quitSafely();
                frameThread = null;
            }
            if (cameraTexture != 0) GLES20.glDeleteTextures(1, new int[]{cameraTexture}, 0);
            GLES20.glDeleteTextures(HS_RING_SIZE, hsCameraTextures, 0);
            for (int i = 0; i < HS_RING_SIZE; i++) hsCameraTextures[i] = 0;
            activeHsTexture = 0;
            if (previewPositionVbo != 0 || texCoordVbo != 0)
                GLES20.glDeleteBuffers(2, new int[]{previewPositionVbo, texCoordVbo}, 0);
            if (program != 0) GLES20.glDeleteProgram(program);
            cameraTexture = 0;
            previewPositionVbo = 0;
            texCoordVbo = 0;
            program = 0;
            hasHsFrame = false;
            hasStFrame = false;
        }
    }

    private static FloatBuffer floats(float[] values) {
        FloatBuffer buffer = ByteBuffer.allocateDirect(values.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        buffer.put(values).position(0);
        return buffer;
    }

    private static void textureParameters(int target) {
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
    }

    private static int shader(int kind, String source) {
        int shader = GLES20.glCreateShader(kind);
        GLES20.glShaderSource(shader, source);
        GLES20.glCompileShader(shader);
        int[] status = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0);
        if (status[0] == 0) throw new IllegalStateException(GLES20.glGetShaderInfoLog(shader));
        return shader;
    }

    private static int createProgram() {
        int vertex = shader(GLES20.GL_VERTEX_SHADER,
                "attribute vec2 aPosition; attribute vec2 aTexCoord; uniform mat4 uTextureMatrix; varying vec2 vTexCoord;"
                        + "void main(){ gl_Position=vec4(aPosition,0.0,1.0); vTexCoord=(uTextureMatrix*vec4(aTexCoord,0.0,1.0)).xy; }");
        int fragment = shader(GLES20.GL_FRAGMENT_SHADER,
                "#extension GL_OES_EGL_image_external : require\nprecision mediump float;"
                        + "uniform samplerExternalOES uCamera; varying vec2 vTexCoord;"
                        + "void main(){ gl_FragColor=texture2D(uCamera,vTexCoord); }");
        int program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vertex);
        GLES20.glAttachShader(program, fragment);
        GLES20.glLinkProgram(program);
        int[] status = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0);
        GLES20.glDeleteShader(vertex);
        GLES20.glDeleteShader(fragment);
        if (status[0] == 0) throw new IllegalStateException(GLES20.glGetProgramInfoLog(program));
        return program;
    }

    private static void checkGl(String stage) {
        int error = GLES20.glGetError();
        if (error != GLES20.GL_NO_ERROR) throw new IllegalStateException(stage + ": GL error " + error);
    }
}
