package com.fydnn.dimensity;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.TextView;
import java.io.File;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/** Visible camera use only; backgrounding releases both camera and the NPU on their owning threads. */
public final class CameraDetectionActivity extends Activity {
    private static final int CAMERA_BUFFER_SLOTS=2;
    private static final long GL_RELEASE_TIMEOUT_MS=1500L;
    private final ExecutorService inference=Executors.newSingleThreadExecutor();
    private final Handler ui=new Handler(Looper.getMainLooper());
    private volatile boolean active;
    private volatile int generation;
    private NpuDetector detector; // Inference worker owns create/run/close.
    private CameraGlView cameraView;
    private DetectionOverlay overlay;
    private FrameLayout previewContainer;
    private TextView status;
    private volatile CameraModeSelector.Mode mode;
    private FrameRateMeter sensorRate,previewRate,detectionRate;
    private volatile double readbackMs,backendMs,decodeMs,processingMs;
    private volatile int boxCount;
    private boolean running;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setDecorFitsSystemWindows(false);
        FrameLayout root=new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        previewContainer=new FrameLayout(this);
        root.addView(previewContainer,new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,ViewGroup.LayoutParams.MATCH_PARENT));

        int pad=(int)(10*getResources().getDisplayMetrics().density);
        status=new TextView(this);
        status.setTextColor(Color.WHITE);
        status.setTextSize(13);
        status.setBackgroundColor(0x88000000);
        status.setPadding(pad,pad,pad,pad);
        FrameLayout.LayoutParams statusParams=new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,ViewGroup.LayoutParams.WRAP_CONTENT,Gravity.TOP);
        root.addView(status,statusParams);

        Button stop=new Button(this);
        stop.setText("停止摄像头检测并返回");
        stop.setAlpha(0.85f);
        stop.setOnClickListener(v -> finish());
        FrameLayout.LayoutParams stopParams=new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        stopParams.bottomMargin=pad;
        root.addView(stop,stopParams);

        root.setOnApplyWindowInsetsListener((v,insets) -> {
            var b=insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
            status.setPadding(pad+b.left,pad+b.top,pad+b.right,pad);
            stopParams.bottomMargin=pad+b.bottom;
            stop.setLayoutParams(stopParams);
            return insets;
        });
        setContentView(root);
        WindowInsetsController controller=getWindow().getInsetsController();
        if (controller!=null) {
            controller.hide(WindowInsets.Type.statusBars() | WindowInsets.Type.navigationBars());
            controller.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
    }

    private int inputWidth=224,inputHeight=224;

    @Override protected void onResume() {
        super.onResume(); active=true; running=false; int token=++generation;
        sensorRate=new FrameRateMeter(); previewRate=new FrameRateMeter(); detectionRate=new FrameRateMeter();
        mode=null; readbackMs=0; backendMs=0; decodeMs=0; processingMs=0; boxCount=0;
        status.setText("正在编译 NPU 模型…\n请求后置摄像头固定 240/120 FPS");
        inference.execute(() -> {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY);
            try {
                if (!isCurrent(token)) return;
                String path=getIntent().getStringExtra("model");
                if (path==null) throw new IllegalArgumentException("未选择模型");
                NpuDetector loaded=new NpuDetector(this,new File(path),
                        YoloDecoder.Family.values()[getIntent().getIntExtra("family",0)],
                        YoloDecoder.Layout.values()[getIntent().getIntExtra("layout",0)],
                        getIntent().getIntExtra("classes",80),getIntent().getBooleanExtra("normalized",false),
                        true,CAMERA_BUFFER_SLOTS);
                if (!isCurrent(token)) { loaded.close(); return; }
                detector=loaded;
                int width=loaded.width,height=loaded.height;
                ui.post(() -> { if (isCurrent(token)) startPreview(token,width,height); });
            } catch (Exception|LinkageError e) { reportError(token,"NPU 模型加载失败："+e); }
        });
    }

    private void startPreview(int token,int width,int height) {
        inputWidth=width; inputHeight=height;
        overlay=new DetectionOverlay(this);
        DetectionOverlay targetOverlay=overlay;
        int displayRotation=getDisplay().getRotation()*90;
        NativeCameraSession sharedInput=detector.cameraInput();
        int slots=Math.max(1,Math.min(30,sharedInput.bufferSlots()));
        AtomicInteger freeSlots=new AtomicInteger((1<<slots)-1);
        cameraView=new CameraGlView(this,width,height,displayRotation,sharedInput,
                detector.cameraFloatInput(),detector.cameraLookup(),new CameraGlView.Listener() {
            @Override public void onMode(CameraModeSelector.Mode selected) {
                if (isCurrent(token)) {
                    mode=selected;
                    int rotation=(selected.sensorRotation()-displayRotation+360)%360;
                    targetOverlay.setCenterCropSource(selected.width(),selected.height(),rotation);
                }
            }
            @Override public void onCapture(long time) { if (isCurrent(token)) sensorRate.add(time); }
            @Override public void onPreviewFrame(long time) { if (isCurrent(token)) previewRate.add(time); }
            @Override public void onError(String message) { reportError(token,message); }
            @Override public int acquireSlot() {
                if (!isCurrent(token)) return -1;
                while (true) {
                    int mask=freeSlots.get();
                    if (mask==0) return -1;
                    int slot=Integer.numberOfTrailingZeros(mask);
                    if (freeSlots.compareAndSet(mask,mask & ~(1<<slot))) return slot;
                }
            }
            @Override public void releaseSlot(int slot) {
                if (slot>=0 && slot<slots) freeSlots.getAndUpdate(m -> m | (1<<slot));
            }
            @Override public void onFrame(int slot,int fence,long start,double submitMs) {
                if (!isCurrent(token)) {
                    NativeCameraSession.discardFence(fence);
                    releaseSlot(slot);
                    return;
                }
                inference.execute(() -> {
                    boolean consumed=false;
                    try {
                        if (!isCurrent(token) || detector==null) return;
                        consumed=true;
                        NpuDetector.Result result=detector.detectSharedCameraFast(slot,fence);
                        if (!isCurrent(token)) return;
                        long now=System.nanoTime();
                        detectionRate.add(now,now);
                        readbackMs=submitMs+result.preprocessMs();
                        backendMs=result.inferenceMs()+result.readbackMs();
                        decodeMs=result.postprocessMs();
                        processingMs=(now-start)/1e6;
                        boxCount=result.boxes().size();
                        targetOverlay.update(result.boxes(),width,height);
                    } catch (Exception|LinkageError e) { reportError(token,"摄像头推理失败："+e); }
                    finally {
                        if (!consumed) NativeCameraSession.discardFence(fence);
                        releaseSlot(slot);
                    }
                });
            }
        });
        previewContainer.addView(cameraView,new FrameLayout.LayoutParams(-1,-1));
        previewContainer.addView(overlay,new FrameLayout.LayoutParams(-1,-1));
        running=true; cameraView.onResume(); ui.post(updateStats);
    }

    private final Runnable updateStats=new Runnable() {
        @Override public void run() {
            if (!active || !running) return;
            CameraModeSelector.Mode current=mode;
            String camera=current==null?"正在配置高速相机…":String.format(Locale.US,
                    "后置相机 %s / %d×%d / 请求 %d FPS / %s",current.cameraId(),current.width(),current.height(),
                    current.maxFps(),current.highSpeed()?"高速会话":"普通会话");
            status.setText(String.format(Locale.US,
                    "%s\n相机回报 %.1f / GPU取帧 %.1f / 检测 %.1f FPS\n%d 个目标 / GPU提交+等待 %.2f ms / 解码 %.2f ms\nNPU %.2f ms / 帧处理 %.2f ms\n模型 %d×%d · 双缓冲共享输入 · 仅NPU · 原生解码",
                    camera,sensorRate.fps(),previewRate.fps(),detectionRate.fps(),boxCount,
                    readbackMs,decodeMs,backendMs,processingMs,inputWidth,inputHeight));
            if (overlay!=null && overlay.hasActiveFrame()) overlay.invalidate(); // Expire boxes when no new result arrives.
            ui.postDelayed(this,500);
        }
    };

    private boolean isCurrent(int token) { return active && generation==token; }
    private void reportError(int token,String message) {
        ui.post(() -> {
            if (!isCurrent(token)) return;
            ++generation; stopPreview(); status.setText(message+"\n未降低采集帧率，未切换 CPU。返回后可重新进入。");
            inference.execute(this::closeDetector);
        });
    }
    private void stopPreview() {
        running=false; ui.removeCallbacks(updateStats);
        if (cameraView!=null) {
            cameraView.stopCamera(); cameraView.releaseGlSync(GL_RELEASE_TIMEOUT_MS); cameraView.onPause(); cameraView=null;
        }
        if (overlay!=null) { overlay.clear(); overlay=null; }
        previewContainer.removeAllViews();
    }
    private void closeDetector() { if (detector!=null) { detector.close(); detector=null; } }
    @Override protected void onPause() {
        active=false; ++generation; stopPreview(); inference.execute(this::closeDetector);
        super.onPause();
    }
    @Override protected void onDestroy() { inference.shutdown(); super.onDestroy(); }
}
