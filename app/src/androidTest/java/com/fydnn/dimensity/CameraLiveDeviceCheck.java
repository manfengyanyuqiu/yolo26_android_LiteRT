package com.fydnn.dimensity;

import android.app.Instrumentation;
import android.app.ActivityOptions;
import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.widget.TextView;
import java.io.File;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.TimeUnit;

/** Opens the real Camera2/SurfaceTexture pipeline and verifies release/reopen. */
final class CameraLiveDeviceCheck {
    private static Object field(Object object,String name) throws Exception {
        Field field=object.getClass().getDeclaredField(name); field.setAccessible(true); return field.get(object);
    }
    static void run(Instrumentation test,Bundle args,PrintWriter report) throws Exception {
        Thread watchdog=new Thread(()->{
            try {Thread.sleep(7000);
                try(PrintWriter out=new PrintWriter(new File(test.getTargetContext().getFilesDir(),"camera-test-stacks.txt"))) {
                    Thread.getAllStackTraces().forEach((thread,stack)->{out.println(thread.getName());for(var frame:stack)out.println("  "+frame);});
                }
            } catch(Exception e) {android.util.Log.e("DIMENSITY-NPU","Camera test watchdog",e);}
        });watchdog.setDaemon(true);watchdog.start();
        File model=new File(test.getTargetContext().getExternalFilesDir("diagnostics"),args.getString("liveCameraModel"));
        var displayOptions=ActivityOptions.makeBasic();displayOptions.setLaunchDisplayId(0);
        // Keep an app task below the camera. Finishing a root camera task returns
        // to another app, and vivo then blocks the next background activity launch.
        Activity anchor=test.startActivitySync(new Intent(test.getTargetContext(),MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK|Intent.FLAG_ACTIVITY_CLEAR_TASK),displayOptions.toBundle());
        try {
        for(int cycle=0;cycle<2;cycle++) {
            Intent intent=new Intent(test.getTargetContext(),CameraDetectionActivity.class)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    .putExtra("model",model.getAbsolutePath())
                    .putExtra("family",YoloDecoder.Family.valueOf(args.getString("family","YOLOV5")).ordinal())
                    .putExtra("layout",YoloDecoder.Layout.valueOf(args.getString("layout","ROWS")).ordinal())
                    .putExtra("classes",80).putExtra("normalized",true);
            report.println("launch cycle="+cycle); report.flush();
            var options=ActivityOptions.makeBasic();options.setLaunchDisplayId(0);
            CameraDetectionActivity activity=(CameraDetectionActivity)test.startActivitySync(intent,options.toBundle());
            report.println("launched"); report.flush();
            ExecutorService worker=(ExecutorService)field(activity,"inference");
            try {
                long deadline=System.nanoTime()+TimeUnit.SECONDS.toNanos(20); boolean pass=false;
                while(System.nanoTime()<deadline) {
                    test.waitForIdleSync();
                    Object value=worker.submit(()->{
                        try { return field(activity,"detectionRate"); } catch(Exception e) { throw new RuntimeException(e); }
                    }).get(8,TimeUnit.SECONDS);
                    if(value instanceof FrameRateMeter rate && rate.fps()>1) { pass=true; break; }
                    Thread.sleep(100);
                }
                if(pass) Thread.sleep(3000); // Allow displayed rates to cover a full stable window.
                String[] status=new String[1]; test.runOnMainSync(()->{
                    try {status[0]=((TextView)field(activity,"status")).getText().toString();}
                    catch(Exception e){throw new RuntimeException(e);}
                });
                report.println("cycle="+cycle+" live_camera="+pass+"\n"+status[0]); report.flush();
                report.println("measured_fps sensor="+((FrameRateMeter)field(activity,"sensorRate")).fps()
                        +" preview="+((FrameRateMeter)field(activity,"previewRate")).fps()
                        +" detection="+((FrameRateMeter)field(activity,"detectionRate")).fps()); report.flush();
                if(!pass) throw new AssertionError("Real camera never completed detection: "+status[0]);
            } finally {
                test.runOnMainSync(activity::finish); test.waitForIdleSync();
                if(!worker.awaitTermination(8,TimeUnit.SECONDS)) throw new AssertionError("Camera worker did not terminate on exit");
            }
        }
        report.println("real camera open/close/reopen PASS");report.flush();
        } finally { test.runOnMainSync(anchor::finish); }
    }
}
