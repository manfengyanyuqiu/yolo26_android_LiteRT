package com.fydnn.dimensity;

import android.app.Instrumentation;
import android.app.Activity;
import android.content.Intent;
import android.graphics.*;
import android.opengl.*;
import android.os.Bundle;
import com.google.ai.edge.litert.TensorBuffer;
import java.io.File;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.nio.*;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/** Real GPU packing, Neuron output equivalence, zero-copy native decode parity, and 2-slot double buffering. */
final class CameraInputDeviceCheck {
    private static void require(boolean ok,String message) { if(!ok) throw new AssertionError(message); }
    private static Object output(NpuDetector detector) throws Exception {
        Field field=NpuDetector.class.getDeclaredField("outputBuffer"); field.setAccessible(true);
        TensorBuffer buffer=(TensorBuffer)field.get(detector);
        Field specField=NpuDetector.class.getDeclaredField("output"); specField.setAccessible(true);
        Object spec=specField.get(detector);
        var method=spec.getClass().getDeclaredMethod("type");method.setAccessible(true);
        return method.invoke(spec)==org.tensorflow.lite.DataType.FLOAT32 ? buffer.readFloat() : buffer.readInt8();
    }
    private static void requireBoxesEqual(List<YoloDecoder.Box> expected,List<YoloDecoder.Box> actual,String label) {
        require(expected.size()==actual.size(),
                label+": box count mismatch expected="+expected.size()+" actual="+actual.size());
        for(int i=0;i<expected.size();i++) {
            var a=expected.get(i); var b=actual.get(i);
            boolean same=a.cls()==b.cls()
                    && Float.floatToIntBits(a.score())==Float.floatToIntBits(b.score())
                    && Float.floatToIntBits(a.left())==Float.floatToIntBits(b.left())
                    && Float.floatToIntBits(a.top())==Float.floatToIntBits(b.top())
                    && Float.floatToIntBits(a.right())==Float.floatToIntBits(b.right())
                    && Float.floatToIntBits(a.bottom())==Float.floatToIntBits(b.bottom());
            require(same,label+": box mismatch at "+i+" expected="+a+" actual="+b);
        }
    }
    private static byte[] cpuReferenceInput(ByteBuffer rgba,int w,int h,boolean floatInput,int[] lookup) {
        ByteBuffer expected=ByteBuffer.allocate(w*h*3*(floatInput?4:1)).order(ByteOrder.nativeOrder());
        for(int y=h-1;y>=0;y--) for(int x=0;x<w;x++) for(int c=0;c<3;c++) {
            int bits=lookup[rgba.get((y*w+x)*4+c)&255];
            if(floatInput) expected.putInt(bits); else expected.put((byte)bits);
        }
        return expected.array();
    }
    static void run(Instrumentation test,Bundle args,PrintWriter report) throws Exception {
        // Keep the measured process visible: vendor background freezing otherwise pauses
        // Java fixture preparation, producing timeouts unrelated to GPU or Neuron.
        Activity foreground=test.startActivitySync(new Intent(test.getTargetContext(),MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK|Intent.FLAG_ACTIVITY_CLEAR_TASK));
        Thread watchdog=new Thread(()->{
            try {Thread.sleep(12000);
                try(PrintWriter out=new PrintWriter(new File(test.getTargetContext().getFilesDir(),"camera-input-stacks.txt"))) {
                    Thread.getAllStackTraces().forEach((thread,stack)->{out.println(thread.getName());for(var frame:stack)out.println("  "+frame);});
                }
            } catch(Exception e) {android.util.Log.e("DIMENSITY-NPU","Camera input watchdog",e);}
        });watchdog.setDaemon(true);watchdog.start();
        EGLDisplay display=EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        require(EGL14.eglInitialize(display,new int[2],0,new int[2],0),"EGL initialize");
        EGLContext context=EGL14.EGL_NO_CONTEXT; EGLSurface surface=EGL14.EGL_NO_SURFACE;
        try {
            EGLConfig[] configs=new EGLConfig[1]; int[] count=new int[1];
            require(EGL14.eglChooseConfig(display,new int[]{EGL14.EGL_RENDERABLE_TYPE,0x40,EGL14.EGL_SURFACE_TYPE,EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE,8,EGL14.EGL_GREEN_SIZE,8,EGL14.EGL_BLUE_SIZE,8,EGL14.EGL_NONE},0,configs,0,1,count,0) && count[0]>0,"ES3 pbuffer config");
            context=EGL14.eglCreateContext(display,configs[0],EGL14.EGL_NO_CONTEXT,new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION,3,EGL14.EGL_NONE},0);
            surface=EGL14.eglCreatePbufferSurface(display,configs[0],new int[]{EGL14.EGL_WIDTH,1,EGL14.EGL_HEIGHT,1,EGL14.EGL_NONE},0);
            require(EGL14.eglMakeCurrent(display,surface,surface,context),"EGL make current");
            report.println("GPU="+GLES20.glGetString(GLES20.GL_RENDERER)); report.flush();
            File model=new File(test.getTargetContext().getExternalFilesDir("diagnostics"),args.getString("cameraModel"));
            var family=YoloDecoder.Family.valueOf(args.getString("family","YOLOV5"));
            var layout=YoloDecoder.Layout.valueOf(args.getString("layout","ROWS"));
            boolean normalized=Boolean.parseBoolean(args.getString("normalized","true"));
            int[] texture=new int[1],fbo=new int[1];
            ByteBuffer rgba=null;
            int w=0,h=0;
            List<YoloDecoder.Box> referenceBoxes;
            try {
                try(NpuDetector legacy=new NpuDetector(test.getTargetContext(),model,family,layout,80,normalized);
                    NpuDetector shared=new NpuDetector(test.getTargetContext(),model,family,layout,80,normalized,true)) {
                    NativeCameraSession input=shared.cameraInput();
                    try {
                        w=shared.width; h=shared.height;
                        rgba=ByteBuffer.allocateDirect(w*h*4).order(ByteOrder.nativeOrder());
                        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
                            rgba.put((byte)((x+y*3)&255)).put((byte)((x*7+y*11)&255)).put((byte)((x*13+y*17)&255)).put((byte)255);
                        }
                        rgba.rewind();
                        GLES20.glGenTextures(1,texture,0); GLES20.glBindTexture(GLES20.GL_TEXTURE_2D,texture[0]);
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D,GLES20.GL_TEXTURE_MIN_FILTER,GLES20.GL_NEAREST);
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D,GLES20.GL_TEXTURE_MAG_FILTER,GLES20.GL_NEAREST);
                        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D,0,GLES30.GL_RGBA8,w,h,0,GLES20.GL_RGBA,GLES20.GL_UNSIGNED_BYTE,rgba);
                        GLES20.glGenFramebuffers(1,fbo,0); GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER,fbo[0]);
                        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER,GLES20.GL_COLOR_ATTACHMENT0,GLES20.GL_TEXTURE_2D,texture[0],0);
                        require(GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)==GLES20.GL_FRAMEBUFFER_COMPLETE,"Test FBO");

                        byte[] patternExpected=cpuReferenceInput(rgba,w,h,shared.cameraFloatInput(),shared.cameraLookup());
                        for(int repeat=0;repeat<3;repeat++) {
                            input.createGl(w,h,shared.cameraFloatInput(),shared.cameraLookup());
                            byte[] actual=input.snapshot(input.submit(texture[0]));
                            require(Arrays.equals(patternExpected,actual),"GPU camera input differs from CPU reference (orientation/quantization)");
                            if(repeat<2) input.releaseGl();
                        }
                        report.println("input_exact_match=true; GL recreate=3 PASS; shape="+w+"x"+h); report.flush();

                        String imageName=args.getString("cameraImage");
                        if(imageName!=null) {
                            Bitmap image=BitmapFactory.decodeFile(new File(test.getTargetContext().getExternalFilesDir("diagnostics"),imageName).getPath());
                            require(image!=null,"Test image decode failed");
                            Bitmap resized=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
                            try {
                                Canvas canvas=new Canvas(resized);canvas.drawColor(Color.rgb(114,114,114));
                                float scale=Math.min((float)w/image.getWidth(),(float)h/image.getHeight());
                                int rw=Math.round(image.getWidth()*scale),rh=Math.round(image.getHeight()*scale);
                                int px=(w-rw)/2,py=(h-rh)/2;
                                canvas.drawBitmap(image,null,new Rect(px,py,px+rw,py+rh),new Paint(Paint.FILTER_BITMAP_FLAG));
                                int[] pixels=new int[w*h];resized.getPixels(pixels,0,w,0,0,w,h);rgba.clear();
                                for(int y=h-1;y>=0;y--) for(int x=0;x<w;x++) {
                                    int p=pixels[y*w+x];rgba.put((byte)(p>>>16)).put((byte)(p>>>8)).put((byte)p).put((byte)255);
                                }
                                rgba.rewind();GLES20.glBindTexture(GLES20.GL_TEXTURE_2D,texture[0]);
                                GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D,0,0,0,w,h,GLES20.GL_RGBA,GLES20.GL_UNSIGNED_BYTE,rgba);
                            } finally {resized.recycle();image.recycle();}
                        }

                        report.println("stage=legacy_image"); report.flush();
                        legacy.detectRgba(rgba,w*4,true);
                        report.println("stage=shared_image"); report.flush();
                        var detected=shared.detectSharedCamera(input.submit(texture[0]));
                        referenceBoxes=detected.boxes();
                        report.println("stage=compare_output"); report.flush();
                        Object oldOutput=output(legacy);
                        boolean equal=oldOutput instanceof float[] values ? Arrays.equals(values,input.floats) : Arrays.equals((byte[])oldOutput,input.bytes);
                        require(equal,"Shared-input and original Neuron outputs differ");
                        report.println("NPU_output_exact_match=true"); report.flush();
                        report.println("test_image="+imageName+"; boxes="+referenceBoxes.size()); report.flush();

                        report.println("stage=native_decode_image"); report.flush();
                        var fastDetected=shared.detectSharedCameraFast(0,input.submit(texture[0]));
                        requireBoxesEqual(referenceBoxes,fastDetected.boxes(),"Zero-copy native decode vs shared Java decode");
                        report.println("native_decode_exact_match=true"); report.flush();

                        ByteBuffer readback=ByteBuffer.allocateDirect(w*h*4).order(ByteOrder.nativeOrder());
                        int runs=Integer.parseInt(args.getString("runs","60"));
                        double[] old=new double[runs],fast=new double[runs],nativeFast=new double[runs];
                        double[] oldInput=new double[runs],gpuInput=new double[runs];
                        for(int i=-10;i<runs;i++) for(int j=0;j<3;j++) {
                            int mode=(i+j)%3; if(mode<0) mode+=3;
                            long start=System.nanoTime();
                            if(mode==0) {
                                int fence=input.submit(texture[0]); double submit=(System.nanoTime()-start)/1e6;
                                var result=shared.detectSharedCamera(fence);
                                if(i>=0) { fast[i]=(System.nanoTime()-start)/1e6; gpuInput[i]=submit+result.preprocessMs(); }
                            } else if(mode==1) {
                                int fence=input.submitSlot(0,texture[0]);
                                var result=shared.detectSharedCameraFast(0,fence);
                                if(i>=0) {
                                    nativeFast[i]=(System.nanoTime()-start)/1e6;
                                    require(result.boxes().size()==referenceBoxes.size(),"Native decode box count changed during benchmark");
                                }
                            } else {
                                readback.clear(); GLES20.glReadPixels(0,0,w,h,GLES20.GL_RGBA,GLES20.GL_UNSIGNED_BYTE,readback);
                                double read=(System.nanoTime()-start)/1e6;
                                var result=legacy.detectRgba(readback,w*4,true);
                                if(i>=0) { old[i]=(System.nanoTime()-start)/1e6; oldInput[i]=read+result.preprocessMs(); }
                            }
                        }
                        report.printf(Locale.US,"runs=%d; legacy_input_avg_ms=%.4f; shared_input_avg_ms=%.4f%n",runs,average(oldInput),average(gpuInput));
                        report.printf(Locale.US,"legacy_pipeline_avg_ms=%.4f; shared_pipeline_avg_ms=%.4f%n",average(old),average(fast));
                        report.printf(Locale.US,"shared_native_decode_pipeline_avg_ms=%.4f%n",average(nativeFast));
                        report.printf(Locale.US,
                                "legacy_pipeline_p50_ms=%.4f; legacy_pipeline_p95_ms=%.4f; shared_pipeline_p50_ms=%.4f; shared_pipeline_p95_ms=%.4f; shared_native_decode_pipeline_p50_ms=%.4f; shared_native_decode_pipeline_p95_ms=%.4f%n",
                                percentile(old,0.50),percentile(old,0.95),
                                percentile(fast,0.50),percentile(fast,0.95),
                                percentile(nativeFast,0.50),percentile(nativeFast,0.95));
                        report.println("pipeline=prepared texture -> input transfer -> NPU -> synchronized output -> Java/native decode/NMS; excludes Camera2, OES render, UI");
                        report.flush();
                    } finally { input.releaseGl(); }
                }

                // Verify 2-slot double-buffered shared camera session cleanly after releasing 1-slot sessions.
                report.println("stage=double_buffer_slots"); report.flush();
                try(NpuDetector doubleBuffered=new NpuDetector(test.getTargetContext(),model,family,layout,80,normalized,true,2)) {
                    NativeCameraSession dblInput=doubleBuffered.cameraInput();
                    require(dblInput.bufferSlots()==2,"Expected 2 double-buffer slots, got "+dblInput.bufferSlots());
                    dblInput.createGl(w,h,doubleBuffered.cameraFloatInput(),doubleBuffered.cameraLookup());
                    try {
                        byte[] expected=cpuReferenceInput(rgba,w,h,doubleBuffered.cameraFloatInput(),doubleBuffered.cameraLookup());
                        byte[] snap0=dblInput.snapshotSlot(0,dblInput.submitSlot(0,texture[0]));
                        byte[] snap1=dblInput.snapshotSlot(1,dblInput.submitSlot(1,texture[0]));
                        require(Arrays.equals(expected,snap0),"Double-buffer slot 0 snapshot differs from CPU reference");
                        require(Arrays.equals(expected,snap1),"Double-buffer slot 1 snapshot differs from CPU reference");
                        require(Arrays.equals(snap0,snap1),"Double-buffer slot 0 and slot 1 snapshots differ");

                        var slot0Res=doubleBuffered.detectSharedCameraFast(0,dblInput.submitSlot(0,texture[0]));
                        var slot1Res=doubleBuffered.detectSharedCameraFast(1,dblInput.submitSlot(1,texture[0]));
                        requireBoxesEqual(referenceBoxes,slot0Res.boxes(),"Double-buffer slot 0 native decode");
                        requireBoxesEqual(referenceBoxes,slot1Res.boxes(),"Double-buffer slot 1 native decode");
                        report.println("double_buffer_slots_exact_match=true; slots="+dblInput.bufferSlots()); report.flush();
                    } finally { dblInput.releaseGl(); }
                }

                report.println("PASS"); report.flush();
            } finally {
                if(fbo[0]!=0) GLES20.glDeleteFramebuffers(1,fbo,0);
                if(texture[0]!=0) GLES20.glDeleteTextures(1,texture,0);
            }
        } finally {
            EGL14.eglMakeCurrent(display,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_CONTEXT);
            if(surface!=EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display,surface);
            if(context!=EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display,context);
            EGL14.eglTerminate(display);
            test.runOnMainSync(foreground::finish);
        }
    }
    private static double average(double[] values) { return Arrays.stream(values).average().orElseThrow(); }
    private static double percentile(double[] values,double q) {
        double[] sorted=values.clone();
        Arrays.sort(sorted);
        int idx=Math.max(0,Math.min(sorted.length-1,(int)Math.ceil(sorted.length*q)-1));
        return sorted[idx];
    }
}
