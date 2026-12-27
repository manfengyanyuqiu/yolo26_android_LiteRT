package com.fydnn.dimensity;

/** Rate from monotonic timestamps, independently usable for sensor, consumed frames and results. */
final class FrameRateMeter {
    private long first,last,lastArrival;
    private int count;
    private double fps;
    synchronized void add(long timeNs) {
        if (timeNs<=0 || timeNs<=last) return;
        record(timeNs,System.nanoTime());
    }
    synchronized void add(long timeNs,long arrivalNs) {
        if (timeNs<=0 || timeNs<=last) return;
        record(timeNs,arrivalNs);
    }
    private void record(long timeNs,long arrivalNs) {
        lastArrival=arrivalNs;
        last=timeNs;
        if (first==0) { first=timeNs; count=1; return; }
        count++;
        long span=timeNs-first;
        if (span>=1_000_000_000L) {
            fps=(count-1)*1e9/span;
            first=timeNs; count=1;
        }
    }
    synchronized double fps() {
        if (lastArrival==0) return 0;
        return System.nanoTime()-lastArrival>1_500_000_000L ? 0 : fps;
    }
}
