"""Paired COCO accuracy: ONNX Runtime, TFLite CPU and actual Neuron outputs.

Config: dataset, models (name/family/onnx/tflites/calibration_report), adb,
serial. Device mode needs the androidTest NpuTensorProbe batch component.
This isolates backend/model accuracy with identical OpenCV letterbox inputs
and shared postprocessing; it does not evaluate Android camera or Java decoder.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import cv2
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from evaluate_yolo import prediction_rows
from quantize_yolo import dataset_split


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare(path,size):
    # Ultralytics-style fixed letterbox: auto=False, scaleup=True, RGB [0,1].
    image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Image decode failed: '+str(path))
    h,w=image.shape[:2];ratio=min(size/w,size/h)
    rw,rh=round(w*ratio),round(h*ratio)
    px,py=(size-rw)//2,(size-rh)//2
    if (rw,rh)!=(w,h):image=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR)
    image=cv2.copyMakeBorder(image,py,size-rh-py,px,size-rw-px,cv2.BORDER_CONSTANT,value=(114,114,114))
    x=np.ascontiguousarray(image[:,:,::-1],dtype=np.float32)[None]/255.
    return x,(w,h,ratio,px,py)


def decode(y,geometry,size,family,normalized):
    rows=prediction_rows(y,85 if family=='v5' else 84)
    if not np.isfinite(rows).all():raise ValueError('Non-finite output')
    scores=rows[:,4,None]*rows[:,5:] if family=='v5' else rows[:,4:]
    classes=scores.argmax(1);confidence=scores[np.arange(len(rows)),classes]
    keep=confidence>=.001
    xywh=rows[keep,:4].copy();confidence=confidence[keep];classes=classes[keep]
    if normalized:xywh*=size
    xyxy=np.concatenate([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],1)
    # NMS before scale/clipping, matching common YOLO inference order.
    boxes=xyxy[:,[1,0,3,2]]+classes[:,None]*7680
    indices=tf.image.non_max_suppression(boxes,confidence,300,iou_threshold=.45).numpy()
    xyxy=xyxy[indices];confidence=confidence[indices];classes=classes[indices]
    w,h,ratio,px,py=geometry
    xyxy[:,[0,2]]=np.clip((xyxy[:,[0,2]]-px)/ratio,0,w)
    xyxy[:,[1,3]]=np.clip((xyxy[:,[1,3]]-py)/ratio,0,h)
    return [{'category_id':int(c),'score':float(s),'bbox':[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])]}
            for b,s,c in zip(xyxy,confidence,classes) if b[2]>b[0] and b[3]>b[1]]


def metrics(truth,detections):
    if not detections:raise ValueError('No detections; inspect backend output')
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator=COCOeval(truth,truth.loadRes(detections),'bbox')
        evaluator.params.imgIds=sorted(truth.imgs)
        evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
    # Micro P/R @ confidence .25, IoU .50; same class, COCO greedy matching.
    tp=fp=fn=0
    for item in evaluator.evalImgs:
        if item is None or item['aRng']!=evaluator.params.areaRng[0]:continue
        selected=np.asarray(item['dtScores'])>=.25
        ignored=item['dtIgnore'][0]
        matched=item['dtMatches'][0]>0
        tp+=int(np.sum(selected & ~ignored & matched))
        fp+=int(np.sum(selected & ~ignored & ~matched))
        fn+=int(np.sum(np.logical_not(item['gtIgnore'])))-int(np.sum(selected & ~ignored & matched))
    return {'mAP50_95':float(evaluator.stats[0]),'AP50':float(evaluator.stats[1]),
            'AP75':float(evaluator.stats[2]),'AR100':float(evaluator.stats[8]),
            'precision_conf025_iou050_micro':tp/(tp+fp) if tp+fp else 0.,
            'recall_conf025_iou050_micro':tp/(tp+fn) if tp+fn else 0.,
            'tp':tp,'fp':fp,'fn':fn,'detections_conf0001':len(detections)}


def evaluate(samples,outputs,truth,family,normalized,size):
    detections=[]
    for index,((_,_,geometry),y) in enumerate(zip(samples,outputs)):
        detections.extend(dict(image_id=index,**item) for item in decode(y,geometry,size,family,normalized))
    return metrics(truth,detections),detections


def numeric(actual,reference,family,size,reference_normalized=True):
    channels=85 if family=='v5' else 84
    coord_sum=score_sum=count=0;coord_max=score_max=0.
    for a,b in zip(actual,reference):
        a=prediction_rows(a,channels);b=prediction_rows(b,channels).copy()
        if not reference_normalized:b[:,:4]/=size
        delta=np.abs(a-b);coord=delta[:,:4]*size;score=delta[:,4:]
        coord_sum+=float(coord.sum());score_sum+=float(score.sum());count+=len(a)
        coord_max=max(coord_max,float(coord.max()));score_max=max(score_max,float(score.max()))
    return {'mean_coordinate_error_input_px':coord_sum/(count*4),'max_coordinate_error_input_px':coord_max,
            'mean_probability_error':score_sum/(count*(channels-4)),'max_probability_error':score_max}


def f1_score(precision,recall):
    return (2.*precision*recall/(precision+recall)) if (precision+recall)>0 else 0.


def summarize_diagnostics(results,recall_warn_pp=5.,precision_warn_pp=5.,map_warn_pp=3.):
    """Build per-model precision/recall diagnostics and flag NPU vs host TFLite divergences."""
    onnx_by_model={r['model']:r for r in results if r.get('backend')=='onnxruntime_cpu'}
    cpu_by_key={(r['model'],r.get('precision')):r for r in results if r.get('backend')=='tflite_cpu'}
    per_model={}
    anomalies=[]
    for r in results:
        model=r['model'];precision_tag=r.get('precision','');backend=r.get('backend','')
        m=r['metrics']
        p_val=float(m.get('precision_conf025_iou050_micro',0.))
        r_val=float(m.get('recall_conf025_iou050_micro',0.))
        entry={
            'precision':precision_tag,
            'backend':backend,
            'file':r.get('file'),
            'mAP50_95':float(m['mAP50_95']),
            'AP50':float(m['AP50']),
            'AP75':float(m['AP75']),
            'precision_conf025_iou050_micro':p_val,
            'recall_conf025_iou050_micro':r_val,
            'f1_conf025_iou050_micro':f1_score(p_val,r_val),
            'tp':int(m['tp']),'fp':int(m['fp']),'fn':int(m['fn']),
            'detections_conf0001':int(m['detections_conf0001']),
        }
        base=onnx_by_model.get(model)
        if base is not None and backend!='onnxruntime_cpu':
            bm=base['metrics']
            entry['mAP50_95_delta_pp_vs_onnx']=100.*(entry['mAP50_95']-float(bm['mAP50_95']))
            entry['precision_delta_pp_vs_onnx']=100.*(p_val-float(bm['precision_conf025_iou050_micro']))
            entry['recall_delta_pp_vs_onnx']=100.*(r_val-float(bm['recall_conf025_iou050_micro']))
        if backend=='neuron_npu':
            host=cpu_by_key.get((model,precision_tag))
            if host is not None:
                hm=host['metrics']
                host_p=float(hm['precision_conf025_iou050_micro'])
                host_r=float(hm['recall_conf025_iou050_micro'])
                host_map=float(hm['mAP50_95'])
                d_r=100.*(r_val-host_r);d_p=100.*(p_val-host_p);d_map=100.*(entry['mAP50_95']-host_map)
                entry['mAP50_95_delta_pp_vs_tflite_cpu']=d_map
                entry['precision_delta_pp_vs_tflite_cpu']=d_p
                entry['recall_delta_pp_vs_tflite_cpu']=d_r
                reasons=[]
                if abs(d_r)>=recall_warn_pp:
                    reasons.append(f'NPU recall diverged by {d_r:+.2f} pp vs host TFLite CPU (host={host_r:.4f}, npu={r_val:.4f})')
                if abs(d_p)>=precision_warn_pp:
                    reasons.append(f'NPU precision diverged by {d_p:+.2f} pp vs host TFLite CPU (host={host_p:.4f}, npu={p_val:.4f})')
                if abs(d_map)>=map_warn_pp:
                    reasons.append(f'NPU mAP50-95 diverged by {d_map:+.2f} pp vs host TFLite CPU (host={host_map:.4f}, npu={entry["mAP50_95"]:.4f})')
                if reasons:
                    anomalies.append({
                        'model':model,'precision':precision_tag,'file':r.get('file'),
                        'recall_delta_pp_vs_tflite_cpu':d_r,
                        'precision_delta_pp_vs_tflite_cpu':d_p,
                        'mAP50_95_delta_pp_vs_tflite_cpu':d_map,
                        'reasons':reasons,
                        'message':f'{model} [{precision_tag}]: ' + '; '.join(reasons),
                    })
        per_model.setdefault(model,[]).append(entry)
    return {
        'thresholds_pp':{'recall':recall_warn_pp,'precision':precision_warn_pp,'mAP50_95':map_warn_pp},
        'per_model':per_model,
        'anomalies':anomalies,
    }


def print_diagnostics_summary(diagnostics):
    print('\n=== Per-Model Precision / Recall / mAP Summary ===',flush=True)
    for model,entries in diagnostics['per_model'].items():
        print(f'Model: {model}',flush=True)
        for e in entries:
            cpu_info=''
            if 'recall_delta_pp_vs_tflite_cpu' in e:
                cpu_info=(f" | vs_cpu: dR={e['recall_delta_pp_vs_tflite_cpu']:+.2f}pp"
                          f" dP={e['precision_delta_pp_vs_tflite_cpu']:+.2f}pp"
                          f" dAP={e['mAP50_95_delta_pp_vs_tflite_cpu']:+.2f}pp")
            print(f"  {e['precision']:<24} {e['backend']:<16}"
                  f" mAP={e['mAP50_95']:.4f} AP50={e['AP50']:.4f}"
                  f" P@0.25={e['precision_conf025_iou050_micro']:.4f}"
                  f" R@0.25={e['recall_conf025_iou050_micro']:.4f}"
                  f" F1={e['f1_conf025_iou050_micro']:.4f}"
                  f" (tp={e['tp']} fp={e['fp']} fn={e['fn']}){cpu_info}",flush=True)
    if diagnostics['anomalies']:
        print('\n=== NPU vs Host TFLite Divergence Warnings ===',flush=True)
        for anomaly in diagnostics['anomalies']:
            print('WARNING: '+anomaly['message'],file=sys.stderr,flush=True)
            print('[WARNING] '+anomaly['message'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['host','device'],required=True)
    p.add_argument('--recall-warn-pp',type=float,default=5.0)
    p.add_argument('--precision-warn-pp',type=float,default=5.0)
    p.add_argument('--map-warn-pp',type=float,default=3.0)
    a=p.parse_args()
    config=json.loads(a.config.read_text(encoding='utf-8'));a.output.mkdir(parents=True,exist_ok=True)
    dataset=Path(config['dataset']);size=config.get('size',320)
    calibration,paths=dataset_split(dataset/'images/train2017')
    samples=[(path,*prepare(path,size)) for path in paths]
    images=[];annotations=[]
    for index,(path,_,g) in enumerate(samples):
        w,h=g[:2];images.append(dict(id=index,width=w,height=h,file_name=path.name))
        label=dataset/'labels/train2017'/path.with_suffix('.txt').name
        if not label.is_file() and path.name not in config.get('verified_background_images',[]):
            raise ValueError('Missing label: '+str(label))
        for line in label.read_text().splitlines() if label.is_file() else []:
            c,x,y,bw,bh=map(float,line.split())
            annotations.append(dict(id=len(annotations)+1,image_id=index,category_id=int(c),bbox=[(x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h],area=bw*w*bh*h,iscrowd=0))
    truth=COCO();truth.dataset=dict(images=images,annotations=annotations,categories=[dict(id=i,name=str(i)) for i in range(80)],info={});truth.createIndex()
    report_path=a.output/'accuracy-results.json'
    if a.stage=='host':
        report={'dataset':'COCO128: 32 images disjoint from PTQ calibration; not official COCO val2017',
                'size':[size,size],'ground_truth_boxes':len(annotations),'images':[dict(file=p.name,sha256=digest(p),label_sha256=digest(dataset/'labels/train2017'/p.with_suffix('.txt').name) if (dataset/'labels/train2017'/p.with_suffix('.txt').name).is_file() else None) for p in paths],
                'verified_background_images':config.get('verified_background_images',[]),
                'preprocess':'OpenCV INTER_LINEAR fixed letterbox, RGB [0,1], pad114, auto=False, scaleup=True; identical base pixels for all backends',
                'postprocess':'Shared TF NMS, best class per anchor, class-aware IoU0.45, conf0.001 for COCO AP; max_det300, COCO maxDets100. P/R micro at conf0.25, IoU0.50',
                'scope':'Backend/model comparison with packed inputs. Does not evaluate Android camera/Bitmap preprocessing or Java decoder.',
                'versions':dict(onnxruntime=ort.__version__,tensorflow=tf.__version__,opencv=cv2.__version__),
                'limitations':['Small 32-image subset; not official validation score','COCO128 train subset may overlap source weight training','Published YOLOv5 source ONNX uses float16 I/O; source precision is recorded explicitly'],
                'results':[]}
    else:
        report=json.loads(report_path.read_text(encoding='utf-8'))
        report['device']=config['device'];report['device_backend']='LiteRT2.3.0 MediaTek Neuron NPU-only'
    def adb(*args,timeout=180):
        r=subprocess.run([config['adb'],'-s',config['serial'],*map(str,args)],capture_output=True,timeout=timeout)
        if r.returncode:raise RuntimeError((r.stdout+r.stderr).decode('utf-8','replace'))
        return r.stdout
    remote='/sdcard/Android/data/com.fydnn.dimensity/files/diagnostics/'
    for model in config['models']:
        name,family=model['name'],model['family'];directory=a.output/name;directory.mkdir(exist_ok=True)
        q=json.loads(Path(model['calibration_report']).read_text(encoding='utf-8'))
        assert not set(p.name for p in paths)&set(x['file'] for x in q['calibration_images']),name
        assert set(p.name for p in paths)==set(q['evaluation_images']),name
        if a.stage=='host':
            options=ort.SessionOptions();options.intra_op_num_threads=4
            session=ort.InferenceSession(model['onnx'],sess_options=options,providers=['CPUExecutionProvider'])
            dtype=np.float16 if session.get_inputs()[0].type=='tensor(float16)' else np.float32
            reference=[session.run(None,{session.get_inputs()[0].name:x.transpose(0,3,1,2).astype(dtype)})[0].astype(np.float32) for _,x,_ in samples]
            np.savez_compressed(directory/'onnx-outputs.npz',*reference)
            metric,detections=evaluate(samples,reference,truth,family,False,size)
            save(directory/'onnx-detections.json',detections)
            record=dict(model=name,backend='onnxruntime_cpu',precision='source_'+np.dtype(dtype).name,file=Path(model['onnx']).name,sha256=digest(model['onnx']),metrics=metric)
            report['results'].append(record);save(report_path,report)
            print(name,record['backend'],json.dumps(metric),flush=True)
        else:
            with np.load(directory/'onnx-outputs.npz') as z:reference=[z[f'arr_{i}'] for i in range(len(samples))]
        for precision,file in model['tflites'].items():
            stage_dir=directory/precision;stage_dir.mkdir(exist_ok=True)
            interpreter=tf.lite.Interpreter(model_path=file,num_threads=1);interpreter.allocate_tensors()
            inp,out=interpreter.get_input_details()[0],interpreter.get_output_details()[0]
            if a.stage=='host':
                input_dir=stage_dir/'inputs';input_dir.mkdir(exist_ok=True)
                outputs=[]
                for index,(_,x,_) in enumerate(samples):
                    if np.issubdtype(inp['dtype'],np.integer):
                        scale,zero=inp['quantization'];limits=np.iinfo(inp['dtype'])
                        packed=np.clip(np.floor(x/scale+zero+.5),limits.min,limits.max).astype(inp['dtype'])
                    else:packed=x.astype(inp['dtype'])
                    packed.tofile(input_dir/f'{index:03d}.bin')
                    interpreter.set_tensor(inp['index'],packed);interpreter.invoke()
                    y=interpreter.get_tensor(out['index']).astype(np.float32)
                    if np.issubdtype(out['dtype'],np.integer):
                        scale,zero=out['quantization'];y=(y-zero)*scale
                    outputs.append(y)
                np.savez_compressed(stage_dir/'host-outputs.npz',*outputs)
                backend='tflite_cpu'
            else:
                backend='neuron_npu'
                if any(r['model']==name and r['precision']==precision and r['backend']==backend for r in report['results']):continue
                adb('push',file,remote+'accuracy-model.tflite')
                adb('shell','mkdir','-p',remote+'accuracy-inputs')
                adb('push',str(stage_dir/'inputs')+'/.',remote+'accuracy-inputs/')
                result=adb('shell','am','instrument','-w','-r','-e','probeModel','accuracy-model.tflite','-e','probeInput','accuracy-inputs','-e','probeBatchCount',len(samples),'com.fydnn.dimensity.test/com.fydnn.dimensity.NpuDeviceInstrumentation')
                (stage_dir/'instrumentation.txt').write_bytes(result)
                if b'INSTRUMENTATION_CODE: -1' not in result:raise RuntimeError(result.decode('utf-8','replace'))
                destination=stage_dir/'device';destination.mkdir(exist_ok=True)
                adb('pull',remote+'probe-outputs/.',destination)
                outputs=[]
                for index in range(len(samples)):
                    y=np.fromfile(destination/f'{index:03d}.bin',dtype=out['dtype']).reshape(out['shape']).astype(np.float32)
                    if np.issubdtype(out['dtype'],np.integer):
                        scale,zero=out['quantization'];y=(y-zero)*scale
                    outputs.append(y)
            metric,detections=evaluate(samples,outputs,truth,family,True,size)
            save(stage_dir/(backend+'-detections.json'),detections)
            record=dict(model=name,precision=precision,backend=backend,file=Path(file).name,sha256=digest(file),metrics=metric,
                        vs_onnx=numeric(outputs,reference,family,size,False))
            baseline=next(r for r in report['results'] if r['model']==name and r['backend']=='onnxruntime_cpu')
            record['mAP50_95_delta_pp_vs_onnx']=100*(metric['mAP50_95']-baseline['metrics']['mAP50_95'])
            record['precision_delta_pp_vs_onnx']=100*(metric['precision_conf025_iou050_micro']-baseline['metrics']['precision_conf025_iou050_micro'])
            record['recall_delta_pp_vs_onnx']=100*(metric['recall_conf025_iou050_micro']-baseline['metrics']['recall_conf025_iou050_micro'])
            if a.stage=='device':
                with np.load(stage_dir/'host-outputs.npz') as z:host=[z[f'arr_{i}'] for i in range(len(samples))]
                record['vs_tflite_cpu']=numeric(outputs,host,family,size)
                host_record=next(r for r in report['results'] if r['model']==name and r['precision']==precision and r['backend']=='tflite_cpu')
                record['mAP50_95_delta_pp_vs_tflite_cpu']=100*(metric['mAP50_95']-host_record['metrics']['mAP50_95'])
                record['precision_delta_pp_vs_tflite_cpu']=100*(metric['precision_conf025_iou050_micro']-host_record['metrics']['precision_conf025_iou050_micro'])
                record['recall_delta_pp_vs_tflite_cpu']=100*(metric['recall_conf025_iou050_micro']-host_record['metrics']['recall_conf025_iou050_micro'])
                if abs(record['recall_delta_pp_vs_tflite_cpu'])>=a.recall_warn_pp:
                    warning=(f"[WARNING] {name} [{precision}]: NPU recall diverged by "
                             f"{record['recall_delta_pp_vs_tflite_cpu']:+.2f} pp vs host TFLite CPU "
                             f"(host={host_record['metrics']['recall_conf025_iou050_micro']:.4f}, "
                             f"npu={metric['recall_conf025_iou050_micro']:.4f})")
                    print(warning,file=sys.stderr,flush=True);print(warning,flush=True)
            report['results'].append(record);save(report_path,report)
            print(name,precision,backend,json.dumps(metric),'delta_pp',record['mAP50_95_delta_pp_vs_onnx'],flush=True)
    report['diagnostics']=summarize_diagnostics(report['results'],a.recall_warn_pp,a.precision_warn_pp,a.map_warn_pp)
    save(report_path,report)
    print_diagnostics_summary(report['diagnostics'])
    print('COMPLETE',a.stage,report_path,flush=True)


if __name__=='__main__':main()
