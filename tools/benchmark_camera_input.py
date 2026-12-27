"""Paired GPU-input device benchmark using CameraInputDeviceCheck instrumentation.

Build/install the debug app and androidTest APK first. Models must be the
one-input/one-output normalized 320 release models. No CPU inference is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


TIMING_RE = re.compile(r'(\w+_(?:avg|p50|p95)_ms)=([\d.]+)')
BOOL_FLAG_RE = re.compile(
    r'\b(input_exact_match|NPU_output_exact_match|native_decode_exact_match|double_buffer_slots_exact_match)=(true|false)\b'
)
BOXES_RE = re.compile(r'\bboxes=(\d+)\b')
SLOTS_RE = re.compile(r'\bslots=(\d+)\b')


def parse_report(report: str) -> dict:
    """Parse CameraInputDeviceCheck report metrics and verification flags.

    Preserves backward compatibility with older reports that only emit
    *_avg_ms fields and omits optional keys when absent.
    """
    parsed = {}
    for key, value in TIMING_RE.findall(report):
        parsed[key] = float(value)
    for key, value in BOOL_FLAG_RE.findall(report):
        parsed[key] = value == 'true'
    boxes_match = BOXES_RE.search(report)
    if boxes_match:
        parsed['boxes'] = int(boxes_match.group(1))
    slots_match = SLOTS_RE.search(report)
    if slots_match:
        parsed['double_buffer_slots'] = int(slots_match.group(1))
    legacy = parsed.get('legacy_pipeline_avg_ms')
    shared = parsed.get('shared_pipeline_avg_ms')
    native_fast = parsed.get('shared_native_decode_pipeline_avg_ms')
    if legacy and shared and shared > 0:
        parsed['shared_vs_legacy_speedup'] = round(legacy / shared, 4)
    if shared and native_fast and native_fast > 0:
        parsed['native_decode_vs_shared_speedup'] = round(shared / native_fast, 4)
    if legacy and native_fast and native_fast > 0:
        parsed['native_decode_vs_legacy_speedup'] = round(legacy / native_fast, 4)
    return parsed


def infer_family_and_layout(model_name: str):
    lower = model_name.lower()
    if lower.startswith('yolov5'):
        return 'YOLOV5', 'ROWS'
    if lower.startswith('yolo26'):
        if '_e2e_' in lower:
            return 'YOLO26_END2END', 'ROWS'
        return 'YOLO26', 'CHANNELS'
    return 'YOLOV8', 'CHANNELS'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adb', default='adb')
    parser.add_argument('--serial')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=60)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    adb = [args.adb] + (['-s', args.serial] if args.serial else [])

    def command(*parameters, timeout=90, retries=3):
        last_err = None
        for attempt in range(retries):
            try:
                return subprocess.check_output(adb + list(parameters), timeout=timeout).decode('utf-8', errors='replace')
            except subprocess.CalledProcessError as exc:
                last_err = exc
                if attempt + 1 < retries:
                    subprocess.run(adb + ['wait-for-device'], timeout=30, check=False)
        raise last_err

    destination = '/sdcard/Android/data/com.fydnn.dimensity/files/diagnostics'
    command('shell', 'mkdir', '-p', destination)
    command('push', str(args.image), destination + '/camera-reference.jpg')
    results = {
        'method': '10 warmup iterations, alternating order (legacy / shared Java decode / shared native decode), synchronized output and decode/NMS',
        'scope': 'prepared RGBA texture to decoded detections; excludes Camera2/OES render/display',
        'runs': args.runs,
        'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'device': command('shell', 'getprop', 'ro.product.model').strip(),
        'models': [],
    }
    if args.output.is_file():
        try:
            existing = json.loads(args.output.read_text(encoding='utf-8'))
            if (existing.get('runs') == args.runs
                    and existing.get('image_sha256') == results['image_sha256']
                    and isinstance(existing.get('models'), list)):
                results['models'] = existing['models']
        except Exception:
            pass
    done_models = {row.get('model') for row in results['models'] if row.get('status') and 'PASS' in row.get('status', '')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for model in sorted(args.models.glob('*.tflite')):
        if model.name in done_models:
            continue
        family, layout = infer_family_and_layout(model.name)
        command('push', str(model), destination + '/' + model.name)
        command('shell', 'am', 'start', '-W', '-n', 'com.fydnn.dimensity/.MainActivity')
        status = command('shell', 'am', 'instrument', '-w', '-e', 'cameraModel', model.name,
                         '-e', 'cameraImage', 'camera-reference.jpg', '-e', 'family', family,
                         '-e', 'layout', layout, '-e', 'runs', str(args.runs),
                         'com.fydnn.dimensity.test/com.fydnn.dimensity.NpuDeviceInstrumentation')
        report = command('exec-out', 'run-as', 'com.fydnn.dimensity', 'cat', 'files/device-test.txt')
        row = {
            'model': model.name,
            'sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
            'report': report,
            'status': status,
        }
        row.update(parse_report(report))
        results['models'].append(row)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(model.name + ': ' + report.replace('\n', ' | '), flush=True)
        if 'Shared camera input PASS' not in status or not report.rstrip().endswith('PASS'):
            raise RuntimeError('Camera input test failed; report saved to ' + str(args.output))


if __name__ == '__main__':
    main()
