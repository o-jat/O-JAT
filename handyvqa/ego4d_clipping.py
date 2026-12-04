"""FFmpeg clipping and full-decode validation shared by Ego4D preparation tools."""
import json
import subprocess


def probe(path, count_frames=False):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0']
    if count_frames:
        cmd += ['-count_frames']
    cmd += ['-show_entries', 'stream=codec_name,width,height,avg_frame_rate,start_time,duration,nb_frames,nb_read_frames:format=duration', '-of', 'json', str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError('ffprobe failed: ' + result.stderr[-1000:])
    data = json.loads(result.stdout)
    if not data.get('streams'):
        raise RuntimeError('Video stream missing')
    return data['streams'][0], data.get('format', {})


def clip_window(timestamp, source_duration, half_window):
    start, end = max(0.0, timestamp - half_window), min(source_duration, timestamp + half_window)
    if end <= start:
        raise ValueError('Annotation lies outside source video')
    return start, end


def verify_clip(path, expected_duration, height, width=None):
    stream, fmt = probe(path, count_frames=True)
    duration = float(stream.get('duration') or fmt['duration'])
    rate = stream.get('avg_frame_rate', '0/1').split('/')
    fps = float(rate[0]) / float(rate[1])
    frames = int(stream['nb_read_frames'])
    if stream['codec_name'] != 'h264' or stream['height'] != height:
        raise RuntimeError('Clip codec or height is incorrect')
    if width is not None and stream['width'] != width:
        raise RuntimeError('Clip width is incorrect')
    if abs(duration - expected_duration) > 0.12 or abs(frames - expected_duration * 30) > 3:
        raise RuntimeError(f'Clip duration/frame count mismatch: {duration}s, {frames} frames, expected {expected_duration}s')
    if abs(fps - 30) > 0.01 or abs(float(stream.get('start_time', 0))) > 0.08:
        raise RuntimeError('Clip frame rate or starting timestamp is incorrect')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path), '-map', '0:v:0', '-f', 'null', '-']
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode or result.stderr.strip():
        raise RuntimeError('Clip decode verification failed: ' + result.stderr[-1000:])
    return {'duration_seconds': duration, 'frames': frames, 'width': stream['width'], 'height': height, 'fps': fps}


def encode_clip(source, destination, start, end, width, height, crf, preset, threads):
    temporary = destination.with_suffix(".partial.mp4")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-threads", str(threads), "-ss", f"{start:.9f}", "-i", str(source),
               "-t", f"{end - start:.9f}", "-map", "0:v:0", "-an",
               "-vf", f"scale={width}:{height}", "-r", "30", "-c:v", "libx264",
               "-crf", str(crf), "-preset", preset, "-threads", str(threads),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        verified = verify_clip(temporary, end - start, height, width)
        return temporary, verified
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

