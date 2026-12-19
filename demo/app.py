"""Launch the HDR-GS Gradio demo with the active Python interpreter."""
import argparse
import copy
import html
import json
import os
import queue
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load pandas before Gradio starts callback threads; Plotly inspects its types.
import pandas as pd
import gradio as gr
import numpy as np
import plotly.graph_objects as go
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from plyfile import PlyData
import uvicorn

from utils.camera_paths import build_camera_path, export_keyframes, model_candidates, retime_preset, scene_preset, scene_registry

SCENES = scene_registry()
PREVIEWS = {item['id']: item for item in json.loads((ROOT / 'demo/scene-previews.json').read_text())}
SIZES = [240, 480, 720]
FRAME_RATES = [12, 24, 30]
MOTIONS = {'Spiral forward & backward': 'spiral', 'Forward & backward': 'dolly',
           'Horizontal sway': 'horizontal', 'Vertical sway': 'vertical', 'Figure eight': 'figure-eight'}
LOCK = threading.Lock()


def estimate_custom_preset(ply_path):
    vertex = PlyData.read(ply_path)['vertex']
    points = np.stack([vertex[k] for k in ['x', 'y', 'z']], axis=1)
    center = np.median(points, axis=0)
    extent = max(float(np.ptp(np.percentile(points, [2, 98], axis=0), axis=0).max()), .1)
    start = np.eye(4)
    start[:3, 3] = center - [0, 0, extent * 1.6]
    return dict(name='Custom model', fps=30, duration_seconds=8, motion='spiral',
                camera_to_world_start=start.tolist(), camera_intrinsics=dict(width=720, height=720, fx=864., fy=864.),
                forward_travel=extent * .5, lateral_radius_x=extent * .08, lateral_radius_y=extent * .05,
                turns_per_leg=2, turn_blend_seconds=.3, viewport_crop=1., base_exposure=1.,
                brightness_minimum=.065, brightness_maximum=.5)


def demo_scene_preset(scene):
    return retime_preset(scene_preset(scene), 8, 30)


def plot_path(preset):
    """Draw the actual HDR-GS poses in the starting camera's right, forward, up frame."""
    poses, _ = build_camera_path(preset)
    centers = poses[:, :3, 3]

    def display(points):
        local = (np.asarray(points) - centers[0]) @ poses[0, :3, :3]
        return local[:, [0, 2, 1]] * [1, 1, -1]

    path = display(centers)
    span = max(float(np.ptp(path, axis=0).max()), .1)
    peak = int(np.argmax(np.linalg.norm(path, axis=1)))
    figure = go.Figure()
    # Match DiffusionGS's time-coloured trail, but keep the HDR-GS camera units.
    figure.add_trace(go.Scatter3d(
        x=path[:, 0], y=path[:, 1], z=path[:, 2], mode='lines+markers', name='Camera path',
        line=dict(color='#4b8bff', width=3),
        marker=dict(size=1.35, color=list(range(len(path))), colorscale='Viridis', showscale=False),
        text=[f'Frame {i}' for i in range(len(path))],
        hovertemplate='%{text}<br>X %{x:.2f}<br>Z %{y:.2f}<br>−Y %{z:.2f}<extra></extra>'))

    intr = preset['camera_intrinsics']
    crop = float(preset.get('viewport_crop', 1))
    half_x = intr['width'] / (2 * intr['fx'] * crop)
    half_y = intr['height'] / (2 * intr['fy'] * crop)
    corners = np.array([[0, 0, 0], [-half_x, -half_y, 1], [half_x, -half_y, 1],
                        [half_x, half_y, 1], [-half_x, half_y, 1]]) * (span * .105)
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    bounds = [path]
    samples = sorted(set(np.linspace(0, len(path), 10, endpoint=False, dtype=int)) | {peak})
    for index in samples:
        camera = display(corners @ poses[index, :3, :3].T + centers[index])
        bounds.append(camera)
        color = '#fb7185' if index == 0 else '#fbbf24' if index == peak else '#7c9ab8'
        segments = []
        for left, right in edges:
            segments.extend([camera[left].tolist(), camera[right].tolist(), [None] * 3])
        x, y, z = zip(*segments)
        figure.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode='lines', line=dict(color=color, width=3 if index in (0, peak) else 1.5),
            name='Start camera' if index == 0 else f'Camera {index}', hoverinfo='name'))

    indices = np.linspace(0, len(path) - 2, 6, dtype=int)
    delta = path[indices + 1] - path[indices]
    lengths = np.linalg.norm(delta, axis=1)
    moving = lengths > 1e-8
    if moving.any():
        x, y, z = path[indices[moving]].T
        u, v, w = (delta[moving] / lengths[moving, None]).T
        figure.add_trace(go.Cone(
            x=x, y=y, z=z, u=u, v=v, w=w, anchor='tail', sizemode='absolute', sizeref=span * .045,
            colorscale=[[0, '#34d399'], [1, '#34d399']], showscale=False,
            name='Travel direction', hoverinfo='name'))

    bounds = np.concatenate(bounds)
    center = (bounds.max(0) + bounds.min(0)) / 2
    radius = max(float(np.ptp(bounds, axis=0).max()), .1) * .69
    axes = [dict(title='', range=[float(value - radius), float(value + radius)], nticks=3,
                 tickformat='.2g', tickfont=dict(size=9), showbackground=True, backgroundcolor='#e5ecf6',
                 gridcolor='white', zerolinecolor='white', color='#334966') for value in center]
    labels = []
    for title, edge, dx, dy in [('X (right)', (0, -1, -1), -18, -37),
                                ('Z (forward)', (1, 0, -1), 12, -37),
                                ('−Y (up)', (-1, -1, 0), -15, 5)]:
        x, y, z = center + radius * np.asarray(edge)
        labels.append(dict(x=x, y=y, z=z, text=title, showarrow=False, xanchor='center', yanchor='middle',
                           xshift=dx, yshift=dy, font=dict(size=10, color='#334966'), captureevents=False))
    figure.update_layout(
        autosize=True, showlegend=False, margin=dict(l=2, r=2, b=25, t=3),
        paper_bgcolor='white', font=dict(family='Arial, sans-serif', size=10, color='#334966'),
        scene=dict(aspectmode='cube', xaxis=axes[0], yaxis=axes[1], zaxis=axes[2], annotations=labels,
                   camera=dict(eye=dict(x=1.95, y=-2.18, z=1.44), center=dict(x=-.09, y=-.09, z=-.15))),
        uirevision='camera-preview')
    return figure


def studio_theme():
    return gr.themes.Base(primary_hue='blue', neutral_hue='slate',
                          font=['Inter', 'system-ui', 'sans-serif']).set(
        body_background_fill='#f5f7fb', body_text_color='#1e2b41',
        block_background_fill='#ffffff', block_border_color='#d4deef', block_shadow='none',
        input_background_fill='#ffffff', input_border_color='#d4deef',
        block_label_background_fill='#ffffff', block_label_text_color='#586984')


def media_tools(label, middle, url, filename, video=False):
    """Keep the same action order and alignment for all four previews."""
    kind = 'video' if video else 'point cloud'
    action, verb = ('play', 'Play') if video else ('reset', 'Reset')
    return (
        f'<h2>{label} {kind}</h2><div class="media-tools"><button type="button" data-viewer-action="{action}" '
        f'aria-label="{verb} {label} {kind}" title="{verb} {kind}"><span>{verb}</span></button>'
        f'{middle}<button type="button" data-viewer-action="fullscreen" '
        f'aria-label="Fullscreen {label} {kind}" title="Fullscreen"></button>'
        f'<a class="viewer-download" href="{html.escape(url, quote=True)}" download="{filename}" '
        f'aria-label="Download {label} {kind}" title="Download {filename}"></a></div>'
    )


def video_html(url, mode, scene_label, poster=None):
    poster_attr = ' poster="{}"'.format(html.escape(str(poster), quote=True)) if poster else ''
    label = f'{scene_label} {mode.upper()} video'
    download = str(url) + ('?download=true' if str(url).startswith('https://huggingface.co/') else '')
    tools = media_tools(mode.upper(), '<span class="timecode"></span>', download, mode + '.mp4', video=True)
    return (f'<section class="video-panel" data-mode="{mode}">'
            f'<video playsinline loop preload="metadata" aria-label="{html.escape(label, quote=True)}"'
            f'{poster_attr} src="{html.escape(str(url), quote=True)}">'
            f'Your browser does not support MP4 video.</video>{tools}</section>')


def viewer_html(base, mode, asset_base=None, exposure_ev=0.):
    source = base + '/viewer/index.html?scene=render&mode=' + mode + '&embed=1&controls=external'
    download_base = asset_base or base + '/assets/scenes/render/'
    download = download_base.rstrip('/') + '/' + mode + '.splat'
    if download.startswith('https://huggingface.co/'):
        download += '?download=true'
    if mode == 'hdr':
        adjustment = ('<label class="viewer-exposure"><span>EV</span>'
                      '<input type="number" min="-8" max="8" step="0.1" value="{:.1f}" '
                      'aria-label="HDR point cloud exposure (EV)"></label>').format(float(exposure_ev))
    else:
        adjustment = '<span class="viewer-hint" title="Right-drag to pan. Pinch or scroll to zoom.">Drag to orbit</span>'
    tools = media_tools(mode.upper(), adjustment, download, mode + '.splat')
    return (f'<section class="gaussian-panel" data-mode="{mode}">'
            f'<iframe title="{mode.upper()} Gaussian point cloud" src="{html.escape(source, quote=True)}" '
            f'allow="fullscreen"></iframe>{tools}</section>')


def render_progress_html(label, fraction=0., elapsed=0., detail=''):
    percent = max(0., min(100., float(fraction) * 100))
    return ('<section class="render-loading"><div class="render-progress-card" role="status" aria-live="polite">'
            '<strong>{}</strong><div class="render-progress-heading"><span>{}</span><span>{:.0f}%</span></div>'
            '<progress value="{:.2f}" max="100" aria-label="Render progress"></progress>'
            '<p>Elapsed {:.1f} s</p></div></section>').format(
                html.escape(label), html.escape(detail or 'Preparing the renderer'), percent, percent, float(elapsed))


def renderer_events(command, env, log):
    """Stream structured progress while preserving the complete CUDA worker log."""
    events = queue.Queue()
    process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)

    def read_output():
        with log.open('w') as stream:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                if line.startswith('HDRGS_PROGRESS '):
                    try:
                        events.put(json.loads(line.split(' ', 1)[1]))
                    except (ValueError, TypeError):
                        pass
        events.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    try:
        finished = False
        while not finished:
            try:
                event = events.get(timeout=.5)
                finished = event is None
            except queue.Empty:
                event = {}
            if not finished:
                yield event
        reader.join()
        if process.wait():
            raise RuntimeError(log.read_text()[-2500:])
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


def download_html(base, links):
    items = []
    for label, path in links:
        url = path if path.startswith(('https://', 'http://', '/')) else base.rstrip('/') + '/' + path
        if url.startswith('https://huggingface.co/'):
            url += '?download=true'
        items.append('<a class="download-link" href="{}" download>{}<span>{}</span></a>'.format(
            html.escape(url, quote=True), html.escape(label),
            html.escape(Path(path.split('?', 1)[0]).suffix.lstrip('.').upper())))
    return '<div class="downloads-grid">' + ''.join(items) + '</div>'


def prepare_previews(outputs):
    """Keep viewer code local and load published scene data directly from Hugging Face."""
    for scene, item in PREVIEWS.items():
        folder = outputs / 'previews' / scene
        shutil.copytree(str(ROOT / 'demo/viewer'), str(folder / 'viewer'), dirs_exist_ok=True)
        (folder / 'assets').mkdir(exist_ok=True)
        metadata = copy.deepcopy(item)
        metadata['id'] = 'render'
        (folder / 'assets/scenes.json').write_text(json.dumps([metadata]))
        (folder / 'camera-path-editable.json').write_text(json.dumps(export_keyframes(demo_scene_preset(scene)), indent=2) + '\n')


def scene_preview(scene, outputs=None):
    if scene == 'custom':
        empty = '<div class="empty-preview">Render the model to preview the videos and point clouds.</div>'
        return empty, '', '', '', '<p class="downloads-note">Render the model to create files.</p>'
    item = PREVIEWS[scene]
    base = '/results/previews/' + scene
    video_folder = outputs / 'previews' / scene / 'videos' if outputs else None
    has_local_preview = video_folder is not None and all(
        (video_folder / (mode + '-8s-30fps.mp4')).is_file() for mode in ['ldr', 'hdr'])
    ldr_url = base + '/videos/ldr-8s-30fps.mp4' if has_local_preview else item.get('previewVideo', item['video'])
    hdr_url = base + '/videos/hdr-8s-30fps.mp4' if has_local_preview else item.get('previewHdrVideo', item['hdrVideo'])
    downloads = download_html(item['dataset_scene_url'].rstrip('/'), [
        ('LDR video', ldr_url), ('HDR video', hdr_url),
        ('LDR point cloud', item['assetBase'] + 'ldr.splat'), ('HDR point cloud', item['assetBase'] + 'hdr.splat'),
        ('Camera trajectory', base + '/camera-path-editable.json'), ('HDR display settings', 'tonemap.json')])
    return (video_html(ldr_url, 'ldr', item['label'],
                       item['dataset_scene_url'] + 'posters/ldr.webp'),
            video_html(hdr_url, 'hdr', item['label'],
                       '/studio-assets/thumbnails/' + scene + '.webp'),
            viewer_html(base, 'ldr', item['assetBase']),
            viewer_html(base, 'hdr', item['assetBase'], item.get('hdrDisplayExposureEV', 0.)), downloads)


def make_demo(renderer_python, models_root, outputs, gpu_id, hosted=None, usage=None):
    outputs.mkdir(parents=True, exist_ok=True)
    prepare_previews(outputs)

    def model_for(scene, ply, mapper):
        if scene == 'custom':
            if not ply or not mapper:
                raise gr.Error('Upload both an HDR-GS point_cloud.ply and its matching tone_mapper.pth.')
            if hosted is not None:
                hosted.check_uploads(Path(ply), Path(mapper))
            return Path(ply), Path(mapper)
        candidates = model_candidates(models_root, scene)
        for directory in candidates:
            if (directory / 'point_cloud.ply').is_file() and (directory / 'tone_mapper.pth').is_file():
                return directory / 'point_cloud.ply', directory / 'tone_mapper.pth'
        if hosted is not None:
            return hosted.download_model(scene)
        raise gr.Error('Model not found. Put point_cloud.ply and tone_mapper.pth in {}.'.format(candidates[0]))

    def preset_for(scene, ply, custom, motion, forward, horizontal, vertical, turns, seconds, fps, low, high):
        if not 0 < float(low) <= float(high) < 1:
            raise gr.Error('Choose brightness limits with 0 < minimum <= peak < 1.')
        if custom:
            try:
                if hosted is not None and Path(custom).stat().st_size > 256 * 1024:
                    raise ValueError('Upload a camera JSON below 256 KB.')
                preset = json.loads(Path(custom).read_text())
                preset.update(brightness_minimum=float(low), brightness_maximum=float(high))
                if hosted is not None:
                    hosted.check_timing(preset)
                build_camera_path(preset)
                return preset
            except (ValueError, KeyError, TypeError) as error:
                raise gr.Error('Invalid camera JSON: {}'.format(error))
        if scene == 'custom':
            if not ply:
                raise gr.Error('Upload your model before previewing its automatic camera path.')
            if hosted is not None:
                hosted.check_ply(Path(ply))
            preset = estimate_custom_preset(ply)
        else:
            preset = copy.deepcopy(scene_preset(scene))
        if hosted is not None:
            hosted.check_timing(dict(duration_seconds=seconds, fps=fps))
        preset = retime_preset(preset, seconds, fps)
        preset.update(motion=MOTIONS[motion], duration_seconds=float(seconds), fps=int(fps),
                      turns_per_leg=float(turns), brightness_minimum=float(low), brightness_maximum=float(high))
        preset['forward_travel'] *= float(forward)
        preset['lateral_radius_x'] *= float(horizontal)
        preset['lateral_radius_y'] *= float(vertical)
        build_camera_path(preset)
        return preset

    def preview(scene, ply, custom, motion, forward, horizontal, vertical, turns, seconds, fps, low, high):
        preset = preset_for(scene, ply, custom, motion, forward, horizontal, vertical, turns, seconds, fps, low, high)
        folder = outputs / ('path-' + uuid.uuid4().hex)
        folder.mkdir()
        destination = folder / 'camera-path.json'
        destination.write_text(json.dumps(export_keyframes(preset), indent=2) + '\n')
        return plot_path(preset), str(destination), 'Trajectory updated. Download its camera JSON or render both videos.'

    def start_render():
        # Clear old media immediately, including any playing videos or WebGL frames.
        return ('Rendering…', '', '', '', '', '', gr.skip(), gr.skip(),
                gr.update(visible=False),
                gr.update(visible=True, value=render_progress_html('Preparing render')),
                gr.update(interactive=False, value='Rendering…'))

    def render_pair(scene, ply, mapper, custom, motion, forward, horizontal, vertical, turns, seconds, fps,
                    low, high, brightness_mode, fixed, size, hdr_ev):
        started = time.perf_counter()
        yield start_render()
        try:
            preset = preset_for(scene, ply, custom, motion, forward, horizontal, vertical, turns, seconds, fps, low, high)
            if hosted is not None:
                hosted.check_size(size)
                hosted.clean_results(outputs)
            model_file, tone_file = model_for(scene, ply, mapper)
            job = uuid.uuid4().hex
            folder = outputs / job
            folder.mkdir()
            trajectory = folder / 'camera-path.json'
            trajectory.write_text(json.dumps(preset, indent=2) + '\n')
            editable = folder / 'camera-path-editable.json'
            editable.write_text(json.dumps(export_keyframes(preset), indent=2) + '\n')
            common = ['--scene', scene if scene != 'custom' else 'bathroom', '--model_path', str(model_file),
                      '--tone_mapper', str(tone_file), '--trajectory', str(trajectory), '--output', str(folder),
                      '--max_size', str(int(size)), '--gpu_id', str(gpu_id), '--progress_json']
            env = os.environ.copy()
            env.update(TMPDIR=str(outputs / '.tmp'), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1', OPENCV_IO_ENABLE_OPENEXR='1')
            Path(env['TMPDIR']).mkdir(exist_ok=True)
            process_times = {}
            with LOCK:
                for mode in ['hdr', 'ldr']:
                    command = [str(renderer_python), str(ROOT / ('render_' + mode + '.py'))] + common
                    if mode == 'hdr':
                        # LDR exports the matching pair of point clouds once both videos are ready.
                        command += ['--exposure', str(hdr_ev), '--no_viewer']
                    elif brightness_mode == 'Fixed brightness':
                        command += ['--brightness', str(fixed)]
                    stage, completed, total = 'loading', 0, 1
                    phase_started = time.perf_counter()
                    last_update = 0.
                    log = folder / (mode + '-render.log')
                    events = (hosted.render_events(mode, command[2:], log) if hosted is not None
                              else renderer_events(command, env, log))
                    for event in events:
                        if event:
                            stage = event['stage']
                            completed, total = event['completed'], max(1, event['total'])
                        now = time.perf_counter()
                        if now - last_update < .4 and not event:
                            continue
                        last_update = now
                        base = 0. if mode == 'hdr' else .46
                        fractions = dict(loading=.01, calibration=.04,
                                         frames=.06 + .35 * completed / total,
                                         encoding=.42, point_clouds=.92, done=.99)
                        fraction = fractions.get(stage, .01)
                        if stage not in ['point_clouds', 'done']:
                            fraction += base
                        elif stage == 'done' and mode == 'hdr':
                            fraction = .45
                        label = 'Preparing point-cloud viewers' if stage == 'point_clouds' else 'Rendering {} video'.format(mode.upper())
                        detail = ('Frame {:,} / {:,}'.format(completed, total) if stage == 'frames' else
                                  dict(loading='Loading model', calibration='Calibrating HDR display',
                                       encoding='Encoding MP4', point_clouds='Preparing both interactive viewers',
                                       done='Finishing outputs').get(stage, 'Preparing renderer'))
                        yield ('Rendering…', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                               gr.skip(), gr.skip(), gr.skip(),
                               gr.update(visible=True, value=render_progress_html(label, fraction, now - started, detail)),
                               gr.skip())
                    process_times[mode] = time.perf_counter() - phase_started
            originals = [(model_file, 'point_cloud.ply'), (tone_file, 'tone_mapper.pth')]
            for original, name in originals if hosted is None else []:
                target = folder / name
                try:
                    os.link(str(original), str(target))
                except OSError:
                    shutil.copy2(str(original), str(target))
            elapsed = time.perf_counter() - started
            (folder / 'render-timing.json').write_text(json.dumps(dict(
                total_seconds=elapsed, cli_seconds=process_times, frames_per_video=len(build_camera_path(preset)[0]),
                fps=int(preset['fps']), long_side_px=int(size)), indent=2) + '\n')
            base = '/results/' + job
            links = [('LDR video', 'ldr.mp4'), ('HDR video', 'hdr.mp4'),
                     ('LDR point cloud', 'assets/scenes/render/ldr.splat'),
                     ('HDR point cloud', 'assets/scenes/render/hdr.splat'),
                     ('Camera trajectory', 'camera-path-editable.json'), ('HDR display settings', 'tonemap.json'),
                     ('Raw HDR frame', 'frames_hdr/{:06d}.exr'.format(len(build_camera_path(preset)[0]) // 2))]
            if hosted is None:
                links[4:4] = [('Original point cloud', 'point_cloud.ply'), ('Tone mapper', 'tone_mapper.pth')]
            result = ('Render complete in {:.1f} s. Videos and point clouds are ready.'.format(elapsed),
                   video_html(base + '/ldr.mp4', 'ldr', 'Rendered'),
                   video_html(base + '/hdr.mp4', 'hdr', 'Rendered'),
                   viewer_html(base, 'ldr'), viewer_html(base, 'hdr', exposure_ev=hdr_ev), download_html(base, links),
                   plot_path(preset), str(editable), gr.update(visible=True), gr.update(visible=False),
                   gr.update(interactive=True, value='Render LDR + HDR'))
            if usage is not None:
                usage.record(job)
            yield result
        except Exception as error:
            message = getattr(error, 'message', str(error))
            yield ('Render failed. Adjust the settings and try again.', gr.skip(), gr.skip(), gr.skip(),
                   gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.update(visible=False),
                   gr.update(visible=True, value=render_progress_html('Render failed', 0., time.perf_counter() - started, message)),
                   gr.update(interactive=True, value='Render LDR + HDR'))
            # The failure is already shown in the result area. Finish the stream
            # normally so Gradio keeps the scene controls available for a retry.
            return

    def choose_scene(scene):
        preset = demo_scene_preset(scene) if scene != 'custom' else demo_scene_preset('bathroom')
        gallery_index = next((i for i, item in enumerate(SCENES) if item['id'] == scene), None)
        return (preset.get('brightness_maximum', .5),
                plot_path(preset) if scene != 'custom' else None,
                *scene_preview(scene, outputs), gr.update(selected_index=gallery_index),
                str(outputs / 'previews' / scene / 'camera-path-editable.json') if scene != 'custom' else None,
                gr.update(visible=True), gr.update(visible=False),
                gr.update(interactive=True, value='Render LDR + HDR'))

    def select_thumbnail(event: gr.SelectData):
        return SCENES[int(event.index)]['id']

    def brightness_visibility(mode):
        is_fixed = mode == 'Fixed brightness'
        return gr.update(visible=is_fixed), gr.update(visible=not is_fixed)

    example = dict(version=1, convention='OpenCV C2W: +X right, +Y down, +Z forward',
                   duration_seconds=8, fps=30, camera_intrinsics=dict(width=720, height=720, fx=864, fy=864),
                   keyframes=[dict(time_seconds=t, camera_to_world=[[1,0,0,0],[0,1,0,0],[0,0,1,z],[0,0,0,1]])
                              for t,z in [(0,0),(4,1),(8,0)]])
    example_file = outputs / 'previews' / 'camera-example.json'
    example_file.write_text(json.dumps(example, indent=2) + '\n')

    def panel_link(target, text):
        return (f'<button type="button" data-panel="{target}" aria-haspopup="dialog" '
                f'aria-controls="{target}">{text}</button>')

    def panel_button(target, text, elem_id=None):
        return gr.HTML(panel_link(target, text), padding=False, elem_id=elem_id)

    def panel_title(title):
        gr.HTML(f'<div class="panel-heading"><h2>{title}</h2>'
                '<button type="button" data-close aria-label="Close">×</button></div>', padding=False)

    def control_heading(title, target, action):
        return f'<div class="panel-heading"><h2>{title}</h2>{panel_link(target, action)}</div>'

    def media_card(key, body):
        with gr.Column(min_width=0, elem_classes='view-card', elem_id=key + '-card'):
            return gr.HTML(body, padding=False, elem_id=key, elem_classes='media-html')

    initial = scene_preview('bathroom', outputs)
    thumbnails = [(str(ROOT / 'demo' / PREVIEWS[item['id']]['thumbnail']),
                   'Dining' if item['label'] == 'Dining Room' else item['label']) for item in SCENES]
    # Gradio 5 rewrites Blocks CSS and drops container queries. Load the stylesheet directly.
    head = ('<link rel="stylesheet" href="/studio-assets/app.css?v=5">'
            '<script>' + (ROOT / 'demo/static/layout.js').read_text() + '</script>')
    panel = dict(min_width=0, elem_classes='settings-panel')
    with gr.Blocks(title='HDR-GS · NeurIPS 2024', theme=studio_theme(), fill_width=True, head=head,
                   js=(ROOT / 'demo/static/studio.js').read_text()) as demo:
        with gr.Column(elem_id='studio', min_width=0):
            gr.HTML((ROOT / 'demo/static/header.html').read_text(), padding=False, elem_id='masthead')
            scene = gr.Dropdown(choices=[(item['label'], item['id']) for item in SCENES] + [('Custom model', 'custom')],
                                value='bathroom', label='Scene', visible=False)
            gr.HTML('<div role="group" aria-label="Studio view">'
                    '<button type="button" data-pane="settings">Settings</button>'
                    '<button type="button" data-pane="camera">Camera path</button>'
                    '<button type="button" data-pane="appearance">Video settings</button>'
                    '<button type="button" data-pane="video">Videos</button>'
                    '<button type="button" data-pane="cloud">Point clouds</button>'
                    '</div>', padding=False, elem_id='view-switch')

            with gr.Row(elem_id='workbench'):
                with gr.Column(min_width=0, elem_id='controls'):
                    with gr.Column(min_width=0, elem_id='scene-row', elem_classes='control-card'):
                        gr.HTML(control_heading('Scenes', 'model-panel', 'Upload model'),
                                padding=False, elem_id='scene-toolbar')
                        gallery = gr.Gallery(
                            thumbnails, columns=6, rows=2, allow_preview=False, selected_index=0,
                            object_fit='cover', show_label=False, container=False, interactive=False,
                            show_download_button=False, show_fullscreen_button=False, elem_id='scene-gallery')

                    with gr.Column(min_width=0, elem_id='camera-panel', elem_classes='control-card'):
                        import_camera = gr.HTML(control_heading('Camera path', 'import-panel', 'Camera JSON'),
                                                padding=False)
                        trajectory_plot = gr.Plot(value=plot_path(demo_scene_preset('bathroom')),
                                                  show_label=False, elem_id='trajectory-plot')
                        with gr.Row(elem_id='camera-fields'):
                            short_names = {'Spiral forward & backward': 'Spiral round trip',
                                           'Forward & backward': 'Straight round trip'}
                            motion = gr.Dropdown([(short_names.get(key, key), key) for key in MOTIONS],
                                                 value='Spiral forward & backward', label='Motion', show_label=False,
                                                 filterable=False, min_width=0)
                            preview_button = gr.Button('Preview path', elem_id='preview-button', min_width=0)

                    with gr.Column(min_width=0, elem_id='video-panel', elem_classes='control-card'):
                        gr.HTML(control_heading('Video settings', 'advanced-panel', 'Advanced'), padding=False)
                        with gr.Row(elem_id='timing-fields'):
                            seconds = gr.Number(8, minimum=2, maximum=8 if hosted else 30, precision=0,
                                                label='Duration (s)', min_width=0)
                            size = gr.Radio(SIZES, value=720,
                                            label='Long side (px)', min_width=0)
                            hdr_ev = gr.Number(0, minimum=-4, maximum=4, step=.1, label='HDR EV', min_width=0)
                        with gr.Row(elem_id='actions'):
                            panel_button('downloads-panel', 'Downloads')
                            render_button = gr.Button('Render LDR + HDR', variant='primary', elem_id='render-button', min_width=0)

                with gr.Column(min_width=0, elem_id='results'):
                    render_progress = gr.HTML('', visible=False, padding=False, elem_id='render-progress')
                    with gr.Row(elem_id='preview-results') as preview_results:
                        ldr_video = media_card('ldr-video', initial[0])
                        hdr_video = media_card('hdr-video', initial[1])
                        ldr_viewer = media_card('ldr-viewer', initial[2])
                        hdr_viewer = media_card('hdr-viewer', initial[3])

            # Keep the API's status output while showing progress and errors in the results area.
            status = gr.Markdown(visible=False)
            with gr.Column(elem_id='advanced-panel', **panel):
                panel_title('Advanced settings')
                with gr.Row(elem_id='motion-adjustments'):
                    forward = gr.Number(1, minimum=.1, maximum=2, step=.05, label='Forward ×', min_width=0)
                    turns = gr.Number(2, minimum=.5, maximum=4, step=.5, label='Spiral turns', min_width=0)
                    horizontal = gr.Number(1, minimum=0, maximum=2, step=.05, label='Horizontal ×', min_width=0)
                    vertical = gr.Number(1, minimum=0, maximum=2, step=.05, label='Vertical ×', min_width=0)
                with gr.Row(elem_id='display-options'):
                    fps = gr.Radio(FRAME_RATES, value=30, label='FPS', min_width=0)
                    brightness_mode = gr.Radio([('Gradient', 'Project-page gradient'), ('Fixed', 'Fixed brightness')],
                                               value='Project-page gradient', label='LDR brightness',
                                               elem_id='brightness-mode', min_width=0)
                with gr.Row(elem_id='brightness-fields'):
                    fixed = gr.Number(.35, minimum=.01, maximum=.9, step=.005, label='Mean luminance',
                                      visible=False, min_width=0)
                    with gr.Row() as gradient_controls:
                        low = gr.Number(.065, minimum=.01, maximum=.5, step=.005, label='Minimum', min_width=0)
                        high = gr.Number(scene_preset('bathroom')['brightness_maximum'], minimum=.1, maximum=.9,
                                         step=.005, label='Peak', min_width=0)
                with gr.Row():
                    if hosted is None:
                        extra_presets = gr.Checkbox(label='Show 960 px and 60 FPS options', value=False,
                                                    container=False, min_width=0, elem_id='extra-presets')
                    gr.HTML('<button type="button" data-dismiss>Done</button>', padding=False)

            with gr.Column(elem_id='model-panel', **panel):
                panel_title('Upload model')
                with gr.Row():
                    ply = gr.File(label='HDR-GS point_cloud.ply', file_types=['.ply'], type='filepath',
                                  height=115, min_width=0)
                    mapper = gr.File(label='Matching tone_mapper.pth', file_types=['.pth', '.pt'], type='filepath',
                                     height=115, min_width=0)
                with gr.Row():
                    builtin_button = gr.Button('Use built-in scenes', min_width=0, elem_id='use-builtin')
                    upload_button = gr.Button('Use model', variant='primary', min_width=0, elem_id='use-model')

            with gr.Column(elem_id='import-panel', **panel):
                panel_title('Camera JSON')
                custom = gr.File(label='Upload camera JSON', file_types=['.json'], type='filepath', height=110)
                gr.Markdown('A camera file overrides the motion and timing controls. Use OpenCV camera-to-world '
                            'coordinates (+X right, +Y down, +Z forward). End the path at its starting pose.',
                            elem_classes='helper')
                with gr.Row():
                    trajectory_download = gr.DownloadButton(
                        'Current path', value=str(outputs / 'previews/bathroom/camera-path-editable.json'),
                        elem_id='download-camera', min_width=0)
                    gr.DownloadButton('Example JSON', value=str(example_file), min_width=0)
                    gr.HTML('<button type="button" data-dismiss>Done</button>', padding=False)

            with gr.Column(elem_id='downloads-panel', **panel):
                panel_title('Downloads')
                downloads = gr.HTML(initial[4], padding=False, elem_id='result-downloads')
                extra = ('After rendering, download an EXR frame with full HDR radiance.' if hosted
                         else 'After rendering, download the original model, tone mapper and an EXR frame with full HDR radiance.')
                gr.HTML('<p class="downloads-note">MP4 previews play on standard screens. '
                        'Splat files are interactive previews. ' + extra + '</p>', padding=False)

        if hosted is None:
            def update_presets(extended, long_side, frame_rate):
                sizes = SIZES + [960] if extended else SIZES
                rates = FRAME_RATES + [60] if extended else FRAME_RATES
                return (gr.update(choices=sizes, value=min(long_side, max(sizes))),
                        gr.update(choices=rates, value=min(frame_rate, max(rates))))

            extra_presets.input(update_presets, [extra_presets, size, fps], [size, fps],
                                queue=False, api_name=False, show_progress='hidden')

        camera_inputs = [scene, ply, custom, motion, forward, horizontal, vertical, turns, seconds, fps, low, high]
        custom.change(lambda file: control_heading('Camera path', 'import-panel', 'JSON loaded' if file else 'Camera JSON'),
                      [custom], [import_camera], queue=False, api_name=False, show_progress='hidden')
        gallery.select(select_thumbnail, outputs=[scene], queue=False, api_name=False, show_progress='hidden')
        upload_button.click(lambda: 'custom', outputs=[scene], queue=False, api_name=False, show_progress='hidden')
        builtin_button.click(lambda: 'bathroom', outputs=[scene], queue=False, api_name=False, show_progress='hidden')
        scene.change(choose_scene, [scene], [high, trajectory_plot, ldr_video, hdr_video,
                     ldr_viewer, hdr_viewer, downloads, gallery, trajectory_download,
                     preview_results, render_progress, render_button], show_progress='hidden')
        brightness_mode.change(brightness_visibility, [brightness_mode], [fixed, gradient_controls],
                               queue=False, api_name=False, show_progress='hidden')
        preview_button.click(preview, camera_inputs, [trajectory_plot, trajectory_download, status],
                             api_name='preview_trajectory', show_progress='hidden')
        render_outputs = [status, ldr_video, hdr_video, ldr_viewer, hdr_viewer, downloads,
                          trajectory_plot, trajectory_download, preview_results, render_progress, render_button]
        render_button.click(start_render, outputs=render_outputs, queue=False, api_name=False,
                            show_progress='hidden').then(
            render_pair, [scene, ply, mapper, custom, motion, forward, horizontal, vertical,
                          turns, seconds, fps, low, high, brightness_mode, fixed, size, hdr_ev],
            render_outputs, api_name='render_pair', concurrency_limit=1, show_progress='hidden')
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--renderer-python', type=Path, default=Path(sys.executable),
                        help='Python executable for CUDA rendering (defaults to the current interpreter).')
    parser.add_argument('--models-root', type=Path, default=ROOT / 'pretrained_weights')
    parser.add_argument('--outputs', type=Path, default=ROOT / 'demo/outputs')
    parser.add_argument('--gpu-id', default='0')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7863)
    args = parser.parse_args()
    demo = make_demo(args.renderer_python.resolve(), args.models_root.resolve(), args.outputs.resolve(), args.gpu_id)
    app = FastAPI()
    app.mount('/results', StaticFiles(directory=str(args.outputs.resolve())), name='results')
    app.mount('/studio-assets', StaticFiles(directory=str(ROOT / 'demo/static')), name='studio-assets')
    app = gr.mount_gradio_app(app, demo.queue(max_size=8), path='/', allowed_paths=[str(args.outputs.resolve()), str(ROOT / 'demo/static')])
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
