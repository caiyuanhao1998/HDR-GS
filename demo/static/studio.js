() => {
  document.documentElement.classList.remove('dark');
  document.body.classList.remove('dark');
  if (window.hdrGSStudioBound) return;
  window.hdrGSStudioBound = true;

  // The camera and video controls share the first screen with both comparison
  // rows. Only split views when there isn't room for usable controls and media.
  const studio = document.getElementById('studio');
  const switcher = document.getElementById('view-switch');
  function setPane(pane) {
    if (studio.dataset.pane === pane) return;
    studio.dataset.pane = pane;
    for (const button of switcher.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button.dataset.pane === pane));
    }
  }
  switcher.addEventListener('click', event => {
    const button = event.target.closest('[data-pane]');
    if (button) setPane(button.dataset.pane);
  });
  const observer = new ResizeObserver(([{contentRect: {width, height}}]) => {
    let layout;
    if (width >= 730 && height >= 450) layout = 'desktop';
    else if (width >= 600 && height >= 660) layout = 'tablet';
    else if (width < 600 && height >= 610) layout = 'phone';
    else if (height >= 450 || (width >= 600 && height >= 335)) layout = 'compact';
    else layout = 'short';
    if (studio.dataset.layout !== layout) {
      studio.dataset.layout = layout;
      setPane(layout === 'short' ? 'camera' : layout === 'compact' ? 'settings' : 'video');
    }
  });
  observer.observe(studio);

  // Plotly measures the drawing surface at mount, before Gradio's iframe settles.
  // Let it remeasure after changing orientation or returning to the camera view.
  let pendingPlot;
  const redraw = new ResizeObserver(([entry]) => {
    if (!entry.contentRect.width || !entry.contentRect.height) return;
    cancelAnimationFrame(pendingPlot);
    pendingPlot = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
  });
  redraw.observe(document.getElementById('trajectory-plot'));
  document.getElementById('render-button').addEventListener('click', () => setPane('video'));

  // Keep files and advanced inputs mounted while their dialogs are closed.
  let current, opener;
  function showPanel(panel, button) {
    if (current) current.removeAttribute('data-open');
    if (panel) {
      if (!current) opener = button;
      panel.setAttribute('role', 'dialog');
      panel.setAttribute('aria-modal', 'true');
      panel.setAttribute('aria-label', panel.querySelector('h2').textContent);
      panel.setAttribute('data-open', '');
    }
    for (const item of studio.children) item.inert = !!panel && item !== panel;
    current = panel;
    (panel?.querySelector('[data-close]') || opener)?.focus({preventScroll:true});
  }
  document.addEventListener('keydown', event => {
    if (current && event.key === 'Escape' && !event.defaultPrevented) {
      showPanel(null);
      return;
    }
    const video = event.target.closest('.video-panel')?.querySelector('video');
    if (video && !video.controls && ['ArrowLeft','ArrowRight'].includes(event.key)) {
      event.preventDefault();
      video.currentTime += event.key === 'ArrowRight' ? 1 : -1;
    }
  });

  function updateVideo(video) {
    const panel = video.closest('.video-panel');
    if (!panel) return;
    const button = panel.querySelector('[data-viewer-action="play"]');
    const action = video.paused ? 'Play' : 'Pause';
    button.classList.toggle('playing', !video.paused);
    button.querySelector('span').textContent = action;
    button.title = action + ' video · Use left and right arrows to seek';
    button.setAttribute('aria-label', action + ' ' + panel.dataset.mode.toUpperCase() + ' video');
    const time = seconds => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
    const clock = panel.querySelector('.timecode');
    if (Number.isFinite(video.duration)) {
      const text = time(video.currentTime) + ' / ' + time(video.duration);
      if (clock.textContent !== text) clock.textContent = text;
    }
  }
  for (const name of ['loadedmetadata', 'play', 'pause', 'timeupdate']) {
    document.addEventListener(name, event => {
      if (event.target.matches?.('.video-panel video')) updateVideo(event.target);
    }, true);
  }
  document.querySelectorAll('.video-panel video').forEach(updateVideo);

  const send = (panel, command) => panel.querySelector('iframe')?.contentWindow?.postMessage(
    {kind:'hdr-gs-viewer-command', ...command}, location.origin);
  document.addEventListener('click', async event => {
    const open = event.target.closest('[data-panel]');
    if (open) {
      showPanel(document.getElementById(open.dataset.panel), open);
      return;
    }
    // Gradio clicks a temporary download link outside the panel programmatically.
    const outside = event.isTrusted && !current?.contains(event.target);
    if (current && (outside || event.target.closest('[data-close], [data-dismiss], #use-builtin, #use-model'))) {
      showPanel(null);
      return;
    }
    const target = event.target.closest('[data-viewer-action], .video-panel video');
    const panel = target?.closest('.gaussian-panel, .video-panel');
    if (!panel) return;
    const video = panel.querySelector('video');
    const action = target.dataset.viewerAction;
    if (action === 'play' || (target === video && !video.controls)) {
      if (video.paused) {
        try { await video.play(); }
        catch { video.controls = true; }
      } else video.pause();
    }
    if (action === 'reset') send(panel, {action:'reset'});
    if (action === 'fullscreen') {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else if (video?.webkitEnterFullscreen && !video.requestFullscreen) video.webkitEnterFullscreen();
        else await (video || panel).requestFullscreen();
      } catch (error) { console.warn('Fullscreen is unavailable.', error); }
    }
  });
  document.addEventListener('fullscreenchange', () => {
    for (const video of document.querySelectorAll('.video-panel video')) {
      video.controls = document.fullscreenElement === video;
    }
    for (const btn of document.querySelectorAll('.gaussian-panel [data-viewer-action="fullscreen"]')) {
      const panel = btn.closest('.gaussian-panel');
      btn.title = document.fullscreenElement === panel ? 'Exit fullscreen' : 'Fullscreen';
      btn.setAttribute('aria-label', btn.title + ' ' + panel.dataset.mode.toUpperCase() + ' point cloud');
    }
  });
  document.addEventListener('input', event => {
    const input = event.target;
    if (!input.matches('.viewer-exposure input') || !input.validity.valid || !Number.isFinite(input.valueAsNumber)) return;
    send(input.closest('.gaussian-panel'), {action:'exposure', value:input.valueAsNumber});
  });
  document.addEventListener('change', event => {
    const input = event.target;
    if (!input.matches('.viewer-exposure input')) return;
    const value = Math.max(-8, Math.min(8, input.valueAsNumber || 0));
    input.value = value.toFixed(1);
    input.dispatchEvent(new Event('input', {bubbles:true}));
  });
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.data?.kind !== 'hdr-gs-viewer-ready') return;
    const panel = [...document.querySelectorAll('.gaussian-panel')].find(
      candidate => candidate.querySelector('iframe')?.contentWindow === event.source);
    if (!panel || panel.dataset.mode !== event.data.mode) return;
    const link = panel.querySelector('.viewer-download');
    if (typeof event.data.download === 'string' && event.data.download.startsWith('blob:' + location.origin + '/')) {
      link.href = event.data.download;
      link.download = event.data.filename || panel.dataset.mode + '.splat';
    }
    const input = panel.querySelector('.viewer-exposure input');
    if (input) send(panel, {action:'exposure', value:input.valueAsNumber});
    panel.dataset.loaded = 'true';
  });
}
