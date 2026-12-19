// Gradio can grow the embedded iframe to fit its contents. Size the studio from
// the Hub's actual viewport so that a resize doesn't feed back into the next one.
(() => {
  const root = document.documentElement;
  if (window.parent !== window) {
    // Gradio 5 measures the first child before the lazy components have mounted.
    // Reserve the studio's height during loading, then let the real column take over.
    const pending = document.createElement('div');
    pending.setAttribute('aria-hidden', 'true');
    pending.style.height = 'var(--studio-height)';
    const onMount = new MutationObserver(reserveStudio);
    function reserveStudio() {
      const slot = document.querySelector('.gradio-container > main > .wrap > .contain');
      if (!slot) return;
      if (!slot.firstElementChild) slot.append(pending);
      if (slot.querySelector(':scope > .column')) {
        onMount.disconnect();
        pending.remove();
      }
    }
    onMount.observe(root, {childList: true, subtree: true});
    reserveStudio();

    let resizeTimer;
    const fit = ({clientHeight, offsetTop}) => {
      const height = Math.floor(clientHeight - Math.max(0, offsetTop)) - 1;
      if (height > 0 && root.style.getPropertyValue('--available') !== height + 'px') {
        root.style.setProperty('--available', height + 'px');
        root.style.setProperty('--embed-reserve', '56px');
        // iframe-resizer throttles size messages during rotation. Report the
        // settled height after Gradio has finished its own resize callbacks.
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => window.parentIFrame?.size(height), 120);
      }
    };
    function connect() {
      if (!window.parentIFrame?.getPageInfo) return;
      window.removeEventListener('message', connect);
      window.parentIFrame.autoResize(false);
      window.parentIFrame.getPageInfo(fit);
    }
    window.addEventListener('message', connect);
    connect();
    // ZeroGPU can replace iframe-resizer's single callback while a job runs.
    const prefix = '[iFrameSizer]pageInfo:';
    window.addEventListener('message', event => {
      if (event.source !== window.parent || typeof event.data !== 'string' ||
          !event.data.startsWith(prefix)) return;
      try { fit(JSON.parse(event.data.slice(prefix.length))); } catch {}
    });
  }
})();
