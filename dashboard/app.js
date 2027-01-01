// RescueVision dashboard: replays a pipeline run (timeline.json + web videos) like an in-car screen.
(() => {
  const $ = (id) => document.getElementById(id);
  const front = $('front'), cabin = $('cabin'), chart = $('chart');
  const COUNTDOWN_S = 10;

  let tl = null, base = '', t = 0, duration = 1, playing = false, lastTs = null;
  let phase = 'safe';           // safe | countdown | sent | cancelled | stopped
  let remaining = COUNTDOWN_S;
  let audio = null;

  // ---------------------------------------------------------------- data
  async function loadDemos() {
    try {
      const demos = await (await fetch('data/demos.json', { cache: 'no-store' })).json();
      const sel = $('demo');
      sel.innerHTML = '';
      demos.forEach((d) => {
        const o = document.createElement('option');
        o.value = d.id;
        o.textContent = `${d.id} (level ${d.level})`;
        sel.appendChild(o);
      });
      sel.onchange = () => loadRun(sel.value);
      if (demos.length) await loadRun(demos[0].id);
    } catch (e) {
      $('status-text').textContent = 'Could not load data/demos.json. Serve this folder over http (e.g. python -m http.server).';
    }
  }

  async function loadRun(id) {
    pause();
    base = `data/${id}/`;
    tl = await (await fetch(base + 'timeline.json', { cache: 'no-store' })).json();
    front.src = base + tl.front.video;
    if (tl.cabin) { cabin.src = base + tl.cabin.video; }
    else { cabin.removeAttribute('src'); }
    $('cabin-none').classList.toggle('hidden', !!tl.cabin);
    $('cabin').classList.toggle('hidden', !tl.cabin);
    const loc = tl.alert && tl.alert.location;
    $('loc').textContent = loc && typeof loc === 'object'
      ? `${loc.lat.toFixed(5)}, ${loc.lon.toFixed(5)}` : 'GPS not provided (demo)';
    duration = computeDuration();
    [front, cabin].forEach((v) => v.addEventListener('loadedmetadata', () => { duration = computeDuration(); drawChart(); }, { once: true }));
    seek(0);
  }

  function cabinLength() {
    if (!tl.cabin) return 0;
    if (cabin.duration && isFinite(cabin.duration)) return cabin.duration;
    const c = tl.cabin;
    const ts = [...((c.blood && c.blood.t) || []), ...((c.consciousness && c.consciousness.t) || [])];
    return ts.length ? Math.max(...ts) + 0.5 : 0;
  }

  function computeDuration() {
    const f = front.duration && isFinite(front.duration) ? front.duration : tl.front.duration_s;
    const c = tl.cabin ? tl.cabin.offset_s + cabinLength() : 0;
    return Math.max(f, c, 0.1);
  }

  // ---------------------------------------------------------------- state at time t
  function lastIndexAtOrBefore(ts, x) {
    let k = -1;
    for (let i = 0; i < ts.length; i++) { if (ts[i] <= x) k = i; else break; }
    return k;
  }

  function stateAt(time) {
    const crashT = tl.crash_time_s;
    const s = { crash: crashT != null && time >= crashT, blood: false, cov: null,
                unresp: false, unrespWhy: '', faceMissing: false, faceMissingLong: false };
    if (!tl.cabin || !s.crash) return s;
    const off = tl.cabin.offset_s, ct = time - off;
    const b = tl.cabin.blood;
    if (b) {
      const k = lastIndexAtOrBefore(b.t, ct);
      if (k >= 0) { s.cov = b.coverage_pct[k]; s.blood = b.flagged.slice(0, k + 1).some(Boolean); }
    }
    const c = tl.cabin.consciousness;
    if (c) {
      const k = lastIndexAtOrBefore(c.t, ct);
      let run0 = null;
      for (let i = 0; i <= k; i++) {
        if (c.eyes_closed[i]) { s.unresp = true; s.unrespWhy = 'eyes closed'; }
        if (c.head_slumped[i]) { s.unresp = true; s.unrespWhy = s.unrespWhy || 'head slumped'; }
        if (!c.face[i]) { if (run0 === null) run0 = c.t[i]; if (c.t[i] - run0 >= 3) s.faceMissingLong = true; }
        else run0 = null;
      }
      if (k >= 0) s.faceMissing = !c.face[k];
    }
    return s;
  }

  function levelOf(s) {
    if (!s.crash) return 0;
    let level = 1 + (s.blood ? 1 : 0) + (s.unresp ? 1 : 0);
    if (level === 1 && (s.faceMissingLong || !tl.cabin)) level = 2;
    return level;
  }

  // ---------------------------------------------------------------- render
  function render() {
    const s = stateAt(t);
    const lvl = levelOf(s);
    $('time').textContent = `${t.toFixed(1)}s / ${duration.toFixed(1)}s`;
    $('status').className = 'status ' + (s.crash ? 'alert' : 'safe');
    $('status-text').textContent = s.crash ? 'Crash Detected' : 'All safe';
    const lv = $('level');
    lv.className = 'level lvl' + lvl;
    lv.textContent = lvl ? `Level ${lvl}` : 'Level 0';
    lv.title = lvl === 3 ? 'Critical: blood and unresponsive occupant' : lvl === 2 ? 'Possible injury' : lvl === 1 ? 'Crash, no injury signs yet' : 'No crash';
    $('front-flag').classList.toggle('hidden', !s.crash);

    if (tl.cabin) {
      $('cabin-standby').classList.toggle('hidden', t >= tl.cabin.offset_s);
      $('cabin-flag').classList.toggle('hidden', !(s.blood || s.unresp));
    }
    setCheck('chk-blood', s.blood, s.cov != null ? `${s.cov.toFixed(1)}% of frame` : '');
    setCheck('chk-unresp', s.unresp, s.unresp ? s.unrespWhy : '');
    setCheck('chk-face', s.faceMissing, '');

    // emergency flow
    if (s.crash && phase === 'safe' && playing) startCountdown();
    if (!s.crash && phase !== 'safe') resetEmergency();
    const cd = $('countdown'); if (cd) cd.textContent = Math.ceil(remaining);
    logEvents(t);
    drawChart();
  }

  function logEvents(time) {
    const ev = [];
    const fmt = (x) => `${x.toFixed(1)}s`;
    if (tl.crash_time_s != null && time >= tl.crash_time_s)
      ev.push([tl.crash_time_s, `Crash confirmed (front cam, conf ${tl.alert.crash.confidence})`, 'red']);
    if (tl.cabin && tl.crash_time_s != null) {
      const off = tl.cabin.offset_s;
      if (time >= off) ev.push([off, 'In-cabin occupant checks started', '']);
      const b = tl.cabin.blood;
      if (b) { const k = b.flagged.findIndex(Boolean); if (k >= 0 && time >= off + b.t[k]) ev.push([off + b.t[k], `Blood detected (${b.coverage_pct[k].toFixed(1)}% of frame)`, 'red']); }
      const c = tl.cabin.consciousness;
      if (c) {
        const k = c.t.findIndex((_, i) => c.eyes_closed[i] || c.head_slumped[i]);
        if (k >= 0 && time >= off + c.t[k]) ev.push([off + c.t[k], c.eyes_closed[k] ? 'Eyes closed > 2 s' : 'Head slumped', 'red']);
      }
    }
    if (phase === 'sent') ev.push([null, 'Emergency alert sent', 'green']);
    if (phase === 'cancelled') ev.push([null, 'Alert cancelled by driver', 'green']);
    const html = ev.length
      ? ev.map(([x, msg, cls]) => `<li class="${cls}"><time>${x == null ? '' : fmt(x)}</time>${msg}</li>`).join('')
      : '<li class="empty">Monitoring — no events</li>';
    const ol = $('log');
    if (ol.innerHTML !== html) ol.innerHTML = html;
  }

  function setCheck(id, on, detail) {
    const li = $(id);
    li.classList.toggle('on', on);
    li.querySelector('em').textContent = detail;
  }

  // ---------------------------------------------------------------- emergency flow
  function startCountdown() {
    phase = 'countdown';
    remaining = COUNTDOWN_S;
    const b = $('banner');
    b.className = 'banner';
    $('banner-title').textContent = 'Emergency Response Activated';
    $('banner-sub').innerHTML = `Playing high-pitched alert. Sending alert in <b id="countdown">${COUNTDOWN_S}</b>s — tap Cancel if you're OK.`;
    $('cancel').classList.remove('hidden');
    $('stop').classList.remove('hidden');
    alarm(true);
  }

  function sendAlert() {
    phase = 'sent';
    const s = stateAt(t), lvl = levelOf(s);
    const labels = { 1: 'crash, no injury signs detected', 2: 'possible injury', 3: 'critical: blood and unresponsive occupant' };
    const b = $('banner');
    b.className = 'banner sent';
    $('banner-title').textContent = 'Emergency alert sent';
    $('banner-sub').textContent = `Level ${lvl} (${labels[lvl] || 'crash'}) shared with emergency services and trusted contacts.`;
    $('cancel').classList.add('hidden');
    ['act-services', 'act-location', 'act-contacts'].forEach((id, i) =>
      setTimeout(() => { if (phase === 'sent' || phase === 'stopped') $(id).classList.add('on'); }, 350 * i));
  }

  function cancelAlert() {
    phase = 'cancelled';
    alarm(false);
    const b = $('banner');
    b.className = 'banner cancelled';
    $('banner-title').textContent = 'Alert cancelled by driver';
    $('banner-sub').textContent = 'No alert was sent. Monitoring continues.';
    $('cancel').classList.add('hidden');
    $('stop').classList.add('hidden');
  }

  function stopResponse() {
    alarm(false);
    if (phase === 'countdown') { cancelAlert(); return; }
    phase = 'stopped';
    $('banner').classList.add('hidden');
    $('stop').classList.add('hidden');
  }

  function resetEmergency() {
    phase = 'safe';
    remaining = COUNTDOWN_S;
    alarm(false);
    $('banner').className = 'banner hidden';
    $('stop').classList.add('hidden');
    ['act-services', 'act-location', 'act-contacts'].forEach((id) => $(id).classList.remove('on'));
  }

  // two-tone alarm with Web Audio (no audio files needed)
  function alarm(on) {
    if (!on || !$('sound').checked) { if (audio) { clearInterval(audio.timer); audio.osc.stop(); audio = null; } return; }
    if (audio) return;
    try {
      const ctx = alarm.ctx || (alarm.ctx = new (window.AudioContext || window.webkitAudioContext)());
      const osc = ctx.createOscillator(), gain = ctx.createGain();
      osc.type = 'square'; osc.frequency.value = 880; gain.gain.value = 0.04;
      osc.connect(gain).connect(ctx.destination); osc.start();
      let hi = false;
      const timer = setInterval(() => { hi = !hi; osc.frequency.value = hi ? 1320 : 880; }, 260);
      audio = { osc, timer };
    } catch (e) { /* audio unavailable */ }
  }

  // ---------------------------------------------------------------- playback
  function syncVideo(v, local, len) {
    if (!v.src) return;
    if (local < 0 || local >= len) {
      if (!v.paused) v.pause();
      const target = local < 0 ? 0 : Math.max(len - 0.05, 0);
      if (Math.abs(v.currentTime - target) > 0.1) v.currentTime = target;
      return;
    }
    if (Math.abs(v.currentTime - local) > 0.3) v.currentTime = local;
    if (playing && v.paused) v.play().catch(() => {});
    if (!playing && !v.paused) v.pause();
  }

  function syncAll() {
    const fl = front.duration && isFinite(front.duration) ? front.duration : tl.front.duration_s;
    syncVideo(front, t, fl);
    if (tl.cabin) syncVideo(cabin, t - tl.cabin.offset_s, cabinLength());
  }

  function tick(ts) {
    if (lastTs !== null && playing) {
      const dt = Math.min((ts - lastTs) / 1000, 0.1);
      t += dt;
      if (t >= duration) { t = duration; pause(true); }
    }
    // the alarm countdown runs in real time, also after the clips end
    if (lastTs !== null && phase === 'countdown' && (playing || t >= duration)) {
      remaining -= Math.min((ts - lastTs) / 1000, 0.1);
      if (remaining <= 0) { remaining = 0; sendAlert(); }
    }
    lastTs = ts;
    if (tl) { syncAll(); render(); }
    requestAnimationFrame(tick);
  }

  function play() {
    if (!tl) return;
    if (t >= duration - 0.01) seek(0);
    playing = true;
    $('play').innerHTML = '&#10073;&#10073; Pause';
    if (phase === 'countdown') alarm(true);
  }
  function pause(atEnd) {
    playing = false;
    $('play').innerHTML = '&#9654; Play';
    if (!atEnd) alarm(false);
    [front, cabin].forEach((v) => { if (!v.paused) v.pause(); });
  }
  function seek(x) {
    t = Math.max(0, Math.min(x, duration));
    if (!tl || tl.crash_time_s == null || t < tl.crash_time_s) resetEmergency();
    if (tl) { syncAll(); render(); }
  }

  // ---------------------------------------------------------------- chart
  function drawChart() {
    if (!tl) return;
    const dpr = window.devicePixelRatio || 1;
    const W = chart.clientWidth, H = 90;
    if (chart.width !== Math.round(W * dpr)) { chart.width = Math.round(W * dpr); chart.height = Math.round(H * dpr); }
    const g = chart.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const x = (sec) => (sec / duration) * W;
    const top = 6, mid = 52, bot = 84;

    // grid
    g.strokeStyle = '#263042'; g.lineWidth = 1;
    [top, mid, bot].forEach((y) => { g.beginPath(); g.moveTo(0, y + .5); g.lineTo(W, y + .5); g.stroke(); });

    // front: confirmed shading + confidence line
    const f = tl.front, dtF = 1 / f.fps;
    g.fillStyle = 'rgba(255,77,94,.22)';
    f.flagged.forEach((v, i) => { if (v) g.fillRect(x(i * dtF), top, Math.max(x(dtF), 1), mid - top); });
    g.strokeStyle = '#ffb547'; g.lineWidth = 1.5; g.beginPath();
    f.conf.forEach((c, i) => { const px = x(i * dtF), py = mid - c * (mid - top); i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.stroke();

    if (tl.cabin) {
      const off = tl.cabin.offset_s;
      const b = tl.cabin.blood;
      if (b && b.t.length) {
        const maxC = Math.max(5, ...b.coverage_pct);
        g.fillStyle = 'rgba(255,77,94,.22)';
        b.flagged.forEach((v, i) => { if (v) { const x0 = x(off + b.t[i]), x1 = x(off + (b.t[i + 1] ?? b.t[i] + 0.5)); g.fillRect(x0, mid + 2, Math.max(x1 - x0, 1), bot - mid - 10); } });
        g.strokeStyle = '#ff4d5e'; g.lineWidth = 1.5; g.beginPath();
        b.t.forEach((tt, i) => { const px = x(off + tt), py = bot - 8 - (b.coverage_pct[i] / maxC) * (bot - mid - 10); i ? g.lineTo(px, py) : g.moveTo(px, py); });
        g.stroke();
      }
      const c = tl.cabin.consciousness;
      if (c) {
        g.fillStyle = '#5aa9ff';
        c.t.forEach((tt, i) => { if (c.eyes_closed[i] || c.head_slumped[i]) g.fillRect(x(off + tt), bot - 4, Math.max(x(0.1), 1.5), 4); });
      }
    }

    // crash marker
    if (tl.crash_time_s != null) {
      const cx = x(tl.crash_time_s);
      g.setLineDash([4, 3]); g.strokeStyle = '#ff4d5e'; g.beginPath(); g.moveTo(cx, top); g.lineTo(cx, bot); g.stroke(); g.setLineDash([]);
      g.fillStyle = '#ff4d5e'; g.font = '11px system-ui'; g.fillText('crash', Math.min(cx + 4, W - 34), top + 11);
    }
    // playhead
    g.strokeStyle = '#ffffff'; g.lineWidth = 2; g.beginPath(); g.moveTo(x(t), 0); g.lineTo(x(t), H); g.stroke();
  }

  // ---------------------------------------------------------------- wiring
  $('play').onclick = () => (playing ? pause() : play());
  $('restart').onclick = () => { seek(0); play(); };
  $('cancel').onclick = cancelAlert;
  $('stop').onclick = stopResponse;
  $('sound').onchange = () => { if (!$('sound').checked) alarm(false); else if (phase === 'countdown' && playing) alarm(true); };
  chart.addEventListener('click', (e) => { const r = chart.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * duration); });
  window.addEventListener('resize', drawChart);
  document.addEventListener('keydown', (e) => { if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); playing ? pause() : play(); } });
  setInterval(() => { $('clock').textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }); }, 1000);

  loadDemos();
  requestAnimationFrame(tick);
})();
