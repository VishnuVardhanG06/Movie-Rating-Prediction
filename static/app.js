/**
 * CineRank — app.js
 * Vanilla JavaScript only. No libraries.
 * Handles: 3D tilt, particles, sliders, predict/random API calls,
 *          star animation, curtain reveal, toast notifications.
 */
'use strict';

const API = '';   // Same origin — FastAPI serves both frontend and API

/* ── Utility ─────────────────────────────────────────────── */
const $ = id => document.getElementById(id);
const fmtVotes = n =>
  n >= 1e6 ? (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M' :
  n >= 1e3 ? Math.round(n / 1e3) + 'K' : String(n);

/* ── Floating particles ──────────────────────────────────── */
(function initParticles() {
  const c = $('particles');
  const e = ['🎬', '🍿', '⭐', '🎥', '🎞', '🎭', '🌟'];
  for (let i = 0; i < 22; i++) {
    const el = document.createElement('span');
    el.className = 'ptcl';
    el.textContent = e[Math.floor(Math.random() * e.length)];
    el.style.cssText = [
      `left: ${Math.random() * 100}vw`,
      `animation-duration: ${13 + Math.random() * 16}s`,
      `animation-delay: ${Math.random() * 22}s`,
      `font-size: ${0.8 + Math.random() * 0.75}rem`
    ].join(';');
    c.appendChild(el);
  }
})();

/* ── 3D Tilt effect ─────────────────────────────────────── */
function applyTilt(el, maxDeg = 5) {
  el.addEventListener('mousemove', e => {
    const r  = el.getBoundingClientRect();
    const x  = ((e.clientX - r.left)  / r.width  - 0.5) * 2;
    const y  = ((e.clientY - r.top)   / r.height - 0.5) * 2;
    el.style.transform   = `perspective(900px) rotateY(${x*maxDeg}deg) rotateX(${-y*maxDeg}deg) translateZ(5px) scale(1.01)`;
    el.style.boxShadow   = `${-x*10}px ${y*10}px 40px rgba(0,0,0,.5), 0 0 ${30+Math.abs(x)*18}px rgba(245,197,24,${.07+Math.abs(x)*.05})`;
  });
  el.addEventListener('mouseleave', () => {
    el.style.transition  = 'transform .55s ease, box-shadow .55s ease';
    el.style.transform   = '';
    el.style.boxShadow   = '';
    setTimeout(() => { el.style.transition = ''; }, 560);
  });
}
applyTilt($('form-card'));
applyTilt($('ticket-card'));

/* ── Slider: Year ────────────────────────────────────────── */
const yr   = $('yr'),   yrv = $('yr-val');
function updYr() {
  const v   = +yr.value;
  const pct = ((v - 1950) / (2023 - 1950)) * 100;
  yrv.textContent = `${v}`;
  yr.style.background = `linear-gradient(90deg, var(--gold) ${pct}%, rgba(255,255,255,.07) ${pct}%)`;
}
yr.addEventListener('input', updYr);
updYr();

/* ── Slider: Duration ────────────────────────────────────── */
const dur  = $('dur'), durv = $('dur-val');
function updDur() {
  const v   = +dur.value;
  const pct = ((v - 60) / (220 - 60)) * 100;
  const h   = Math.floor(v / 60), m = v % 60;
  durv.textContent = `${h}h ${m}m`;
  dur.style.background = `linear-gradient(90deg, var(--gold) ${pct}%, rgba(255,255,255,.07) ${pct}%)`;
}
dur.addEventListener('input', updDur);
updDur();

/* ── Votes badge ─────────────────────────────────────────── */
const votesEl  = $('votes'), vbadge = $('vbadge');
function updVotes() { vbadge.textContent = fmtVotes(+votesEl.value || 0); }
votesEl.addEventListener('input', updVotes);
updVotes();

/* ── Input focus micro-animation ─────────────────────────── */
document.querySelectorAll('select, input[type="text"], input[type="number"]')
  .forEach(el => {
    const fg = el.closest('.fg');
    el.addEventListener('focus', () => {
      if (fg) { fg.style.transform = 'translateX(3px)'; fg.style.transition = 'transform .2s ease'; }
    });
    el.addEventListener('blur', () => {
      if (fg) { fg.style.transform = ''; }
    });
  });

/* ── Toast ───────────────────────────────────────────────── */
function toast(msg, type = 'info', ms = 4500) {
  const icons = { info: 'ℹ️', success: '✅', error: '❌' };
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${icons[type]}</span><span>${msg}</span>`;
  $('toasts').appendChild(el);
  setTimeout(() => {
    el.classList.add('out');
    el.addEventListener('animationend', () => el.remove());
  }, ms);
}

/* ── Clapperboard snap ───────────────────────────────────── */
function snap() {
  const fc = $('form-card');
  fc.classList.remove('snap');
  void fc.offsetWidth;
  fc.classList.add('snap');
}

/* ── UI state machine ────────────────────────────────────── */
function showIdle() {
  $('idle').style.display = 'block';
  $('skel').style.display = 'none';
  $('result').style.display = 'none';
}
function showSkel() {
  $('idle').style.display = 'none';
  $('skel').style.display = 'block';
  $('result').style.display = 'none';
}
function showResult() {
  $('idle').style.display = 'none';
  $('skel').style.display = 'none';
  $('result').style.display = 'block';
}



/* ── Animate stars ───────────────────────────────────────── */
function animateStars(rating) {
  const stars = document.querySelectorAll('.star');
  const lit   = Math.round((rating / 10) * stars.length);
  stars.forEach(s => {
    s.classList.remove('lit');
    s.style.opacity   = '0';
    s.style.filter    = 'grayscale(1) brightness(.5)';
    s.style.transform = 'scale(.35) rotate(-35deg)';
  });
  for (let i = 0; i < lit; i++) {
    setTimeout(() => stars[i].classList.add('lit'), i * 105);
  }
}

/* ── Verdict badge ───────────────────────────────────────── */
function getVerdict(r) {
  if (r >= 8)  return { label: '🏆 Masterpiece', cls: 'v-master' };
  if (r >= 7)  return { label: '🎬 Great',        cls: 'v-great'  };
  if (r >= 6)  return { label: '👍 Good',          cls: 'v-good'   };
  if (r >= 5)  return { label: '😐 Average',       cls: 'v-avg'    };
  return           { label: '👎 Flop',          cls: 'v-flop'  };
}

/* ── Render prediction ───────────────────────────────────── */
function renderResult(data) {
  // Score
  $('score-num').textContent = data.rating.toFixed(1);

  // Stars
  animateStars(data.rating);

  // Verdict
  const v = getVerdict(data.rating);
  const vb = $('verdict-badge');
  vb.textContent = v.label;
  vb.className   = `verdict ${v.cls}`;

  // Confidence
  $('cl-val').textContent = data.confidence_low.toFixed(1);
  $('ch-val').textContent = data.confidence_high.toFixed(1);

  // Feature influences
  const ic = $('infs');
  ic.innerHTML = '';
  (data.feature_influences || []).forEach((f, i) => {
    const row = document.createElement('div');
    row.className = 'inf-row';
    row.innerHTML = `
      <div class="inf-meta">
        <span class="inf-name">${f.name}</span>
        <span class="inf-pct">${f.value}%</span>
      </div>
      <div class="inf-track"><div class="inf-fill" id="ifill-${i}"></div></div>`;
    ic.appendChild(row);
    setTimeout(() => {
      const bar = document.getElementById(`ifill-${i}`);
      if (bar) bar.style.width = f.value + '%';
    }, 750 + i * 130);
  });

  // Reveal
  showResult();
}

/* ── Predict ─────────────────────────────────────────────── */
async function predict() {
  const payload = {
    genre:    $('genre').value.trim(),
    director: $('director').value.trim() || 'Unknown',
    actor:    $('actor').value.trim()    || 'Unknown',
    year:     +yr.value,
    duration: +dur.value,
    votes:    +votesEl.value || 0,
  };

  snap();
  showSkel();

  try {
    const res = await fetch(API + '/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }
    const data = await res.json();
    setTimeout(() => renderResult(data), 380);
    toast('Prediction ready!', 'success');
  } catch (e) {
    showIdle();
    toast(
      e.message || 'Cannot reach API — is the server running?',
      'error', 6000
    );
  }
}

$('btn-predict').addEventListener('click', predict);

// Enter key also triggers predict
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.tagName !== 'BUTTON') predict();
});

/* ── Random movie ────────────────────────────────────────── */
async function loadRandom() {
  const btn = $('btn-random');
  btn.disabled  = true;
  btn.textContent = '⏳';
  try {
    const res = await fetch(API + '/random');
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const m = await res.json();
    $('genre').value    = m.genre;
    $('director').value = m.director;
    $('actor').value    = m.actor;
    yr.value    = m.year;
    dur.value   = m.duration;
    votesEl.value = m.votes;
    updYr(); updDur(); updVotes();
    toast(`Loaded: ${m.name} (${m.year})`, 'info');
    setTimeout(predict, 200);
  } catch (e) {
    toast('Could not load random movie.', 'error');
  } finally {
    btn.disabled    = false;
    btn.textContent = '🎲 Random';
  }
}
$('btn-random').addEventListener('click', loadRandom);

/* ── Metrics panel ───────────────────────────────────────── */
let metricsLoaded = false;

async function loadMetrics() {
  if (metricsLoaded) return;
  try {
    const res = await fetch(API + '/metrics');
    if (!res.ok) throw new Error('error');
    const m = await res.json();
    metricsLoaded = true;
    const w1  = m.within_1  ? `${(m.within_1  * 100).toFixed(1)}%` : '—';
    const w05 = m.within_05 ? `${(m.within_05 * 100).toFixed(1)}%` : '—';
    $('metrics-content').innerHTML = `
      <div class="film-strip">
        <div class="film-card">
          <div class="fc-icon">📉</div>
          <div class="fc-val">${m.rmse.toFixed(3)}</div>
          <div class="fc-lbl">RMSE</div>
          <div class="fc-sub">Root Mean Sq. Error</div>
        </div>
        <div class="film-card">
          <div class="fc-icon">📐</div>
          <div class="fc-val">${m.mae.toFixed(3)}</div>
          <div class="fc-lbl">MAE</div>
          <div class="fc-sub">Mean Abs. Error</div>
        </div>
        <div class="film-card">
          <div class="fc-icon">📈</div>
          <div class="fc-val">${(m.r2 * 100).toFixed(1)}%</div>
          <div class="fc-lbl">R² Score</div>
          <div class="fc-sub">Variance Explained</div>
        </div>
        <div class="film-card">
          <div class="fc-icon">🎯</div>
          <div class="fc-val">${w1}</div>
          <div class="fc-lbl">±1 Star</div>
          <div class="fc-sub">Accuracy Proxy</div>
        </div>
        <div class="film-card">
          <div class="fc-icon">⭐</div>
          <div class="fc-val">${w05}</div>
          <div class="fc-lbl">±0.5 Star</div>
          <div class="fc-sub">Tight Accuracy</div>
        </div>
      </div>`;
  } catch {
    $('metrics-content').innerHTML =
      '<div class="metrics-msg" style="color:var(--crimson2)">Could not load metrics.</div>';
  }
}

const mt = $('metrics-toggle');
const mp = $('metrics-panel');
const mc = $('mchev');

mt.addEventListener('click', () => {
  const open = mp.classList.toggle('open');
  mc.classList.toggle('open', open);
  mt.setAttribute('aria-expanded', String(open));
  if (open) loadMetrics();
});
mt.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); mt.click(); }
});

/* ── Initial state ───────────────────────────────────────── */
showIdle();
