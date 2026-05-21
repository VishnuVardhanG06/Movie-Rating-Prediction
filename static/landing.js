'use strict';

const stage = document.getElementById('stage');
const enterBtn = document.getElementById('enter-btn');

function setTilt(clientX, clientY) {
  if (!stage) return;
  const rect = stage.getBoundingClientRect();
  const x = ((clientX - rect.left) / rect.width - 0.5) * 2;
  const y = ((clientY - rect.top) / rect.height - 0.5) * 2;
  stage.style.setProperty('--tilt-x', `${x * 7}deg`);
  stage.style.setProperty('--tilt-y', `${-y * 5}deg`);
}

window.addEventListener('pointermove', event => {
  setTilt(event.clientX, event.clientY);
});

window.addEventListener('pointerleave', () => {
  if (!stage) return;
  stage.style.setProperty('--tilt-x', '0deg');
  stage.style.setProperty('--tilt-y', '0deg');
});

enterBtn?.addEventListener('click', () => {
  document.body.classList.add('entering');
  window.setTimeout(() => {
    window.location.href = '/app';
  }, 180);
});
