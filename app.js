// ============================================================
//  VisionFX – Hand Pose Detection with MediaPipe Runtime
// ============================================================
//  Uses @tensorflow-models/hand-pose-detection wrapper
//  with runtime='mediapipe' backed by @mediapipe/hands WASM.
//
//  Tracks: Thumb tip (landmark 4) + Index tip (landmark 8)
//          from BOTH hands → 4 points → quadrilateral
// ============================================================

function log(msg) { console.log('[VFX]', msg); }

// ── DOM ───────────────────────────────────────────────────────
const videoEl       = document.getElementById('webcamVideo');
const outputCanvas  = document.getElementById('outputCanvas');
const overlayCanvas = document.getElementById('overlayCanvas');
const outCtx        = outputCanvas.getContext('2d');
const overCtx       = overlayCanvas.getContext('2d');

const statusText      = document.getElementById('statusText');
const statusBadge     = document.getElementById('statusBadge');
const effectNameEl    = document.getElementById('currentEffectName');
const gestureEl       = document.getElementById('detectedGesture');
const pinchMeterEl    = document.getElementById('pinchMeter');
const fingerInfoEl    = document.getElementById('fingerPointsInfo');
const effectBtns      = document.querySelectorAll('.effect-btn');
const autoCycleToggle = document.getElementById('autoCycleToggle');
const showLandmarks   = document.getElementById('showLandmarksToggle');
const showQuadOutline = document.getElementById('showQuadOutline');
const recordBtn       = document.getElementById('recordBtn');
const recLabel        = document.getElementById('recLabel');

const fxCanvas = document.createElement('canvas');
const fxCtx    = fxCanvas.getContext('2d');

// ── State ─────────────────────────────────────────────────────
let currentEffectIndex = 0;
const effectModes  = ['rgb','sharpContrast','noir','nightVision','sepia','cyberpunk','rgbGlitch','posterize','emboss','thermal'];
const effectLabels = [
  '1. RGB','2. Sharp Contrast','3. Noir','4. Night Vision','5. Sepia',
  '6. Cyberpunk','7. RGB Glitch','8. Posterize','9. Emboss','10. Thermal'
];
let quadPoints  = null;
let displayQuad = null;   // mirrored version of quadPoints for rendering
let autoCycleId = null;
let detector    = null;

// ── Recording state ───────────────────────────────────────────
let mediaRecorder  = null;
let recordedChunks = [];
let isRecording    = false;

// ── Pinch-to-switch state ─────────────────────────────────────
// When all 4 finger tips come together (quad area → ~0),
// we switch to the next mode. Track state to avoid rapid re-triggers.
const PINCH_AREA_THRESHOLD = 2500;  // pixels² — below this = "pinched"
let wasPinched       = false;       // were all 4 points pinched last frame?
let lastPinchSwitch  = 0;           // timestamp of last pinch-triggered switch
const PINCH_COOLDOWN = 800;         // ms before another pinch-switch is allowed
let loggedOnce  = false;

// ── 1. Camera ─────────────────────────────────────────────────
async function setupCamera() {
  log('Requesting camera…');
  statusText.innerText = 'Requesting camera access…';
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1920 },
      height: { ideal: 1080 },
      frameRate: { ideal: 60, max: 60 },
      facingMode: 'user'
    },
    audio: false
  });
  videoEl.srcObject = stream;
  return new Promise(resolve => {
    videoEl.onloadedmetadata = async () => {
      await videoEl.play();
      const w = videoEl.videoWidth  || 640;
      const h = videoEl.videoHeight || 480;
      outputCanvas.width  = w;  outputCanvas.height  = h;
      overlayCanvas.width = w;  overlayCanvas.height = h;
      fxCanvas.width      = w;  fxCanvas.height      = h;
      log(`Camera: ${w}×${h}`);
      statusText.innerText = 'Camera active – loading hand model…';
      resolve();
    };
  });
}

// ── 2. Create Detector ────────────────────────────────────────
async function createDetector() {
  log('Creating detector (mediapipe runtime)…');
  statusText.innerText = 'Downloading hand model…';

  const model = handPoseDetection.SupportedModels.MediaPipeHands;

  detector = await handPoseDetection.createDetector(model, {
    runtime: 'mediapipe',
    solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240',
    modelType: 'full',
    maxHands: 2
  });

  log('✓ Detector created (mediapipe runtime)');
  statusBadge.style.borderColor = 'rgba(0,242,254,0.5)';
  statusBadge.style.color       = '#00f2fe';
  statusText.innerText = '✓ Camera & Hand Tracking Active';
}

// ── 3. Detect Hands ───────────────────────────────────────────
async function detectHands() {
  if (!detector || videoEl.readyState < 2) return;

  let hands;
  try {
    hands = await detector.estimateHands(videoEl, { flipHorizontal: false });
  } catch (e) {
    log('Detect err: ' + e.message);
    return;
  }

  // Log raw structure once
  if (!loggedOnce && hands.length > 0) {
    loggedOnce = true;
    const h0 = hands[0];
    log('Keys: ' + Object.keys(h0).join(', '));
    const kps = h0.keypoints || [];
    log('KP count: ' + kps.length);
    if (kps[4]) log('KP[4]: ' + JSON.stringify(kps[4]));
    if (kps[8]) log('KP[8]: ' + JSON.stringify(kps[8]));
  }

  const numHands = hands.length;

  if (numHands >= 2) {
    const raw = [];
    for (let h = 0; h < 2; h++) {
      const kps = hands[h].keypoints || [];
      const thumb = kps[4];
      const index = kps[8];
      if (thumb && isFinite(thumb.x) && isFinite(thumb.y)) {
        raw.push({ x: thumb.x, y: thumb.y });
      }
      if (index && isFinite(index.x) && isFinite(index.y)) {
        raw.push({ x: index.x, y: index.y });
      }
    }

    if (raw.length >= 4) {
      quadPoints = orderClockwise(raw);
      gestureEl.innerText = '2 Hands → Quad Active';
      const area    = quadArea(quadPoints);
      const maxArea = outputCanvas.width * outputCanvas.height;
      pinchMeterEl.style.width = Math.min(100, (area / maxArea) * 200).toFixed(0) + '%';
      fingerInfoEl.innerText = quadPoints.map(
        (p,i) => `P${i+1}(${p.x.toFixed(0)},${p.y.toFixed(0)})`
      ).join('  ');
    } else {
      quadPoints = null;
      gestureEl.innerText = `2 Hands / ${raw.length} valid pts`;
      fingerInfoEl.innerText = raw.length > 0
        ? raw.map((p,i) => `P${i+1}(${p.x.toFixed(0)},${p.y.toFixed(0)})`).join('  ')
        : 'null coords';
      pinchMeterEl.style.width = '0%';
    }

  } else if (numHands === 1) {
    quadPoints = null;
    const kps = hands[0].keypoints || [];
    const t = kps[4], idx = kps[8];
    gestureEl.innerText = '1 Hand (need 2)';
    fingerInfoEl.innerText =
      (t && isFinite(t.x) ? `Thumb(${t.x.toFixed(0)},${t.y.toFixed(0)})` : 'Thumb(null)') + '  ' +
      (idx && isFinite(idx.x) ? `Index(${idx.x.toFixed(0)},${idx.y.toFixed(0)})` : 'Index(null)');
    pinchMeterEl.style.width = '0%';
  } else {
    quadPoints = null;
    gestureEl.innerText = 'No hands';
    fingerInfoEl.innerText = '--';
    pinchMeterEl.style.width = '0%';
  }
}

// ── Geometry ──────────────────────────────────────────────────
function orderClockwise(pts) {
  const cx = pts.reduce((s,p) => s+p.x, 0) / pts.length;
  const cy = pts.reduce((s,p) => s+p.y, 0) / pts.length;
  return [...pts].sort((a,b) =>
    Math.atan2(a.y-cy, a.x-cx) - Math.atan2(b.y-cy, b.x-cx)
  );
}
function quadArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i+1) % pts.length;
    a += pts[i].x*pts[j].y - pts[j].x*pts[i].y;
  }
  return Math.abs(a)/2;
}

// ── 4. Render Loop ────────────────────────────────────────────
async function renderFrame() {
  if (videoEl.readyState >= 2) {
    const w = outputCanvas.width, h = outputCanvas.height;

    await detectHands();

    // ── Mirror quad points for display (camera acts as mirror) ──
    if (quadPoints) {
      displayQuad = quadPoints.map(p => ({ x: w - p.x, y: p.y }));
    } else {
      displayQuad = null;
    }

    // ── Pinch-to-switch gesture (when auto-cycle is OFF) ──────
    if (!autoCycleToggle.checked && quadPoints) {
      const area = quadArea(quadPoints);
      const pinched = area < PINCH_AREA_THRESHOLD;

      if (pinched && !wasPinched) {
        const now = Date.now();
        if (now - lastPinchSwitch > PINCH_COOLDOWN) {
          setEffect((currentEffectIndex + 1) % effectModes.length);
          lastPinchSwitch = now;
          log('Pinch switch → ' + effectLabels[currentEffectIndex]);
        }
      }
      wasPinched = pinched;
    } else if (!quadPoints) {
      wasPinched = false;
    }

    // ── Draw mirrored video (like a mirror) ──────────────────
    outCtx.save();
    outCtx.scale(-1, 1);
    outCtx.drawImage(videoEl, -w, 0, w, h);
    outCtx.restore();

    const mode = effectModes[currentEffectIndex];

    if (mode !== 'rgb' && displayQuad) {
      // Render effect on offscreen canvas (also mirrored)
      fxCtx.save();
      fxCtx.scale(-1, 1);
      fxCtx.drawImage(videoEl, -w, 0, w, h);
      fxCtx.restore();
      applyEffect(fxCtx, mode, w, h);

      // Clip to mirrored quad and composite
      outCtx.save();
      outCtx.beginPath();
      outCtx.moveTo(displayQuad[0].x, displayQuad[0].y);
      for (let i = 1; i < displayQuad.length; i++) outCtx.lineTo(displayQuad[i].x, displayQuad[i].y);
      outCtx.closePath();
      outCtx.clip();
      outCtx.drawImage(fxCanvas, 0, 0);
      outCtx.restore();
    } else if (mode !== 'rgb') {
      applyEffect(outCtx, mode, w, h);
    }

    overCtx.clearRect(0, 0, w, h);
    drawFingerOverlay();
  }
  requestAnimationFrame(renderFrame);
}

// ── 5. Finger Overlay ─────────────────────────────────────────
function drawFingerOverlay() {
  if (!displayQuad) return;

  if (showQuadOutline.checked) {
    overCtx.strokeStyle = '#00f2fe';
    overCtx.lineWidth = 3;
    overCtx.shadowColor = '#00f2fe';
    overCtx.shadowBlur = 14;
    overCtx.beginPath();
    overCtx.moveTo(displayQuad[0].x, displayQuad[0].y);
    for (let i = 1; i < displayQuad.length; i++) overCtx.lineTo(displayQuad[i].x, displayQuad[i].y);
    overCtx.closePath();
    overCtx.stroke();
    overCtx.shadowBlur = 0;
  }

  if (showLandmarks.checked) {
    const colors = ['#ff2a85','#00f2fe','#ffcc00','#7928ca'];
    const labels = ['Thumb₁','Index₁','Thumb₂','Index₂'];
    displayQuad.forEach((p, i) => {
      overCtx.beginPath();
      overCtx.arc(p.x, p.y, 14, 0, Math.PI*2);
      overCtx.strokeStyle = colors[i]; overCtx.lineWidth = 2;
      overCtx.globalAlpha = 0.4; overCtx.stroke(); overCtx.globalAlpha = 1;
      overCtx.beginPath();
      overCtx.arc(p.x, p.y, 8, 0, Math.PI*2);
      overCtx.fillStyle = colors[i]; overCtx.fill();
      overCtx.strokeStyle = '#fff'; overCtx.lineWidth = 2; overCtx.stroke();
      overCtx.fillStyle = '#fff';
      overCtx.font = 'bold 11px JetBrains Mono, monospace';
      overCtx.fillText(labels[i], p.x+16, p.y-8);
    });
  }
}

// ── 6. Effects ────────────────────────────────────────────────
function clamp(v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

function applyEffect(ctx, mode, w, h) {
  switch (mode) {

    // ── Sharp Contrast: Aggressive S-curve contrast enhancement ──
    case 'sharpContrast': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      const contrast = 128;  // high contrast factor
      const f = (259 * (contrast + 255)) / (255 * (259 - contrast));
      for (let i = 0; i < d.length; i += 4) {
        d[i]   = clamp(f * (d[i]   - 128) + 128);
        d[i+1] = clamp(f * (d[i+1] - 128) + 128);
        d[i+2] = clamp(f * (d[i+2] - 128) + 128);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── Noir: Deep moody grayscale with crushed blacks & cool tint ──
    case 'noir': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        let gray = 0.299*d[i] + 0.587*d[i+1] + 0.114*d[i+2];
        // Crush blacks with gamma curve
        gray = Math.pow(gray / 255, 1.4) * 255;
        // Slight cold blue tint
        d[i]   = clamp(gray * 0.85);
        d[i+1] = clamp(gray * 0.90);
        d[i+2] = clamp(gray * 1.15);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── Night Vision: Green phosphor + noise grain + CRT scanlines ──
    case 'nightVision': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        let lum = 0.299*d[i] + 0.587*d[i+1] + 0.114*d[i+2];
        // Boost brightness for "amplified light" look
        lum = Math.pow(lum / 255, 0.75) * 255;
        // Random noise grain
        const noise = (Math.random() - 0.5) * 35;
        // Scanline darkening (every 3rd row)
        const y = Math.floor((i / 4) / w);
        const scanline = (y % 3 === 0) ? 0.7 : 1.0;
        // Green phosphor output
        d[i]   = clamp((lum * 0.05 + noise) * scanline);
        d[i+1] = clamp((lum * 1.15 + noise + 25) * scanline);
        d[i+2] = clamp((lum * 0.08 + noise) * scanline);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── Sepia: Classic warm vintage ──
    case 'sepia': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        const r=d[i], g=d[i+1], b=d[i+2];
        d[i]   = clamp(r*0.393 + g*0.769 + b*0.189);
        d[i+1] = clamp(r*0.349 + g*0.686 + b*0.168);
        d[i+2] = clamp(r*0.272 + g*0.534 + b*0.131);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── Cyberpunk: Neon-shifted colors, boosted saturation in cyan/magenta ──
    case 'cyberpunk': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        const r=d[i], g=d[i+1], b=d[i+2];
        const max = Math.max(r,g,b), min = Math.min(r,g,b);
        const l = (max+min) / 2;
        // Push toward cyan (boost G+B) and magenta (boost R+B)
        // based on luminance zones
        if (l > 140) {
          // Highlights → hot magenta/pink
          d[i]   = clamp(r * 1.3);
          d[i+1] = clamp(g * 0.5);
          d[i+2] = clamp(b * 1.4);
        } else if (l > 70) {
          // Midtones → electric cyan
          d[i]   = clamp(r * 0.3);
          d[i+1] = clamp(g * 1.3);
          d[i+2] = clamp(b * 1.5);
        } else {
          // Shadows → deep purple
          d[i]   = clamp(r * 0.6);
          d[i+1] = clamp(g * 0.2);
          d[i+2] = clamp(b * 1.2);
        }
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── RGB Glitch: Offset R/G/B channels horizontally for glitch/3D effect ──
    case 'rgbGlitch': {
      const src = ctx.getImageData(0,0,w,h);
      const out = ctx.createImageData(w, h);
      const s = src.data, o = out.data;
      const shift = 12;  // pixel offset for R and B channels
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const idx = (y * w + x) * 4;
          // Red channel shifted right
          const rx = Math.min(w-1, x + shift);
          const rIdx = (y * w + rx) * 4;
          // Blue channel shifted left
          const bx = Math.max(0, x - shift);
          const bIdx = (y * w + bx) * 4;
          o[idx]   = s[rIdx];       // R from shifted-right
          o[idx+1] = s[idx+1];      // G stays centered
          o[idx+2] = s[bIdx+2];     // B from shifted-left
          o[idx+3] = 255;
        }
      }
      ctx.putImageData(out, 0, 0);
      break;
    }

    // ── Posterize: Reduce to N color levels → pop-art / comic style ──
    case 'posterize': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      const levels = 5;
      const step = 255 / (levels - 1);
      for (let i = 0; i < d.length; i += 4) {
        d[i]   = Math.round(Math.round(d[i]   / step) * step);
        d[i+1] = Math.round(Math.round(d[i+1] / step) * step);
        d[i+2] = Math.round(Math.round(d[i+2] / step) * step);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }

    // ── Emboss: 3×3 convolution kernel for raised relief / edge carving ──
    case 'emboss': {
      const src = ctx.getImageData(0,0,w,h);
      const out = ctx.createImageData(w, h);
      const s = src.data, o = out.data;
      // Emboss kernel: [-2,-1,0],[-1,1,1],[0,1,2]
      const k = [-2,-1,0, -1,1,1, 0,1,2];
      for (let y = 1; y < h-1; y++) {
        for (let x = 1; x < w-1; x++) {
          let rr=0, gg=0, bb=0, ki=0;
          for (let ky = -1; ky <= 1; ky++) {
            for (let kx = -1; kx <= 1; kx++) {
              const si = ((y+ky)*w + (x+kx)) * 4;
              rr += s[si]   * k[ki];
              gg += s[si+1] * k[ki];
              bb += s[si+2] * k[ki];
              ki++;
            }
          }
          const idx = (y*w+x)*4;
          o[idx]   = clamp(rr + 128);
          o[idx+1] = clamp(gg + 128);
          o[idx+2] = clamp(bb + 128);
          o[idx+3] = 255;
        }
      }
      ctx.putImageData(out, 0, 0);
      break;
    }

    // ── Thermal: Realistic infrared camera look ──
    case 'thermal': {
      const img = ctx.getImageData(0,0,w,h), d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        // Simulated skin/heat intensity
        const heat = (d[i]*0.35 + d[i+1]*0.50 + d[i+2]*0.15) / 255;
        // Ironbow palette: black→purple→red→orange→yellow→white
        let r, g, b;
        if (heat < 0.15) {
          r = heat/0.15 * 30;  g = 0;  b = heat/0.15 * 60;
        } else if (heat < 0.4) {
          const t = (heat-0.15)/0.25;
          r = 30 + t*180;  g = 0;  b = 60 - t*60;
        } else if (heat < 0.65) {
          const t = (heat-0.4)/0.25;
          r = 210 + t*45;  g = t*180;  b = 0;
        } else if (heat < 0.85) {
          const t = (heat-0.65)/0.2;
          r = 255;  g = 180 + t*75;  b = t*40;
        } else {
          const t = (heat-0.85)/0.15;
          r = 255;  g = 255;  b = 40 + t*215;
        }
        d[i] = clamp(r); d[i+1] = clamp(g); d[i+2] = clamp(b);
      }
      ctx.putImageData(img, 0, 0);
      break;
    }
  }
}

// ── 7. UI ─────────────────────────────────────────────────────
function setEffect(idx) {
  currentEffectIndex = idx;
  effectNameEl.innerText = effectLabels[idx];
  effectBtns.forEach((b,i) => b.classList.toggle('active', i===idx));
}
effectBtns.forEach((btn,i) => {
  btn.addEventListener('click', () => {
    if(autoCycleToggle.checked){autoCycleToggle.checked=false;stopCycle();}
    setEffect(i);
  });
});
autoCycleToggle.addEventListener('change', e => e.target.checked ? startCycle() : stopCycle());
function startCycle(){stopCycle();autoCycleId=setInterval(()=>setEffect((currentEffectIndex+1)%effectModes.length),3000);}
function stopCycle(){if(autoCycleId){clearInterval(autoCycleId);autoCycleId=null;}}

// ── 8. Recording ──────────────────────────────────────────────
function getSupportedMimeType() {
  const types = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/mp4;codecs=h264',
    'video/webm'
  ];
  for (const t of types) {
    if (MediaRecorder.isTypeSupported(t)) return t;
  }
  return '';
}

function startRecording() {
  const recCanvas = document.createElement('canvas');
  recCanvas.width = outputCanvas.width;
  recCanvas.height = outputCanvas.height;
  const recCtx = recCanvas.getContext('2d');

  // Detect camera stream fps if available, default to 60fps
  let targetFps = 60;
  if (videoEl.srcObject) {
    const videoTrack = videoEl.srcObject.getVideoTracks()[0];
    if (videoTrack) {
      const settings = videoTrack.getSettings();
      if (settings.frameRate) targetFps = settings.frameRate;
    }
  }

  const stream = recCanvas.captureStream(targetFps);
  const mimeType = getSupportedMimeType();
  const options = { videoBitsPerSecond: 15000000 }; // 15 Mbps for crisp full resolution
  if (mimeType) options.mimeType = mimeType;

  mediaRecorder = new MediaRecorder(stream, options);
  recordedChunks = [];

  mediaRecorder.ondataavailable = e => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };

  mediaRecorder.onstop = () => {
    const ext = mimeType.includes('mp4') ? 'mp4' : 'webm';
    const blob = new Blob(recordedChunks, { type: mimeType || 'video/webm' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `VisionFX_${Date.now()}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Composite frames in sync with render loop at full resolution
  function compositeFrame() {
    if (!isRecording) return;
    recCtx.drawImage(outputCanvas, 0, 0);
    recCtx.drawImage(overlayCanvas, 0, 0);
    requestAnimationFrame(compositeFrame);
  }

  mediaRecorder.start(1000); // 1-second timeslices for robust chunking
  isRecording = true;
  recordBtn.classList.add('recording');
  recLabel.textContent = 'STOP';
  compositeFrame();
}

function stopRecording() {
  isRecording = false;
  mediaRecorder.stop();
  recordBtn.classList.remove('recording');
  recLabel.textContent = 'REC';
}

recordBtn.addEventListener('click', () => {
  if (isRecording) stopRecording();
  else startRecording();
});

// ── 9. Init ───────────────────────────────────────────────────
async function init() {
  try {
    await setupCamera();
    await createDetector();
    log('Starting render loop…');
    renderFrame();
  } catch (err) {
    log('ERROR: ' + err.message + '\n' + (err.stack||''));
    statusBadge.style.borderColor = '#ff2a85';
    statusText.innerText = '✗ ' + err.message;
    if (videoEl.readyState >= 2) {
      (function fb(){
        outCtx.save(); outCtx.scale(-1,1);
        outCtx.drawImage(videoEl,-outputCanvas.width,0,outputCanvas.width,outputCanvas.height);
        outCtx.restore(); requestAnimationFrame(fb);
      })();
    }
  }
}

init();
