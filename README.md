# ⚡ VisionFX — Real-Time 4-Point Finger Quadrilateral Shader Studio

VisionFX is a dynamic, browser-based computer vision web application that tracks your fingers in real-time to create a floating quadrilateral lens. Visual effects and shaders are rendered strictly **inside** the dynamic area covered by your 4 fingertips, leaving the surrounding camera background completely normal.

![VisionFX Tech Stack](https://img.shields.io/badge/Tech--Stack-HTML5%20%7C%20Canvas%20%7C%20TensorFlow.js%20%7C%20MediaPipe-cyan)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## ✨ Features

- 🖐️ **4-Point Finger Tracking Engine**: Tracks the **Thumb Tip (Landmark 4)** and **Index Tip (Landmark 8)** across **both hands** in real-time.
- 📐 **Non-Self-Intersecting Quadrilateral Math**: Orders tracked points clockwise around their dynamic centroid using trigonometric sorting (`Math.atan2`).
- 🎯 **Localized Quadrilateral Masking**: Canvas clipping isolates visual effects exclusively inside your finger polygon. As your fingers move or spread, the effect area dynamically resizes.
- 🤌 **Pinch-to-Switch Gesture Control**: Bring all 4 fingertips together (reducing quad area to ~0) to instantly cycle to the next shader effect.
- 🪞 **Natural Mirror Mode**: Horizontally flipped camera feed so movements match real-world mirror intuition seamlessly.
- 🎥 **Ultra-HD Recording Studio**: Record live footage at full camera resolution & native FPS (up to 1080p @ 60 FPS / 15 Mbps VP9) with auto-download.
- 🎨 **10 Custom Visual Shader Modes**:
  1. **RGB**: Clean camera feed
  2. **Sharp Contrast**: Aggressive S-curve contrast boost
  3. **Noir**: Deep atmospheric monochrome with crushed blacks
  4. **Night Vision**: Green phosphor glow with animated static noise & CRT scanlines
  5. **Sepia**: Vintage warm color matrix
  6. **Cyberpunk**: Saturation-boosted neon cyan/magenta hue split
  7. **RGB Glitch**: Horizontal channel-shifting 3D chromatic aberration
  8. **Posterize**: 5-level color quantization (comic/pop-art style)
  9. **Emboss**: 3x3 convolution edge carving matrix
  10. **Thermal**: Ironbow heat-map simulation

---

## 🚀 Quick Start (Local Setup)

No heavy installation or dependencies required! You can run VisionFX locally using any static web server:

### Option 1: Using `npx http-server` (Recommended)
```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/VisionFX.git
cd VisionFX

# 2. Start a local server
npx http-server ./ -p 8080
```
Then open your browser and navigate to: `http://localhost:8080`

### Option 2: Using VS Code Live Server
Simply open the project folder in VS Code and click **"Go Live"** using the Live Server extension.

---

## 🎮 How to Use

1. **Allow Camera Access**: When prompted by your browser, grant camera permissions.
2. **Form the Quadrilateral**: Hold **both hands** in front of the camera with your **thumb and index fingers** extended.
3. **Control the Effect Area**: Move your hands apart or closer — the shader effect automatically scales to fit your finger boundary.
4. **Switch Modes via Gesture**: Bring all 4 fingertips together into a single pinch point to cycle through shader modes without touching your mouse!
5. **Record Video**: Click the **REC** button in the top right header to start recording high-quality WebM/MP4 footage. Click **STOP** to download the video.

---

## 🛠️ Built With

- **HTML5 Canvas API** (`2D Context`, `clip()`, `captureStream()`)
- **TensorFlow.js & MediaPipe Hands** (`@tensorflow-models/hand-pose-detection` with MediaPipe runtime)
- **Modern JavaScript (ES6+)** & **Vanilla CSS3**

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
