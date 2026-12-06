# Forma3D Studio

**Image-to-3D & Multi-View 3D Reconstruction Studio** built with React, Three.js, local neural background segmentation (`RMBG-1.4`), depth estimation (`Depth-Anything-V2`), and a combined **Kaggle Free GPU (30 hrs/week NVIDIA T4×2) + Hugging Face GPU** native `.glb` pipeline.

---

## Visual Pipeline: Raw Photo → Background Removed & Cropped → Interactive 3D (`.glb` / `.stl`)

Forma3D Studio runs local foreground isolation (`RMBG-1.4`) at **$0 API cost** before routing clean cutouts to your free **Kaggle T4×2 + Hugging Face GPU** cluster (or built-in 3D reconstruction engines) to produce watertight, textured 3D meshes.

| Background Removed & Cropped Cutout (`RMBG-1.4`) |
| :---: |
| <img src="docs/images/urban_reign_cutout.png" alt="Background removed and tightly cropped Urban Reign characters" width="380" /> |
| *Wallpaper background, sidebar text, watermark, and edge color spill automatically removed and centered.* |

## Quality Target: Meshy.ai Reference Gallery

These are screenshots of what a production image-to-3D agent (Meshy.ai) produces from the same *Urban Reign* duo image. Meshy's agent splits the two characters, redraws each one as a complete full-body figure on a clean background, then generates one textured 3D model per character (about 1.3M faces with PBR maps). Forma3D Studio is measured against these results.

### Textured models (PBR)

| Woman: Shun Ying Lee | | |
| :---: | :---: | :---: |
| <img src="docs/reference/meshy/01_woman_front_textured.jpg" width="240" /> | <img src="docs/reference/meshy/02_woman_side_textured.jpg" width="240" /> | <img src="docs/reference/meshy/03_woman_back_textured.jpg" width="240" /> |
| *Front* | *Side* | *Back* |

| Man: Brad Hawk | | |
| :---: | :---: | :---: |
| <img src="docs/reference/meshy/04_man_front_textured.jpg" width="240" /> | <img src="docs/reference/meshy/05_man_side_textured.jpg" width="240" /> | <img src="docs/reference/meshy/06_man_back_textured.jpg" width="240" /> |
| *Front* | *Side* | *Back* |

### Untextured clay mesh (1,312,254 faces)

| Clay side view | Clay angled view |
| :---: | :---: |
| <img src="docs/reference/meshy/07_man_clay_side.jpg" width="300" /> | <img src="docs/reference/meshy/08_man_clay_angle.jpg" width="300" /> |

> These are 2D screenshots used as a visual benchmark. They are not interactive 3D files.

---

### View & Download the Real 3D Model Directly on GitHub

GitHub natively renders `.stl` files in an **interactive, rotatable 3D viewer** right in your browser, and ships the full binary `.glb` for Blender, Unity, Unreal Engine, and web viewers:

- **Interactive 3D View on GitHub (`.stl`):** [`docs/models/urban_reign_fighters.stl`](docs/models/urban_reign_fighters.stl) *(click to orbit, pan, and zoom in GitHub's built-in 3D viewer)*
- **Binary PBR 3D Asset (`.glb`):** [`docs/models/urban_reign_fighters.glb`](docs/models/urban_reign_fighters.glb) *(glTF 2.0 binary mesh)*

> **Note on `.glb` vs `.stl` in GitHub:** GitHub's native markdown preview supports interactive 3D rendering for `.stl` files (click the `.stl` link above to rotate the mesh directly inside GitHub), while `.glb` files are downloadable and openable in Forma3D Studio's **Import `.GLB`** button, Blender, or any glTF 2.0 viewer.

---

## Architecture & Combined Free GPU Cluster

```mermaid
flowchart LR
    A[Raw Input Image] --> B[Local RMBG-1.4 Cutout & Auto-Crop<br/>$0 API Cost]
    B --> C{3D Engine Router}
    C -->|Priority 1: Free 30h/wk| D[Kaggle GPU T4x2 Worker<br/>Hunyuan3D-2 Native .GLB]
    C -->|Priority 2: Free ZeroGPU| E[Hugging Face GPU Spaces<br/>TRELLIS / TripoSG / Hunyuan3D-2.1]
    C -->|Optional Dedicated| F[Tripo3D v3 / Fal.ai Hunyuan3D]
    C -->|Offline Local| G[4-View Neural SDF + PBR Studio]
    D & E & F & G --> H[Three.js Interactive Studio<br/>PBR · Segment · Retopo · UV · Rig · Export GLB/STL/OBJ]
```

---

## Key Capabilities

- **Zero-Cost Local Cutout & Crop:** Server-side `briaai/RMBG-1.4` removes complex backgrounds and crops subjects cleanly without spending Gemini or third-party API credits.
- **Combined Kaggle + Hugging Face GPU Broker:** Automatically routes native `.glb` generation across your free **Kaggle NVIDIA T4×2 (30 hrs/week)** notebook worker and **Hugging Face GPU Spaces** (`TRELLIS`, `TripoSG`, `Hunyuan3D-2.1`).
- **One-Click Kaggle Worker Notebook:** Downloadable directly from the app (`GET /api/kaggle-worker/notebook`) or included in [`kaggle/forma3d_kaggle_gpu_worker.ipynb`](kaggle/forma3d_kaggle_gpu_worker.ipynb).
- **Full WebGL 3D Inspection Suite:** PBR / Clay / Normal / Wireframe / Topology shading, X/Y/Z Move-Rotate-Scale transform gizmos, per-part hierarchy solo/hide/material editor, smart UV viewer, retopology & printability checks, and `.GLB` / `.STL` / `.OBJ` / `.PNG` export.

---

## Environment Variables

Configure these in **Settings > Secrets** (or a local `.env` file based on [`.env.example`](.env.example); never commit `.env`):

| Variable | Required | Purpose |
| :--- | :---: | :--- |
| `GEMINI_API_KEY` | Optional | Multimodal vision analysis & explicit 4-view turnaround synthesis (`$0` by default unless triggered). |
| `KAGGLE_3D_URL` | Recommended (Free) | Live `https://xxxx.trycloudflare.com` HTTPS tunnel URL printed by your running Kaggle GPU worker notebook. |
| `KAGGLE_3D_TOKEN` | Optional | Shared bearer token if you set `KAGGLE_3D_TOKEN` inside your Kaggle notebook secrets. |
| `HF_TOKEN` | Recommended (Free) | Hugging Face token for TRELLIS, TripoSG, and Hunyuan3D-2.1 GPU Spaces. |
| `TRIPO_API_KEY` | Optional (Paid) | Official Tripo3D v3.1 API key for dedicated high-throughput native `.glb` generation. |
| `FAL_KEY` | Optional (Paid) | Fal.ai API key for hosted Hunyuan3D-2 queue jobs. |
| `APP_URL` | Auto | Deployment URL injected at runtime. |

---

## Quick Start

### 1. Run Locally

```bash
npm install
cp .env.example .env
npm run dev
```

Open `http://localhost:3000`.

### 2. Activate Your Free Kaggle GPU Worker (30 hrs/week NVIDIA T4×2)

1. Open the included notebook [`kaggle/forma3d_kaggle_gpu_worker.ipynb`](kaggle/forma3d_kaggle_gpu_worker.ipynb) (or your pushed Kaggle kernel) in Kaggle.
2. In Kaggle **Session options**, enable **Accelerator: GPU T4 x2** and **Internet: On**.
3. Run all cells in an interactive session and copy the printed tunnel URL:
   ```text
   FORMA3D KAGGLE_3D_URL READY: https://xxxx-xxxx.trycloudflare.com
   ```
4. Set that `https://xxxx-xxxx.trycloudflare.com` URL as `KAGGLE_3D_URL` in **Settings > Secrets** (or `.env`) and restart the server.

---

## License

See [`LICENSE`](LICENSE).
