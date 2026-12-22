# Structure from Motion from Scratch

[**Open the interactive 3D viewer ↗**](https://bohan-shao.github.io/sfm-from-scratch/) · [Viewer controls and data](#interactive-viewer)

Recover camera trajectories and coloured 3D point clouds from overlapping phone photos or video frames. The pipeline starts with two views, adds cameras with P3P and RANSAC, refines the reconstruction with sparse bundle adjustment, then fuses depth maps from multiple views.

![A hydrant photographed on campus, its sparse reconstruction and its fused dense point cloud](assets/dense_photo2.jpg)

*All 44 views registered. The sparse model contains 57,715 points. Depth fusion recovers 3.44 million points, including detail on the chains and the surrounding grass.*

[Run the synthetic benchmark](#synthetic-benchmark) · [Use your own images](#your-own-images) · [Explore the code](#implementation)

## Interactive viewer

Choose a scene in the [viewer](https://bohan-shao.github.io/sfm-from-scratch/).

- **Fire hydrant** · Switch between sparse and dense reconstruction from 44 poses. Use ↻ to rotate automatically or ⛶ for full screen.
- **Twin tables** · Enable **Compare tracks** in the display panel. Toggle P3P, DLT and EPnP to locate the breaks in the DLT trajectory. P3P drives the perspective preview and timeline. The three clips are ordered from low to high.
- **Room** · Compare the 15 estimated camera centres with synthetic ground truth. Mean position error after similarity alignment was 0.0014 scene units.

The [registration table](results/registration.csv) covers three scenes. [Video tracks](docs/scenes/tables.csv) and [synthetic tracks](docs/scenes/room.csv) contain anonymous frame numbers and aligned coordinates. The [export script](scripts/compare_poses.py) fits a similarity transform to shared registered cameras and uses the P3P viewer frame as the reference. Overlap measures geometric agreement in this frame. It cannot establish absolute campus pose accuracy. Each line connects consecutive registered frames within a clip. The conventional trajectory view connects registered views in order.

Drag to orbit, scroll or pinch to zoom, and Shift-drag to pan. Switch between sparse and dense points, or hide the cameras to inspect the surface. Click a camera, scrub the timeline or press play to see the cloud from each estimated pose.

The main viewport uses an orthographic projection. The selected camera uses its estimated orientation, focal length and image aspect ratio to reproject the points. Gaps are expected in low-texture regions. The three table trajectories have separate colours and no connecting lines between clips. Playback advances through registered views in capture order at a fixed rate.

The browser loads a cropped preview of each reconstruction. Dense clouds are sampled to 320,000 points. **Source points** reports the count before cropping and sampling. The preview contains quantised XYZ positions, RGB colours and normalised poses. Original photos, video and local paths stay out of the web assets.

To serve the included viewer locally, run `python -m http.server 8000 --directory docs` and open [localhost:8000](http://localhost:8000/). To try your own object-centric model, run the following after dense reconstruction and reload the first scene locally.

```bash
uv run python scripts/export_viewer.py outputs/object docs/scenes/hydrant
```

To compare poses in a separate local export, pass the camera file for the reference model and each comparison run in the same image naming convention.

```bash
uv run python scripts/export_viewer.py outputs/p3p docs/scenes/tables --clips
uv run python scripts/compare_poses.py docs/scenes/tables.json outputs/p3p/cameras.json dlt=outputs/dlt/cameras.json epnp=outputs/opencv/cameras.json
```

The hydrant command replaces the first scene's local preview. For multiple clips, use filenames like `c1_00001.jpg` and `c2_00001.jpg` with the `--clips` flag.

## Where the pose solver matters

In three video clips, the camera circles two tables at different heights. When the textured background leaves the frame, most matched 3D points lie on the floor. Six-point DLT becomes ill-conditioned in this geometry. Switching to a calibrated P3P solver raised registration from **67 to 140 of 145 frames** (46.2% to 96.6%), matching OpenCV EPnP.

| Capture | Input views | Six-point DLT | P3P (default) | OpenCV EPnP |
|---|---:|---:|---:|---:|
| Outdoor sculpture | 68 | 65 | 67 | 68 |
| Tables, screenshots | 98 | 44 | 85 | 85 |
| Tables, video frames | 145 | 67 | **140** | 140 |

Each row holds features, matches and thresholds fixed across solvers. The sculpture shows how small the difference can be in a less degenerate scene.

![Recovered camera positions and viewing directions in red, shown in 3D and from the top and side](assets/recon_video.jpg)

*The three rings correspond to the three capture heights. The reconstruction contains 18,288 sparse points with a mean reprojection error of 0.56 px.*

Across eight campus datasets the team registered **576 of 595 images**. Four photo sets used the defaults. Four screenshot and video sets used the [low-texture settings](configs/low_texture.yaml). We selected those settings on the tables scene, so this aggregate includes tuning data. The original captures stay private. The synthetic benchmark below includes its own renderer and ground truth.

## Synthetic benchmark

Install [uv](https://docs.astral.sh/uv/) and run these commands from a shell. The project pins Python 3.12 and includes a dependency lockfile.

```bash
git clone https://github.com/bohan-shao/sfm-from-scratch.git
cd sfm-from-scratch
uv sync --frozen
uv run pytest
uv run python scripts/make_synthetic_scene.py --out data/synthetic
uv run python scripts/run_sfm.py --images data/synthetic/images \
  --out outputs/synthetic --no-cache --dense
uv run python scripts/evaluate_gt.py --cameras outputs/synthetic/cameras.json \
  --gt data/synthetic/gt_cameras.json --dense outputs/synthetic/dense.ply \
  --planes data/synthetic/gt_planes.json --out outputs/synthetic/metrics.json
```

![Synthetic room corner, sparse reconstruction and dense reconstruction](assets/dense_synthetic.jpg)

A reference run with 15 rendered views and seed 0 produced the following results. Evaluation aligns the model to ground truth by a similarity transform. The room spans four scene units. Counts can vary with feature matching and numerical libraries.

| Measurement | Reference run |
|---|---:|
| Registered views | 15 / 15 |
| Mean reprojection error | 0.261 px |
| Mean camera position error | 0.0014 scene units |
| Mean camera rotation error | 0.037° |
| Sparse / dense points | 4,072 / 704,810 |
| Median distance to a ground-truth surface | 0.0067 scene units |
| Points within 1% of scene size | 99.6% |
| Surface completeness at the same tolerance | 99.9% |

## Your own images

Walk around a static object with a fixed zoom and roughly 70–80% overlap. Translation provides the parallax needed for triangulation. Place JPEGs with intact focal-length metadata in `data/object/images/` and run

```bash
uv run python scripts/run_sfm.py --images data/object/images --out outputs/object --dense
```

For video, this example keeps the frame with the highest Laplacian variance in each half-second window. Adjust the 29 mm equivalent focal length in the preset to match your camera and crop. To compare solvers on the same input, run

```bash
uv run python scripts/extract_frames.py --video data/clip.mp4 --out data/clip/images --fps 2
for solver in dlt p3p opencv
do
  uv run python scripts/run_sfm.py --images data/clip/images --out "outputs/$solver" \
    --config configs/low_texture.yaml --set pnp_solver="$solver"
done
```

Compare `summary.num_registered` in each `stats.json`. For a longer sequence, add `matching_mode=sequential` after `--set`. Use `--no-cache` after replacing images under the same filenames. Run `uv run python scripts/densify.py --model outputs/p3p` to densify a saved sparse model.

- **Inspect** camera paths in `reconstruction.png` and pose estimates in `cameras.json`.
- **Open** `scene.ply` (sparse points and cameras) or `dense.ply` in MeshLab or CloudCompare.
- **Diagnose** gaps using `dense_comparison.png`. The texture mask rejects unreliable depths on blank surfaces, so a white tabletop may have holes even when camera poses are accurate.

## Implementation

| Stage | Implementation and dependencies |
|---|---|
| [Features](sfm/features.py) and [matching](sfm/matching.py) | OpenCV SIFT and FLANN, RootSIFT, ratio test and mutual checks |
| [Geometry](sfm/geometry.py) and [RANSAC](sfm/ransac.py) | Normalised eight-point estimation, homography checks, essential matrix decomposition, triangulation, Grunert P3P and six-point DLT in NumPy. OpenCV EPnP is a comparison baseline. |
| [Incremental reconstruction](sfm/reconstruction.py) | Initial pair selection, track building, pose refinement and outlier filtering |
| [Bundle adjustment](sfm/bundle_adjustment.py) | Camera and point residuals, Jacobian sparsity and optional focal refinement with SciPy least squares |
| [Dense stereo](sfm/dense.py) | Pair selection, rectification, OpenCV StereoSGBM disparity, texture filtering, multi-view consistency and voxel fusion |
| [Validation](sfm/evaluation.py) | Pose alignment and dense surface metrics against a [procedurally generated scene](sfm/synthetic.py) |

## Credits

This is a public edition of an NTU AI6121 Computer Vision team project. Bohan Shao worked on the P3P pose solver, sparse bundle adjustment and multi-view depth fusion. Campus experiments and figures are team results.

The team used Claude Code to assist with implementation, testing, dataset preparation, experiments, figures and report drafting. Codex assisted with preparing this public edition and rerunning the synthetic benchmark.
