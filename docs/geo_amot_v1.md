# Geo-AMOT v1 Cache Contract

Geo-AMOT v1 is a training-free geometry-aware motion prior for AMOT. It does
not run a depth model or pose estimator inside the tracker. Depth, pose, and
camera intrinsics are read from an offline cache.

## Coordinate Convention

Pose files store `T_prev_to_curr`.

`T_prev_to_curr` is a 4x4 homogeneous transform that maps a 3D point from the
previous camera coordinate system into the current camera coordinate system:

```text
X_curr = T_prev_to_curr @ X_prev
```

Camera coordinates follow the usual pinhole convention used by the projection
equations in this repository:

```text
x right, y down, z forward
```

If your pose estimator outputs `T_curr_to_prev`, invert it before writing the
cache.

## Intrinsics Format

The preferred file is JSON:

```json
{
  "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
}
```

Per-sequence intrinsics are also supported:

```json
{
  "sequences": {
    "uav0000009_03358_v": {
      "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    }
  }
}
```

A plain text file containing 9 numbers or a 3x3 matrix is also accepted.

If no intrinsics file is found and `--geo_allow_approx_intrinsics` is enabled,
Geo-AMOT uses an approximate pinhole camera:

```text
fx = fy = max(image_width, image_height)
cx = image_width / 2
cy = image_height / 2
```

## Cache Layout

The default cache layout is:

```text
geo_cache/
  intrinsics.json
  <sequence_name>/
    depth/
      0000001.npy
      0000002.npy
    pose/
      rel_0000001_0000002.txt
      rel_0000002_0000003.txt
```

A minimal dummy cache can be generated without any depth model:

```bash
cd /home/pc1/AMOT/AMOT
/home/pc1/anaconda3/bin/conda run -n DAMOT python tools/create_dummy_geo_cache.py \
  --output geo_cache_dummy \
  --seq uav0000009_03358_v
```

The generated tree is:

```text
geo_cache_dummy/
  intrinsics.json
  uav0000009_03358_v/
    depth/
      0000001.npy
      0000002.npy
    pose/
      rel_0000001_0000002.txt
```

Depth files are 2D arrays in image pixel coordinates. Values are metric or
relative depth along the camera z axis. The first version only uses local
relative motion and reliability checks, so absolute metric scale is helpful but
not mandatory if the pose translation scale is consistent.

Pose text files contain either 16 numbers or a 4x4 matrix representing
`T_prev_to_curr`.

JSON pose files are accepted when they contain one of these fields:

```json
{
  "T_prev_to_curr": [[...], [...], [...], [...]],
  "quality": 1.0
}
```

or:

```json
{
  "T": [[...], [...], [...], [...]],
  "quality": 1.0
}
```

`quality` is optional. Missing quality defaults to 1.0.

## Anchor And Depth Sampling

Geo-AMOT v1 uses bottom-center as the primary anchor:

```text
u = x + w / 2
v = y + h
```

Depth is sampled with bottom strip median, not full-box mean. The default strip
uses the lower 20% of the bounding box and the middle 50% of the box width.

If bottom strip depth is invalid, Geo-AMOT may fall back to a small center patch
or a per-track depth EMA. Bbox center is never the default primary anchor.

## Fallback

The tracker must not fail because geometry is unavailable. If depth, pose,
intrinsics, projection, or reliability checks fail, Geo-AMOT marks the geometry
prior invalid and the association falls back to the original AMOT Kalman prior.

## Smoke Test

Run the first-stage verification without full detector inference:

```bash
cd /home/pc1/AMOT/AMOT
/home/pc1/anaconda3/bin/conda run -n DAMOT python tools/smoke_geo_amot_v1.py --keep-cache
```

The smoke test checks:

```text
A. Geo prior off: original AMOT IoU path is unchanged.
B. Geo prior on + missing cache: no crash, fallback to B_kf.
C. Geo prior on + dummy cache: GeoCacheReader and GeometryMotionPrior are called.
D. Geo prior on + abnormal depth/pose: reliability rejects geometry, fallback to B_kf.
```

Recommended experiment order:

```text
1. baseline: original AMOT, no --use_geo_prior
2. geo off same path: keep the code changes but leave --use_geo_prior disabled
3. geo on + empty cache: verify fallback behavior
4. geo on + dummy cache: verify cache and geometry path
5. geo on + real cache: run the actual Geo-AMOT experiment
```
