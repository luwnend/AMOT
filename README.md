# AMOT
> Official code for multi-object tracker AMOT, AAAI, 2026
> 
![](readme/MOT.png)
> [**Tracking the Unstable: Appearance-Guided Motion Modeling for Robust Multi-Object Tracking in UAV-Captured Videos**](https://arxiv.org/abs/2508.01730),            
> Jianbo Ma, Hui Luo, Qi Chen, Yuankai Qi, Yumei Sun, Amin Beheshti, Jianlin Zhang, Ming-Hsuan Yang

## 💁 Get Started

### Environment preparation

> git clone https://github.com/ydhcg-BoBo/AMOT.git

> You can follow our [STCMOT](https://github.com/ydhcg-BoBo/STCMOT) to install the environment and prepare the datasets.


### Trained Models
| Dataset    | Link                                                                                    |
|------------|-----------------------------------------------------------------------------------------|
| Visdrone   | [BaiduDrive](https://pan.baidu.com/s/1BjGru5Xoi8tuejdG8VsnMw?pwd=2026) (password: 2026) |
| UAVDT      | [BaiduDrive](https://pan.baidu.com/s/1WX2zLrNSTRlekhWUhcJLQw?pwd=2026) (password: 2026) |
| VT-MOT-UAV | [BaiduDrive](https://pan.baidu.com/s/1FcPbXRnFAiNAc-oY2m1a3g?pwd=2026 ) (password: 2026) |
* VT-MOT-UAV is a subdata of [VTMOT](https://github.com/wqw123wqw/PFTrack)

### Test
```
cd src
Run python track_AMOT.py
```

### Geo-AMOT v1

Geo-AMOT v1 adds an optional training-free geometry-aware motion prior. It is
disabled by default; running `python track_AMOT.py` keeps the original AMOT
tracking path.

The geometry cache contract is documented in
[`docs/geo_amot_v1.md`](docs/geo_amot_v1.md). In short, pose files must store
`T_prev_to_curr`, a 4x4 transform that maps previous-camera 3D points into the
current camera coordinate system:

```
X_curr = T_prev_to_curr @ X_prev
```

Depth maps are read from offline cache files. The default anchor is bbox
bottom-center, and depth is sampled by bottom strip median rather than full-box
mean. If depth, pose, intrinsics, or projection reliability checks fail,
Geo-AMOT falls back to the original AMOT Kalman prior.

Example:

```
cd src
python track_AMOT.py --use_geo_prior --geo_cache_dir ../geo_cache --geo_intrinsics_file ../geo_cache/intrinsics.json
```

Create a minimal dummy cache and run first-stage smoke checks:

```
cd /home/pc1/AMOT/AMOT
/home/pc1/anaconda3/bin/conda run -n DAMOT python tools/create_dummy_geo_cache.py --output geo_cache_dummy --seq uav0000009_03358_v
/home/pc1/anaconda3/bin/conda run -n DAMOT python tools/smoke_geo_amot_v1.py --keep-cache
```

Recommended experiment order:

```
1. baseline: original AMOT, no --use_geo_prior
2. geo off same path: keep the code changes but leave --use_geo_prior disabled
3. geo on + empty cache: verify fallback behavior
4. geo on + dummy cache: verify cache and geometry path
5. geo on + real cache: run the actual Geo-AMOT experiment
```

## 📚 Citation
>If you find this code useful, please star the project and consider citing:
```bibtex
@article{ma2025tracking,
  title={Tracking the Unstable: Appearance-Guided Motion Modeling for Robust Multi-Object Tracking in UAV-Captured Videos},
  author={Ma, Jianbo and Luo, Hui and Chen, Qi and Qi, Yuankai and Sun, Yumei and Beheshti, Amin and Zhang, Jianlin and Yang, Ming-Hsuan},
  journal={arXiv preprint arXiv:2508.01730},
  year={2025}
}
```

## 🙏 Acknowledgement
A large part of the code is borrowed from [Fairmot](https://github.com/ifzhang/FairMOT) and [STCMOT](https://github.com/ydhcg-BoBo/STCMOT).
Thanks for their wonderful works.

>If you have any questions related to the paper and the code please contact me.
> 
