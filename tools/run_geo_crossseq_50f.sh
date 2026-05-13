#!/usr/bin/env bash
set -euo pipefail

SEQ_LIST=(
  uav0000297_00000_v
  uav0000119_02301_v
  uav0000009_03358_v
  uav0000249_02688_v
  uav0000188_00000_v
)

REPORT_ROOT="reports/geo_crossseq_50f"
CONDA="/home/pc1/anaconda3/bin/conda"

mkdir -p "${REPORT_ROOT}/cache/new" "${REPORT_ROOT}/cache/old_rebuilt_default" "${REPORT_ROOT}/logs" "${REPORT_ROOT}/tables"

for seq in "${SEQ_LIST[@]}"; do
  echo "=== ${seq} ==="
  new_cache="${REPORT_ROOT}/cache/new/${seq}"
  old_cache="${REPORT_ROOT}/cache/old_rebuilt_default/${seq}"
  mkdir -p "${new_cache}" "${old_cache}" "${REPORT_ROOT}/logs/${seq}"

  if [[ ! -f "${new_cache}/depth_metadata.json" ]]; then
    "${CONDA}" run -n DUMOT python tools/generate_depth_anything_v2_cache.py \
      --seq "${seq}" --frames 50 --output "${new_cache}" --temporal-ema 0.25 \
      > "${REPORT_ROOT}/logs/${seq}/depth_generation.log" 2>&1
  fi

  rm -rf "${old_cache}/${seq}/depth"
  mkdir -p "${old_cache}/${seq}"
  cp -r "${new_cache}/${seq}/depth" "${old_cache}/${seq}/depth"
  cp "${new_cache}/intrinsics.json" "${old_cache}/intrinsics.json"

  if [[ ! -f "${old_cache}/${seq}/pose/pose_metadata.json" ]]; then
    python tools/generate_pose_cache_cv2.py --seq "${seq}" --frames 50 --cache-root "${old_cache}" \
      > "${REPORT_ROOT}/logs/${seq}/pose_old_default.log" 2>&1
  fi

  "${CONDA}" run -n DAMOT python tools/run_geo_amot_subset.py \
    --seq "${seq}" --max-frames 50 \
    --exp-name "geo_cross50_baseline_${seq}" \
    --log-file "${REPORT_ROOT}/logs/${seq}/baseline.log" \
    > "${REPORT_ROOT}/logs/${seq}/baseline_stdout.log" 2>&1

  "${CONDA}" run -n DAMOT python tools/run_geo_amot_subset.py \
    --seq "${seq}" --max-frames 50 \
    --exp-name "geo_cross50_geo_off_${seq}" \
    --log-file "${REPORT_ROOT}/logs/${seq}/geo_off.log" \
    > "${REPORT_ROOT}/logs/${seq}/geo_off_stdout.log" 2>&1

  "${CONDA}" run -n DAMOT python tools/run_geo_amot_subset.py \
    --seq "${seq}" --max-frames 50 \
    --exp-name "geo_cross50_old_rebuilt_default_${seq}" \
    --use-geo-prior --geo-cache-dir "${old_cache}" --geo-debug \
    --log-file "${REPORT_ROOT}/logs/${seq}/old_rebuilt_default.log" \
    > "${REPORT_ROOT}/logs/${seq}/old_rebuilt_default_stdout.log" 2>&1
done
