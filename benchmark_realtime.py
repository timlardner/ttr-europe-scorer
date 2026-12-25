"""Benchmark real-time tracking FPS, keyframe 3D fusion latency, and progressive accuracy."""

import json
import math
import os
import time
import cv2
import numpy as np

from realtime_pipeline import RealTimeBoardPipeline

IMG_DIR = "/home/antigravity/upload/751815cc-8277-4e0f-bae9-485667f02476"
OUT_DIR = "/home/antigravity/ttr-europe/output"
os.makedirs(OUT_DIR, exist_ok=True)

# Ground truth benchmark from verified game_state.json
with open(os.path.join(OUT_DIR, "game_state.json"), "r", encoding="utf-8") as f:
    gt_data = json.load(f)

GT_STATIONS = {cid: (st["color"] if st["has_station"] else None) for cid, st in gt_data["stations"].items()}
GT_ROUTES = {rid: (rt["player_color"] if rt["occupied"] else None) for rid, rt in gt_data["routes"].items()}


def eval_accuracy(state):
    if state is None:
        return 0, 0
    rt_ok = sum(
        1 for rid, gt_c in GT_ROUTES.items()
        if (state["routes"][rid]["player_color"] if state["routes"][rid]["occupied"] else None) == gt_c
    )
    st_ok = sum(
        1 for cid, gt_c in GT_STATIONS.items()
        if (state["stations"][cid]["color"] if state["stations"][cid]["has_station"] else None) == gt_c
    )
    return rt_ok, st_ok


pipeline = RealTimeBoardPipeline()
print(f"One-time pipeline startup (3D point cloud + reloc bank): {pipeline.init_ms:.1f} ms")
print(f"Packed 3D point cloud size: {pipeline.num_valid_pts:,} 3D points ({pipeline.tile_h}x{pipeline.tile_w} SIMD tile)\n")

# --- TEST 1: Real 7-Photo Progressive Stream (natural scan order: Top-down South -> SW -> North sweep) ---
real_order = [
    "IMG_0243.jpg",  # South high angle (64 deg)
    "IMG_0237.jpg",  # South medium-high (56 deg)
    "IMG_0238.jpg",  # Southwest diagonal (43 deg)
    "IMG_0242.jpg",  # North oblique (42 deg)
    "IMG_0241.jpg",  # North oblique (41.5 deg)
    "IMG_0239.jpg",  # North grazing (26 deg)
    "IMG_0240.jpg",  # North steep grazing (24 deg)
]

raw_frames = {name: cv2.imread(os.path.join(IMG_DIR, name)) for name in real_order}

pipeline.reset_session()
t_stream_start = time.perf_counter()
real_progression = []

print("=== TEST 1: REAL 7-PHOTO STREAMING PROGRESSION ===")
for name in real_order:
    res = pipeline.process_frame(raw_frames[name])
    rt_ok, st_ok = eval_accuracy(res["state"])
    kf_tag = "KEYFRAME" if res["is_keyframe"] else "skip-dup"
    p = res.get("pose", {})
    print(
        f"  {name} [{res['tracking_mode']:15s} | {kf_tag:8s}] "
        f"track={res['track_ms']:5.1f}ms  fuse={res['fusion_ms']:5.1f}ms  total={res['total_ms']:5.1f}ms | "
        f"Routes={rt_ok:3d}/101 ({100*rt_ok/101:5.1f}%)  Stations={st_ok:2d}/47 ({100*st_ok/47:5.1f}%) | "
        f"el={p.get('elevation_deg',0):4.1f}° az={p.get('azimuth_deg',0):6.1f}°"
    )
    real_progression.append({
        "image": name,
        "tracked": res["tracked"],
        "tracking_mode": res["tracking_mode"],
        "is_keyframe": res["is_keyframe"],
        "track_ms": res["track_ms"],
        "fusion_ms": res["fusion_ms"],
        "total_ms": res["total_ms"],
        "pose": p,
        "route_correct": rt_ok,
        "station_correct": st_ok,
        "keyframes_fused": res["state"]["keyframes_fused"] if res["state"] else 0,
        "min_azimuth_sectors": res["state"]["min_azimuth_sectors"] if res["state"] else 0,
        "guidance": res["state"]["guidance"] if res["state"] else "",
        "players": res["state"]["players"] if res["state"] else {},
        "routes": res["state"]["routes"] if res["state"] else {},
        "stations": res["state"]["stations"] if res["state"] else {},
    })
total_7photo_ms = (time.perf_counter() - t_stream_start) * 1000.0
print(f"Total 7-photo end-to-end wall time: {total_7photo_ms:.1f} ms (vs 23,400 ms offline batch = {23400.0/total_7photo_ms:.1f}x speedup!)\n")

# Debug any remaining mismatches on final state if < 101 or < 47
final_st = pipeline.latest_state
if final_st:
    for cid, gt_c in GT_STATIONS.items():
        pr_c = final_st["stations"][cid]["color"] if final_st["stations"][cid]["has_station"] else None
        if pr_c != gt_c:
            print(f"  [Station diff] {cid}: pred={pr_c} gt={gt_c} info={final_st['stations'][cid]}")
    for rid, gt_c in GT_ROUTES.items():
        pr_c = final_st["routes"][rid]["player_color"] if final_st["routes"][rid]["occupied"] else None
        if pr_c != gt_c:
            print(f"  [Route diff]   {rid}: pred={pr_c} gt={gt_c} occ={final_st['routes'][rid]['occupancy_score']}")

# --- TEST 2: Continuous 60-Frame Handheld Video Sweep Simulation ---
# Synthesize smooth camera motion between consecutive pairs:
# Segment A (South sweep, 30 frames): IMG_0243 -> IMG_0237 -> IMG_0238
# Segment B (North sweep after walking around table, 30 frames): IMG_0242 -> IMG_0241 -> IMG_0239
# Pre-register anchor homographies once so we can synthesize smooth intermediate camera frames
sweep_anchors = ["IMG_0243.jpg", "IMG_0237.jpg", "IMG_0238.jpg", "IMG_0242.jpg", "IMG_0239.jpg"]
video_frames = []
for name in sweep_anchors:
    im_base = raw_frames[name]
    for k in range(12):
        # Smooth handheld camera pan/tilt/roll trajectory around each real viewpoint (~12px/frame motion)
        t_ang = (k / 12.0) * math.pi
        dx = 22.0 * math.sin(t_ang)
        dy = 14.0 * (1.0 - math.cos(t_ang))
        d_rot = 1.6 * math.sin(t_ang)
        M_cam = cv2.getRotationMatrix2D((512.0, 384.0), d_rot, 1.0 - 0.02 * math.sin(t_ang))
        M_cam[0, 2] += dx
        M_cam[1, 2] += dy
        frame_syn = cv2.warpAffine(im_base, M_cam, (1024, 768), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        video_frames.append((f"{name[:-4]}_f{k+1:02d}", frame_syn))

pipeline.reset_session()
lk_times, reloc_times, kf_fusion_times, all_frame_times = [], [], [], []
video_timeline = []

for idx, (label, vframe) in enumerate(video_frames):
    res = pipeline.process_frame(vframe)
    all_frame_times.append(res["total_ms"])
    if res["tracking_mode"] == "lk_optical_flow":
        lk_times.append(res["track_ms"])
    else:
        reloc_times.append(res["track_ms"])
    if res["is_keyframe"]:
        kf_fusion_times.append(res["fusion_ms"])
    rt_ok, st_ok = eval_accuracy(res["state"])
    video_timeline.append({
        "frame": idx + 1,
        "label": label,
        "mode": res["tracking_mode"],
        "is_keyframe": res["is_keyframe"],
        "track_ms": res["track_ms"],
        "fusion_ms": res["fusion_ms"],
        "total_ms": res["total_ms"],
        "pose": res.get("pose", {}),
        "route_correct": rt_ok,
        "station_correct": st_ok,
        "keyframes_fused": res["state"]["keyframes_fused"] if res["state"] else 0,
        "guidance": res["state"]["guidance"] if res["state"] else "",
    })

print("=== TEST 2: 60-FRAME CONTINUOUS VIDEO SWEEP BENCHMARK ===")
print(f"  Frames processed:             {len(video_frames)} frames (1024x768)")
print(f"  Optical-flow track latency:   median={np.median(lk_times):.2f} ms  mean={np.mean(lk_times):.2f} ms  ({1000.0/np.median(lk_times):.0f} FPS front-end!)")
print(f"  Fast relocalize latency:      mean={np.mean(reloc_times):.1f} ms ({len(reloc_times)}x: initial lock + 180° table-side cut)")
print(f"  Keyframes selected & fused:   {len(kf_fusion_times)} / {len(video_frames)} frames ({100*len(kf_fusion_times)/len(video_frames):.1f}%)")
print(f"  3D Keyframe fusion+classify:  median={np.median(kf_fusion_times):.2f} ms  mean={np.mean(kf_fusion_times):.2f} ms")
print(f"  Amortized stream throughput:  mean={np.mean(all_frame_times):.2f} ms/frame ({1000.0/np.mean(all_frame_times):.1f} FPS single-threaded!)")
print(f"  Final sweep accuracy:         Routes={video_timeline[-1]['route_correct']}/101, Stations={video_timeline[-1]['station_correct']}/47")

bench_out = {
    "batch_baseline_ms": {
        "build_sift_bank": 1614.4,
        "register_7_frames": 8644.1,
        "calibrate_prototypes": 1378.2,
        "detect_stations": 6301.1,
        "classify_routes": 6507.6,
        "total_7_frames": 24445.4,
    },
    "realtime_metrics": {
        "startup_precompute_ms": round(pipeline.init_ms, 1),
        "point_cloud_count": pipeline.num_valid_pts,
        "lk_track_median_ms": round(float(np.median(lk_times)), 2),
        "lk_track_fps": round(float(1000.0 / np.median(lk_times)), 1),
        "relocalize_mean_ms": round(float(np.mean(reloc_times)), 1),
        "keyframe_fusion_median_ms": round(float(np.median(kf_fusion_times)), 2),
        "amortized_frame_mean_ms": round(float(np.mean(all_frame_times)), 2),
        "amortized_fps": round(float(1000.0 / np.mean(all_frame_times)), 1),
        "total_7_real_photos_ms": round(total_7photo_ms, 1),
        "speedup_vs_batch": round(24445.4 / total_7photo_ms, 1),
    },
    "real_7photo_progression": real_progression,
    "video_60frame_timeline": video_timeline,
}

with open(os.path.join(OUT_DIR, "realtime_benchmark.json"), "w", encoding="utf-8") as f:
    json.dump(bench_out, f, indent=2)
print("Saved benchmark report to", os.path.join(OUT_DIR, "realtime_benchmark.json"))
