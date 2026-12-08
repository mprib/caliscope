# Validation

Caliscope v0.12.0 was compared against the Qualisys-aligned reference calibration supplied with the [BioCV Motion Capture Dataset](https://doi.org/10.15125/BATH-01258) (Evans et al., 2024).
This page summarizes how closely Caliscope's board and pose-based calibrations agree with BioCV's reference cameras.
This includes the core camera pose extrinsic calibration, as well as board-free orientation, scaling, and floor-height steps.

!!! note "Manuscript in preparation"
    This page summarizes the primary cohort results.
    A full validation manuscript with protocol details, per-activity breakdowns, and supplementary figures is in preparation.

## Benchmark setup

The comparison used 13 participants from the BioCV dataset recorded with nine synchronized cameras across 116 trials (walking, running, submaximal and maximal countermovement jumping, and hopping).
Each participant's marker-free walk in a straight line through the capture volume supplied the pose-based calibration input, and their marker-wearing walk served as the held-out walking test.

To isolate camera placement from lens calibration and pose-detector noise, all three rigs (BioCV's reference, Caliscope board, and Caliscope pose-based) used BioCV's fixed lens intrinsics.
Participants were tracked using [YOLOX-M](https://github.com/Megvii-BaseDetection/YOLOX) for person detection and bounding boxes (Ge et al., 2021), [ByteTrack](https://github.com/ifzhang/ByteTrack) to join bounding boxes across frames (Zhang et al., 2022), and [RTMPose-m Halpe26](https://github.com/open-mmlab/mmpose) for 2D keypoint detection (Jiang et al., 2023).
Every fourth frame of the original 200 Hz recording was sampled.

Figure 1 shows how the two Caliscope workflows were built and placed into BioCV's coordinate frame:

- **Board calibration** solved for camera poses and metric scale from BioCV's supplied 2D observations of a rigid 9 × 10 circle grid.
  To place compared camera rigs in a common reference frame, triangulated board points from BioCV and Caliscope were aligned via a single rotation and translation.
- **Pose-based calibration** solved for camera poses from one straight-line walk per participant.
  Scale was set from BioCV's longest inter-camera distance, and a single rotation and translation aligned 12 joint trajectories from the BioCV and Caliscope pose-based camera rigs.


![Comparing Caliscope board and pose-based calibration workflows with BioCV](images/validation_calibration_overview.svg)

**Figure 1. How Caliscope's board and pose-based calibrations were built and aligned to BioCV.**
In the board workflow (A), known spacing on BioCV's 9 × 10 circle grid fixes metric scale from supplied 2D board observations, and one rigid transform aligns the triangulated board points to BioCV.
In the pose-based workflow (B), camera poses estimated from one marker-free walk are scaled by BioCV's longest inter-camera distance, and one rigid transform aligns 12 joint trajectories from that walk to BioCV.

## Camera geometry and 3D reconstructed motion

Camera poses tell you where each camera sits and where it points.
What matters for motion analysis is where the body lands in 3D and what angles its joints make, so both are reported below.

Because the pose-based calibration came from a person walking in a straight line down the lab walkway, we report 3D trajectory differences along three fixed room axes: **forward/backward** along that walkway (BioCV Y), **left/right** across it (BioCV X), and **vertical** from the floor (BioCV Z).
Keeping those axes separate prevents errors along the walk direction from hiding in an overall average.

Values in the table are `median [min, max]` of the 13 participant means.
Camera differences were averaged across all nine cameras per participant.
Trajectory offsets cover six bilateral joints (ankle, knee, hip, shoulder, elbow, and wrist), and 3D joint angles were calculated directly between adjacent limb segments (ankle, knee, hip, shoulder, and elbow) on all held-out frames where both calibrations produced a 3D point.

| Difference from BioCV | Board | Pose-based (one walk) |
|---|---:|---:|
| **Camera geometry** | | |
|  Camera centre (mm) | 0.76 [0.29, 1.89] | 29.1 [14.3, 51.5] |
|  Camera orientation (°) | 0.007 [0.003, 0.017] | 0.25 [0.14, 0.44] |
| **3D reconstructed motion (held-out trials, RMS)** | | |
|  Joint trajectory, left/right (mm) | 0.2 [0.1, 0.5] | 1.5 [0.6, 2.6] |
|  Joint trajectory, forward/backward (mm) | 0.7 [0.4, 1.1] | 14.3 [2.6, 20.8] |
|  Joint trajectory, vertical (mm) | 0.2 [0.1, 0.4] | 2.1 [1.1, 3.2] |
|  Joint angle (°) | 0.09 [0.05, 0.13] | 0.18 [0.09, 0.26] |

Board calibration matched BioCV closely: median camera-centre difference was 0.76 mm (largest participant mean 1.89 mm), trajectory medians stayed within 0.7 mm on every axis, and joint angles agreed to 0.09° RMS.

Pose-based calibration from one walk placed cameras a median of 29.1 mm from BioCV, with nearly all of the position error along the forward/backward (walkway) axis.
Across trials and joints, every participant's mean stayed within 0.26° for joint angles and within 3.2 mm left/right and vertically.
Individual activities and joints could be larger (for example, the median ankle angle difference during marker-free running was 0.89° RMS).

On the held-out walk, the forward/backward offset depended on where the person was along the walkway (Figure 2).
Across the 13 participants, the median offset dipped to −15.4 mm near the middle of the walkway and rose to +4.9 mm at the negative end and +10.9 mm at the positive end, while left/right and vertical offsets stayed near zero.
Because nearby landmarks shifted together, body posture and joint angles changed far less than global position.
A potential reason is that one straight walk keeps most 2D keypoints in a narrow corridor along a single axis; wider or multi-directional calibration movements may produce different results.

![Walkway offset across 13 participants](images/validation_walkway_offset.png)

**Figure 2. Board calibration stayed close to BioCV along the walkway, whereas single-walk pose-based calibration shifted positions along the walkway axis (Y) depending on location while keeping body configuration intact.**
(A) Side view of one exemplar walking trial at three instants (#1 to #3), with the dotted line showing the pelvis path and boxes marking the leading foot.
(B) Leading foot at each instant, centred on the BioCV foot.
(C) Signed offset (Caliscope minus BioCV, averaged over 12 joints) across all 13 participants: thin lines are 0.7 m running medians for each participant, bold lines are cohort medians where at least six participants contribute, and circles mark instants #1 to #3 from the exemplar trial.

Lower 2D reprojection error did not mean better 3D camera geometry.
In every activity, pose-based calibration reprojected held-out keypoints 0.13 to 0.33 pixels more closely than BioCV despite its 29.1 mm camera-centre difference.
Reprojection checks how well 3D points project back into the images; verifying 3D rig geometry requires an independent reference.

## Orienting, scaling, and setting floor height without a board

Without a calibration board, a pose-based capture volume has no built-in vertical axis, physical scale, or floor height.
We tested Caliscope's three board-free steps separately on the marker-free walks triangulated directly with BioCV's cameras (`+Z` vertical, `z = 0` at the force plates).
Values below are `mean ± SD` across the 13 participants (Figure 3).

- **Vertical orientation ([GeoCalib](https://github.com/cvg/GeoCalib), Veicht et al., 2025):** Averaging vertical estimates across nine cameras cut mean error 4.5-fold, from 1.23 ± 0.82° per camera (117 camera estimates) to 0.27 ± 0.15° per rig (13 rigs).
- **Scale from measured height:** Summing RTMPose-m (Halpe26) body segments on each complete walking frame and scaling the median to measured height gave a signed scale error of +1.13 ± 0.90% (absolute error 1.18 ± 0.83%).
  Because the summed segments were slightly shorter than measured height, the scaled volume came out about 1% too large on average.
- **Floor height from low keypoints:** Relative to BioCV's force plates (`z = 0`), the lower-1st-percentile keypoint height sat +23.6 ± 5.8 mm above the plates (placing the person too low unless padded upward).
  The single-lowest-point default dipped −16.2 ± 9.9 mm below the plates (lifting the person above the floor when grounded to zero).

In the current scripting API, these steps correspond to `estimate_vertical`, `CaptureVolume.scaled(Stature(...))`, and `grounded(mode=...)`.

![Board-free orienting, scaling, and ground-plane estimation across 13 participants](images/validation_world_frame.png)

**Figure 3. Averaging GeoCalib vertical estimates across nine cameras reduced mean vertical error to 0.27°, whereas height-based scaling (+1.13%) and lower-1st-percentile floor estimation (+23.6 mm) showed systematic offsets.**
(A) Illustration of the board-free workflow on one exemplar walk.
(B to D) Independent benchmarks of each step on BioCV-triangulated walks: (B) single-camera versus nine-camera vertical error, (C) height-based scale error, and (D) lower-1st-percentile floor height relative to the force plates.
Boxes show interquartile range and median, whiskers span min to max, dots show individual estimates, and labels report `mean ± SD`.

## Upstream models and licenses

Caliscope itself is licensed under [BSD 2-Clause](https://opensource.org/license/bsd-2-clause/).
Figures on this page are derived from the BioCV dataset (Evans et al., 2024) and fall outside the BSD-2-Clause code license.
Optional models downloaded on first use (YOLOX, RTMPose, and GeoCalib) carry their own upstream licenses.
Caliscope implements ByteTrack locally and lists its upstream license for attribution.

| Tool / model | Role in benchmark | Upstream license |
|---|---|---|
| [YOLOX-M](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii) | Person detection | [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) |
| [ByteTrack](https://github.com/ifzhang/ByteTrack) (algorithm) | Single-camera track association | [MIT](https://github.com/ifzhang/ByteTrack/blob/main/LICENSE) |
| [RTMPose-m Halpe26](https://github.com/open-mmlab/mmpose) (OpenMMLab MMPose) | 2D pose estimation | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) |
| [GeoCalib](https://github.com/cvg/GeoCalib) (ETH Zurich CVG) | Single-image vertical estimation | [Apache-2.0](https://github.com/cvg/GeoCalib/blob/main/LICENSE) |

## References

- Evans, M., Needham, L., Wade, L., Parsons, M., Colyer, S., McGuigan, P., Bilzon, J., & Cosker, D. (2024). Synchronised video, motion capture and force plate dataset for validating markerless human movement analysis. *Scientific Data*, 11(1), 1300. [https://doi.org/10.1038/s41597-024-04077-3](https://doi.org/10.1038/s41597-024-04077-3) (Dataset record: [https://doi.org/10.15125/BATH-01258](https://doi.org/10.15125/BATH-01258))
- Ge, Z., Liu, S., Wang, F., Li, Z., & Sun, J. (2021). YOLOX: Exceeding YOLO Series in 2021. *arXiv:2107.08430*. [https://doi.org/10.48550/arXiv.2107.08430](https://doi.org/10.48550/arXiv.2107.08430)
- Jiang, T., Lu, P., Zhang, L., Ma, N., Han, R., Lyu, C., Li, Y., & Chen, K. (2023). RTMPose: Real-Time Multi-Person Pose Estimation Based on MMPose. *arXiv:2303.07399*. [https://doi.org/10.48550/arXiv.2303.07399](https://doi.org/10.48550/arXiv.2303.07399)
- Veicht, A., Sarlin, P.-E., Lindenberger, P., & Pollefeys, M. (2025). GeoCalib: Learning Single-Image Calibration with Geometric Optimization. In *Computer Vision - ECCV 2024* (pp. 1–20). Springer. [https://doi.org/10.1007/978-3-031-73661-2_1](https://doi.org/10.1007/978-3-031-73661-2_1)
- Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. In *Computer Vision - ECCV 2022* (pp. 1–21). Springer. [https://doi.org/10.1007/978-3-031-20047-2_1](https://doi.org/10.1007/978-3-031-20047-2_1)
