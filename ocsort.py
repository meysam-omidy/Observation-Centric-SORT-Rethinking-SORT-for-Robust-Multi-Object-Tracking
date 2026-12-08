from track import Track
from track_state import TrackState, StateUnconfirmed, StateTracking, StateLost, StateDeleted
from utils import (
    select_indices, batch_iou, batch_speed_direction, assignment, compute_motion_features,
    compute_adaptive_kalman_features, compute_detection_context, get_dict_item,
    tlbr_to_z, BBOX, DETECTION_CONTEXT_DIM, ADAPTIVE_KALMAN_FEATURE_DIM,
)
from kalman_filter import learned_measurement_noise_matrix
from pydantic import BaseModel, Field
from motion_predictor import MotionPredictorConfig, MotionPredictorEngine
from association_model import AssociationScorerEngine, build_pair_features
from typing import Literal
import numpy as np
import logging

class OCSORTTrackerConfig(BaseModel):
    max_age : int = 30
    update_window_start : int = 20
    update_window_end : int = 50
    min_box_area : int = 100
    max_aspect_ratio : float = 1.6
    delta_t : int = 3
    high_score_det_threshold : float = 0.6
    low_score_det_threshold : float = 0.1
    init_track_score_threshold : float = 0.6
    match_high_score_dets_with_confirmed_trks_threshold : float = 0.2
    match_low_score_dets_with_confirmed_trks_threshold : float = 0.5
    match_remained_high_score_dets_with_unconfirmed_trks_threshold : float = 0.3
    association_iou_coefficient : float = 1
    association_speed_direction_coefficient : float = 0.2
    # Compatibility mode for results produced before invalid IoU pairs were
    # masked before Hungarian assignment. It is intentionally opt-in: the
    # legacy path assigns on the raw matrix and drops invalid matches afterward.
    legacy_post_assignment_iou_gate : bool = False
    # Optional covariance-aware association. ``use_mahalanobis_association`` is
    # retained as a legacy switch for both behaviours. New experiments should
    # enable the soft cost and hard gate independently.
    use_mahalanobis_association : bool = False
    use_mahalanobis_cost : bool = False
    use_mahalanobis_gate : bool = False
    mahalanobis_cost_coefficient : float = Field(default=1.0, ge=0)
    # The soft ranking term is clip(d^2 / reference, 0, 1), keeping it on the
    # same bounded scale as IoU and direction costs.  This is intentionally
    # independent from the optional raw-distance hard-gate radius.  9.4877 is
    # the 95% chi-square quantile for a 4-D SORT measurement.
    mahalanobis_cost_reference : float = Field(default=9.4877, gt=0)
    mahalanobis_gate_threshold : float = Field(default=9.4877, gt=0)
    # Motion-driven association (DeepSORT without appearance): tracks with at
    # least ``motion_association_min_observations`` real updates are ranked by
    # d^2 / mahalanobis_gate_threshold alone (in [0, 1] inside the gate) and may
    # match only inside that chi-square gate, with no fallback.  Younger tracks,
    # whose covariance is still the initial one, keep the normal IoU/direction cost,
    # as DeepSORT does for tentative tracks.  With require_iou the IoU threshold of
    # the phase still applies to mature tracks too; without it the gate alone decides.
    # Use with masked assignment (no legacy_post_assignment_iou_gate).
    motion_association : bool = False
    motion_association_min_observations : int = Field(default=3, ge=1)
    motion_association_require_iou : bool = False
    # Post-hoc coverage recalibration of the association covariance: rows
    # [max_gap, scale] sorted by max_gap (the last may have max_gap None = no
    # limit).  A track missed for g frames (track.age = g at association) uses the
    # first row with g <= max_gap and S -> scale * S, i.e. d^2 -> d^2 / scale, in
    # the Mahalanobis cost, gate and motion association.  The Kalman filter itself
    # is unchanged.  Fitted by fit_association_calibration.py.
    association_gap_scales : list[tuple[int | None, float]] | None = None
    # Optional learned geometric association residual. The scorer is trained
    # listwise, so inference converts logits to a per-track softmax and centers
    # each candidate probability around the uniform row probability. It is
    # deliberately separate from the motion model and never changes candidate
    # validity.
    use_learned_association : bool = False
    association_weights_path : str | None = None
    association_device : str | None = None
    association_cost_weight : float = Field(default=0.10, ge=0)
    association_residual_clip : float = Field(default=0.50, ge=0, le=1)
    image_width : int = 1920
    image_height : int = 1080
    use_byte : bool = False
    use_oru : bool = False
    use_confidence_r : bool = False
    fixed_r : Literal['sort', 'ocsort'] = 'sort'   # KF's fixed R, see create_sort_kalman
    calibrated_q : list[list[float]] | None = None   # see fit_constant_noise.py
    calibrated_r : list[list[float]] | None = None
    use_learned_q : bool = True   # False -> ignore the model's var_q, keep the KF's fixed Q
    q_scale : float = Field(default=1.0, gt=0)
    r_scale : float = Field(default=1.0, gt=0)
    # Opt-in online extrapolation output for short confirmed-track occlusions.
    # This changes only what is written to MOT output; association/lifecycle stay
    # unchanged and tracks still obey max_age.
    output_lost_tracks : bool = False
    lost_output_max_age : int = Field(default=3, ge=1)
    lost_output_score_decay : float = Field(default=0.7, gt=0, le=1)
    lost_output_min_score : float = Field(default=0.1, ge=0, le=1)
    lost_output_require_inside_frame : bool = True
    # Conservative, opt-in lifecycle controls for preventing independently
    # spawned tracks from following the same object.  They are intentionally
    # disabled by default so existing experiment baselines remain unchanged.
    suppress_duplicate_track_births : bool = False
    cleanup_duplicate_tracks : bool = False
    duplicate_track_iou_threshold : float = Field(default=0.85, gt=0, le=1)
    duplicate_track_min_observations : int = Field(default=3, ge=1)
    duplicate_track_overlap_frames : int = Field(default=3, ge=1)
    # Give stable, currently observed tracks first use of high-score detections
    # before recently born or lost tracks can compete for the remainder.
    prioritize_mature_tracks : bool = False
    mature_track_min_observations : int = Field(default=3, ge=1)
    # Debug-only, per-frame association matrices. Kept disabled during normal
    # tracking so no extra matrix copies or memory traffic are incurred.
    collect_association_diagnostics : bool = False
    # ---- paper-update options (all off by default = thesis behaviour) ----
    # Compute learned R for every match of a frame in ONE network call after all
    # association phases (phases touch disjoint tracks, so results are the same).
    batch_measurement_noise : bool = False
    # False -> ignore the model's R head; the KF keeps its fixed R (ablation).
    use_learned_r : bool = True
    # Use the learned R of each candidate detection in the innovation covariance
    # S = HPH^T + R for the Mahalanobis cost/gate (and reuse it for the update).
    learned_r_in_association : bool = False
    # Add the row-relative log|S| to the Mahalanobis cost, i.e. rank candidates by
    # Gaussian likelihood instead of distance alone. Needs a candidate-specific R.
    mahalanobis_include_logdet : bool = False
    # Enlarge the predicted box of a LOST track (missed >= 1 frame, >= 2 real
    # observations) by k predicted-position std per side before IoU (0 = off).
    # Fresh tracks are skipped: their std is dominated by the initial velocity
    # variance (~100 px), which would make the box far larger than the detection.
    association_box_expansion_sigma : float = Field(default=0.0, ge=0)
    # Per-side expansion is capped at this fraction of the box width / height.
    association_box_expansion_cap : float = Field(default=0.5, gt=0)
    # Control without uncertainty: enlarge the same lost-track boxes by this
    # fixed fraction of box width / height per side (0 = off; overrides sigma).
    association_box_expansion_fixed : float = Field(default=0.0, ge=0)
    # Uncertainty-driven lifecycle, see TrackConfig.max_position_uncertainty.
    max_position_uncertainty : float | None = Field(default=None, gt=0)
    uncertainty_max_age : int = Field(default=90, ge=1)
    # Keep per-update innovation statistics on each track (calibration study).
    record_innovations : bool = False
    log_path : str | None = None
    reupdate_type : Literal['constant', 'relative', None] = None
    reupdate_constant_weight : float = 1
    motion : MotionPredictorConfig = Field(default_factory=MotionPredictorConfig)   
    

class OCSORTTracker:
    def __init__(self, config:dict={}, motion_engine: MotionPredictorEngine | None = None,
                 association_engine: AssociationScorerEngine | None = None):
        self.config = OCSORTTrackerConfig.model_validate(config)
        self.tracks : list[Track] = []
        self.frame_number = 0
        self.id_counter = 1
        self.last_association_diagnostics: list[dict] = []
        self._duplicate_overlap_streaks: dict[tuple[int, int], int] = {}
        self._pending_duplicate_track_deletions: set[int] = set()
        self._pending_updates: list[tuple] = []
        self._candidate_var_r: dict[tuple[int, int], np.ndarray] = {}
        self._frame_context: np.ndarray | None = None
        self.motion_engine = motion_engine
        self.association_engine = association_engine
        if self.config.motion.enabled and self.motion_engine is None:
            try:
                self.motion_engine = MotionPredictorEngine(self.config.motion)
            except FileNotFoundError as err:
                print(f'[OCSORTTracker] {err}; using heuristic motion prediction.')
        if self.config.use_learned_association and self.association_engine is None:
            if not self.config.association_weights_path:
                raise ValueError(
                    "--use_learned_association requires --association_weights_path"
                )
            self.association_engine = AssociationScorerEngine(
                self.config.association_weights_path, self.config.association_device
            )
        if self.config.log_path:
            self.logger = logging.getLogger(f"{self.__class__.__name__}-{id(self)}")
            self.logger.setLevel(logging.INFO)
            file_handler = logging.FileHandler(self.config.log_path, 'w')
            file_handler.setLevel(logging.INFO)
            formatter = logging.Formatter("%(message)s")
            file_handler.setFormatter(formatter)
            if not self.logger.handlers:
                self.logger.addHandler(file_handler)
        else:
            self.logger = None

    def update(self, boxes, association_override=None, association_observer=None):
        """Advance one frame.

        ``association_override`` is an analysis-only callback.  When supplied,
        it may force a disjoint set of already-valid track/detection pairs in
        each association phase.  It cannot introduce a detection, bypass a
        gate, or alter the Kalman predict/update path.  Normal tracking never
        supplies this callback.
        """
        self.predict_tracks()
        # A consumer such as analyze_tracking.py reads this immediately after
        # update. Retaining only the current frame prevents a diagnostic run
        # from accumulating every dense association matrix in tracker memory.
        self.last_association_diagnostics = []
        self._candidate_var_r = {}

        if self.config.log_path:
            text = f'FRAME {self.frame_number}'
            self.logger.info('')
            self.logger.info(f'{"#" * int((150 - len(text)) / 2)}  {text}  {"#" * int((150 - len(text)) / 2)}')
            self.logger.info('')

        high_mask = boxes[:, 4] >= self.config.high_score_det_threshold
        low_mask = np.logical_and(
            boxes[:, 4] <= self.config.high_score_det_threshold,
            boxes[:, 4] >= self.config.low_score_det_threshold,
        )
        high_detection_indices = np.flatnonzero(high_mask)
        low_detection_indices = np.flatnonzero(low_mask)
        high_confidence_detections = boxes[high_mask][:, :4]
        high_scores = boxes[high_mask][:, 4]
        low_confidence_detections = boxes[low_mask][:, :4]
        low_scores = boxes[low_mask][:, 4]
        frame_context = None
        if self._uses_detection_context:
            frame_context = compute_detection_context(
                boxes[:, :4], self.config.image_width, self.config.image_height
            )
        self._frame_context = frame_context
        confirmed_tracks = self.get_tracks([StateTracking, StateLost])   
        matches, unmatched_confirmed_track_indices, unmatched_high_confidence_detection_indices = self._associate_confirmed_tracks(
            confirmed_tracks, 
            high_confidence_detections, 
            high_scores,
            self.config.match_high_score_dets_with_confirmed_trks_threshold,
            phase=1,
            detection_indices=high_detection_indices,
            association_override=association_override,
            association_observer=association_observer,
        )
        self._update_matches(
            confirmed_tracks, high_confidence_detections, high_scores, matches,
            detection_indices=high_detection_indices,
        )

        if self.config.use_byte:
            remained_confirmed_tracks = select_indices(confirmed_tracks, unmatched_confirmed_track_indices)
            # remained_tracking_tracks = [t for t in remained_confirmed_tracks if t.state in [StateTracking]]
            remained_tracking_tracks = [t for t in remained_confirmed_tracks if t.state in [StateTracking, StateLost]]
            matches, unmatched_remained_track_indices, unmatched_low_score_detection_indices = self.associate(
                remained_tracking_tracks, 
                low_confidence_detections, 
                low_scores,
                self.config.match_low_score_dets_with_confirmed_trks_threshold,
                phase=2,
                detection_indices=low_detection_indices,
                association_override=association_override,
                association_observer=association_observer,
            )
            self._update_matches(
                remained_tracking_tracks, low_confidence_detections, low_scores, matches,
                detection_indices=low_detection_indices,
            )

        remained_high_confidence_detections = select_indices(high_confidence_detections, unmatched_high_confidence_detection_indices)
        remained_high_scores = select_indices(high_scores, unmatched_high_confidence_detection_indices)
        remained_high_detection_indices = select_indices(
            high_detection_indices, unmatched_high_confidence_detection_indices
        )
        unconfirmed_tracks = self.get_tracks([StateUnconfirmed])
        matches, unmatched_unconfirmed_track_indices, unmatched_remained_high_score_detection_indices = self.associate(
            unconfirmed_tracks, 
            remained_high_confidence_detections, 
            remained_high_scores,
            self.config.match_remained_high_score_dets_with_unconfirmed_trks_threshold,
            phase=3,
            detection_indices=np.asarray(remained_high_detection_indices, dtype=int),
            association_override=association_override,
            association_observer=association_observer,
        )
        self._update_matches(
            unconfirmed_tracks,
            remained_high_confidence_detections,
            remained_high_scores,
            matches,
            detection_indices=np.asarray(remained_high_detection_indices, dtype=int),
        )
        self._flush_pending_updates()

        # Observe duplicate candidates only after every association phase has
        # consumed this frame.  Deletion is deferred to the next frame so a
        # real current-frame update is never silently removed from the output.
        self._queue_duplicate_track_cleanup()
        
        unmatched_remained_high_score_detections = select_indices(remained_high_confidence_detections, unmatched_remained_high_score_detection_indices)
        unmatched_remained_high_scores = select_indices(remained_high_scores, unmatched_remained_high_score_detection_indices)
        for d, s in zip(unmatched_remained_high_score_detections, unmatched_remained_high_scores):
            if s < self.config.init_track_score_threshold:
                continue
            if (
                self.config.suppress_duplicate_track_births
                and self._is_duplicate_track_birth(d)
            ):
                continue
            self.init_track(d, s)

    def init_track(self, bbox, score):
        track_config = {**self.config.model_dump()}
        track_config['use_kalman'] = self.config.motion.use_kalman
        track_config['kalman_fusion_blend'] = self.config.motion.kalman_fusion_blend
        if self.frame_number == 1:
            self.tracks.append(Track(bbox, score, self.id_counter, self.frame_number, track_config, StateTracking))
        else:
            self.tracks.append(Track(bbox, score, self.id_counter, self.frame_number, track_config, StateUnconfirmed))
        self.id_counter += 1

    def _is_mature_tracking_track(self, track: Track) -> bool:
        return (
            track.state == StateTracking
            and track.observation_count >= self.config.mature_track_min_observations
        )

    def _associate_confirmed_tracks(
        self,
        tracks: list[Track],
        detections: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float,
        phase: int,
        detection_indices: np.ndarray,
        association_override=None,
        association_observer=None,
    ):
        """Optionally use a two-pass, maturity-aware high-score association.

        The first pass protects established *currently tracking* identities.
        Unmatched mature tracks receive a normal second chance with all other
        tracks, so the policy does not turn a weak mature prediction into a
        hard gate.  Returned indices always refer to the original inputs.
        """
        if not self.config.prioritize_mature_tracks:
            return self.associate(
                tracks, detections, scores, iou_threshold, phase,
                detection_indices=detection_indices,
                association_override=association_override,
                association_observer=association_observer,
            )

        mature_indices = [
            index for index, track in enumerate(tracks)
            if self._is_mature_tracking_track(track)
        ]
        # With zero or all mature tracks a cascade would be exactly the same
        # matching problem while adding a second assignment call.
        if not mature_indices or len(mature_indices) == len(tracks):
            return self.associate(
                tracks, detections, scores, iou_threshold, phase,
                detection_indices=detection_indices,
                association_override=association_override,
                association_observer=association_observer,
            )

        mature_tracks = [tracks[index] for index in mature_indices]
        first_matches, _, unmatched_detection_indices = self.associate(
            mature_tracks,
            detections,
            scores,
            iou_threshold,
            phase,
            detection_indices=detection_indices,
            association_override=association_override,
            association_observer=association_observer,
        )
        first_matches = [
            [mature_indices[track_index], detection_index]
            for track_index, detection_index in first_matches
        ]
        matched_mature_indices = {match[0] for match in first_matches}
        remaining_track_indices = [
            index for index in range(len(tracks))
            if index not in matched_mature_indices
        ]
        remaining_detection_indices = list(unmatched_detection_indices)

        second_matches: list[list[int]] = []
        if remaining_track_indices and remaining_detection_indices:
            second_tracks = [tracks[index] for index in remaining_track_indices]
            second_detections = detections[remaining_detection_indices]
            second_scores = scores[remaining_detection_indices]
            second_detection_ids = detection_indices[remaining_detection_indices]
            local_matches, _, unmatched_second_detections = self.associate(
                second_tracks,
                second_detections,
                second_scores,
                iou_threshold,
                phase,
                detection_indices=second_detection_ids,
                association_override=association_override,
                association_observer=association_observer,
            )
            second_matches = [
                [
                    remaining_track_indices[track_index],
                    remaining_detection_indices[detection_index],
                ]
                for track_index, detection_index in local_matches
            ]
            unmatched_detection_indices = [
                remaining_detection_indices[index]
                for index in unmatched_second_detections
            ]

        matches = sorted(first_matches + second_matches)
        matched_track_indices = {track_index for track_index, _ in matches}
        unmatched_track_indices = [
            index for index in range(len(tracks))
            if index not in matched_track_indices
        ]
        return matches, unmatched_track_indices, list(unmatched_detection_indices)

    def _is_duplicate_track_birth(self, detection: np.ndarray) -> bool:
        """Whether an unmatched detection is already covered by a mature track."""
        candidates = [
            track for track in self.get_tracks([StateTracking, StateLost])
            if track.observation_count >= self.config.duplicate_track_min_observations
        ]
        if not candidates:
            return False
        candidate_boxes = np.asarray([track.bbox.to_tlbr() for track in candidates])
        overlap = batch_iou(candidate_boxes, np.asarray(detection, dtype=float).reshape(1, 4))
        return bool(np.any(overlap[:, 0] >= self.config.duplicate_track_iou_threshold))

    @staticmethod
    def _duplicate_track_winner(first: Track, second: Track) -> Track:
        """Deterministically retain the more established duplicate candidate."""
        first_key = (first.observation_count, -first.entered_frame, first.score, -first.id)
        second_key = (second.observation_count, -second.entered_frame, second.score, -second.id)
        return first if first_key >= second_key else second

    def _queue_duplicate_track_cleanup(self) -> None:
        """Queue persistent, highly-overlapping observed tracks for retirement.

        Two independently assigned boxes can momentarily overlap during a
        crossing.  Requiring real observations on both tracks and the same
        high overlap for several consecutive frames makes this deliberately
        conservative.  The loser is deleted at the following predict step.
        """
        if not self.config.cleanup_duplicate_tracks:
            self._duplicate_overlap_streaks.clear()
            return

        candidates = []
        for track in self.get_tracks([StateTracking]):
            item = track.history.update.get(track.current_frame)
            if (
                item is not None
                and item.observed
                and track.observation_count >= self.config.duplicate_track_min_observations
            ):
                candidates.append(track)

        active_pairs: set[tuple[int, int]] = set()
        losers: set[int] = set()
        if len(candidates) >= 2:
            boxes = np.asarray([track.bbox.to_tlbr() for track in candidates])
            overlaps = batch_iou(boxes, boxes)
            for first_index in range(len(candidates) - 1):
                for second_index in range(first_index + 1, len(candidates)):
                    if overlaps[first_index, second_index] < self.config.duplicate_track_iou_threshold:
                        continue
                    first, second = candidates[first_index], candidates[second_index]
                    pair = tuple(sorted((int(first.id), int(second.id))))
                    active_pairs.add(pair)
                    streak = self._duplicate_overlap_streaks.get(pair, 0) + 1
                    self._duplicate_overlap_streaks[pair] = streak
                    if streak >= self.config.duplicate_track_overlap_frames:
                        winner = self._duplicate_track_winner(first, second)
                        loser = second if winner is first else first
                        losers.add(int(loser.id))

        self._duplicate_overlap_streaks = {
            pair: self._duplicate_overlap_streaks[pair]
            for pair in active_pairs
        }
        self._pending_duplicate_track_deletions.update(losers)

    def _apply_pending_duplicate_track_deletions(self) -> None:
        if not self._pending_duplicate_track_deletions:
            return
        pending = self._pending_duplicate_track_deletions
        self._pending_duplicate_track_deletions = set()
        for track in self.tracks:
            if track.id in pending and track.state != StateDeleted:
                track.last_state = track.state
                track.state = StateDeleted
                track.exited_frame = self.frame_number - 1

    @staticmethod
    def _cv_bbox(k_last_updates) -> np.ndarray:
        """Constant-velocity extrapolation: mean frame-to-frame diff + last bbox."""
        diffs = [
            k_last_updates[i].bbox - k_last_updates[i - 1].bbox
            for i in range(1, len(k_last_updates))
        ]
        return np.array(diffs).mean(axis=0) + k_last_updates[-1].bbox

    @property
    def _use_adaptive_kalman(self) -> bool:
        return (
            self.motion_engine is not None
            and self.motion_engine.cfg.model_type == 'adaptive_kalman'
        )

    @property
    def _uses_detection_context(self) -> bool:
        return bool(
            getattr(self.motion_engine, 'uses_detection_context', False)
            and self._use_adaptive_kalman
        )

    def _adaptive_context(self, track):
        """Fixed-size completed-frame context matching training exactly.

        Q and R ask for the same window within a frame, so it is cached per frame.
        """
        history = getattr(track, 'history', None)
        if history is None or not hasattr(self, 'frame_number'):
            return self._build_adaptive_context(track)
        key = (self.frame_number, track.current_frame, len(history.update),
               len(history.predict))
        cached = getattr(track, '_adaptive_context_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        context = self._build_adaptive_context(track)
        track._adaptive_context_cache = (key, context)
        return context

    def _build_adaptive_context(self, track):
        history_len = self.motion_engine.history_len
        items = (
            track.history_items(history_len)
            if hasattr(track, 'history_items')
            else track.k_last_updates[-history_len:]
        )
        if len(items) < history_len:
            return None
        items = items[-history_len:]
        boxes = np.asarray([item.bbox for item in items], dtype=float)
        boxes /= np.array(
            [self.config.image_width, self.config.image_height,
             self.config.image_width, self.config.image_height],
            dtype=float,
        )
        scores = np.asarray([item.score for item in items], dtype=float)
        observed = np.asarray([item.observed for item in items], dtype=bool)
        detection_context = None
        if self._uses_detection_context:
            detection_context = np.zeros((len(items), DETECTION_CONTEXT_DIM), dtype=float)
            for row, item in enumerate(items):
                if getattr(item, 'context', None) is not None:
                    detection_context[row] = item.context
        features = compute_adaptive_kalman_features(
            boxes, scores, observed, self.motion_engine.max_gap_norm, context=detection_context
        )
        return boxes, scores, observed, features

    def _measurement_feature(self, context, detection, score, detection_context=None):
        boxes, scores, observed, features = context
        # Context columns are kept on observed rows and zero elsewhere, which is
        # exactly what the builder needs to reproduce them for the extended window.
        history_context = (
            features[:, -DETECTION_CONTEXT_DIM:]
            if features.shape[1] > ADAPTIVE_KALMAN_FEATURE_DIM else None
        )
        current = np.asarray(BBOX.from_tlbr(detection), dtype=float)
        current /= np.array(
            [self.config.image_width, self.config.image_height,
             self.config.image_width, self.config.image_height],
            dtype=float,
        )
        context_window = None
        if history_context is not None:
            current_context = (
                np.zeros(DETECTION_CONTEXT_DIM) if detection_context is None
                else np.asarray(detection_context, dtype=float).reshape(DETECTION_CONTEXT_DIM)
            )
            context_window = np.concatenate([history_context, current_context[None]], axis=0)
        ext = compute_adaptive_kalman_features(
            np.concatenate([boxes, current[None]], axis=0),
            np.concatenate([scores, [float(score)]]),
            np.concatenate([observed, [True]]),
            self.motion_engine.max_gap_norm,
            context=context_window,
        )
        return ext[-1]

    def _detection_context_row(self, detection_index):
        if self._frame_context is None or detection_index is None:
            return None
        return self._frame_context[int(detection_index)]

    def _predict_var_r(self, requests):
        """One batched R call for [(track, detection, score, context_row), ...]."""
        var_rs = [None] * len(requests)
        if not (
            self._use_adaptive_kalman
            and self.config.use_learned_r
            and not self.config.use_confidence_r
            and requests
        ):
            return var_rs
        rows, measurements, valid_positions = [], [], []
        for pos, (track, detection, score, detection_context) in enumerate(requests):
            context = self._adaptive_context(track)
            if context is None:
                continue
            rows.append(context[3])
            measurements.append(
                self._measurement_feature(context, detection, float(score), detection_context)
            )
            valid_positions.append(pos)
        if rows:
            batched = np.stack(rows).astype(np.float32, copy=False)
            lens = [self.motion_engine.history_len] * len(rows)
            predicted = self.motion_engine.predict_r_batch(
                batched, lens, np.stack(measurements)
            ).cpu().numpy()
            for pos, var_r in zip(valid_positions, predicted):
                var_rs[pos] = var_r
        return var_rs

    def _update_matches(self, tracks, detections, scores, matches, detection_indices=None):
        """Condition R on each matched current detection, then perform KF update."""
        if detection_indices is None:
            detection_indices = [None] * len(detections)
        jobs = []
        for t_i, d_i in matches:
            global_index = detection_indices[d_i]
            jobs.append((
                tracks[t_i], detections[d_i], float(scores[d_i]),
                self._detection_context_row(global_index), global_index,
            ))
        self._pending_updates.extend(jobs)
        if not self.config.batch_measurement_noise:
            self._flush_pending_updates()

    def _flush_pending_updates(self):
        jobs, self._pending_updates = self._pending_updates, []
        if not jobs:
            return
        var_rs = [None] * len(jobs)
        missing = []
        for pos, (track, _, _, _, global_index) in enumerate(jobs):
            cached = self._candidate_var_r.get((track.id, global_index))
            if cached is not None:
                var_rs[pos] = cached
            else:
                missing.append(pos)
        predicted = self._predict_var_r([jobs[pos][:4] for pos in missing])
        for pos, var_r in zip(missing, predicted):
            var_rs[pos] = var_r
        for (track, detection, score, detection_context, _), var_r in zip(jobs, var_rs):
            track.update(detection, score=score, var_r=var_r, context=detection_context)

    def innovation_records(self) -> list[dict]:
        """All recorded KF innovations (needs record_innovations=True)."""
        return [record for track in self.tracks for record in track.innovation_records]

    def predict_tracks(self):
        self.frame_number += 1
        # Duplicate retirement is deliberately applied one frame after the
        # confirming overlap, preserving the just-observed output at the frame
        # where the evidence was gathered.
        self._apply_pending_duplicate_track_deletions()
        active_tracks = self.get_tracks([StateTracking, StateLost, StateUnconfirmed])
        for track in active_tracks:
            track.predict()

        # A motion window only exists to provide a model with enough history.  If
        # no model is available, bypass feature construction/batching entirely.
        # Two completed states are sufficient for the CV fallback and, with the
        # normal Kalman blend of zero, the KF prediction remains the final box.
        if self.motion_engine is None:
            for track in active_tracks:
                recent_items = track.history_items(2)
                if len(recent_items) == 1:
                    bbox = recent_items[0].bbox
                    score = float(recent_items[0].score)
                else:
                    bbox = self._cv_bbox(recent_items)
                    score = track.score
                track.set_prediction_from_motion(
                    bbox,
                    score,
                    var_q=None,
                    var_r=None,
                )
            self._delete_invalid_tracks()
            return

        use_adaptive = self._use_adaptive_kalman

        tracks_batch = []
        cv_bboxes = []
        srcs = []
        valid_lens = []
        prediction_gaps = []
        max_len = 0
        for track in active_tracks:
            k_last_updates = track.k_last_updates
            adaptive_context = self._adaptive_context(track) if use_adaptive else None
            if len(k_last_updates) == 1:
                it0 = k_last_updates[0]
                track.set_prediction_from_motion(
                    it0.bbox,
                    float(it0.score),
                    var_q=None,
                    var_r=None,
                )
            elif (
                adaptive_context is None
                if use_adaptive
                else len(k_last_updates) < self.config.update_window_start
            ):
                track.set_prediction_from_motion(
                    self._cv_bbox(k_last_updates),
                    track.score,
                    var_q=None,
                    var_r=None,
                )
            else:
                tracks_batch.append(track)
                cv_bboxes.append(self._cv_bbox(k_last_updates))
                if use_adaptive:
                    srcs.append(adaptive_context[3])
                    L = self.motion_engine.history_len
                    # track.predict() has already incremented age for this frame.
                    prediction_gaps.append(
                        min(track.age / self.motion_engine.max_gap_norm, 1.0)
                    )
                else:
                    boxes = np.array([item.bbox for item in k_last_updates])
                    scores = np.array([item.score for item in k_last_updates])
                    boxes[:, 0] /= self.config.image_width
                    boxes[:, 1] /= self.config.image_height
                    boxes[:, 2] /= self.config.image_width
                    boxes[:, 3] /= self.config.image_height
                    L = len(boxes)
                    srcs.append((compute_motion_features(boxes), scores))
                valid_lens.append(L)
                max_len = max(max_len, L)

        if len(tracks_batch) > 0:
            if use_adaptive:
                # Fixed length from the checkpoint: positional encodings no longer
                # depend on which other tracks happen to share this frame's batch.
                batched = np.stack(srcs).astype(np.float32, copy=False)
            else:
                batched = np.zeros(
                    shape=(len(tracks_batch), max_len, 13), dtype=np.float32
                )
                for i, L in enumerate(valid_lens):
                    motion12, scores = srcs[i]
                    batched[i, :L, :12] = motion12
                    batched[i, :L, 12] = scores

            if use_adaptive:
                preds_t = None
                var_q_t = self.motion_engine.predict_q_batch(
                    batched, valid_lens, np.asarray(prediction_gaps, dtype=np.float32)
                )
                var_r_t = None
            else:
                preds_t, var_q_t, var_r_t = (
                    self.motion_engine.predict_batch(batched, valid_lens)
                    if self.motion_engine is not None
                    else (None, None, None)
                )
            preds = None
            if preds_t is not None:
                preds = preds_t.cpu().numpy()
                preds[:, 0] *= self.config.image_width
                preds[:, 1] *= self.config.image_height
                preds[:, 2] *= self.config.image_width
                preds[:, 3] *= self.config.image_height
            var_q_np = var_q_t.cpu().numpy() if var_q_t is not None else None
            var_r_np = var_r_t.cpu().numpy() if var_r_t is not None else None

            for i, track in enumerate(tracks_batch):
                vq = None if (var_q_np is None or not self.config.use_learned_q) else var_q_np[i]
                vr = None if var_r_np is None else var_r_np[i]
                if preds is not None:
                    xywh, score = preds[i][:4], float(preds[i][4].item())
                else:
                    xywh, score = cv_bboxes[i], track.score
                track.set_prediction_from_motion(xywh, score, var_q=vq, var_r=vr)
        self._delete_invalid_tracks()

    def _delete_invalid_tracks(self):
        """Mark tracks invalidated by the current prediction step as deleted."""
        for track in self.tracks:
            if track.state != StateDeleted and not track.is_valid:
                track.last_state = track.state
                track.state = StateDeleted
                track.exited_frame = self.frame_number - 1

    def get_tracks(self, included_states : list[TrackState] = []):
        return [track for track in self.tracks if track.state in included_states]
    
    def show_tracks(self):
        for t in self.tracks:
            print(t.clean_format)

    def get_outputs(self):
        outputs = []
        for track in self.tracks:
            s, a = track.bbox.to_xysa()[2:]
            is_current_detection = track.current_frame in track.history.update
            if track.state == StateTracking and (
                is_current_detection or not self.config.output_lost_tracks
            ):
                # With the feature disabled, normal output remains byte-for-byte
                # equivalent to the old path (including the first missed frame).
                output = track.mot_format
            elif (
                self.config.output_lost_tracks
                and track.state in [StateTracking, StateLost]
                and not is_current_detection
                and 1 <= track.age <= self.config.lost_output_max_age
            ):
                # track.bbox is this frame's KF/CV prediction. Decay the last real
                # detection confidence each missed frame, and stop once it becomes
                # too weak to be a credible online output.
                predicted_score = track.score * (
                    self.config.lost_output_score_decay ** track.age
                )
                if predicted_score < self.config.lost_output_min_score:
                    continue
                if self.config.lost_output_require_inside_frame:
                    x1, y1, x2, y2 = track.bbox.to_tlbr()
                    if x1 < 0 or y1 < 0 or x2 > self.config.image_width or y2 > self.config.image_height:
                        # A partial out-of-frame prediction likely represents an
                        # exit, not an occlusion. Do not emit a ghost detection.
                        continue
                output = track.mot_format_for(track.bbox, predicted_score)
            else:
                continue

            if s >= self.config.min_box_area and a <= self.config.max_aspect_ratio:
                outputs.append(output)
        return outputs

    def _mahalanobis_distances(
        self,
        tracks: list[Track],
        detections: np.ndarray,
        scores: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> np.ndarray:
        """Squared innovation distance for every track/detection candidate.

        ``Track.set_prediction_from_motion`` has already advanced each KF, so
        ``x`` and ``P`` here are its current predicted state and covariance.
        The confidence-R mode uses the same candidate-specific R used by
        ``Track.update``.  Learned R is produced only after association in the
        current model contract, so its last/fixed KF R remains the fallback here.
        """
        distances = np.full((len(tracks), len(detections)), np.nan, dtype=float)
        measurements = np.asarray([tlbr_to_z(box).reshape(4) for box in detections])
        fixed_r_tracks = []
        confidence_r_tracks = []
        for track_index, track in enumerate(tracks):
            candidate_indices = np.flatnonzero(candidate_mask[track_index])
            if len(candidate_indices) == 0:
                continue
            if track.kf is None:
                distances[track_index, candidate_indices] = 0.0
                continue
            if track.config.use_confidence_r:
                confidence_r_tracks.append((track_index, track, candidate_indices))
            else:
                fixed_r_tracks.append((track_index, track, candidate_indices))

        if fixed_r_tracks:
            # Fixed R is by far the common learned-Kalman path.  Batch all
            # tracks into one linear-algebra call rather than factorizing once
            # per track in Python.
            indices = np.asarray([item[0] for item in fixed_r_tracks])
            kfs = [item[1].kf for item in fixed_r_tracks]
            try:
                predicted_measurements = np.stack(
                    [(kf.H @ kf.x).reshape(4) for kf in kfs]
                )
                predicted_covariances = np.stack(
                    [kf.H @ kf.P @ kf.H.T + kf.R for kf in kfs]
                )
                predicted_covariances = 0.5 * (
                    predicted_covariances
                    + np.swapaxes(predicted_covariances, -1, -2)
                )
                if not np.isfinite(predicted_covariances).all():
                    raise np.linalg.LinAlgError("non-finite innovation covariance")
                predicted_covariances += np.eye(4) * 1e-6
                innovations = measurements[None, :, :] - predicted_measurements[:, None, :]
                solved = np.linalg.solve(
                    predicted_covariances,
                    np.swapaxes(innovations, 1, 2),
                )
                solved = np.swapaxes(solved, 1, 2)
                all_distances = np.einsum('...i,...i->...', innovations, solved)
                all_distances = np.where(
                    np.isfinite(all_distances) & (all_distances >= 0),
                    all_distances,
                    np.inf,
                )
                distances[indices] = np.where(
                    candidate_mask[indices], all_distances, np.nan
                )
            except np.linalg.LinAlgError:
                for track_index, _, candidate_indices in fixed_r_tracks:
                    distances[track_index, candidate_indices] = np.inf

        for track_index, track, candidate_indices in confidence_r_tracks:
            # Candidate R changes by score, but its candidate matrices are
            # still solved in a single NumPy batch for this track.
            kf = track.kf
            innovations = measurements[candidate_indices] - (kf.H @ kf.x).reshape(4)
            try:
                predicted_covariance = kf.H @ kf.P @ kf.H.T
                base_r = np.diag([1.0, 1.0, 10.0, 10.0])
                scales = np.exp(2.0 * (1.0 - scores[candidate_indices]))
                innovation_covariances = (
                    predicted_covariance[None, :, :]
                    + scales[:, None, None] * base_r
                )
                innovation_covariances = 0.5 * (
                    innovation_covariances
                    + np.swapaxes(innovation_covariances, -1, -2)
                )
                if not np.isfinite(innovation_covariances).all():
                    raise np.linalg.LinAlgError("non-finite innovation covariance")
                innovation_covariances += np.eye(4) * 1e-6
                solved = np.linalg.solve(
                    innovation_covariances, innovations[..., None]
                ).squeeze(-1)
                candidate_distances = np.einsum('ij,ij->i', innovations, solved)
                distances[track_index, candidate_indices] = np.where(
                    np.isfinite(candidate_distances) & (candidate_distances >= 0),
                    candidate_distances,
                    np.inf,
                )
            except np.linalg.LinAlgError:
                distances[track_index, candidate_indices] = np.inf
        return distances
    
    def _record_association_diagnostic(
        self,
        phase: int,
        tracks: list[Track],
        detections: np.ndarray,
        scores: np.ndarray,
        detection_indices: np.ndarray,
        iou: np.ndarray,
        direction_cost: np.ndarray,
        cost: np.ndarray,
        valid_pairs: np.ndarray,
        matches: list[list[int]],
    ) -> None:
        """Save the current phase's matrices for an opt-in diagnostics consumer."""
        if not self.config.collect_association_diagnostics:
            return
        self.last_association_diagnostics.append({
            "frame": int(self.frame_number),
            "phase": int(phase),
            "track_ids": [int(track.id) for track in tracks],
            "track_states": [track.state.name for track in tracks],
            # Indices refer to the unfiltered ``boxes`` argument of update().
            "detection_indices": np.asarray(detection_indices, dtype=int).copy(),
            "scores": np.asarray(scores, dtype=float).copy(),
            "iou": np.asarray(iou, dtype=float).copy(),
            "direction_cost": np.asarray(direction_cost, dtype=float).copy(),
            "cost": np.asarray(cost, dtype=float).copy(),
            "valid_pairs": np.asarray(valid_pairs, dtype=bool).copy(),
            "matches": [list(map(int, match)) for match in matches],
        })

    def associate(
        self,
        tracks: list[Track],
        detections: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float,
        phase: int,
        detection_indices: np.ndarray | None = None,
        association_override=None,
        association_observer=None,
    ):
        detections = np.asarray(detections, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if detection_indices is None:
            detection_indices = np.arange(len(detections), dtype=int)
        else:
            detection_indices = np.asarray(detection_indices, dtype=int).reshape(-1)
        if len(detection_indices) != len(detections):
            raise ValueError("detection_indices must align with detections")
        if len(tracks) == 0:
            matches, unmatched_tracks, unmatched_detections = [], [], list(range(len(detections)))
            self._record_association_diagnostic(
                phase, tracks, detections, scores, detection_indices,
                np.empty((0, len(detections))), np.empty((0, len(detections))),
                np.empty((0, len(detections))), np.zeros((0, len(detections)), dtype=bool),
                matches,
            )
            return matches, unmatched_tracks, unmatched_detections
        elif len(detections) == 0:
            matches, unmatched_tracks, unmatched_detections = [], list(range(len(tracks))), []
            self._record_association_diagnostic(
                phase, tracks, detections, scores, detection_indices,
                np.empty((len(tracks), 0)), np.empty((len(tracks), 0)),
                np.empty((len(tracks), 0)), np.zeros((len(tracks), 0), dtype=bool),
                matches,
            )
            return matches, unmatched_tracks, unmatched_detections
        
        track_speed_directions = np.array([t.speed_direction for t in tracks])
        track_speed_directions = track_speed_directions.repeat(len(detections)).reshape(-1, len(detections))
        track_tlbrs = np.array([t.bbox.to_tlbr() for t in tracks])
        association_tlbrs = self._expanded_track_boxes(tracks, track_tlbrs)
        track_previous_obs = np.array([t.k_last_observation for t in tracks])
        speed_directions = batch_speed_direction(track_previous_obs, detections)
        speed_directions_cost = np.abs(speed_directions - track_speed_directions)
        speed_directions_cost = np.where(speed_directions_cost > np.pi, 2 * np.pi - speed_directions_cost, speed_directions_cost) / np.pi
        scores_matrix = np.array(scores).reshape(1, -1).repeat(len(tracks), axis=0)
        speed_directions_cost *= scores_matrix
        mask = (track_previous_obs == [0,0,1,1]).all(axis=1).repeat(len(detections)).reshape(-1, len(detections))
        speed_direction_coefficient_matrix = np.ones_like(speed_directions_cost) * self.config.association_speed_direction_coefficient
        speed_direction_coefficient_matrix = np.where(mask, np.zeros_like(speed_directions_cost), speed_direction_coefficient_matrix)

        plain_iou = batch_iou(track_tlbrs, detections)
        iou_cost = (
            1 - plain_iou if association_tlbrs is track_tlbrs
            else 1 - batch_iou(association_tlbrs, detections)
        )
        iou_valid_pairs = (1 - iou_cost) > iou_threshold
        cost = self.config.association_iou_coefficient * iou_cost + speed_direction_coefficient_matrix * speed_directions_cost
        learned_residual = None
        if self.association_engine is not None:
            # Score only pairs that have passed the existing IoU gate. Invalid
            # cells retain their original sentinel cost below.
            learned_features = build_pair_features(
                tracks, detections, scores, plain_iou, speed_directions_cost,
                self.config.image_width, self.config.image_height,
            )
            learned_residual = np.zeros_like(cost)
            candidate_rows, candidate_cols = np.nonzero(iou_valid_pairs)
            if len(candidate_rows):
                logits = self.association_engine.predict_logits(
                    learned_features[candidate_rows, candidate_cols]
                )
                learned_residual = self._learned_association_residual_from_logits(
                    logits,
                    candidate_rows,
                    candidate_cols,
                    cost.shape,
                    self.config.association_residual_clip,
                )
                cost += self.config.association_cost_weight * learned_residual
        # The original flag remains a compatibility alias for the old coupled
        # behaviour.  New callers can evaluate the ranking cost and rejection
        # gate separately.
        use_mahalanobis_cost = (
            self.config.use_mahalanobis_association
            or self.config.use_mahalanobis_cost
        )
        use_mahalanobis_gate = (
            self.config.use_mahalanobis_association
            or self.config.use_mahalanobis_gate
        )
        mahalanobis_distances = None
        mahalanobis_logdet = None
        invalid_mahalanobis_pairs = np.zeros_like(iou_cost, dtype=bool)
        if use_mahalanobis_cost or use_mahalanobis_gate:
            if self._use_learned_candidate_r:
                mahalanobis_distances, mahalanobis_logdet = self._learned_r_mahalanobis(
                    tracks, detections, scores, iou_valid_pairs, detection_indices
                )
            else:
                mahalanobis_distances = self._mahalanobis_distances(
                    tracks, detections, scores, iou_valid_pairs
                )
            mahalanobis_distances = self._recalibrate_distances(tracks, mahalanobis_distances)
            if use_mahalanobis_gate:
                valid_mahalanobis_pairs = iou_valid_pairs & (
                    mahalanobis_distances <= self.config.mahalanobis_gate_threshold
                )
                # A fixed SORT covariance can be temporarily miscalibrated after
                # sharp motion/scale change. If it rejects every geometrically
                # viable candidate for a track, retain the original association
                # row rather than creating short-lived replacement tracks.
                enforce_mahalanobis_gate = valid_mahalanobis_pairs.any(axis=1)
                invalid_mahalanobis_pairs = (
                    mahalanobis_distances > self.config.mahalanobis_gate_threshold
                ) & enforce_mahalanobis_gate[:, None]
            if use_mahalanobis_cost:
                # A non-finite innovation distance means this covariance could
                # not score the pair reliably. In soft-cost mode it must not
                # turn into NumPy's maximum float (an accidental hard gate);
                # fall back to the existing IoU/direction association instead.
                # Explicit gate mode still handles non-finite values as invalid
                # through ``invalid_mahalanobis_pairs`` above.
                # Normalize and clamp the ranking term to [0, 1].  Therefore
                # an arbitrarily distant, but IoU-valid, candidate can add at
                # most mahalanobis_cost_coefficient to its association cost.
                # The optional hard gate above still uses raw d^2 and is not
                # weakened by this saturation.
                ranking_distance = mahalanobis_distances
                if self.config.mahalanobis_include_logdet and mahalanobis_logdet is not None:
                    ranking_distance = mahalanobis_distances + self._row_relative(
                        mahalanobis_logdet, iou_valid_pairs
                    )
                mahalanobis_cost = np.where(
                    np.isfinite(ranking_distance),
                    np.clip(
                        ranking_distance / self.config.mahalanobis_cost_reference,
                        0.0,
                        1.0,
                    ),
                    0.0,
                )
                cost += self.config.mahalanobis_cost_coefficient * mahalanobis_cost

        if self.config.motion_association:
            iou_valid_pairs = iou_valid_pairs.copy()
            self._apply_motion_association(
                tracks, detections, scores, detection_indices, cost, iou_valid_pairs
            )
        invalid_pairs = ~iou_valid_pairs
        invalid_pairs |= invalid_mahalanobis_pairs
        # Historical OC-SORT ran assignment on the raw cost matrix and only
        # removed IoU-invalid pairs afterward. Keep that exact behaviour behind
        # an explicit switch so old result files remain reproducible. The
        # current/default path masks invalid pairs before global assignment.
        if self.config.legacy_post_assignment_iou_gate:
            assignment_cost = cost
        else:
            assignment_cost = np.where(invalid_pairs, 1e6, cost)
            cost = assignment_cost
        if association_observer is not None:
            association_observer(
                phase=phase,
                tracks=tracks,
                detections=detections,
                scores=scores,
                detection_indices=detection_indices,
                iou=1 - iou_cost,
                direction_cost=speed_directions_cost,
                valid_pairs=~invalid_pairs,
                base_cost=cost,
            )
        forced_matches = []
        if association_override is not None:
            requested = association_override(
                phase=phase,
                tracks=tracks,
                detection_indices=detection_indices,
                valid_pairs=~invalid_pairs,
                cost=cost,
            )
            seen_tracks, seen_detections = set(), set()
            for pair in requested or []:
                if len(pair) != 2:
                    raise ValueError("association_override pairs must be (track_index, detection_index)")
                track_index, detection_index = map(int, pair)
                if not (0 <= track_index < len(tracks) and 0 <= detection_index < len(detections)):
                    raise ValueError("association_override returned an out-of-range pair")
                if not (~invalid_pairs)[track_index, detection_index]:
                    raise ValueError("association_override may force only valid pairs")
                if track_index in seen_tracks or detection_index in seen_detections:
                    raise ValueError("association_override pairs must be one-to-one")
                seen_tracks.add(track_index)
                seen_detections.add(detection_index)
                forced_matches.append([track_index, detection_index])

        if forced_matches:
            # Preserve the normal global assignment for all remaining rows and
            # columns, while making each requested valid pair unavoidable.
            assignment_cost = assignment_cost.copy()
            for track_index, detection_index in forced_matches:
                assignment_cost[track_index, :] = 1e6
                assignment_cost[:, detection_index] = 1e6
                assignment_cost[track_index, detection_index] = -1e6
        matched_tracks, unmatched_tracks, unmatched_detections = assignment(assignment_cost)
        matchs_to_remove = []
        for i, j in matched_tracks:
            if invalid_pairs[i, j]:
                matchs_to_remove.append([i,j])
                unmatched_tracks.append(i)
                unmatched_detections.append(j)
        for i,j in matchs_to_remove:
            matched_tracks.remove([i,j])
        if self.logger:
            track_ids = [t.id for t in tracks]
            unmatched_track_ids = [track_ids[i] for i in unmatched_tracks]
            matched_tracks_ = [[track_ids[i], j+1] for i,j in matched_tracks]
            unmatched_detections_ = [i+1 for i in unmatched_detections]
            matchs_to_remove_ = [[track_ids[i], j+1] for i,j in matchs_to_remove]
            text = f'PHASE {phase}'
            self.logger.info(f'{"*" * int((150 - len(text)) / 2)}  {text}  {"*" * int((150 - len(text)) / 2)}')
            self.logger.info(f'tracks')
            self.logger.info(f'{np.array2string(track_tlbrs, precision=3, suppress_small=True)}')
            self.logger.info(f'track ids')
            self.logger.info(f'{track_ids}')
            self.logger.info(f'track_speed_directions')
            self.logger.info(f'{np.array2string(track_speed_directions, precision=3, suppress_small=True)}')
            self.logger.info(f'detections')
            self.logger.info(f'{np.array2string(np.array(detections), precision=3, suppress_small=True)}',)
            self.logger.info(f'scores_matrix')
            self.logger.info(f'{np.array2string(scores_matrix, precision=3, suppress_small=True)}')
            self.logger.info(f'iou')
            self.logger.info(f'{np.array2string(1 - iou_cost, precision=3, suppress_small=True)}')
            if mahalanobis_distances is not None:
                self.logger.info('mahalanobis_squared')
                self.logger.info(f'{np.array2string(mahalanobis_distances, precision=3, suppress_small=True)}')
                self.logger.info('mahalanobis_gated_pairs')
                self.logger.info(f'{np.array2string(invalid_mahalanobis_pairs)}')
                self.logger.info('mahalanobis_cost')
                self.logger.info(f'{np.array2string(mahalanobis_cost)}')
            if learned_residual is not None:
                self.logger.info('learned_association_softmax_residual')
                self.logger.info(f'{np.array2string(learned_residual, precision=3, suppress_small=True)}')
            self.logger.info(f'speed_directions_cost')
            self.logger.info(f'{np.array2string(speed_directions_cost, precision=3, suppress_small=True)}')
            self.logger.info(f'cost')
            self.logger.info(f'{np.array2string(cost, precision=3, suppress_small=True)}')
            self.logger.info(f'matchs_to_remove')
            self.logger.info(f'{matchs_to_remove_}')
            self.logger.info(f'matched_tracks')
            self.logger.info(f'{matched_tracks_}')
            self.logger.info(f'unmatched_track ids')
            self.logger.info(f'{unmatched_track_ids}')
            self.logger.info(f'unmatched_detections')
            self.logger.info(f'{unmatched_detections_}')
        self._record_association_diagnostic(
            phase,
            tracks,
            detections,
            scores,
            detection_indices,
            1 - iou_cost,
            speed_directions_cost,
            cost,
            ~invalid_pairs,
            matched_tracks,
        )
        return matched_tracks, unmatched_tracks, unmatched_detections
    
    def _gap_scale(self, gap: int) -> float:
        for max_gap, scale in self.config.association_gap_scales:
            if max_gap is None or gap <= max_gap:
                return float(scale)
        return float(self.config.association_gap_scales[-1][1])

    def _recalibrate_distances(self, tracks, distances: np.ndarray) -> np.ndarray:
        """d^2 / scale(gap) per track row (association_gap_scales; identity if unset)."""
        if not self.config.association_gap_scales:
            return distances
        scales = np.array([self._gap_scale(int(track.age)) for track in tracks])
        return distances / scales[:, None]

    def _apply_motion_association(
        self, tracks, detections, scores, detection_indices, cost, valid_pairs
    ) -> None:
        """Replace cost and validity of mature rows in place (motion_association)."""
        rows = np.flatnonzero([
            track.observation_count >= self.config.motion_association_min_observations
            for track in tracks
        ])
        if not len(rows):
            return
        candidates = np.zeros_like(valid_pairs)
        candidates[rows] = (
            valid_pairs[rows] if self.config.motion_association_require_iou else True
        )
        if self._use_learned_candidate_r:
            distances, _ = self._learned_r_mahalanobis(
                tracks, detections, scores, candidates, detection_indices
            )
        else:
            distances = self._mahalanobis_distances(tracks, detections, scores, candidates)
        distances = self._recalibrate_distances(tracks, distances)
        distances = np.where(candidates & np.isfinite(distances), distances, np.inf)
        valid_pairs[rows] = distances[rows] <= self.config.mahalanobis_gate_threshold
        cost[rows] = np.clip(
            distances[rows] / self.config.mahalanobis_gate_threshold, 0.0, 1.0
        )

    @property
    def _use_learned_candidate_r(self) -> bool:
        return bool(
            self.config.learned_r_in_association
            and self._use_adaptive_kalman
            and self.config.use_learned_r
            and not self.config.use_confidence_r
        )

    @staticmethod
    def _row_relative(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Subtract each row's minimum over valid finite cells (others -> 0)."""
        out = np.zeros_like(values, dtype=float)
        usable = valid & np.isfinite(values)
        for row in np.flatnonzero(usable.any(axis=1)):
            columns = usable[row]
            out[row, columns] = values[row, columns] - values[row, columns].min()
        return out

    def _expanded_track_boxes(self, tracks, track_tlbrs: np.ndarray) -> np.ndarray:
        """Predicted boxes of lost, established tracks enlarged per side by
        min(k * position std, cap * box size) (k = 0 -> unchanged)."""
        k = self.config.association_box_expansion_sigma
        fixed = self.config.association_box_expansion_fixed
        if k <= 0 and fixed <= 0:
            return track_tlbrs
        cap = self.config.association_box_expansion_cap
        expanded = np.array(track_tlbrs, dtype=float, copy=True)
        if not hasattr(self, 'box_expansion_records'):
            self.box_expansion_records = []
        for row, track in enumerate(tracks):
            # age counts predictions since the last update: 1 = updated last frame.
            if track.kf is None or track.age < 2 or track.observation_count < 2:
                continue
            width = max(float(expanded[row, 2] - expanded[row, 0]), 0.0)
            height = max(float(expanded[row, 3] - expanded[row, 1]), 0.0)
            if fixed > 0:
                dx, dy = fixed * width, fixed * height
                capped_x = capped_y = False
            else:
                wanted_x = k * np.sqrt(max(float(track.kf.P[0, 0]), 0.0))
                wanted_y = k * np.sqrt(max(float(track.kf.P[1, 1]), 0.0))
                dx, dy = min(wanted_x, cap * width), min(wanted_y, cap * height)
                capped_x, capped_y = wanted_x > cap * width, wanted_y > cap * height
            expanded[row] += np.array([-dx, -dy, dx, dy])
            # (age, dx / width, dy / height, capped_x, capped_y) for the cap diagnostic.
            self.box_expansion_records.append((
                track.age, dx / max(width, 1e-6), dy / max(height, 1e-6), capped_x, capped_y))
        return expanded

    def _learned_r_mahalanobis(
        self,
        tracks: list[Track],
        detections: np.ndarray,
        scores: np.ndarray,
        candidate_mask: np.ndarray,
        detection_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Squared distance and log|S| with S = HPH^T + R(candidate) for every
        valid candidate, in one batched R call. The R of each candidate is cached
        so the eventual KF update reuses it instead of calling the network again.
        Tracks without a full history window fall back to their fixed KF R.
        """
        distances = np.full((len(tracks), len(detections)), np.nan, dtype=float)
        logdets = np.full_like(distances, np.nan)
        rows, cols = np.nonzero(candidate_mask)
        if not len(rows):
            return distances, logdets
        requests = [
            (tracks[r], detections[c], float(scores[c]),
             self._detection_context_row(detection_indices[c]))
            for r, c in zip(rows, cols)
        ]
        var_rs = self._predict_var_r(requests)
        for (r, c), var_r in zip(zip(rows, cols), var_rs):
            track = tracks[r]
            kf = track.kf
            if kf is None:
                distances[r, c] = 0.0
                logdets[r, c] = 0.0
                continue
            if var_r is None:
                R = kf.R
            else:
                self._candidate_var_r[(track.id, int(detection_indices[c]))] = var_r
                R = track.config.r_scale * learned_measurement_noise_matrix(
                    var_r, BBOX.from_tlbr(detections[c]),
                    self.config.image_width, self.config.image_height,
                )
            S = kf.H @ kf.P @ kf.H.T + R
            S = 0.5 * (S + S.T) + np.eye(4) * 1e-6
            innovation = tlbr_to_z(detections[c]).reshape(4) - (kf.H @ kf.x).reshape(4)
            try:
                sign, logdet = np.linalg.slogdet(S)
                d2 = float(innovation @ np.linalg.solve(S, innovation))
            except np.linalg.LinAlgError:
                sign, logdet, d2 = -1.0, np.nan, np.inf
            distances[r, c] = d2 if np.isfinite(d2) and d2 >= 0 else np.inf
            logdets[r, c] = logdet if sign > 0 else np.nan
        return distances, logdets

    @staticmethod
    def _learned_association_residual_from_logits(
        logits: np.ndarray,
        candidate_rows: np.ndarray,
        candidate_cols: np.ndarray,
        shape: tuple[int, int],
        residual_clip: float,
    ) -> np.ndarray:
        """Map listwise logits to a bounded, row-relative association cost.

        Training groups candidates by source track and optimizes a softmax
        ranking loss.  Absolute logits are therefore not calibrated across
        rows; applying ``tanh(logit)`` directly can make every candidate look
        bad when a whole row has a negative offset.  For each track, map its
        valid candidates to probabilities and center around the uniform prior:

            residual = 1 / candidate_count - softmax(logit)

        A preferred candidate gets a negative (cost-reducing) residual, a less
        likely candidate gets a positive residual, and each row sums to zero
        before clipping.  Invalid IoU pairs retain a zero residual.
        """
        residual = np.zeros(shape, dtype=float)
        if not len(candidate_rows) or residual_clip == 0:
            return residual
        logits = np.asarray(logits, dtype=float).reshape(-1)
        if len(logits) != len(candidate_rows):
            raise ValueError('one learned-association logit is required per candidate pair')
        finite_logits = np.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        for row in np.unique(candidate_rows):
            positions = np.flatnonzero(candidate_rows == row)
            row_logits = finite_logits[positions]
            shifted = row_logits - np.max(row_logits)
            exp_logits = np.exp(shifted)
            probabilities = exp_logits / np.maximum(exp_logits.sum(), 1e-12)
            centered = (1.0 / len(positions)) - probabilities
            residual[row, candidate_cols[positions]] = np.clip(
                centered, -residual_clip, residual_clip,
            )
        return residual
