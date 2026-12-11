"""Unit tests for cutter_rank_reduce 24-digit Decimal shard reduction and retraction."""

from __future__ import annotations

import random
import unittest

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector
from router_bit_reduce.cutter_rank_reduce.service import CutterRankReduceService
from router_bit_reduce.flute_feed_norm.models import NormalizedCutterFeatures


class TestCutterRankReduce(unittest.TestCase):
    """Verify five-state Decimal equivalence, serialization, and late retraction."""

    def _feat(
        self,
        cid: str,
        species: str,
        profile: str,
        raw: float,
        rpm_z: float = 0.2,
        chip_z: float = 0.1,
        chip_delta: float = 0.05,
        active: bool = True,
    ) -> NormalizedCutterFeatures:
        return NormalizedCutterFeatures(
            candidate_id=cid,
            species_code=species,
            cutter_profile=profile,
            shard_id="cnc-a",
            event_ts=1700000200,
            rule_version=1,
            active_mask=active,
            rpm_zscore=rpm_z if active else 0.0,
            chipload_zscore=chip_z if active else 0.0,
            chipload_target_delta=chip_delta if active else 0.0,
            density_ratio=1.05 if active else 0.0,
            helix_factor=0.52 if active else 0.0,
            raw_rank_score=raw if active else 0.0,
            zero_variance_guarded=False,
        )

    def _sample_features(self) -> list[NormalizedCutterFeatures]:
        return [
            self._feat("B-1", "OAK", "spiral_upcut", 3.2134567, 0.31, 0.42, 0.02),
            self._feat("B-2", "OAK", "spiral_upcut", 3.1987654, -0.14, 0.11, -0.04),
            self._feat("B-3", "OAK", "spiral_downcut", 2.8511223, 0.44, -0.22, 0.09),
            self._feat("B-4", "WALNUT", "compression_2flute", 4.1029384, -0.25, 0.55, 0.01),
            self._feat("B-5", "WALNUT", "straight_carbide", 1.7501234, 0.72, -0.35, 0.15),
            self._feat("B-6", "OAK", "spiral_upcut", 99.0, 0.0, 0.0, 0.0, active=False),
        ]

    def test_single_micro_full_shuffled_shard_bit_exact_equivalence(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        feats = self._sample_features()

        full_state = svc.reduce_shard(feats, shard_label="full")
        single_states = [svc.reduce_shard([f], shard_label=f"s-{i}") for i, f in enumerate(feats)]
        merged_single = svc.merge_shards(single_states, merged_label="single")

        micro_states = [
            svc.reduce_shard(feats[i : i + 2], shard_label=f"m-{i}")
            for i in range(0, len(feats), 2)
        ]
        merged_micro = svc.merge_shards(micro_states, merged_label="micro")

        shuffled = list(feats)
        random.Random(42).shuffle(shuffled)
        shuffled_state = svc.reduce_shard(shuffled, shard_label="shuffled")

        self.assertEqual(full_state.state_digest, merged_single.state_digest)
        self.assertEqual(full_state.state_digest, merged_micro.state_digest)
        self.assertEqual(full_state.state_digest, shuffled_state.state_digest)

        r_full = svc.finalize_ranking(full_state)
        r_single = svc.finalize_ranking(merged_single)
        self.assertEqual(r_full.ranking_digest, r_single.ranking_digest)

    def test_late_shard_retraction_restores_exact_pre_commit_state(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        base_feats = self._sample_features()
        late_feats = [
            self._feat("L-1", "OAK", "spiral_upcut", 1.11, 0.8, -0.5, 0.3),
            self._feat("L-2", "BIRCH", "flush_trim_3flute", 2.95, 0.1, 0.2, 0.02),
        ]
        base_state = svc.reduce_shard(base_feats, shard_label="base")
        late_state = svc.reduce_shard(late_feats, shard_label="late")
        combined = svc.merge_shards([base_state, late_state], merged_label="combined")
        self.assertIn("BIRCH::flush_trim_3flute", combined.buckets)

        restored = svc.retract_shard(combined, late_state, result_label="restored")
        self.assertNotIn("BIRCH::flush_trim_3flute", restored.buckets)
        self.assertEqual(restored.state_digest, base_state.state_digest)
        self.assertEqual(restored.total_active, base_state.total_active)

    def test_retraction_underflow_and_unknown_bucket_rejected(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        base_state = svc.reduce_shard([self._feat("B-1", "OAK", "spiral_upcut", 2.0)])
        unknown = svc.reduce_shard([self._feat("B-9", "TEAK", "straight_carbide", 2.0)])
        with self.assertRaises(ValueError):
            svc.retract_shard(base_state, unknown)
        too_many = svc.reduce_shard(
            [
                self._feat("B-1", "OAK", "spiral_upcut", 2.0),
                self._feat("B-2", "OAK", "spiral_upcut", 2.0),
            ]
        )
        with self.assertRaises(ValueError):
            svc.retract_shard(base_state, too_many)

    def test_masked_only_bucket_excluded_from_ranked_entries(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        state = svc.reduce_shard(
            [self._feat("M-1", "CHERRY", "straight_carbide", 5.0, active=False)]
        )
        res = svc.finalize_ranking(state)
        self.assertEqual(res.total_active, 0)
        self.assertEqual(res.total_masked, 1)
        self.assertEqual(len(res.ranked_entries), 0)

    def test_deterministic_tie_breaking_by_profile_name(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        state = svc.reduce_shard(
            [
                self._feat("B-1", "OAK", "z_profile", 3.0, 0.0, 0.0, 0.0),
                self._feat("B-2", "OAK", "a_profile", 3.0, 0.0, 0.0, 0.0),
            ]
        )
        ranked = svc.finalize_ranking(state).ranked_entries
        self.assertEqual([r.cutter_profile for r in ranked], ["a_profile", "z_profile"])
        self.assertEqual([r.rank_position for r in ranked], [1, 2])

    def test_serialize_and_deserialize_preserves_exact_decimal_digest(self) -> None:
        svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        state = svc.reduce_shard(self._sample_features())
        payload = svc.serialize_state(state)
        restored = svc.deserialize_state(payload)
        self.assertEqual(state.state_digest, restored.state_digest)
        self.assertEqual(state.buckets, restored.buckets)

    def test_merge_rejects_cross_version_shards(self) -> None:
        s1 = CutterRankReduceService(RankWeightVector(rule_version=1)).reduce_shard(
            [self._feat("B-1", "OAK", "spiral_upcut", 2.0)]
        )
        s2 = CutterRankReduceService(RankWeightVector(rule_version=2)).reduce_shard(
            [self._feat("B-2", "OAK", "spiral_upcut", 2.5)]
        )
        with self.assertRaises(ValueError):
            CutterRankReduceService(RankWeightVector(rule_version=2)).merge_shards([s1, s2])


if __name__ == "__main__":
    unittest.main()
