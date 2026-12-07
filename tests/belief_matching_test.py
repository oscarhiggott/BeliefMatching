import os
from typing import List

import pymatching
from scipy.sparse import csc_matrix
import stim
import numpy as np
import sinter
import pytest

from beliefmatching import (
    iter_set_xor,
    dict_to_csc_matrix,
    detector_error_model_to_check_matrices,
    BeliefMatching,
    BeliefMatchingSinterDecoder,
)

test_dir = os.path.dirname(os.path.realpath(__file__))


def assert_csc_eq(sparse_mat: csc_matrix, dense_mat: List[List[int]]) -> None:
    assert (sparse_mat != csc_matrix(dense_mat)).nnz == 0


def test_iter_set_xor():
    assert iter_set_xor([[0, 1, 2, 5]]) == frozenset((0, 1, 2, 5))
    assert iter_set_xor([[0, 1], [1, 2]]) == frozenset((0, 2))
    assert iter_set_xor([[4, 1, 9, 2], [4, 2, 5, 10]]) == frozenset((1, 5, 9, 10))


def test_dict_to_csc_matrix():
    m = dict_to_csc_matrix(
        {0: frozenset((0, 3)), 1: frozenset((2, 4)), 3: frozenset((1, 3))}, shape=(5, 5)
    )
    assert (
        m
        != csc_matrix(
            [
                [1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 1, 0],
                [0, 1, 0, 0, 0],
            ]
        )
    ).nnz == 0


def test_dem_to_check_matrices():
    dem = stim.DetectorErrorModel.from_file(
        os.path.join(test_dir, "one_hyperedge_decomposed.dem")
    )
    mats = detector_error_model_to_check_matrices(dem)
    assert_csc_eq(mats.check_matrix, [[1, 1, 0], [1, 0, 1], [1, 0, 1], [1, 1, 0]])
    assert_csc_eq(mats.observables_matrix, [[1, 1, 0], [0, 1, 1]])
    assert_csc_eq(mats.edge_check_matrix, [[1, 0], [0, 1], [0, 1], [1, 0]])
    assert_csc_eq(mats.edge_observables_matrix, [[1, 0], [1, 1]])
    assert_csc_eq(mats.hyperedge_to_edge_matrix, [[1, 1, 0], [1, 0, 1]])
    assert np.allclose(mats.priors, np.array([0.22, 0.2, 0.46]))


def generate_shot_data():
    d = 7
    p = 0.007
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        rounds=d,
        distance=d,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        after_clifford_depolarization=p,
    )
    circuit.to_file(f"surface_code_rotated_memory_x_d_{d}_p_{p}.stim")
    dem = circuit.detector_error_model(decompose_errors=True)
    dem.to_file(f"surface_code_rotated_memory_x_d_{d}_p_{p}.dem")

    num_shots = 500

    sampler = circuit.compile_detector_sampler()
    shot_data = sampler.sample(
        num_shots, separate_observables=False, append_observables=True
    )
    stim.write_shot_data_file(
        data=shot_data,
        path=f"surface_code_rotated_memory_x_d_{d}_p_{p}_{num_shots}_shots.b8",
        num_detectors=dem.num_detectors,
        num_observables=dem.num_observables,
        format="b8",
    )


def test_belief_matching_surface_code():
    circuit = stim.Circuit.from_file(
        os.path.join(test_dir, "surface_code_rotated_memory_x_d_7_p_0.007.stim")
    )
    dem = stim.DetectorErrorModel.from_file(
        os.path.join(test_dir, "surface_code_rotated_memory_x_d_7_p_0.007.dem")
    )

    bm_dem_init = BeliefMatching(dem, max_bp_iters=20, bp_method="product_sum")
    bm_dem_class = BeliefMatching.from_detector_error_model(
        dem, max_bp_iters=20, bp_method="product_sum"
    )
    bm_circuit_init = BeliefMatching(circuit, max_bp_iters=20, bp_method="product_sum")
    bm_circuit_class = BeliefMatching.from_stim_circuit(
        circuit, max_bp_iters=20, bp_method="product_sum"
    )

    matching = pymatching.Matching.from_detector_error_model(dem)
    shot_data = stim.read_shot_data_file(
        path=os.path.join(
            test_dir, "surface_code_rotated_memory_x_d_7_p_0.007_500_shots.b8"
        ),
        format="b8",
        num_detectors=dem.num_detectors,
        num_observables=dem.num_observables,
    )

    shots = shot_data[:, 0 : dem.num_detectors]
    observables = shot_data[:, dem.num_detectors :]

    predicted_observables = matching.decode_batch(shots)
    num_mistakes_pm = np.sum(np.any(predicted_observables != observables, axis=1))
    assert num_mistakes_pm == 11

    for bm in (bm_dem_init, bm_dem_class):
        predicted_observables = bm.decode_batch(shots)
        num_mistakes_bm = np.sum(np.any(predicted_observables != observables, axis=1))
        assert num_mistakes_bm == 7

    for bm in (bm_circuit_init, bm_circuit_class):
        num_mistakes_bm = 0
        for i in range(shots.shape[0]):
            predicted_obs_bm = bm.decode(shots[i, :])
            actual_obs = observables[i, :]
            num_mistakes_bm += not np.array_equal(actual_obs, predicted_obs_bm)
        assert num_mistakes_bm == 7


try:
    from ldpc import BpDecoder  # noqa: F401

    _is_ldpc_v2 = True
except ImportError:
    _is_ldpc_v2 = False


@pytest.mark.skipif(
    not _is_ldpc_v2, reason="This test requires ldpc package version 2.x or higher."
)
def test_belief_matching_surface_code_serial():
    dem = stim.DetectorErrorModel.from_file(
        os.path.join(test_dir, "surface_code_rotated_memory_x_d_7_p_0.007.dem")
    )

    bm = BeliefMatching(
        dem,
        max_bp_iters=5,
        bp_method="product_sum",
        schedule="serial",
        random_schedule_seed=0,
    )

    shot_data = stim.read_shot_data_file(
        path=os.path.join(
            test_dir, "surface_code_rotated_memory_x_d_7_p_0.007_500_shots.b8"
        ),
        format="b8",
        num_detectors=dem.num_detectors,
        num_observables=dem.num_observables,
    )

    shots = shot_data[:, 0 : dem.num_detectors]
    observables = shot_data[:, dem.num_detectors :]

    predicted_observables = bm.decode_batch(shots)
    _ = np.sum(np.any(predicted_observables != observables, axis=1))


def generate_trivial_circuit_task():
    yield sinter.Task(
        circuit=stim.Circuit("""X_ERROR(0.1) 0
M 0
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(4) rec[-1]"""),
    )


def test_belief_matching_sinter_multiple_obs():
    sinter.collect(
        num_workers=1,
        max_shots=1_000_000,
        max_errors=1000,
        tasks=generate_trivial_circuit_task(),
        decoders=["beliefmatching"],
        custom_decoders={"beliefmatching": BeliefMatchingSinterDecoder()},
    )


def test_obs_map_picks_highest_probability_mechanism():
    # Two mechanisms share a detector pattern but differ in observables (issue #4).
    # The higher-probability mechanism's observables must be selected, and the result
    # must not depend on the order of the error instructions in the DEM. This covers
    # both the hyperedge-level matrix (used when BP converges) and the edge-level
    # matrix (used by the matching fallback).
    dem_a = stim.DetectorErrorModel("error(0.4) D0 L0\nerror(0.001) D0 L1")
    dem_b = stim.DetectorErrorModel("error(0.001) D0 L1\nerror(0.4) D0 L0")
    mats_a = detector_error_model_to_check_matrices(dem_a)
    mats_b = detector_error_model_to_check_matrices(dem_b)
    assert_csc_eq(mats_a.observables_matrix, [[1], [0]])
    assert_csc_eq(mats_b.observables_matrix, [[1], [0]])
    assert_csc_eq(mats_a.edge_observables_matrix, [[1], [0]])
    assert_csc_eq(mats_b.edge_observables_matrix, [[1], [0]])
    # The probability merge is unchanged by this fix.
    assert np.allclose(mats_a.priors, mats_b.priors)
    assert np.allclose(mats_a.priors, np.array([0.4 + 0.001 - 2 * 0.4 * 0.001]))


def test_obs_map_single_mechanism_unchanged():
    # Hyperedges and edges with a single mechanism keep their observables, so the
    # matrices are identical to the pre-fix behaviour for ordinary DEMs.
    dem = stim.DetectorErrorModel("error(0.3) D0 D1 L0\nerror(0.05) D1 D2 L1")
    mats = detector_error_model_to_check_matrices(dem)
    assert_csc_eq(mats.observables_matrix, [[1, 0], [0, 1]])
    assert_csc_eq(mats.edge_observables_matrix, [[1, 0], [0, 1]])


def test_obs_map_tie_break_is_deterministic():
    # More than two candidates, with two equal probabilities: the tie must be broken
    # deterministically (smallest sorted observable indices), independently of the
    # order in which the mechanisms appear in the DEM.
    dem_a = stim.DetectorErrorModel(
        "error(0.3) D0 L2\nerror(0.4) D0 L1\nerror(0.4) D0 L0"
    )
    dem_b = stim.DetectorErrorModel(
        "error(0.4) D0 L0\nerror(0.3) D0 L2\nerror(0.4) D0 L1"
    )
    mats_a = detector_error_model_to_check_matrices(dem_a)
    mats_b = detector_error_model_to_check_matrices(dem_b)
    # L1 and L0 tie at 0.4; the deterministic tie-break selects {L0}.
    expected = [[0], [1], [0]]
    assert_csc_eq(mats_a.observables_matrix, expected)
    assert_csc_eq(mats_b.observables_matrix, expected)
    assert np.allclose(mats_a.priors, mats_b.priors)
