"""YNyn0 transformer primitive (pydae.uds.transformers.trafo_yprim): star-star with both
neutrals as bus node 3, no phase shift."""
import numpy as np
import pytest

from pydae.uds.transformers.transformers import trafo_yprim

S_N, U_1, U_2, Z = 1e6, 20e3, 400.0, 0.01 + 0.06j


@pytest.fixture(scope="module")
def yprim():
    Y, nodes_j, nodes_k = trafo_yprim(S_N, U_1, U_2, Z, connection="YNyn0")
    assert Y.shape == (8, 8) and nodes_j == [0, 1, 2, 3] and nodes_k == [0, 1, 2, 3]
    return Y


def test_no_load_ratio_and_no_phase_shift(yprim):
    a = np.exp(-2j * np.pi / 3)
    V1 = U_1 / np.sqrt(3) * np.array([1, a, a * a])
    Vj = np.r_[V1, 0.0]                                    # HV neutral grounded
    k = [0, 1, 2]                                          # LV phases open, LV neutral grounded
    Vk = np.linalg.solve(yprim[4:, 4:][np.ix_(k, k)], -yprim[4:, :4][k, :] @ Vj)
    assert np.allclose(Vk / (U_2 / np.sqrt(3)), V1 / (U_1 / np.sqrt(3)), atol=1e-9)


def test_short_circuit_current(yprim):
    a = np.exp(-2j * np.pi / 3)
    Vj = np.r_[U_1 / np.sqrt(3) * np.array([1, a, a * a]), 0.0]
    I = yprim[:4, :4] @ Vj                                 # LV shorted to its grounded neutral
    assert abs(I[0]) / (S_N / (np.sqrt(3) * U_1)) == pytest.approx(1 / abs(Z), rel=1e-9)
