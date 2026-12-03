
import numpy as np
from mpi4py import MPI

from orthogonalize import (
    dist_dot,
    dist_norm,
    make_test_vectors,
    orthonormalize_three,
    check_basis
)


def run_tests():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Test 1: Distributed dot product
    x = np.array([rank + 1.0, 2.0])
    y = np.array([2.0, 1.0])

    dot = dist_dot(comm, x, y)
    expected_dot = size * (size + 3)

    assert np.isclose(dot, expected_dot), "Dot product test failed"

    # Test 2: Distributed norm
    norm = dist_norm(comm, x)

    expected_norm = np.sqrt(
        size * (size + 1) * (2 * size + 1) / 6 + 4 * size
    )

    assert np.isclose(norm, expected_norm), "Norm test failed"

    # Test 3: Modified Gram-Schmidt
    v1, v2, v3 = make_test_vectors(comm)

    q1, q2, q3 = orthonormalize_three(comm, v1, v2, v3)

    valid = check_basis(comm, q1, q2, q3)

    assert valid, "Orthonormalization test failed"

    if rank == 0:
        print("\nAll tests passed successfully!")
        print("Number of MPI processes:", size)


if __name__ == "__main__":
    run_tests()
