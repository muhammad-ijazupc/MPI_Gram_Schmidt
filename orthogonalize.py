
import numpy as np
from mpi4py import MPI


def dist_dot(comm, x, y):
    """Compute the global dot product of distributed vectors."""

    local_sum = np.array([np.dot(x, y)], dtype=np.float64)
    global_sum = np.zeros(1, dtype=np.float64)

    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)

    return float(global_sum[0])


def dist_norm(comm, x):
    """Compute the global Euclidean norm."""

    return float(np.sqrt(dist_dot(comm, x, x)))


def orthonormalize_three(comm, v1, v2, v3):
    """Orthonormalize three distributed vectors using Modified Gram-Schmidt."""

    # Make copies of the input vectors
    w1, w2, w3 = v1.copy(), v2.copy(), v3.copy()

    # Step 1: Normalize w1
    q1 = w1 / dist_norm(comm, w1)

    # Step 2: Remove q1 projections using one Allreduce
    local_p = np.array(
        [np.dot(q1, w2), np.dot(q1, w3)],
        dtype=np.float64
    )

    global_p = np.zeros(2, dtype=np.float64)
    comm.Allreduce(local_p, global_p, op=MPI.SUM)

    w2 -= global_p[0] * q1
    w3 -= global_p[1] * q1

    # Step 3: Normalize w2
    q2 = w2 / dist_norm(comm, w2)

    # Step 4: Remove q2 projection from w3
    w3 -= dist_dot(comm, q2, w3) * q2

    # Step 5: Normalize w3
    q3 = w3 / dist_norm(comm, w3)

    return q1, q2, q3


def check_basis(comm, q1, q2, q3, tol=1e-10):
    """Check that three distributed vectors form an orthonormal basis."""

    norms = [
        dist_norm(comm, q1),
        dist_norm(comm, q2),
        dist_norm(comm, q3)
    ]

    dots = [
        dist_dot(comm, q1, q2),
        dist_dot(comm, q1, q3),
        dist_dot(comm, q2, q3)
    ]

    if comm.Get_rank() == 0:
        print(f"Norms (want 1.0): {norms[0]:.6f}, {norms[1]:.6f}, {norms[2]:.6f}")
        print(f"Dots (want 0.0):  {dots[0]:.2e}, {dots[1]:.2e}, {dots[2]:.2e}")

    return (
        all(abs(norm - 1.0) < tol for norm in norms)
        and all(abs(dot) < tol for dot in dots)
    )


def make_test_vectors(comm):
    """Generate three distributed non-orthogonal test vectors."""

    rank = comm.Get_rank()

    rng = np.random.default_rng(seed=100 + rank)

    # Each rank chooses its own local size
    n_local = int(rng.integers(50, 200))

    # Find global starting offset using Exscan
    my_n = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)

    comm.Exscan(my_n, offset, op=MPI.SUM)

    if rank == 0:
        offset[0] = 0

    # Generate the global index range for this rank
    x = np.arange(
        offset[0],
        offset[0] + n_local,
        dtype=np.float64
    )

    # Create three non-orthogonal vectors
    v1 = np.ones(n_local, dtype=np.float64)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)

    return v1, v2, v3

if __name__ == "__main__":

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Generate distributed test vectors
    v1, v2, v3 = make_test_vectors(comm)

    # Orthonormalize the three vectors
    q1, q2, q3 = orthonormalize_three(comm, v1, v2, v3)

    # Check the orthonormal basis
    valid = check_basis(comm, q1, q2, q3)

    # Calculate global vector size
    local_n = np.array([len(v1)], dtype=np.int64)
    global_n = np.zeros(1, dtype=np.int64)

    comm.Allreduce(local_n, global_n, op=MPI.SUM)

    if rank == 0:
        print("\nGram-Schmidt orthogonalization completed.")
        print("Number of MPI processes:", size)
        print("Global vector size:", global_n[0])
        print("Orthonormal basis valid:", valid)
