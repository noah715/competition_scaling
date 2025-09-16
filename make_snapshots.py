import numpy as np
from functions import Community
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.rank

# Model parameters
nspecies = 25
grid_size = 101
radii = [1, 2, 5, 10, 20, 30, 40, 50]

# Simulation parameters/initialization
n_iter = 2500
data = np.zeros((n_iter, nspecies))
survive = np.zeros((n_iter, nspecies))


com = Community(nspecies, grid_size, radii[rank], 6)

snapshots = np.random.choice(np.arange(1000, 2500), 100, replace = False)
shot = 0

if rank == 0:
    np.savetxt("betas.csv", com.betas, delimiter=',')
    print("Starting simulation")

for i in range(n_iter):
    data[i,:] = com.get_size()

    survive[i,:]  = com.iterate(intermediate = True)

    if i % 100 == 0:
        if rank == comm.size - 1:
            print(f"\tStep {i}")

        np.savetxt(f"results/abundances_rank-{rank}.csv", data, delimiter=",")
        np.savetxt(f"results/survival_rank-{rank}.csv", survive, delimiter=",")

    if np.sum(snapshots == i) > 0:
        np.savetxt(f"snapshots/rank-{rank}_snapshot{shot}")

        shot += 1
        



np.savetxt(f"results/abundances_rank-{rank}.csv", data, delimiter=",")
np.savetxt(f"results/survival_rank-{rank}.csv", survive, delimiter=",")




