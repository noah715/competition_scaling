import numpy as np
from functions import Community
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.rank

# Model parameters
nspecies = 25
grid_size = 61
radii = [1, 2, 5]
traits = [1, 2, 3, 4]

nsnaps = 25
nsamples = 1

species = np.nonzero(np.loadtxt("trait_results/abundances_1_trait-3-0.csv", delimiter = ',')[-1, :] > 0)[0]

species = np.arange(25)

# Simulation parameters/initialization
n_iter = nsnaps * nsamples * len(species)
abundances = np.zeros((n_iter, nspecies))
old_survive = np.zeros((n_iter, nspecies))
new_survive = np.zeros((n_iter, nspecies))
species_removed = np.zeros(n_iter)

# com = Community(nspecies, grid_size, radii[rank], 6)

iter = 0

for r2 in traits:
    # species = np.nonzero(np.loadtxt(f"trait_results/abundances_1_trait-{r2}-0.csv", delimiter = ',')[-1, :] > 0)[0]
    species = np.arange(25)

    # Simulation parameters/initialization
    n_iter = nsnaps * nsamples * len(species)
    abundances = np.zeros((n_iter, nspecies))
    old_survive = np.zeros((n_iter, nspecies))
    new_survive = np.zeros((n_iter, nspecies))
    species_removed = np.zeros(n_iter)

    for r in radii:
        iter = 0
        com = Community(nspecies, grid_size, r, 6)

        for i in range(nsnaps):

            if rank == 0:
                print(i)

            grid = np.loadtxt(f"july_snapshots/rank-{rank}_radius-{r}_sim-{r2}_snapshot-{i}.csv", delimiter = ',').astype(np.int64)

            for k in range(nsamples):
                if rank == 0:
                    print(f"   {k}")
                for s in species:
                    if np.sum(grid == s) == grid_size**2:
                        continue

                    com.grid = np.copy(grid)

                    abundances[iter, :] = com.get_size()

                    probs = com.get_probs()

                    old_survive[iter, :] = [np.mean(probs[com.grid == spec + 1]) if np.sum(com.grid == spec + 1) > 0 else 0 for spec in species]

                    com.grid = np.copy(grid)
                    com.grid[com.grid == s + 1] = 0 


                    new_probs = com.get_probs()
                    new_survive[iter, :] = [np.mean(new_probs[com.grid == spec + 1]) if np.sum(com.grid == spec + 1) > 0 else 0 for spec in species]

                    # com.iterate(recruit = False, intermediate = True)
                    # new_survive[iter, :] = com.get_size()

                    species_removed[iter] = s

                    iter += 1

            np.savetxt(f"july_snapshot_results2/rank-{rank}_abundances_radius-{r}_sim-{r2}.csv", abundances, delimiter = ',')
            np.savetxt(f"july_snapshot_results2/rank-{rank}_old_survival_radius-{r}_sim-{r2}.csv", old_survive, delimiter = ',')
            np.savetxt(f"july_snapshot_results2/rank-{rank}_new_survival_radius-{r}_sim-{r2}.csv", new_survive, delimiter = ',')

