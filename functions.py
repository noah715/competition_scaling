import numpy as np
import scipy.stats as stat

class Community():
    def __init__(self, nspecies, grid_size, interaction_radius, seed = None, traits = False, ntraits = 10, power = 2,
                 normal = False, sigma = 0.00375):

        self.size = grid_size
        self.radius = interaction_radius
        self.species = nspecies

        
        self.betas = np.random.rand(nspecies, nspecies) * 0.015
        np.fill_diagonal(self.betas, np.diagonal(self.betas) + 0.015)

        if seed:
            rng = np.random.default_rng(seed)

            self.betas = rng.uniform(0, 1, (nspecies, nspecies)) * 0.015
            np.fill_diagonal(self.betas, np.diagonal(self.betas) + 0.015)

        if traits:
            rng = np.random.default_rng(seed)

            trait = np.random.rand(nspecies, ntraits)
            trait = trait / np.sqrt(np.sum(trait**2, axis = 1))[:, None]
            scaling = np.random.rand(nspecies) * 0.4 + 0.8


            self.betas = (np.matmul(trait, trait.T) ** 2) * 0.02 * scaling[None, :]
        
        if normal:
            np.random.seed(seed)

            dist = stat.truncnorm((0 - 0.0075)/sigma, (0.015 - 0.0075)/sigma, 0.0075, sigma)
            self.betas = dist.rvs((nspecies, nspecies))
            np.fill_diagonal(self.betas, np.diagonal(self.betas) + 0.015)


        #### For non gridded 
        # self.individuals = np.array((50000, 3))

        # self.size = 100
        # self.abundance = 1000

        # for i in range(self.abundance):
        #     self.individuals[i, :] = [i % 10 + 1, np.random.rand()*100, np.random.rand()*100]

        self.grid = np.random.randint(1, nspecies + 1, (grid_size, grid_size))

    def iterate(self, intermediate = False, recruit = True, spatial_recruit = False, recruit_radius = 1):
        deaths = 0

        old_grid = np.copy(self.grid)

        for i in range(self.size):
            # Slices the grid horizontally (toroidally wrapped)
            gridslice = old_grid[np.asarray(range(i - self.radius, i + self.radius + 1)) % self.size, :]

            for j in range(self.size):
                # Sets focal species
                focal = old_grid[i, j] 

                # Slices the horizontal slice vertically into a chunk
                gridchunk = gridslice[:, np.asarray(range(j - self.radius, j + self.radius + 1)) % self.size]

                # Removes focal individual from the chunk and counts the remaining neighbors
                gridchunk[self.radius + 1, self.radius + 1] = 0
                neighbors = np.asarray([np.sum(gridchunk == i) for i in range(1, self.species + 1)])

                # Correcting for the fact that different radii will impact survival rate
                radius_cor = 8 / ((2*self.radius + 1)**2 - 1)

                survival_prob = np.exp(-np.sum(self.betas[focal - 1, :] * neighbors) * radius_cor)

                if np.random.rand() > survival_prob:
                    self.grid[i, j] = 0
                    deaths += 1


                if (self.grid[i,j] == 0) & (spatial_recruit):
                    if recruit_radius == self.radius:
                        weights = neighbors / np.sum(neighbors)
                        
                        self.grid[i,j] = np.random.choice(np.arange(1, self.species + 1), size = 1, p = weights)
                    else:
                        recruit_gridslice = old_grid[np.asarray(range(i - recruit_radius, i + recruit_radius + 1)) % self.size, :]
                        recruit_gridchunk = recruit_gridslice[:, np.asarray(range(j - recruit_radius, j + recruit_radius + 1)) % self.size]

                        # Removes focal individual from the chunk and counts the remaining neighbors
                        recruit_gridchunk[recruit_radius + 1, recruit_radius + 1] = 0
                        recruit_neighbors = np.asarray([np.sum(gridchunk == i) for i in range(1, self.species + 1)])

                        weights = neighbors / np.sum(neighbors)
                        self.grid[i,j] = np.random.choice(np.arange(1, self.species + 1), size = 1, p = weights)




        if intermediate:
            surv_grid = np.copy(self.grid)

        if recruit:
            # Calc new abundance weights
            new_abundances = np.asarray([np.sum(self.grid == i) for i in range(1, self.species + 1)])
            weights = new_abundances / np.sum(new_abundances)

            # Add new recruits to the grid
            recruits = np.random.choice(np.arange(1, self.species + 1), size = deaths, p = weights)
            self.grid[self.grid == 0] = recruits

        if intermediate:
            return np.asarray([np.sum(surv_grid == i) for i in range(1, self.species + 1)])

        else:
            return
    
    def get_size(self):
        return np.asarray([np.sum(self.grid == i) for i in range(1, self.species + 1)])
    
    def get_probs(self):

        probs = np.zeros((self.size, self.size))
        old_grid = np.copy(self.grid)

        for i in range(self.size):
            # Slices the grid horizontally (toroidally wrapped)
            gridslice = old_grid[np.asarray(range(i - self.radius, i + self.radius + 1)) % self.size, :]

            for j in range(self.size):
                # Sets focal species
                focal = old_grid[i, j] 

                # Slices the horizontal slice vertically into a chunk
                gridchunk = gridslice[:, np.asarray(range(j - self.radius, j + self.radius + 1)) % self.size]

                # Removes focal individual from the chunk and counts the remaining neighbors
                gridchunk[self.radius + 1, self.radius + 1] = 0
                neighbors = np.asarray([np.sum(gridchunk == i) for i in range(1, self.species + 1)])

                # Correcting for the fact that different radii will impact survival rate
                radius_cor = 8 / ((2*self.radius + 1)**2 - 1)

                survival_prob = np.exp(-np.sum(self.betas[focal - 1, :] * neighbors) * radius_cor)

                probs[i,j] = survival_prob

        return probs





        

    

