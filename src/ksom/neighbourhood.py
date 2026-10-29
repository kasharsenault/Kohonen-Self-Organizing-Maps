import numpy as np

def gaussian_neighbourhood(c, positions, sigma):

    # c     : int, index of the BMU
    #positions : (M,2) array of grid coordinates, one row per node
    #sigma
    #returns

    if sigma <= 0:
        raise ValueError("sigma must be stricly greater than zero ")
    positions = np.asarray(positions, dtype = float)
    d2 = np.sum((positions - positions[c]) ** 2, axis = 1) #squared grid distance

    return np.exp(-d2 / (2.0 * sigma **2))