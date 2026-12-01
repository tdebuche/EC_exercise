import numpy as np
import parameters as p

def maxwellian(vpar, vperp):
    """
    Distribution maxwellienne normalisée
    dans l'espace des vitesses.
    """
    v2 = vpar**2 + vperp**2
    return np.exp(-v2 / p.vth**2)
