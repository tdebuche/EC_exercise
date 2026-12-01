import numpy as np

# Géométrie
R0 = 3.0           # Grand rayon [m]
a = 0.5            # Petit rayon [m]
q = 2.0            # Facteur de sécurité
epsilon = a / R0

# Plasma
Te_eV = 1000.0     # Température électronique [eV]
Ti_eV = 1000.0     # Température électronique [eV]
B0 = 3.0      

# Profil du facteur de sécurité
q0 = 1.1
qa = 3.5
q_power = 2
psi_a = B0 * a**2 / (q0 + qa)

     # Champ magnétique [T]

# Constantes
me = 9.109e-31
mp = 1.67e-27 
mi = mp * 1
e = 1.602e-19

# Vitesse thermique
vth_e = np.sqrt(2 * Te_eV * e / me)
vth_i = np.sqrt(2 * Ti_eV * e / mi)

# Grille en vitesses normalisées
N = 300
N_theta = 100
vpar = np.linspace(-3, 3, N)
vperp = np.linspace(0, 3, N)
