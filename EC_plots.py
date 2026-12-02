# -*- coding: utf-8 -*-
"""
@author: Peter Donnel
"""

# Import useful libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Load arrays for their exploitation
vec_R = np.load('vec_R.npy')
vec_theta = np.load('vec_theta.npy')
vec_Ne = np.load('vec_Ne.npy')
vec_Te = np.load('vec_Te.npy')
Vpar = np.load('Vpar.npy')
Vperp = np.load('Vperp.npy')
vec_Power = np.load('vec_Power.npy')
vec_Albajar = np.load('vec_Albajar.npy')
Dn= np.load('Dn.npy')


# Plot the density, temperature and Power profiles
fig0 = plt.figure(0, figsize=(10, 10))
ax01 = fig0.add_subplot(511)
ax01.plot(vec_R, vec_Ne)
ax01.set_ylabel("$N_e$ [$m^{-3}$]", fontsize=20)
ax02 = fig0.add_subplot(512)
ax02.plot(vec_R, vec_Te / (1.602 * 10**(-19)))
ax02.set_ylabel("$T_e$ [eV]", fontsize=20)
ax03 = fig0.add_subplot(513)
ax03.plot(vec_R, (vec_Power[-1] - vec_Power)/vec_Power[-1], '-b')
ax03.plot(vec_R, (vec_Albajar[-1] - vec_Albajar)/vec_Albajar[-1], '--r')
ax03.set_xlabel("$R - R_0$", fontsize=20)
ax03.set_ylabel("$P_{abs}/P_{in}$", fontsize=20)
ax03.legend(["simulation", "theory"])
ax04 = fig0.add_subplot(514)
dP_on_dR = np.diff(vec_Power)
print(np.count_nonzero(dP_on_dR))
ax04.plot(vec_R[1:], dP_on_dR, '-b')
ax04.set_xlabel("$R - R_0$", fontsize=20)
ax04.set_ylabel(r"$dP/dR$ [W/m]", fontsize=20)
ax05 = fig0.add_subplot(515)
ax05.plot(vec_R,vec_theta)
ax05.set_ylabel("$theta0$ [rad]", fontsize=20)

fig0.show()

# Compute the position of maximum absorption
dP_on_dR = np.diff(vec_Power)
iR_max = np.argmax(dP_on_dR)

data = np.transpose(Dn[iR_max, :, :])

# Colormap: white -> blue -> red
cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom",
    ["white", "lightblue", "blue", "darkblue", "red"]
)

fig1 = plt.figure(1, figsize=(10, 10))
fig1.clf()
ax1 = fig1.add_subplot(111)

# Velocity grid
VPAR, VPERP = np.meshgrid(Vpar, Vperp)

# Only display non-zero and finite values
mask = (data > 0) & np.isfinite(data)

x = VPAR[mask]
y = VPERP[mask]
values = data[mask]

# Sort from smallest to largest values
order = np.argsort(values)

# Heatmap with larger points
pcm = ax1.scatter(
    x[order],
    y[order],
    c=values[order],
    cmap=cmap,
    vmin=0,
    vmax=np.nanmax(data),
    s=50,
    marker="s",
    linewidths=0
)

ax1.set_xlabel(r"$v_{\parallel}$", fontsize=20)
ax1.set_ylabel(r"$v_{\perp}$", fontsize=20)
ax1.set_title(r"$D_{n}/(v_{Te}^2 \Omega_{ce})$", fontsize=20)
ax1.set_aspect('equal', 'box')

ax1.set_xlim(Vpar.min(), Vpar.max())
ax1.set_ylim(Vperp.min(), Vperp.max())

plt.colorbar(pcm, ax=ax1)
plt.tight_layout()
plt.show()

print('P_{abs,tot}^{mod} / P_{abs,tot}^{ana}',
      (vec_Power[-1] - vec_Power[1])/(vec_Albajar[-1]-vec_Albajar[1]))

"""saving = input("Do you want to save the figures? [y/n] (default = n)")
if saving == ("y"):
    fig0.savefig("Radial_profiles.png")
    fig1.savefig("Dn_max.png")"""
