

import numpy as np
import parameters as p
import geometry as g

from scipy.integrate import quad
from scipy.constants import e, m_e


# Angle de rebroussement en angle de champ droit
def theta_b(lam, psi):

    epsilon = g.r(psi) / p.R0

    return np.arccos(
        (lam - 1 + epsilon) / (lam * epsilon)
    )


# Integrande de rebond
def integrand_bounce(theta, lam, psi):

    epsilon = g.r(psi) / p.R0
    q = g.q(psi)

    R = p.R0 * (1 - epsilon**2) / (
        1 - epsilon * np.cos(theta)
    )

    x = lam * (1 - epsilon * np.cos(theta)) / (
        1 - epsilon
    )

    return q * R / np.sqrt(1 - x)


# Frequence de rebond
def bounce_frequency(E, lam, psi):

    thetab = theta_b(lam, psi)

    A, _ = quad(
        integrand_bounce,
        -thetab, thetab,
        args=(lam, psi)
    )

    return np.pi * np.sqrt(E) * p.vth_e / A


# Facteur geometrique de derive
def drift_geometry(theta, psi):

    epsilon = g.r(psi) / p.R0
    s = g.magnetic_shear(psi)

    c = np.cos(theta)

    return (
        (1 + epsilon**2)*c - 2*epsilon
        + s*(1 - epsilon**2)*theta*np.sin(theta)
    ) / (
        np.sqrt(1 - epsilon**2)
        * (1 - epsilon*c)
    )

# Frequence de derive magnetique locale
def omega_d_local(theta, E, lam, psi):

    epsilon = g.r(psi) / p.R0
    r = g.r(psi)
    q = g.q(psi)

    R = p.R0 * (1 - epsilon**2) / (
        1 - epsilon * np.cos(theta)
    )

    # Conversion vers l'angle geometrique
    theta_g = 2 * np.arctan2(
        np.sqrt(1 + epsilon) * np.sin(theta / 2),
        np.sqrt(1 - epsilon) * np.cos(theta / 2)
    )

    B = g.B(theta_g, psi)
    Bmin = g.B_min(psi)

    v2 = E * p.vth_e**2

    vpar2 = v2 * (1 - lam * B / Bmin)
    vperp2 = v2 * lam * B / Bmin

    # Frequence cyclotron electronique signee
    Omega_ce = -e * B / m_e

    return (
        -q / r
        * (vpar2 + vperp2 / 2)
        / (Omega_ce * R)
        * drift_geometry(theta, psi)
    )


# Frequence de derive locale normalisee
def omega_d_local_normalized(theta, lam, psi):

    epsilon = g.r(psi) / p.R0

    x = lam * (1 - epsilon * np.cos(theta)) / (
        1 - epsilon
    )

    return (2 - x) * drift_geometry(theta, psi)


# Integrande de derive normalisee
def integrand_drift_normalized(theta, lam, psi):

    return (
        omega_d_local_normalized(theta, lam, psi)
        * integrand_bounce(theta, lam, psi)
    )


# Frequence de precession normalisee
def drift_frequency_normalized(lam, psi):

    thetab = theta_b(lam, psi)

    A, _ = quad(
        integrand_bounce,
        -thetab, thetab,
        args=(lam, psi)
    )

    D, _ = quad(
        integrand_drift_normalized,
        -thetab, thetab,
        args=(lam, psi)
    )

    return D / A