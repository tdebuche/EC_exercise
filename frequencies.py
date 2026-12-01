
import numpy as np
import parameters as p
import geometry as g
from scipy.integrate import quad


def theta_b(lam, psi):
    epsilon = g.r(psi) / p.R0
    return np.arccos(
        (lam * (1 + epsilon) - 1) / epsilon
    )

def bounce_frequency(E,lam,psi):
    thetab = theta_b(lam,psi)
    A,B =quad(integrand_bounce, -thetab, thetab,args=(lam,psi))
    omega_b = 2* np.sqrt(2)*g.q(psi) * g.Rmax(psi)/ (np.pi *A)
    
    return np.pi * np.sqrt(E) * p.vth_e / A

def integrand_bounce(theta,lam,psi):
    
    B = g.B(theta,psi)
    
    return(B*g.jac(theta,psi)/np.sqrt(1-lam*B/g.B_min(psi)))
   

import numpy as np
from scipy.integrate import quad
from scipy.constants import e, m_e

import parameters as p
import geometry as g


# Frequence de derive magnetique locale
def omega_d_local(theta, E, lam, psi):

    B = g.B(theta, psi)
    Bmin = g.B_min(psi)
    R = g.R(theta, psi)
    r = g.r(psi)
    q = g.q(psi)

    v2 = E*p.vth_e**2

    vpar2 = v2*(1 - lam*B/Bmin)
    vperp2 = v2*lam*B/Bmin

    # Frequence cyclotron electronique signee
    Omega_ce = -e*B/m_e

    return (
        q/r
        * (vpar2 + vperp2/2)
        / (Omega_ce*R)
        * np.cos(theta)
    )


from scipy.constants import e, m_e


def omega_d_local_normalized(theta, lam, psi):

    B = g.B(theta, psi)
    Bmin = g.B_min(psi)
    s = g.magnetic_shear(psi)

    x = lam * B / Bmin

    return (2 - x) * (
        np.cos(theta) + s * theta * np.sin(theta)
    )


def integrand_drift_normalized(theta, lam, psi):

    return (
        omega_d_local_normalized(theta, lam, psi)
        * integrand_bounce(theta, lam, psi)
    )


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