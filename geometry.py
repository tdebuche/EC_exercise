import numpy as np
import parameters as p
import numpy as np


def q(psi):
    return p.q0 + (p.qa - p.q0) * psi / p.psi_a

def dq_dpsi(psi):
    return (p.qa - p.q0) / p.psi_a

def r(psi):
    return np.sqrt(
        (2 * p.q0 * psi
         + (p.qa - p.q0) * psi**2 / p.psi_a)
        / p.B0
    )

def R(theta, psi):
    return p.R0 + r(psi) * np.cos(theta)

def Rmax(psi):
    return R(0, psi)

def B(theta, psi):
    return p.B0 * p.R0 / R(theta, psi)

def B_min(psi):
    return B(0, psi)

def B_max(psi):
    return B(np.pi, psi)

def jac(theta, psi):
    return q(psi) * R(theta, psi)**2 / (p.R0 * p.B0)

def magnetic_shear(psi):

    dq_dpsi = (p.qa - p.q0)/p.psi_a

    return p.B0*r(psi)**2/q(psi)**2*dq_dpsi

"""
def q_from_r(r):
    rho = np.asarray(r) / p.a
    return p.q0 + (p.qa - p.q0) * rho**p.q_power

def r_from_psi(psi, q):
    return np.sqrt(2 * q * psi / p.B0)

def q(psi,q):
    r = r_from_psi(psi, q)
    return q_from_r(r)

def B(psi, theta,q):
    r = r_from_psi(psi,q)
    epsilon = r / p.R0
    return p.B0 / (1 + epsilon * np.cos(theta))

def"""