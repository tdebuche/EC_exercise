# -*- coding: utf-8 -*-
"""
Created in 2023

@author: XG123794 & PD247651
"""
#-------------------------------------------------------
# Compute dispersion relation TEM
#     Dom = epsilon_T - 1. -  [omega * (1 - f_t*eps_T)
#     - 1.5 + 1/eta ] * <G(eps_d,omega*k_d)>_lambda
# where G(epsilon,omega) =
# 2/sqrt(pi) int(0,+infty, dE E**0.5 exp(-E)/(E-omega-i*epsilon) )  
# It can be shown that G(omega)= 2. + 2. * u * Z(u)
# where u = epsilon*omega**0.5.
# Average over lambda is defined as
# <...>_lambda = integ(lambda_moins, lambda_plus, 
#    dlambda /(2**0.5*Omegabar_b) ... )/ f_t
# f_t =  integ(lambda_moins, lambda_plus, 
#    dlambda /(2**0.5*Omegabar_b) ) is the fraction of trapped electrons
# Integral over lambda is transformed in an integral over theta_0
# k_d = K_d/<K_d>_lambda, K_d=1/Omega_d
#  eps_d =  sign(K_d)
# epsilon_T = 1/(f_t*A_T) 
# and A_T is dLogT/dr, T temperature
# epsilon_T  must be between 0 and 1
#
#-------------------------------------------------------

import scipy 
import scipy.integrate
import scipy.optimize
import matplotlib.pyplot as plt
import numpy as np
#from cxroots import Rectangle

#-------------------------------------------------------
#-------------------------------------------------------
# Parameters
#-------------------------------------------------------
#-------------------------------------------------------

# Plasma

eta = 1000            # parameter eta

C_orb = 1.0           # orbit width effect - coefficient in Bessel function

D_mode = 0.0          # mode width effect - coefficient in Gaussian shape

epsilon_Dom = 0.00001 # accuracy on 1/Dom

    
# Switch to old dispersion relation if 0 - 1 otherwise
    
eps_disp = 1.

# Looking for a zero  0:no search 1:Newton method  2=Davies
# Newton requires a tolerance
# Davies makes a search within a disk of radius Omega_rad centered
#  on Omega_centre 
    
iroot = 1

tolerance = 0.001    # tolerance Newton

Omega_radius = 3.0   # Centre disk Davies


# Geometry

epsilon_s = 0.1          # inverse aspect ratio r_s/R_0

alpha_s = 0.0            # MHD alpha parameter  

shear_s = 2.0            # magnetic shear nominal

q_s = 2.0                # safety factor
 
kappa_s = 1           # elongation scan triangularity

delta_s = 0       # triangularity circular or scan elongation


# Conversion
# Belli : delta_s = 0.19/0.46 * (kappa_s - 1.)
# Culham E function - must be <1 
 
E_s = (kappa_s - 1.) / (kappa_s + 1.)  
       
# Culham T function

T_s = 1./4. * delta_s   

# Temperature gradient scan
A_T_max = 30

N_A_T = 100

A_T_vec = np.linspace( A_T_max, 0.0, N_A_T )


#-------------------------------------------------------
# 2D mesh in frequency
#-------------------------------------------------------

omega_R_min = 0.0

omega_R_max = 5.0

omega_I_min = 0.01

omega_I_max = 5.0

N_omega_R = 50

N_omega_I = 50

omega_R = np.linspace( omega_R_min , omega_R_max , N_omega_R )

omega_I = np.linspace( omega_I_min , omega_I_max , N_omega_I )

Omega_R, Omega_I = np.meshgrid( omega_R, omega_I )

       

# Meshes
#-------------------------------------------------------
# Integration over variable v
# Variable v spans the interval [0 pi/2]
# cos(theta) = 1 - 2 *chi**2 sin(v)**2
# sin(theta) = 2*chi*sin(v)*( 1 - chi**2*sin(v)**2 )**0.5
# chi = sin(theta_b/2) , theta_b is the bounce angle
#-------------------------------------------------------
N_v = 1000

v_max = 0.5 * np.pi * ( 1. - 1./float(N_v) )

v_min = 0.

v_mesh = np.linspace(v_min , v_max , N_v )

d_v = np.mean(np.diff(v_mesh))

#-------------------------------------------------------
# Integration over bounce angle variable theta_b_mesh
#-------------------------------------------------------

N_theta_b = 1000

theta_b_max = np.pi * ( 1. - 1./float(N_theta_b) )

theta_b_min = 0.

theta_b_mesh = np.linspace(theta_b_min , theta_b_max , N_theta_b)

d_theta_b =  np.mean(np.diff(theta_b_mesh))

# Regularisation singularity in K_d when Omega_d changes sign

epsilon_regul = 1. / N_theta_b 


#-------------------------------------------------------
# Derived quantities and definitions
# lambda = mu*B_min/E
# Shafranov shift included in R_0
# P_s included in r_s
# ------------------------------------------------------

R_max = 1. / epsilon_s + 1. - E_s + T_s

R_min = 1. / epsilon_s - 1. + E_s + T_s

B_min = 1. / R_max 

B_max = 1. / R_min


#-------------------------------------------------------
#-------------------------------------------------------
# Filter for integration in v
#-------------------------------------------------------
#-------------------------------------------------------

filter_integ = np.ones(np.size(v_mesh))

filter_integ[0] = 0.5

filter_integ[N_v - 1] = 0.5

#-------------------------------------------------------
#-------------------------------------------------------
# Filter for integration in theta_b
#-------------------------------------------------------
#-------------------------------------------------------

filter_integ_theta_b = np.ones(np.size(theta_b_mesh))

filter_integ_theta_b[0] = 0.5

filter_integ_theta_b[N_theta_b  - 1] = 0.5

#-------------------------------------------------------

#-------------------------------------------------------
#-------------------------------------------------------
# Major radius, vertical length , derivatives
#-------------------------------------------------------
#-------------------------------------------------------
#-------------------------------------------------------
#-------------------------------------------------------
# Major radius, vertical length , derivatives, local polopidal radius a_s
#-------------------------------------------------------
#-------------------------------------------------------
def R_s(epsilon_s , E_s , T_s  , theta):
    
    R_s = 1./epsilon_s  + ( 1 - E_s ) * np.cos(theta) + \
          T_s * np.cos(2. * theta)
         
    return R_s

# Function b_s defined as B_s/B_min = R_max/R_s

def b_s(epsilon_s , E_s , T_s , theta):
          
    b_s = R_max / R_s( epsilon_s , E_s , T_s  , theta )
         
    return b_s

def Z_s(epsilon_s ,  E_s , T_s  , theta):
    
    Z_s = ( 1 + E_s ) * np.sin(theta) - \
          T_s * np.sin(2. * theta)
         
    return Z_s

def derR_s(epsilon_s ,  E_s , T_s  , theta):
    
    derR_s = - ( 1. - E_s ) * np.sin(theta) + \
          - 2. * T_s * np.sin(2. * theta)
         
    return derR_s

def derZ_s(epsilon_s , E_s , T_s , theta):
    
    derZ_s = ( 1 + E_s ) * np.cos(theta) - \
          2. * T_s * np.cos(2. * theta)
         
    return derZ_s


def ar_s(epsilon_s , E_s , T_s , theta):
    
    derR_s_theta =  derR_s(epsilon_s , E_s , T_s , theta)
    
    derZ_s_theta =  derZ_s(epsilon_s , E_s , T_s , theta)
    
    ar_s = ( derR_s_theta**2 + derZ_s_theta**2 )**0.5
         
    return ar_s

#-------------------------------------------------------
#-------------------------------------------------------
# # Computation of k_s for local shear
#-------------------------------------------------------
#-------------------------------------------------------

# Computation of ktilde

def k_s(epsilon_s , E_s , T_s , theta):
    
    k_s = ( 1 - E_s )*np.cos(theta) + \
              T_s * np.cos(2. * theta)
              
    k_s = k_s/ar_s(epsilon_s , E_s , T_s , theta)**2
         
    return k_s

#-------------------------------------------------------
#-------------------------------------------------------
# Function that describes the singularity in v
#-------------------------------------------------------
#-------------------------------------------------------
def Res( chi, v):
    
    Res =  ( 1. - chi**2 * np.sin(v)**2 )**0.5 
         
    return Res


#-------------------------------------------------------
#-------------------------------------------------------
# Gom is the function 2/pi**0.5*Int(0,+infty,
#   dE E**0.5 exp(-E) / (E - omega - 1J * epsilon) ) 
#-------------------------------------------------------
#-------------------------------------------------------

def GandGderom( omega , epsilon ):
    
    u =  epsilon * omega**0.5
    # Z_aux is the plasma dispersion function of u
    Z_aux = 1j * np.pi**0.5 * scipy.special.wofz(u)

    Gom = 2. + 2. * u * Z_aux

    #  Proxy for 1/u
    
    eps_Z = 1e-9
    
    unsuru = u / (u**2 + eps_Z**2)
    
    Gderom = - 2. + ( 1. - 2. * u**2 ) * Z_aux * unsuru 
         
    return Gom , Gderom


#-------------------------------------------------------
#-------------------------------------------------------
# Compute dispersion relation
#-------------------------------------------------------
#-------------------------------------------------------
def Domega( Omega, eps_T ):
    
    # Compute G and derivative        
    
#    Aux_Gom , Aux_Gom_der = GandGderom(  Omega * k_d  , epsilon_d )
    Aux_Gom , Aux_Gom_der = GandGderom( np.outer( Omega, k_d )  , epsilon_d )
    
    # Weight in integral 1/ (2**0.5 * Omega_b)    
    
    Aux_Gom = Aux_Gom * K_b_mesh / 2**0.5
    
    # Change of variable from lambda to theta_b      
    
    der_s_theta_b = np.abs( derR_s(epsilon_s ,  E_s ,
                                  T_s  , theta_b_mesh ) ) / R_max     
     
    Aux_Gom = Aux_Gom *  der_s_theta_b 
    
    # Orbit width effect - multiply by J_0^2(C * theta_b) 
    
    cut_off = scipy.special.j0(C_orb * theta_b_mesh)**2
        
    # Mode width effect  - multiply by exp( - D_mode * theta_b**2)
    
    cut_off = cut_off * np.exp(- D_mode * theta_b_mesh**2 )
    
    Aux_Gom = Aux_Gom * cut_off
    
    # Prefactor k_d    
    
    Aux_Gom_1 = Aux_Gom * k_d
    
    Aux_Gom_2 = Aux_Gom * k_d**2  
    
    # Integration over theta_b     
    Mean_bracket_1 = d_theta_b *  np.sum( filter_integ_theta_b * Aux_Gom_1, axis=1 ) 
    
    Mean_bracket_2 = d_theta_b *  np.sum( filter_integ_theta_b * Aux_Gom_2, axis=1 )    

    # Reshaping in form a 2D array if needed
    if np.size(Omega)>1:
        Mean_bracket_1 = np.reshape(Mean_bracket_1, (N_omega_I, N_omega_R))
        
        Mean_bracket_2 = np.reshape(Mean_bracket_2, (N_omega_I, N_omega_R))
    # Prefactor
    
    Average_1 = - ( Omega * eps_disp * f_t * eps_T +  
                   1.5  - 1. / eta ) *  Mean_bracket_1    

    Average_2 = Omega *  Mean_bracket_2
    
    Mean_bracket = (Average_1 +  Average_2) / f_t
    
    # Compute D(Omega)   

    Domega =  eps_T - 1. - Mean_bracket
    
    return Domega 


#-------------------------------------------------------
#-------------------------------------------------------
# Compute the derivative of the dispersion relation
# with respect to Omega
#-------------------------------------------------------
#-------------------------------------------------------

def Dderomega( Omega, eps_T ):
    
    # Compute G and derivative       
    
    Aux_Gom , Aux_Gom_der = GandGderom(  Omega * k_d  , epsilon_d )  
    
    # Weight in integral 1/ (2**0.5 * Omega_b)    
    
    Aux_Gom = Aux_Gom * K_b_mesh / 2**0.5
    
    Aux_Gom_der = Aux_Gom_der * K_b_mesh / 2**0.5   
        
    
   # Change of variable from lambda to theta_b      
    
    der_s_theta_b = np.abs( derR_s(epsilon_s ,  E_s ,
                                  T_s  , theta_b_mesh ) ) / R_max     
     
    Aux_Gom = Aux_Gom *  der_s_theta_b 
    
    Aux_Gom_der = Aux_Gom_der * der_s_theta_b
    
    # Orbit width effect - multiply by J_0^2(C * theta_b) 
    
    cut_off = scipy.special.j0(C_orb * theta_b_mesh)**2
        
    # Mode width effect  - multiply by exp( - D_mode * theta_b**2)
    
    cut_off = cut_off * np.exp(- D_mode * theta_b_mesh**2 )

    Aux_Gom = Aux_Gom * cut_off   
    
    Aux_Gom_der = Aux_Gom_der * cut_off 
    
    # Compute derivative of D(Omega)
    
    # Build power laws in kd
    
    Aux_Gom_Dder_1 = Aux_Gom * k_d                        

    Aux_Gom_Dder_2 = Aux_Gom_der * k_d**2   
     
     # Multiplication by k_d and Omega dependent prefactors

    Aux_Gom_Dder_1 = - Aux_Gom_Dder_1 * ( k_d - eps_disp * f_t * eps_T )
                                 
    Aux_Gom_Dder_2 = - Aux_Gom_Dder_2 * \
        ( Omega * ( k_d - eps_disp * f_t * eps_T ) 
                                 - 1.5  + 1. / eta )  
    
    # Calculation of means  in theta_b

    Mean_bracket_1 = d_theta_b * np.sum( filter_integ_theta_b * 
                                         Aux_Gom_Dder_1 ) 
    
    Mean_bracket_2 = d_theta_b * np.sum( filter_integ_theta_b * 
                                         Aux_Gom_Dder_2 ) 
                               
                                 
    # Compute dD/dOmega(Omega)      
    
    Dderomega = Mean_bracket_1 + Mean_bracket_2 

    # Normalisation average over lambda - bug found 19/07/23           
    # old version          
    # Dderomega = Dderomega / ( 2**0.5 * f_t ) 
    
    Dderomega = Dderomega / f_t  
   
    return Dderomega


#-------------------------------------------------------
#-------------------------------------------------------
# Zero Davies method
# Case of a single zero - curve is a circle
# centred on centre and radius rho
# number_zero is a test of precision
#-------------------------------------------------------
#-------------------------------------------------------
def zero_Davies(centre, radius, func_anal ): 
    
    integral_Davies = complex( 0.,1.)    
    
    z_ind = complex( 0.,1.)  

    z_dec_ind = complex( 0.,1.) 
    
    g_ind = complex( 0.,1.) 
    
    integrand_ind  = complex( 0.,1.) 
    
    N_phi = 10000

    phi_min = 0.

    phi_max = 2. * np.pi

    phi_mesh = np.linspace(phi_min , phi_max , N_phi )
    
#    aux_f_mesh = complex( 0. , 1.) * np.zeros(np.size(phi_mesh))    
    
    phase_mesh =complex( 0. , 1.) * np.zeros(np.size(phi_mesh)) 
    
    d_phi  = np.mean( np.diff( phi_mesh ) )
    
    rho_mesh = complex( 0. , 1.) * np.zeros(np.size(phi_mesh)) 
    
    integrand_mesh = complex( 0. , 1.) * np.zeros(np.size(phi_mesh))
    
#    g_mesh = complex( 0. , 1.) * np.zeros(np.size(phi_mesh)) 
    
    z_mesh = complex( 0. , 1.) * np.zeros(np.size(phi_mesh))
    
    rho_mesh = np.exp( 1j * phi_mesh  )
        
    z_mesh = radius * rho_mesh

    
# Compute integrand for computation of root
    
    for ind_phi  in range( 0 , N_phi ):
        
        z_ind = z_mesh[ind_phi] 
        
        z_dec_ind = z_ind + centre
        
        g_ind = np.log(func_anal(z_dec_ind) / z_dec_ind )
        
        integrand_ind = z_ind * g_ind
        
        integrand_mesh[ind_phi] = integrand_ind

# Compute number of zeros via jump of phase       
        
    N_jump = 0

    z_0 = z_mesh[0] 
    
    z_dec_0 = z_0 + centre
    
    aux_f_0 = func_anal(z_dec_0)
    
    phase_mesh_0 = np.arctan( np.imag(aux_f_0) / np.real(aux_f_0) )
    
    phase_mesh[0] = phase_mesh_0
        
    phase_mesh_previous = phase_mesh_0
    
    for ind_phi  in range( 1 , N_phi ):  
        
        z_ind = z_mesh[ind_phi] 
        
        z_dec_ind = z_ind + centre
        
        aux_f_ind = func_anal(z_dec_ind)
        
        phase_mesh_ind = np.arctan( np.imag(aux_f_ind) / np.real(aux_f_ind) )
        
        phase_mesh[ind_phi] = phase_mesh_ind
    
        if np.abs(phase_mesh_ind - phase_mesh_previous)  > 2 :
            
            print( " jump  " ) 
        
            N_jump = N_jump + 1
        
            
        phase_mesh_previous = phase_mesh_ind

    
    N_zero = N_jump / 2
                
    
#    g_mesh = np.log(func_anal(z_mesh + centre) / (z_mesh + centre) )
    
#    aux_1_mesh =  z_mesh * g_mesh  

    integral_Davies = scipy.integrate.trapezoid(integrand_mesh, dx = d_phi)
    
    Const = - 1. / 2. / np.pi   
    
    zero_func =  Const * integral_Davies 
    
    return zero_func , N_zero , phi_mesh , phase_mesh , integrand_mesh

#-------------------------------------------------------
#-------------------------------------------------------
# Computation of the average of k_s over theta
#-------------------------------------------------------
#-------------------------------------------------------

N_theta_av = 100

theta_av_max = np.pi

theta_av_min = - np.pi

theta_av = np.linspace(theta_av_min , theta_av_max , N_theta_av )

d_theta_av = np.mean(np.diff(theta_av))
    
# Initialisation
    
k_s_theta_av  = np.zeros(np.size(theta_av))
    
# Compute ks(theta), ks(v) and average
# The average must be computed for theta that goes from -pi to pi
    
k_s_theta_av = k_s(epsilon_s , E_s , T_s , theta_av)
         
k_s_av = np.sum(k_s_theta_av)*d_theta_av/( 2. * np.pi )

#-------------------------------------------------------
#-------------------------------------------------------
# Loop in theta_b
#-------------------------------------------------------
#-------------------------------------------------------
Omega_d_mesh = np.zeros( N_theta_b )
K_d_mesh     = np.zeros( N_theta_b )
epsilon_d    = np.zeros( N_theta_b )
K_b_mesh     = np.zeros( N_theta_b )
Omega_b_mesh = np.zeros( N_theta_b )

for ind_theta_b  in range( 0 , N_theta_b ):
    
    theta_b = theta_b_mesh[ind_theta_b]
    
    chi = np.sin( theta_b / 2. ) 


#-------------------------------------------------------
#-------------------------------------------------------
# Useful functions in theta
#-------------------------------------------------------
#-------------------------------------------------------            
# Parameter chi
# This choice differs from the conventional one, e.g. note on
# trajectories


# Trigonometric functions

    cos_theta = 1 - 2 * chi**2 * np.sin(v_mesh)**2
    
    cos_2_theta = 2. * cos_theta**2 - 1.
    
    sin_theta =  2 * chi * np.sin(v_mesh) * Res( chi, v_mesh)
                      
    sin_2_theta = 2. * cos_theta * sin_theta   
    
    # Angle theta and Jacobian to move from v to theta mesh
    
    theta = np.arccos( cos_theta )
    
    dtheta_dv = 2. * np.cos(v_mesh) / Res( chi, v_mesh)
    
# Major radius R_s, vertical coordinate Z_s, and derivatives in theta 
#  Z_s is not used, but who knows ...         
                     
    R_s_theta =  R_s(epsilon_s , E_s , T_s , theta)

    Z_s_theta =  Z_s(epsilon_s , E_s , T_s , theta)  

    derR_s_theta =  derR_s(epsilon_s , E_s , T_s , theta)

    derZ_s_theta =  derZ_s(epsilon_s , E_s , T_s , theta)

    b_s_theta =  b_s(epsilon_s , E_s , T_s , theta)
    
# Poloidal curvature radius a_s  
    
    ar_s_theta = ar_s(epsilon_s , E_s , T_s , theta)
    
# Compute inverse of a_s
     
    ar_s_theta_inv = 1. / ar_s_theta
    
    
#-------------------------------------------------------
#-------------------------------------------------------
# Local shear
#-------------------------------------------------------
#-------------------------------------------------------

    
# Integrand for local shear
    
    k_s_theta = k_s(epsilon_s , E_s , T_s , theta)
    
    ktilde_s_theta = k_s_theta - k_s_av
                  
    ktilde_s_v = dtheta_dv * ktilde_s_theta             
    
    
# Compute local shear
    
    Dtilde_ind = 0.
    Dtilde_s_theta = np.zeros(N_v)
    Dtilde_s_theta[0] = 0.
 
    for ind_v  in range( 1 , N_v - 1 ):
        
        Dtilde_ind = Dtilde_ind + d_v * ktilde_s_v[ind_v] 
            
        Dtilde_s_theta[ind_v] = Dtilde_ind
        
    
    Dtilde_s_theta[N_v - 1] = Dtilde_ind + \
       0.5* d_v * ktilde_s_v[N_v - 1] 
        
     
#-------------------------------------------------------
#-------------------------------------------------------
# Functions to be integrated
#-------------------------------------------------------
#-------------------------------------------------------    


# Functions to compute the bounce frequency. 
 
# Old version   
#    F_res = R_s_theta**(3/2) / ( 1. - E_s - 
#               2. * T_s * ( cos_theta +  np.cos(theta_b) ) )**0.5
    
    F_res = R_s_theta**(3/2) / ( 1. - E_s + 
               2. * T_s * ( cos_theta +  np.cos(theta_b) ) )**0.5   

    F_res = F_res / np.pi / R_max

# TEST pour retrouver limite cylindrique
    
#    F_res = 1. / ( 1. - E_s + 
#               2. * T_s * ( cos_theta +  np.cos(theta_b) ) )**0.5   

#    F_res = F_res / np.pi * R_max**0.5    
    
    
# Test circulaire concentrique grand rapport d'aspect    
#    F_res = 1. / ( 1. - E_s - 
#               2. * T_s * ( cos_theta +  np.cos(theta_b) ) )**0.5   
    
# Function to compute the average magnetic drift

    R_s_theta_b = R_s(epsilon_s , E_s , T_s , theta_b)
        
    Prefactor = 2 -  b_s_theta 
            
    G_res = derZ_s_theta * ar_s_theta_inv**2  - \
            ( shear_s * theta - alpha_s * Dtilde_s_theta) * derR_s_theta
            
    G_res =  G_res * Prefactor
        
    curv_pres = alpha_s / 2. / q_s**2  
            
    G_res =  G_res -  curv_pres
            
    G_res = F_res * G_res       
    
    
#-------------------------------------------------------
#-------------------------------------------------------
# Integration over v
#-------------------------------------------------------
#------------------------------------------------------- 

# dJ_dK
    
    dJ_dK_theta_b = d_v * np.sum( filter_integ * F_res  /
                            Res( chi, v_mesh)  ) 
    
# dJ_dpsi
    
    dJ_dpsi_theta_b = d_v * np.sum( filter_integ * G_res / 
                           Res( chi, v_mesh) )
    
#    dJ_dpsi_theta_b = dJ_dpsi_theta_b + \
#                             G_res_vmax * scipy.special.ellipk( chi**2 )
    Omega_d_theta_b = dJ_dpsi_theta_b / dJ_dK_theta_b  
    
# Inverse of Omega_b   
    
    Inv_Omega_b_theta_b = dJ_dK_theta_b 
    
# Inverse of Omega_d - regularisation of singularity when Omega_d changes sign

    K_d_ind =  Omega_d_theta_b / ( Omega_d_theta_b**2 + epsilon_regul**2  )      
    
    
#-------------------------------------------------------
#-------------------------------------------------------
# Arrays build-up
#-------------------------------------------------------
#-------------------------------------------------------     
    
    Omega_d_mesh[ind_theta_b] = Omega_d_theta_b
      
    K_d_mesh[ind_theta_b] = K_d_ind    
    
    epsilon_d[ind_theta_b] = np.sign(K_d_ind) 

    K_b_mesh[ind_theta_b] = Inv_Omega_b_theta_b 
    
    Omega_b_mesh[ind_theta_b] = 1. / Inv_Omega_b_theta_b 
    
    
#-------------------------------------------------------
#-------------------------------------------------------
# Fraction of trapped particles
#-------------------------------------------------------
#-------------------------------------------------------

# Change of variable from lambda to theta_b      
    
der_s_theta_b = np.abs ( derR_s(epsilon_s ,  E_s ,
                               T_s  , theta_b_mesh ) ) / R_max  


# Orbit width effect - multiply by J_0^2(C * theta_b) 
    
cut_off = scipy.special.j0(C_orb * theta_b_mesh)**2
        
# Mode width effect  - multiply by exp( - D_mode * theta_b**2)
    
cut_off = cut_off * np.exp(- D_mode * theta_b_mesh**2 )

f_t =  d_theta_b * np.sum( filter_integ_theta_b *
                           K_b_mesh * cut_off * der_s_theta_b) / 2**0.5
   
#-------------------------------------------------------
#-------------------------------------------------------
# Compute auxiliary quantities
#-------------------------------------------------------
#-------------------------------------------------------

K_d_mean = d_theta_b * np.sum( filter_integ_theta_b * K_b_mesh * 
              K_d_mesh * cut_off * der_s_theta_b ) / ( 2**0.5 * f_t )
    
k_d = K_d_mesh / K_d_mean

Omega_d_mean = d_theta_b * np.sum( filter_integ_theta_b * K_b_mesh * 
         Omega_d_mesh* cut_off * der_s_theta_b ) / ( 2**0.5 * f_t )


#-------------------------------------------------------
#-------------------------------------------------------
# Find the root of the dispesrion relation with the highest
# growth rate
#-------------------------------------------------------
#-------------------------------------------------------
def Find_root(A_T, initial_guess): 

    eps_T = 1. / ( A_T *  f_t * K_d_mean )

    if iroot==1 :
        if (initial_guess == 0.):
            #-------------------------------------------------------
            # If initial_guess = None then construct a 2D map of epsilon/(|epsilon^2 + D^2|)
            #-------------------------------------------------------
            omega = np.add.outer( complex(0,1) * omega_I, omega_R)
            
            Dom = Domega( omega, eps_T )

            D_omega_mod = abs( Dom )
        
            un_sur_D_omega_mod = epsilon_Dom / (D_omega_mod**2 + epsilon_Dom**2 )

            #-------------------------------------------------------
            # Finding zero of dispersion relation
            # We start the search from the maximum of the 
            # 2D array un_sur_D_omega_mod
            #------------------------------------------------------- 

            index_max_un_sur_D = np.unravel_index(un_sur_D_omega_mod.argmax(), un_sur_D_omega_mod.shape)

            Omega_guess = omega_R[index_max_un_sur_D[1]] + 1j*omega_I[index_max_un_sur_D[0]]

        else:
            Omega_guess = initial_guess

        Omega_root = scipy.optimize.newton( Domega, Omega_guess,
                                            fprime=Dderomega, args = (eps_T, ) ,  tol=tolerance )   

#    elif iroot==2 :
#        # This method, based on cxroots, seems not to work. 
#        # Probably because the function are not analytical
#        Omega_centre = 0.5 * (omega_R_min + omega_R_max) + complex(0,1) * (omega_I_min + omega_I_max)
#   
#        Rect = Rectangle( x_range=(omega_R_min,omega_R_max), y_range=(omega_I_min,omega_I_max))
#
#
#        def Domega_eps_T( Omega ):
#
#            return Domega( Omega, eps_T )
#
#        Omega_root = Rect.roots( Domega_eps_T )
#
#        Omega_root = Rect.roots( Domega_eps_T, Dderomega_eps_T )
#
#        Omega_root.show()
#
#        print( 'solutions of searching = ')
#        print( Omega_root  )     


    omega_ov_omegadt = Omega_root / K_d_mean 


    return omega_ov_omegadt


#Test 
gamma = np.zeros( N_A_T )
omega_r = np.zeros( N_A_T )
# We look for the first root on the list without knowing where it starts
solution = Find_root(A_T_vec[0],0.)
ind_sol = 0
while np.imag(solution)>0.1:
    solution = Find_root(A_T_vec[ind_sol],solution)
    gamma[ind_sol] = np.imag(solution)
    omega_r[ind_sol] = np.real(solution)
    print( 'For A_T =', A_T_vec[ind_sol], ', = gamma', gamma[ind_sol] )
    ind_sol += 1

title_gamma  = 'gamma_delta_' + str(delta_s) + '_epsilon_' + str(epsilon_s)  
title_omegar = 'omegar_delta_' + str(delta_s) + '_epsilon_' + str(epsilon_s)  

np.save('vec_A', A_T_vec)
np.save(title_gamma, gamma)
np.save(title_omegar, omega_r)
omega_r_sol = omega_r[:ind_sol]
gamma_sol = gamma[:ind_sol]
A_T_sol = A_T_vec[:ind_sol]

plt.figure(figsize=(9, 7))

plt.plot(omega_r_sol, gamma_sol,
         color='gray', linewidth=1, alpha=0.6)

sc = plt.scatter(omega_r_sol, gamma_sol,
                 c=A_T_sol, cmap='viridis',
                 s=35, zorder=3)

plt.colorbar(sc, label=r'$A_T$')

# Automatic axis limits
plt.margins(x=0.05, y=0.05)

plt.xlabel(r'$\omega_r/\omega_{dT}$', fontsize=14)
plt.ylabel(r'$\gamma/\omega_{dT}$', fontsize=14)

plt.title('TEM roots in the complex frequency plane')

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()