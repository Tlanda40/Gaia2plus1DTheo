import numpy as np
import scipy.special as special
import scipy.optimize as optimize
from astropy.table import Table
from astropy.io import fits

N = 120
Nw = 18
Nz = 12

WPIXSCALE = 0.059 # arcsec
ZPIXSCALE = 3. * WPIXSCALE

R = 18 * WPIXSCALE

def get_pixel_average(arr):
    """
    ## input: 
    - `arr`: a (2 * (Nw + 6)) x (6 * (Nz + 6)) x n array of evaluated control points
    
    ## output:
    - a (Nw + 6) x (Nz + 6) x n array corresponding to the pixel average of the control points
    """
    meanz = np.mean(arr.reshape((arr.shape[0], np.int32(arr.shape[1] / 6), 6, -1)), 2)
    return np.mean(meanz.reshape((np.int32(arr.shape[0] / 2), 2, np.int32(arr.shape[1] / 6), -1)), 1)

def W(samples):
    pixs = get_pixel_average(samples)
    W_fft = np.fft.fft2(pixs, axes=(0, 1))
    return W_fft.reshape(-1, W_fft.shape[2])

def X_rotshift(W, ms, psis, offsets):
    rot_vec = np.exp(1j * psis[:,None] * ms[None,:])
    rot_mat = (rot_vec[:,None,:] * np.ones((Nw + 6) * (Nz + 6))[None,:,None]).reshape(N * (Nw + 6) * (Nz + 6), -1)
    dispw_vec = np.exp(1j * -offsets[:,0][:,None] * WPIXSCALE * (np.fft.fftfreq((Nw + 6), WPIXSCALE) * 2*np.pi)[None,:])
    dispz_vec = np.exp(1j * -offsets[:,1][:,None] * ZPIXSCALE * (np.fft.fftfreq((Nz + 6), ZPIXSCALE) * 2*np.pi)[None,:])
    disp_vec_mat = dispw_vec[:,:,None] * dispz_vec[:,None,:]
    disp_vec_mat = np.ravel(disp_vec_mat)[:,None]
    W_big = np.reshape(W[None,:,:] * np.ones(N)[:,None,None], (N * (Nw + 6) * (Nz + 6), -1))
    return disp_vec_mat * W_big * rot_mat

def ell_ker(sigma):
    ells = np.fft.fftfreq(Nz + 6, ZPIXSCALE) * 2*np.pi
    ell_filter = np.exp(-ells**2 / (2*sigma**2))
    return np.ravel(np.ravel(np.ones(Nw + 6)[:,None] * ell_filter[None,:])[None,:] * np.ones(N)[:,None])

def X_des(X_rotshift, ell_ker):
    return np.fft.ifft2((X_rotshift * ell_ker[:,None]).reshape(N, Nw + 6, Nz + 6, -1), axes=(1, 2))[:,3:-3,3:-3,:].reshape(N * Nw * Nz, -1)

def solve(X, Y, lam):
    C_half_inv = np.ones(X.shape[0])
    L_half = np.zeros(X.shape[1]) + lam
    return np.linalg.lstsq(np.vstack((C_half_inv[:,None] * X, L_half[:,None] * np.eye(X.shape[1]))), \
                           np.concatenate((C_half_inv * Y, np.zeros(X.shape[1]))))[0]

def chi_squared_sigma(sigma, Y, X_rotshift, a, lam):
    guess = (X_des(X_rotshift, ell_ker(sigma)) @ a).real
    #return ((Y - guess).conj().T @ C_inv @ (Y - guess)).real
    return (Y - guess).T @ (Y - guess)
    #return ((Y - guess).T @ (Y - guess)) + lam * (a.T.conj() @ a).real

def optimize_sigma(X_rs, sigma_init, Y_eq, lam, iters):
    sigma = sigma_init
    for i in range(iters):
        a = solve(X_des(X_rs, ell_ker(sigma)), Y_eq, lam)
        sigma = optimize.minimize_scalar(fun=lambda sigma: chi_squared_sigma(sigma, Y_eq, X_rs, a, lam)).x
        print("step "+str(i)+" of "+str(iters))
    return sigma

def estimate_centroid(Y_scan):
    bright_pixel = np.unravel_index(np.argmax(Y_scan[0]), Y_scan[0].shape)
    patch = np.indices((3, 3)) - 1
    patch[0] += bright_pixel[0]
    patch[1] += bright_pixel[1]
    W_patch = np.ravel(patch[0])
    Z_patch = np.ravel(patch[1])
    Y_patch = np.ravel(Y_scan[0][patch[0], patch[1]])
    A = np.array([np.ones(9), W_patch, Z_patch, W_patch**2, W_patch * Z_patch, Z_patch**2]).T
    _, b, c, d, e, f = np.linalg.lstsq(A, Y_patch)[0]
    return np.linalg.inv(np.array([[2 * d, e], [e, 2 * f]])) @ np.array([-b, -c])