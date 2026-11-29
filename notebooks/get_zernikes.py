import numpy as np

def recur(n, m, r, r4, r2):
    return (2 * (n - 1) * (2 * n * (n - 2) * r**2 - m**2 - n * (n - 2)) * r2 - n * (n + m - 2) * (n - m - 2) * r4) \
    / ((n + m) * (n - m) * (n - 2))

def Rmm(m, r):
    return r**m

def Rmm2(m, r):
    return ((m + 2) * r**2 - (m + 1)) * r**m

def angular(m, phi):
    return np.exp(1j * m * phi)

def get_radial_zernikes(Nn, Nm, rs):
    zernikes = np.full((Nn, Nm, *rs.shape), np.nan)
    for i in range(Nm):
        zernikes[i,i,...] = Rmm(i, rs)
        if i + 2 < Nn:
            zernikes[i + 2,i,...] = Rmm2(i, rs)
        for j in range(Nn):
            if (j - 4 >= i and (i - j) % 2 == 0):
                zernikes[j, i,...] = recur(j, i, rs, zernikes[j - 4, i,...], zernikes[j - 2, i,...])
    return zernikes

def get_full_zernikes(Nn, Nm, rs, phis):
    half_radial = get_radial_zernikes(Nn, Nm, rs)
    full_radial = np.full((Nn, 2 * Nm - 1, *rs.shape), np.nan)
    full_radial[:,Nm-1:,...] = half_radial
    full_radial[:,:Nm,...] = half_radial[:,::-1,...]
    angular_part = angular((np.arange(2 * Nm - 1)- Nm + 1)[:,None,None], phis[None,...])
    return full_radial * angular_part[None,...]