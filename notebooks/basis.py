import numpy as np
import scipy.special as special
import get_zernikes

def jzeros(Nm, Nn):
    """
    ## input: 
    - `Nm`: a positive integer
    - `Nn`: a positive integer
    
    ## output:
    - a (2 * Nm - 1) x Nn array, each entry corresponding to the nth zero of the mth Bessel function, symmetric around 0 in m
    """
    jzeros = np.zeros([2 * Nm - 1, Nn])
    for m in np.arange(Nm):
        row = special.jn_zeros(m, Nn)
        jzeros[Nm - 1 + m] = row
        jzeros[Nm - 1 - m] = row
    return jzeros

def besselize(ms, ns, rs):
    Nm, Nn = (np.max(np.abs(ms)) + 1), (np.max(ns) + 1)
    bessel_zeros = jzeros(Nm, Nn)
    samples = special.jv(np.abs(ms)[None,None,:], bessel_zeros[ms + Nm - 1, ns][None,None,:] * rs[:,:,None])
    return samples

def zernikize(ms, ns, rs):
    Nm, Nn = (np.max(np.abs(ms)) + 1), (np.max(ns) + 1)
    zernikes = get_zernikes.get_radial_zernikes(Nm, Nn, rs)
    samples = zernikes[:,:,np.abs(ms),ns]
    return samples

class Basis:
    def __init__(self, radial_type, mns):
        self.radial_type = radial_type
        self.mns = mns
        self.ms = mns[:,0]
        self.ns = mns[:,1]
        assert self.radial_type in ["zernike", "bessel"]
        assert np.issubdtype(self.mns.dtype, np.integer)
        assert np.all(self.ns >= 0)
        if (radial_type == "zernike"):
            assert np.all(((self.ns - self.ms) % 2 == 0) & (np.abs(self.ns) >= np.abs(self.ms)))
        self.basis_evals = None
        self.radial_basis_evals = None
        self.phase_basis_evals = None

    def compute_basis(self, rs, phis, R):
        if (self.radial_type == "bessel"):
            self.radial_basis_evals = besselize(self.ms, self.ns, rs / R)
        if (self.radial_type == "zernike"):
            self.radial_basis_evals = zernikize(self.ms, self.ns, rs / R)
        self.phase_basis_evals = np.exp(1j * self.ms[None,None,:] * phis[:,:,None])
        self.basis_evals = self.radial_basis_evals * self.phase_basis_evals