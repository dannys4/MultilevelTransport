import numpy as np

def sqexp_kernel_matrix(pts1, pts2, sig):
    sq_diffs = np.square(pts1[:,np.newaxis] - pts2[np.newaxis,:])
    sq_dists = (-0.5 / np.square(sig)) * sq_diffs.sum(axis=-1)
    return np.exp(sq_dists)

def matern05_kernel_matrix(pts1, pts2, sig):
    sq_diff = np.square(pts1[:,np.newaxis] - pts2[np.newaxis,:])
    return np.exp(-np.sqrt(sq_diff.sum(axis=-1)) / sig)

def matern15_kernel_matrix(pts1, pts2, sig):
    sq_diff = np.square(pts1[:,np.newaxis] - pts2[np.newaxis,:])
    scaled_dist = np.sqrt(3) * np.sqrt(sq_diff.sum(axis=-1)) / sig
    return np.exp(-scaled_dist)*(1 + scaled_dist)

def mmd(pts1, pts2, kernel_matrix, length_scale, wts1 = None, wts2 = None):
    if wts1 is None:
        wts1 = np.ones(pts1.shape[0])/pts1.shape[0]
    if wts2 is None:
        wts2 = np.ones(pts2.shape[0])/pts2.shape[0]
    k_term = kernel_matrix(pts1, pts1, length_scale)
    term = np.einsum('ij,i,j', k_term, wts1, wts1)
    k_term = kernel_matrix(pts1, pts2, length_scale)
    term -= 2*np.einsum('ij,i,j', k_term, wts1, wts2)
    k_term = kernel_matrix(pts2, pts2, length_scale)
    term += np.einsum('ij,i,j', k_term, wts2, wts2)
    return np.sqrt(term)