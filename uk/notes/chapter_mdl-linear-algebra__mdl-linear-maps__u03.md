# Notes on chapter_mdl-linear-algebra/mdl-linear-maps.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 08:17 UTC)

- c6b28fb4, a641a54d: Constructing the unit normal requires a nonzero base vector. The resulting polynomial still gives zero for a zero base.
- 438e7575: The diagonal entry can itself be zero. The translation describes the only entry and permutation that can contribute.
- fb686b2e: In a flow the quantity is the log of the absolute determinant. The sum of scalar logarithms is guaranteed in the triangular case, while a block-triangular Jacobian generally requires a log-determinant for each diagonal block.
- baa6705a: The factors are signed area factors. Ordinary unsigned areas scale by their absolute values, as in the next block.
- 9a085680, 629cc03b: The columns are basis vectors along the axes, as established in u01.
- a6773a5a, 6a979864, adcadb91: Elimination starting from the lower-right block requires that block to be invertible. The inverse identities apply when the updated matrix is invertible. The determinant identity also holds for singular updates.
- 7f5e9e4c: NumPy counts the singular values strictly greater than the threshold, so equality with the threshold is also treated as zero.
- 6919740e: The product of the exact singular values is 5. The displayed math is protected, and the translation identifies its printed factors as rounded.
- 9b1a240e, d5ad3b48: The ratio of singular values describes relative proximity to singularity.
- 2e0f8046: The classification as a rotation or a reflection applies in the plane. Preservation of dot products, norms, and angles holds in all dimensions.
- 291b4b39: The linear operation count applies to computing the sign and log-magnitude directly from the diagonal. NumPy’s general slogdet routine uses LU factorization.
