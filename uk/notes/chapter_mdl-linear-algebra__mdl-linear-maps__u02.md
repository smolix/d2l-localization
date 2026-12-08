# Notes on chapter_mdl-linear-algebra/mdl-linear-maps.md#u02 (codex gpt-6.2-sol (medium), 2026-11-29 08:17 UTC)

- afc834f5, 38fe2c05, 6014bc63, bf2bbb4a: «Нев’язка» is the numerical linear algebra term for the discrepancy in a system of equations, distinct from the glossary’s statistical «залишок».
- 666c3ae6: The entries of the second factor are coefficients relative to the column-space basis in the first factor. Their span contains the rows of the original matrix. Applying this argument to the transpose proves the opposite rank bound, as in 06c0e30f.
- b4af9dcc: “For each axis” refers to the standard basis vector along each axis, as the right-hand side of the equation shows.
- 6014bc63: The residual bound is scaled as in afc834f5. The operation counts denote multiply-adds, and the increase is a possibility rather than a guarantee.
- 38fe2c05, bf2bbb4a: The quoted Hilbert residuals and errors are representative floating-point results and vary with the numerical library. Inversion of sparse matrices typically destroys sparsity, as qualified in 54f467c6.
- f86ef4d2: Rotation gives a perpendicular vector of unchanged length. A nonzero base vector must then be normalized to obtain the unit normal.
- 5e7fd4a8: The example in panel (c) collapses to a segment. In general a zero determinant gives zero area, which includes collapse to a point.
- b22da505: All three axioms together determine the permutation sum.
- 21a305e5: For a triangular matrix the diagonal permutation can give a nonzero term, but even that term vanishes if a diagonal entry is zero.
- `4a94a451`: Усунено прийменникову кальку 'при множенні' (§3)
- `41328772`: Усунено прийменникову кальку 'при транспонуванні' на слайді (§3)
- `70de0145`: Прибрано англійську глосу на слайді (§6)
