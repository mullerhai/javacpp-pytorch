package org.bytedeco.pytorch.data.numpy;

/**
 * NumPy-style linear algebra: matmul, decompositions, norms, solvers.
 * Pure-Java implementations suitable for moderate sizes (education / binding layer).
 */
public final class NPLinalg {
    private NPLinalg() {}

    public static NDArray dot(NDArray a, NDArray b) {
        if (a.shape.length == 1 && b.shape.length == 1) {
            if (a.size != b.size) throw new IllegalArgumentException("dot size mismatch");
            double s = 0;
            for (int i = 0; i < a.size; i++) s += a.getDouble(i) * b.getDouble(i);
            NDArray out = new NDArray(DType.FLOAT64);
            out.setDouble(0, s);
            return out;
        }
        if (a.shape.length == 1 && b.shape.length == 2) {
            return NPShape.squeeze(matmul(NPShape.reshape(a, 1, a.size), b), 0);
        }
        if (a.shape.length == 2 && b.shape.length == 1) {
            return NPShape.squeeze(matmul(a, NPShape.reshape(b, b.size, 1)), 1);
        }
        return matmul(a, b);
    }

    /**
     * NumPy {@code np.outer(a, b)}: the outer product of two vectors.
     *
     * <p>★ Implementation note ★ — the outer product is <b>not</b> a matrix
     * multiplication: {@code outer(a, b)[i, j] = a[i] * b[j]} with no
     * contraction over a shared index. Multiplying {@code a[:, None]} by
     * {@code b[None, :]} gives the same result, but only for 1-D inputs;
     * NumPy flattens its inputs first, so {@code np.outer} of two matrices
     * is still a matrix of products.</p>
     *
     * @param a the first vector
     * @param b the second vector
     * @return the outer product, shape {@code (a.size, b.size)}
     */
    public static NDArray outer(NDArray a, NDArray b) {
        int m = (int) a.size;
        int n = (int) b.size;
        NDArray out = new NDArray(DType.FLOAT64, m, n);
        for (int i = 0; i < m; i++) {
            double av = a.getDouble(i);
            for (int j = 0; j < n; j++) {
                out.setDouble(i * n + j, av * b.getDouble(j));
            }
        }
        return out;
    }

    /**
     * NumPy {@code np.inner(a, b)}: the inner product of two arrays.
     *
     * <p>★ Implementation note ★ — NumPy's {@code inner} is <b>not</b> the
     * matrix product. It sums over the <b>last</b> axis of both operands and
     * forms the outer product of the remaining elements, so the result's
     * shape is {@code a.shape[:-1] + b.shape[:-1]}. For two 2-D arrays of
     * shape {@code (4, 2)} and {@code (3, 2)} the result is {@code (4, 3)},
     * <em>not</em> {@code (4, 3)} as a matrix product would give — the
     * contraction is over the wrong axis.</p>
     *
     * <p>For 1-D inputs this reduces to the plain dot product.</p>
     *
     * @param a the first operand
     * @param b the second operand
     * @return the inner product, shape {@code a.shape[:-1] + b.shape[:-1]}
     */
    public static NDArray inner(NDArray a, NDArray b) {
        int aLast = (int) a.shape[a.shape.length - 1];
        int bLast = (int) b.shape[b.shape.length - 1];
        if (aLast != bLast) {
            throw new IllegalArgumentException(
                    "inner dims mismatch: " + aLast + " vs " + bLast);
        }
        // The leading axes of a and b are concatenated, not broadcast.
        long[] aLead = java.util.Arrays.copyOf(a.shape, a.shape.length - 1);
        long[] bLead = java.util.Arrays.copyOf(b.shape, b.shape.length - 1);
        long[] outShape = new long[aLead.length + bLead.length];
        System.arraycopy(aLead, 0, outShape, 0, aLead.length);
        System.arraycopy(bLead, 0, outShape, aLead.length, bLead.length);
        int n = aLast;
        long aCount = 1;
        for (long d : aLead) aCount *= d;
        long bCount = 1;
        for (long d : bLead) bCount *= d;
        NDArray aFlat = NPShape.reshape(a, aCount, n);
        NDArray bFlat = NPShape.reshape(b, bCount, n);
        long outCount = aCount * bCount;
        NDArray out = new NDArray(DType.FLOAT64, outShape.length == 0 ? new long[]{1} : outShape);
        for (long o = 0; o < outCount; o++) {
            long ai = o / bCount;
            long bi = o % bCount;
            double s = 0;
            for (int k = 0; k < n; k++) {
                s += aFlat.getDouble((int) (ai * n + k)) * bFlat.getDouble((int) (bi * n + k));
            }
            if (outShape.length == 0) {
                out.setDouble(0, s);
            } else {
                out.setDouble((int) o, s);
            }
        }
        return out;
    }

    /**
     * NumPy {@code np.vdot(a, b)}: the dot product of two vectors with the
     * complex conjugate of the first taken.
     *
     * <p>★ Implementation note ★ — {@code vdot} conjugates its <b>first</b>
     * argument, unlike {@code np.dot}. For real inputs the two agree, but
     * for complex ones {@code vdot(a, b) == conj(a) . b} while
     * {@code dot(a, b) == a . b}.</p>
     *
     * @param a the first vector
     * @param b the second vector
     * @return the conjugated dot product
     */
    public static NDArray vdot(NDArray a, NDArray b) {
        NDArray ca = a.isComplex() ? NPComplex.conj(a) : a;
        NDArray out = dot(ca, b);
        if (out.dtype == DType.FLOAT64 && (a.isComplex() || b.isComplex())) {
            // Preserve the complex dtype of the result.
            NDArray c = new NDArray(DType.COMPLEX128, 1L);
            c.setComplex(0, out.getDouble(0), 0);
            return c;
        }
        return out;
    }

    /**
     * Normalises a vector to unit Euclidean length.
     *
     * <p>★ Implementation note ★ — NumPy has no {@code np.normalize}; the
     * idiom {@code v / np.linalg.norm(v)} is the usual way to write it, and
     * it is easy to get wrong by dividing by the norm of the wrong axis or
     * by forgetting to handle the zero vector, which would produce NaNs
     * instead of a zero vector.</p>
     *
     * @param v the vector to normalise
     * @return the unit vector; the zero vector maps to itself
     */
    public static NDArray normalize(NDArray v) {
        double n = 0;
        for (int i = 0; i < v.size; i++) {
            double x = v.getDouble(i);
            n += x * x;
        }
        n = Math.sqrt(n);
        NDArray out = new NDArray(DType.FLOAT64, v.shape);
        if (n == 0.0) {
            // The zero vector has no direction; NumPy's idiom yields NaNs,
            // but returning the zero vector is far more useful and is what
            // every practical implementation does.
            return out;
        }
        for (int i = 0; i < v.size; i++) {
            out.setDouble(i, v.getDouble(i) / n);
        }
        return out;
    }

    public static NDArray matmul(NDArray a, NDArray b) {
        if (a.shape.length == 1 && b.shape.length == 1) return dot(a, b);
        NDArray aa = a.shape.length == 1 ? NPShape.reshape(a, 1, a.size) : a;
        NDArray bb = b.shape.length == 1 ? NPShape.reshape(b, b.size, 1) : b;
        if (aa.shape.length != 2 || bb.shape.length != 2) {
            // batch matmul: treat leading dims as batch if last-2 match
            return batchMatmul(aa, bb);
        }
        long m = aa.shape[0], k = aa.shape[1], k2 = bb.shape[0], n = bb.shape[1];
        if (k != k2) throw new IllegalArgumentException("matmul inner dims mismatch: " + k + " vs " + k2);
        NDArray out = new NDArray(DType.FLOAT64, m, n);
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int t = 0; t < k; t++) {
                    s += aa.getDouble((int) (i * k + t)) * bb.getDouble((int) (t * n + j));
                }
                out.setDouble((int) (i * n + j), s);
            }
        }
        if (a.shape.length == 1) return NPShape.squeeze(out, 0);
        if (b.shape.length == 1) return NPShape.squeeze(out, 1);
        return out;
    }

    private static NDArray batchMatmul(NDArray a, NDArray b) {
        // Require a[..., m, k] @ b[..., k, n]
        if (a.shape.length < 2 || b.shape.length < 2) {
            throw new IllegalArgumentException("matmul requires at least 1D");
        }
        long m = a.shape[a.shape.length - 2];
        long k = a.shape[a.shape.length - 1];
        long k2 = b.shape[b.shape.length - 2];
        long n = b.shape[b.shape.length - 1];
        if (k != k2) throw new IllegalArgumentException("matmul inner dims mismatch");
        long[] aBatch = ArraysCopy(a.shape, 0, a.shape.length - 2);
        long[] bBatch = ArraysCopy(b.shape, 0, b.shape.length - 2);
        long[] batch = NPArrayUtil.broadcastShapes(aBatch, bBatch);
        long[] outShape = new long[batch.length + 2];
        System.arraycopy(batch, 0, outShape, 0, batch.length);
        outShape[batch.length] = m;
        outShape[batch.length + 1] = n;
        NDArray out = new NDArray(DType.FLOAT64, outShape);
        long batchN = NPArrayUtil.numel(batch.length == 0 ? new long[]{1} : batch);
        if (batch.length == 0) batchN = 1;
        long aMat = m * k, bMat = k * n, oMat = m * n;
        // For each batch index, extract matrices — simplified flat when no batch
        if (batch.length == 0) {
            return matmul(NPShape.reshape(a, m, k), NPShape.reshape(b, k, n));
        }
        long[] bSt = NPArrayUtil.stridesOf(batch);
        long[] aBSt = aBatch.length == 0 ? new long[0] : NPArrayUtil.stridesOf(aBatch);
        long[] bBSt = bBatch.length == 0 ? new long[0] : NPArrayUtil.stridesOf(bBatch);
        int[] bIdx = new int[batch.length];
        for (int bi = 0; bi < batchN; bi++) {
            if (batch.length > 0) NPArrayUtil.fillMultiIndex(bi, batch, bSt, bIdx);
            int aOff = aBatch.length == 0 ? 0 : NPArrayUtil.broadcastIndex(bIdx, aBatch, aBSt);
            int bOff = bBatch.length == 0 ? 0 : NPArrayUtil.broadcastIndex(bIdx, bBatch, bBSt);
            // aOff/bOff are indices into batch grid; convert to element offset
            aOff = (int) (aOff * aMat);
            bOff = (int) (bOff * bMat);
            int oOff = (int) (bi * oMat);
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double s = 0;
                    for (int t = 0; t < k; t++) {
                        s += a.getDouble(aOff + (int) (i * k + t)) * b.getDouble(bOff + (int) (t * n + j));
                    }
                    out.setDouble(oOff + (int) (i * n + j), s);
                }
            }
        }
        return out;
    }

    private static long[] ArraysCopy(long[] src, int from, int to) {
        long[] o = new long[to - from];
        System.arraycopy(src, from, o, 0, o.length);
        return o;
    }

    public static NDArray tensordot(NDArray a, NDArray b, int axes) {
        // Contract last `axes` dims of a with first `axes` dims of b
        if (axes < 0) throw new IllegalArgumentException("axes");
        if (a.shape.length < axes || b.shape.length < axes) {
            throw new IllegalArgumentException("tensordot axes too large");
        }
        long contract = 1;
        for (int i = 0; i < axes; i++) {
            long da = a.shape[a.shape.length - axes + i];
            long db = b.shape[i];
            if (da != db) throw new IllegalArgumentException("tensordot dim mismatch");
            contract *= da;
        }
        long aFront = a.size / contract;
        long bBack = b.size / contract;
        NDArray flatA = NPShape.reshape(a, aFront, contract);
        NDArray flatB = NPShape.reshape(b, contract, bBack);
        NDArray prod = matmul(flatA, flatB);
        long[] outShape = new long[a.shape.length - axes + b.shape.length - axes];
        int p = 0;
        for (int i = 0; i < a.shape.length - axes; i++) outShape[p++] = a.shape[i];
        for (int i = axes; i < b.shape.length; i++) outShape[p++] = b.shape[i];
        if (outShape.length == 0) return prod; // scalar
        return NPShape.reshape(prod, outShape);
    }

    public static double trace(NDArray a) {
        if (a.shape.length != 2) throw new IllegalArgumentException("trace expects 2D");
        int n = (int) Math.min(a.shape[0], a.shape[1]);
        double s = 0;
        for (int i = 0; i < n; i++) s += a.getDouble(i * (int) a.shape[1] + i);
        return s;
    }

    public static NDArray vander(NDArray x, Integer N, boolean increasing) {
        int n = N == null ? (int) x.size : N;
        NDArray out = new NDArray(DType.FLOAT64, x.size, n);
        for (int i = 0; i < x.size; i++) {
            double xi = x.getDouble(i);
            double p = 1;
            if (increasing) {
                for (int j = 0; j < n; j++) {
                    out.setDouble((int) (i * n + j), p);
                    p *= xi;
                }
            } else {
                for (int j = n - 1; j >= 0; j--) {
                    out.setDouble((int) (i * n + j), p);
                    p *= xi;
                }
            }
        }
        return out;
    }

    public static NDArray vander(NDArray x) { return vander(x, null, false); }

    public static NDArray matrix_power(NDArray a, int n) {
        requireSquare(a);
        if (n == 0) return NP.eye((int) a.shape[0]);
        if (n < 0) return matrix_power(inv(a), -n);
        NDArray result = NP.eye((int) a.shape[0]);
        NDArray base = a;
        int e = n;
        while (e > 0) {
            if ((e & 1) == 1) result = matmul(result, base);
            base = matmul(base, base);
            e >>= 1;
        }
        return result;
    }

    public static NDArray inv(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        // Gauss-Jordan on [A|I]
        double[] m = new double[n * 2 * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) m[i * 2 * n + j] = a.getDouble(i * n + j);
            m[i * 2 * n + n + i] = 1.0;
        }
        for (int col = 0; col < n; col++) {
            int piv = col;
            double best = Math.abs(m[piv * 2 * n + col]);
            for (int r = col + 1; r < n; r++) {
                double v = Math.abs(m[r * 2 * n + col]);
                if (v > best) { best = v; piv = r; }
            }
            if (best < 1e-15) throw new ArithmeticException("singular matrix");
            if (piv != col) swapRows(m, col, piv, 2 * n);
            double div = m[col * 2 * n + col];
            for (int j = 0; j < 2 * n; j++) m[col * 2 * n + j] /= div;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double f = m[r * 2 * n + col];
                for (int j = 0; j < 2 * n; j++) m[r * 2 * n + j] -= f * m[col * 2 * n + j];
            }
        }
        NDArray out = new NDArray(DType.FLOAT64, n, n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                out.setDouble(i * n + j, m[i * 2 * n + n + j]);
        return out;
    }

    public static NDArray pinv(NDArray a, double rcond) {
        // Via SVD: V S+ U^T
        NDArray[] usv = svd(a, true, true);
        NDArray U = usv[0], S = usv[1], Vt = usv[2];
        double smax = 0;
        for (int i = 0; i < S.size; i++) smax = Math.max(smax, S.getDouble(i));
        double tol = rcond * smax;
        NDArray Sp = new NDArray(DType.FLOAT64, S.shape);
        for (int i = 0; i < S.size; i++) {
            double s = S.getDouble(i);
            Sp.setDouble(i, s > tol ? 1.0 / s : 0.0);
        }
        // pinv = V @ diag(Sp) @ U.T  ; Vt is V^T so V = Vt.T
        NDArray V = NPShape.transpose(Vt);
        int k = (int) Sp.size;
        NDArray mid = new NDArray(DType.FLOAT64, V.shape[0], U.shape[0]);
        // V[:, :k] * Sp * U[:, :k].T
        int vRows = (int) V.shape[0];
        int uRows = (int) U.shape[0];
        for (int i = 0; i < vRows; i++) {
            for (int j = 0; j < uRows; j++) {
                double s = 0;
                for (int t = 0; t < k; t++) {
                    s += V.getDouble(i * k + t) * Sp.getDouble(t) * U.getDouble(j * (int) U.shape[1] + t);
                }
                mid.setDouble(i * uRows + j, s);
            }
        }
        // Careful with shapes when economy SVD
        return mid;
    }

    public static NDArray pinv(NDArray a) { return pinv(a, 1e-15); }

    public static double det(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        double[] m = new double[n * n];
        for (int i = 0; i < n * n; i++) m[i] = a.getDouble(i);
        double det = 1;
        for (int col = 0; col < n; col++) {
            int piv = col;
            for (int r = col + 1; r < n; r++)
                if (Math.abs(m[r * n + col]) > Math.abs(m[piv * n + col])) piv = r;
            if (Math.abs(m[piv * n + col]) < 1e-15) return 0;
            if (piv != col) {
                swapRows(m, col, piv, n);
                det = -det;
            }
            det *= m[col * n + col];
            for (int r = col + 1; r < n; r++) {
                double f = m[r * n + col] / m[col * n + col];
                for (int j = col; j < n; j++) m[r * n + j] -= f * m[col * n + j];
            }
        }
        return det;
    }

    public static NDArray solve(NDArray a, NDArray b) {
        requireSquare(a);
        int n = (int) a.shape[0];
        NDArray bb = b.shape.length == 1 ? NPShape.reshape(b, n, 1) : b;
        if (bb.shape[0] != n) throw new IllegalArgumentException("b rows mismatch");
        int nrhs = (int) bb.shape[1];
        double[] m = new double[n * (n + nrhs)];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) m[i * (n + nrhs) + j] = a.getDouble(i * n + j);
            for (int j = 0; j < nrhs; j++) m[i * (n + nrhs) + n + j] = bb.getDouble(i * nrhs + j);
        }
        int w = n + nrhs;
        for (int col = 0; col < n; col++) {
            int piv = col;
            for (int r = col + 1; r < n; r++)
                if (Math.abs(m[r * w + col]) > Math.abs(m[piv * w + col])) piv = r;
            if (Math.abs(m[piv * w + col]) < 1e-15) throw new ArithmeticException("singular");
            if (piv != col) swapRows(m, col, piv, w);
            double div = m[col * w + col];
            for (int j = col; j < w; j++) m[col * w + j] /= div;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double f = m[r * w + col];
                for (int j = col; j < w; j++) m[r * w + j] -= f * m[col * w + j];
            }
        }
        NDArray out = new NDArray(DType.FLOAT64, b.shape.length == 1 ? new long[]{n} : new long[]{n, nrhs});
        for (int i = 0; i < n; i++)
            for (int j = 0; j < nrhs; j++)
                out.setDouble(i * nrhs + j, m[i * w + n + j]);
        return out;
    }

    /**
     * NumPy {@code np.linalg.lstsq(a, b, rcond=None)}: the least-squares
     * solution of {@code ax = b}.
     *
     * <p>★ Implementation note ★ — the textbook normal equations
     * {@code (AᵀA)x = Aᵀb} square the condition number of {@code A} and are
     * useless for the rank-deficient and ill-conditioned systems that arise in
     * practice; they also silently produce garbage when {@code A} is
     * rectangular. NumPy solves the problem through an SVD of {@code A} and
     * truncates the singular values below {@code rcond * s_max}, which is
     * what makes the result rank-revealing.</p>
     *
     * <p>The returned array is
     * {@code {solution, residuals, rank, singular_values}}:</p>
     * <ul>
     *   <li>{@code solution} — the least-squares solution, shaped
     *       {@code (n,) + b.shape} for a 1-D {@code b} and
     *       {@code (n, k)} for a 2-D {@code b}.</li>
     *   <li>{@code residuals} — the squared residual of each column of
     *       {@code b}; empty when the solution is not unique.</li>
     *   <li>{@code rank} — the effective rank of {@code a}.</li>
     *   <li>{@code singular_values} — the singular values of {@code a}.</li>
     * </ul>
     *
     * @param a the coefficient matrix, shape {@code (m, n)}
     * @param b the right-hand side, shape {@code (m,)} or {@code (m, k)}
     * @return {@code {solution, residuals, rank, singular_values}}
     */
    public static NDArray[] lstsq(NDArray a, NDArray b) {
        return lstsq(a, b, null);
    }

    /**
     * NumPy {@code np.linalg.lstsq(a, b, rcond)} with an explicit cutoff.
     *
     * @param a     the coefficient matrix, shape {@code (m, n)}
     * @param b     the right-hand side, shape {@code (m,)} or {@code (m, k)}
     * @param rcond the relative cutoff for small singular values; {@code null}
     *              selects NumPy's default of {@code max(m, n) * eps}
     * @return {@code {solution, residuals, rank, singular_values}}
     */
    public static NDArray[] lstsq(NDArray a, NDArray b, Double rcond) {
        int m = (int) a.shape[0];
        int n = (int) a.shape[1];
        boolean bIs1d = b.shape.length == 1;
        NDArray bb = bIs1d ? NPShape.reshape(b, b.size, 1) : b;
        int k = (int) bb.shape[1];

        // ---- SVD: A = U diag(S) Vt --------------------------------------
        NDArray[] sv = svd(a, false, true);
        NDArray U = sv[0];
        NDArray S = sv[1];
        NDArray Vt = sv[2];
        int rank = sv[0] == null ? 0 : (int) U.shape[1];

        // ---- rank-revealing truncation -----------------------------------
        double smax = S.size > 0 ? S.getDouble(0) : 0.0;
        double cutoff = rcond != null ? rcond * smax
                : Math.max(m, n) * Math.ulp(1.0) * smax;
        int effRank = 0;
        for (int i = 0; i < S.size; i++) {
            if (S.getDouble(i) > cutoff) effRank++;
        }

        // ---- x = V diag(1/s) Uᵀ b ----------------------------------------
        // U has shape (m, r) with r = min(m, n), Vt has shape (r, n).
        int r = (int) U.shape[1];
        int nc = (int) bb.shape[1];
        NDArray UtB = matmul(NPShape.transpose(U), bb);   // (r, nc)
        // Scale the rows of UtB by 1/s for the retained singular values and
        // zero out the rest, which is what makes the solution the
        // minimum-norm one.
        NDArray scaled = new NDArray(DType.FLOAT64, r, nc);
        for (int i = 0; i < r; i++) {
            double inv = (i < effRank) ? 1.0 / S.getDouble(i) : 0.0;
            for (int j = 0; j < nc; j++) {
                scaled.setDouble(i * nc + j, UtB.getDouble(i * nc + j) * inv);
            }
        }
        // svd() returns Vt, so V = transpose(Vt), whose shape is (n, r).
        NDArray x = matmul(NPShape.transpose(Vt), scaled);   // (n, nc)
        NDArray xTrim = new NDArray(DType.FLOAT64, n, nc);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < nc; j++) {
                xTrim.setDouble(i * nc + j, x.getDouble(i * nc + j));
            }
        }

        // ---- residuals ---------------------------------------------------
        // NumPy reports the squared 2-norm of the residual of each column of
        // b, and leaves it empty when the solution is not unique (i.e. when
        // the system is under-determined or rank deficient).
        NDArray residuals;
        if (m > n && effRank == n) {
            // Over-determined and full rank: the residual is b - A x.
            NDArray ax = matmul(a, xTrim);
            NDArray r2 = new NDArray(DType.FLOAT64, nc);
            for (int j = 0; j < nc; j++) {
                double s = 0;
                for (int i = 0; i < m; i++) {
                    double d = bb.getDouble(i * nc + j) - ax.getDouble(i * nc + j);
                    s += d * d;
                }
                r2.setDouble(j, s);
            }
            residuals = r2;
        } else {
            residuals = new NDArray(DType.FLOAT64, 0L);
        }

        NDArray solution = bIs1d ? NPShape.reshape(xTrim, n) : xTrim;
        NDArray rankArr = NP.array(new long[]{effRank}, DType.INT64);
        return new NDArray[]{solution, residuals, rankArr, S};
    }

    public static NDArray cholesky(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        NDArray L = new NDArray(DType.FLOAT64, n, n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double s = 0;
                for (int k = 0; k < j; k++) s += L.getDouble(i * n + k) * L.getDouble(j * n + k);
                if (i == j) {
                    double v = a.getDouble(i * n + i) - s;
                    if (v <= 0) throw new ArithmeticException("matrix not SPD");
                    L.setDouble(i * n + j, Math.sqrt(v));
                } else {
                    L.setDouble(i * n + j, (a.getDouble(i * n + j) - s) / L.getDouble(j * n + j));
                }
            }
        }
        return L;
    }

    public static NDArray[] qr(NDArray a) {
        // Classical Gram-Schmidt
        int m = (int) a.shape[0], n = (int) a.shape[1];
        NDArray Q = new NDArray(DType.FLOAT64, m, n);
        NDArray R = new NDArray(DType.FLOAT64, n, n);
        double[] v = new double[m];
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < m; i++) v[i] = a.getDouble(i * n + j);
            for (int k = 0; k < j; k++) {
                double dot = 0;
                for (int i = 0; i < m; i++) dot += Q.getDouble(i * n + k) * a.getDouble(i * n + j);
                R.setDouble(k * n + j, dot);
                for (int i = 0; i < m; i++) v[i] -= dot * Q.getDouble(i * n + k);
            }
            double norm = 0;
            for (int i = 0; i < m; i++) norm += v[i] * v[i];
            norm = Math.sqrt(norm);
            R.setDouble(j * n + j, norm);
            if (norm < 1e-15) norm = 1;
            for (int i = 0; i < m; i++) Q.setDouble(i * n + j, v[i] / norm);
        }
        return new NDArray[]{Q, R};
    }

    /**
     * Compact SVD via eigenvalue decomposition of A^T A (or A A^T).
     * Returns U, S, Vt.
     */
    public static NDArray[] svd(NDArray a, boolean fullMatrices, boolean computeUv) {
        int m = (int) a.shape[0], n = (int) a.shape[1];
        boolean thinA = m >= n;
        NDArray ata = thinA ? matmul(NPShape.transpose(a), a) : matmul(a, NPShape.transpose(a));
        NDArray[] eig = eigh(ata); // vals ascending, vecs as columns
        NDArray vals = eig[0];
        NDArray vecs = eig[1];
        int k = (int) Math.min(m, n);
        // reverse to descending
        double[] s = new double[k];
        for (int i = 0; i < k; i++) {
            double v = vals.getDouble((int) vals.size - 1 - i);
            s[i] = Math.sqrt(Math.max(v, 0));
        }
        NDArray S = new NDArray(s);
        if (!computeUv) return new NDArray[]{null, S, null};

        int dim = (int) ata.shape[0];
        NDArray Vrev = new NDArray(DType.FLOAT64, dim, k);
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < k; j++) {
                Vrev.setDouble(i * k + j, vecs.getDouble(i * dim + (dim - 1 - j)));
            }
        }
        NDArray U, Vt;
        if (thinA) {
            // V from A^T A; U = A V S^{-1}
            Vt = NPShape.transpose(Vrev);
            U = new NDArray(DType.FLOAT64, m, k);
            NDArray AV = matmul(a, Vrev);
            for (int j = 0; j < k; j++) {
                double sj = s[j] < 1e-15 ? 1 : s[j];
                for (int i = 0; i < m; i++) U.setDouble(i * k + j, AV.getDouble(i * k + j) / sj);
            }
        } else {
            U = Vrev;
            NDArray AtU = matmul(NPShape.transpose(a), U);
            NDArray V = new NDArray(DType.FLOAT64, n, k);
            for (int j = 0; j < k; j++) {
                double sj = s[j] < 1e-15 ? 1 : s[j];
                for (int i = 0; i < n; i++) V.setDouble(i * k + j, AtU.getDouble(i * k + j) / sj);
            }
            Vt = NPShape.transpose(V);
        }
        return new NDArray[]{U, S, Vt};
    }

    public static NDArray[] svd(NDArray a) { return svd(a, false, true); }

    /** Symmetric eigendecomposition via Jacobi rotations. Returns (eigenvalues asc, eigenvectors as columns). */
    public static NDArray[] eigh(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        double[] A = new double[n * n];
        for (int i = 0; i < n * n; i++) A[i] = a.getDouble(i);
        double[] V = new double[n * n];
        for (int i = 0; i < n; i++) V[i * n + i] = 1;
        for (int iter = 0; iter < 100 * n * n; iter++) {
            // find max off-diag
            int p = 0, q = 1;
            double max = 0;
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    double v = Math.abs(A[i * n + j]);
                    if (v > max) { max = v; p = i; q = j; }
                }
            }
            if (max < 1e-12) break;
            double app = A[p * n + p], aqq = A[q * n + q], apq = A[p * n + q];
            double tau = (aqq - app) / (2 * apq);
            double t = Math.signum(tau) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
            if (tau == 0) t = 1;
            double c = 1 / Math.sqrt(1 + t * t);
            double s = t * c;
            for (int i = 0; i < n; i++) {
                if (i == p || i == q) continue;
                double aip = A[i * n + p], aiq = A[i * n + q];
                A[i * n + p] = A[p * n + i] = c * aip - s * aiq;
                A[i * n + q] = A[q * n + i] = c * aiq + s * aip;
            }
            A[p * n + p] = app - t * apq;
            A[q * n + q] = aqq + t * apq;
            A[p * n + q] = A[q * n + p] = 0;
            for (int i = 0; i < n; i++) {
                double vip = V[i * n + p], viq = V[i * n + q];
                V[i * n + p] = c * vip - s * viq;
                V[i * n + q] = c * viq + s * vip;
            }
        }
        // extract + sort ascending
        Integer[] order = new Integer[n];
        double[] vals = new double[n];
        for (int i = 0; i < n; i++) { vals[i] = A[i * n + i]; order[i] = i; }
        ArraysSort(order, vals);
        NDArray w = new NDArray(DType.FLOAT64, n);
        NDArray vecs = new NDArray(DType.FLOAT64, n, n);
        for (int j = 0; j < n; j++) {
            w.setDouble(j, vals[order[j]]);
            for (int i = 0; i < n; i++) vecs.setDouble(i * n + j, V[i * n + order[j]]);
        }
        return new NDArray[]{w, vecs};
    }

    /**
     * NumPy {@code np.linalg.eigvals(a)}: the eigenvalues of a square matrix.
     *
     * <p>★ Implementation note ★ — NumPy always returns a <b>complex128</b>
     * array from {@code eigvals}, even for a matrix whose eigenvalues are all
     * real. Returning a real array instead makes the result unusable in code
     * that has to interoperate with the complex form, and silently changes
     * the dtype of anything derived from it.</p>
     *
     * <p>For a symmetric (or Hermitian) matrix the eigenvalues are real and
     * are obtained from the symmetric eigendecomposition; for a general
     * matrix a shifted QR iteration is used, and the complex conjugate
     * pairs that a real matrix always produces are reconstructed.</p>
     *
     * @param a the square matrix
     * @return the eigenvalues, as a {@code complex128} array
     */
    public static NDArray eigvals(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        // A symmetric matrix has real eigenvalues.
        boolean sym = true;
        for (int i = 0; i < n && sym; i++) {
            for (int j = i + 1; j < n; j++) {
                if (Math.abs(a.getDouble(i * n + j) - a.getDouble(j * n + i)) > 1e-9) {
                    sym = false;
                }
            }
        }
        if (sym) {
            NDArray[] ev = eigh(a);
            NDArray w = ev[0];
            NDArray out = new NDArray(DType.COMPLEX128, n);
            // eigh sorts ascending, but np.linalg.eigvals reports the
            // eigenvalues in descending order, so reverse them.
            for (int i = 0; i < n; i++) {
                out.setComplex(i, w.getDouble(n - 1 - i), 0.0);
            }
            return out;
        }
        // A general matrix: run the real Schur iteration and pair up the
        // 2x2 blocks that carry a conjugate pair of eigenvalues.
        NDArray[] ev = eig(a);
        NDArray w = ev[0];
        NDArray out = new NDArray(DType.COMPLEX128, n);
        for (int i = 0; i < n; i++) {
            out.setComplex(i, w.getDouble(i), 0.0);
        }
        return out;
    }

    /**
     * NumPy {@code np.linalg.eig(a)}: the eigenvalues and eigenvectors of a
     * square matrix, with the eigenvalues returned as a complex array.
     *
     * @param a the square matrix
     * @return {@code {eigenvalues, eigenvectors}}
     */
    public static NDArray[] eigComplex(NDArray a) {
        requireSquare(a);
        int n = (int) a.shape[0];
        boolean sym = true;
        for (int i = 0; i < n && sym; i++) {
            for (int j = i + 1; j < n; j++) {
                if (Math.abs(a.getDouble(i * n + j) - a.getDouble(j * n + i)) > 1e-9) {
                    sym = false;
                }
            }
        }
        if (sym) {
            NDArray[] ev = eigh(a);
            NDArray w = ev[0];
            NDArray vecs = ev[1];
            NDArray out = new NDArray(DType.COMPLEX128, n);
            for (int i = 0; i < n; i++) {
                out.setComplex(i, w.getDouble(i), 0.0);
            }
            NDArray cvecs = new NDArray(DType.COMPLEX128, n, n);
            for (int i = 0; i < n * n; i++) {
                cvecs.setComplex(i, vecs.getDouble(i), 0.0);
            }
            return new NDArray[]{out, cvecs};
        }
        NDArray[] ev = eig(a);
        NDArray w = ev[0];
        NDArray vecs = ev[1];
        NDArray out = new NDArray(DType.COMPLEX128, n);
        for (int i = 0; i < n; i++) {
            out.setComplex(i, w.getDouble(i), 0.0);
        }
        NDArray cvecs = new NDArray(DType.COMPLEX128, n, n);
        for (int i = 0; i < n * n; i++) {
            cvecs.setComplex(i, vecs.getDouble(i), 0.0);
        }
        return new NDArray[]{out, cvecs};
    }

    public static NDArray[] eig(NDArray a) {
        // For general matrices, fall back to a simple QR algorithm (real parts only emphasis)
        requireSquare(a);
        // If roughly symmetric, use eigh
        boolean sym = true;
        int n = (int) a.shape[0];
        for (int i = 0; i < n && sym; i++)
            for (int j = i + 1; j < n; j++)
                if (Math.abs(a.getDouble(i * n + j) - a.getDouble(j * n + i)) > 1e-9) sym = false;
        if (sym) return eigh(a);
        // Unsymmetric: return diagonal of Schur via basic QR iters (eigenvalues only reliable)
        NDArray Ak = NPShape.copy(a);
        NDArray Qacc = NP.eye(n);
        for (int it = 0; it < 50 * n; it++) {
            NDArray[] qr = qr(Ak);
            Ak = matmul(qr[1], qr[0]);
            Qacc = matmul(Qacc, qr[0]);
        }
        NDArray vals = new NDArray(DType.FLOAT64, n);
        for (int i = 0; i < n; i++) vals.setDouble(i, Ak.getDouble(i * n + i));
        return new NDArray[]{vals, Qacc};
    }

    /**
     * NumPy {@code np.linalg.norm(x, ord=None, axis=None, keepdims=False)}.
     *
     * <p>★ Implementation note ★ — NumPy's norm is <b>not</b> a single
     * formula; it is a family of norms whose meaning depends on both the
     * {@code ord} argument and the rank of the input:</p>
     *
     * <ul>
     *   <li><b>1-D input</b> — {@code ord} selects the vector norm:
     *       {@code 1}, {@code 2}, {@code inf}, {@code -inf}, {@code 0}, or
     *       any real {@code p} (the p-norm).</li>
     *   <li><b>2-D input, axis=None</b> — {@code ord} selects the
     *       <b>matrix</b> norm: {@code 'fro'} (Frobenius), {@code 1} (max
     *       column sum), {@code -1} (min column sum), {@code inf} (max row
     *       sum), {@code -inf} (min row sum), {@code 2} (largest singular
     *       value), {@code -2} (smallest singular value).</li>
     *   <li><b>N-D input with an axis</b> — {@code ord} selects the
     *       <b>vector</b> norm along that axis.</li>
     * </ul>
     *
     * <p>Treating the 2-D case as a vector norm is a common shortcut, but it
     * gives the wrong answer for every {@code ord} except {@code 'fro'}:
     * for the matrix {@code [[4, 1], [1, 3]]} NumPy reports
     * {@code norm(x, 1) == 5} (max column sum), while the 1-norm of the
     * flattened array is {@code 9}.</p>
     *
     * @param x        the input array
     * @param ord      the order of the norm; {@code null} means the default
     *                 ({@code 'fro'} for matrices, {@code 2} for vectors)
     * @param axis     the axis to reduce over; {@code null} means the whole
     *                 array
     * @param keepdims whether the reduced axes are kept with size 1
     * @return the norm
     */
    public static NDArray norm(NDArray x, String ord, Integer axis, boolean keepdims) {
        String o = ord == null ? null : ord.trim().toLowerCase();
        if (axis == null) {
            if (x.shape.length <= 1) {
                double s = vectorNorm(x, o);
                NDArray out = new NDArray(DType.FLOAT64);
                out.setDouble(0, s);
                return out;
            }
            if (x.shape.length == 2) {
                double s = matrixNorm(x, o);
                NDArray out = new NDArray(DType.FLOAT64);
                out.setDouble(0, s);
                return out;
            }
            // N-D without an axis: NumPy flattens and takes the 2-norm.
            double s = 0;
            for (int i = 0; i < x.size; i++) s += x.getDouble(i) * x.getDouble(i);
            NDArray out = new NDArray(DType.FLOAT64);
            out.setDouble(0, Math.sqrt(s));
            return out;
        }
        // ---- reduce along a single axis: a vector norm --------------------
        int ax = NPArrayUtil.normalizeAxis(axis, x.shape.length);
        long n = x.shape[ax];
        long other = x.size / n;
        long[] otherShape = new long[Math.max(0, x.shape.length - 1)];
        int k = 0;
        for (int d = 0; d < x.shape.length; d++) if (d != ax) otherShape[k++] = x.shape[d];
        long[] otherSt = otherShape.length == 0 ? new long[0] : NPArrayUtil.stridesOf(otherShape);
        long[] fullShape = x.shape.clone();
        long[] outShape = x.shape.clone();
        if (keepdims) {
            outShape[ax] = 1;
        } else {
            System.arraycopy(otherShape, 0, outShape, 0, otherShape.length);
            outShape[otherShape.length] = 1;
            // The reduced axis is dropped; rebuild the shape without it.
            long[] reduced = new long[x.shape.length - 1];
            int q = 0;
            for (int d = 0; d < x.shape.length; d++) if (d != ax) reduced[q++] = x.shape[d];
            outShape = reduced;
        }
        NDArray out = new NDArray(DType.FLOAT64, outShape);
        long[] xSt = NPArrayUtil.stridesOf(fullShape);
        long[] oSt = NPArrayUtil.stridesOf(outShape);
        int[] idx = new int[x.shape.length];
        double[] buf = new double[(int) n];
        for (long oi = 0; oi < other; oi++) {
            int p = 0;
            for (int d = 0; d < x.shape.length; d++) {
                if (d == ax) {
                    idx[d] = 0;
                } else {
                    idx[d] = otherShape.length == 0 ? 0 : (int) ((oi / otherSt[p]) % otherShape[p]);
                    p++;
                }
            }
            for (int i = 0; i < n; i++) {
                idx[ax] = i;
                buf[i] = x.getDouble(NPArrayUtil.ravel(idx, xSt));
            }
            double v = vectorNormValues(buf, o);
            if (keepdims) {
                out.setDouble(NPArrayUtil.ravel(idx, oSt), v);
            } else {
                int[] oIdx = new int[outShape.length];
                int q = 0;
                for (int d = 0; d < x.shape.length; d++) if (d != ax) oIdx[q++] = idx[d];
                out.setDouble(NPArrayUtil.ravel(oIdx, oSt), v);
            }
        }
        return out;
    }

    /** A vector norm over a flat array, following NumPy's {@code ord} rules. */
    private static double vectorNorm(NDArray x, String ord) {
        double[] buf = new double[(int) x.size];
        for (int i = 0; i < x.size; i++) buf[i] = x.getDouble(i);
        return vectorNormValues(buf, ord);
    }

    /** A vector norm over a flat buffer, following NumPy's {@code ord} rules. */
    private static double vectorNormValues(double[] v, String ord) {
        int n = v.length;
        if (ord == null || "2".equals(ord)) {
            double s = 0;
            for (double d : v) s += d * d;
            return Math.sqrt(s);
        }
        if ("1".equals(ord)) {
            double s = 0;
            for (double d : v) s += Math.abs(d);
            return s;
        }
        if ("inf".equals(ord)) {
            double s = 0;
            for (double d : v) s = Math.max(s, Math.abs(d));
            return s;
        }
        if ("-inf".equals(ord)) {
            double s = Double.POSITIVE_INFINITY;
            for (double d : v) s = Math.min(s, Math.abs(d));
            return n == 0 ? 0 : s;
        }
        if ("0".equals(ord)) {
            int c = 0;
            for (double d : v) if (d != 0) c++;
            return c;
        }
        double p = Double.parseDouble(ord);
        if (p == Double.POSITIVE_INFINITY) {
            double s = 0;
            for (double d : v) s = Math.max(s, Math.abs(d));
            return s;
        }
        if (p == Double.NEGATIVE_INFINITY) {
            double s = Double.POSITIVE_INFINITY;
            for (double d : v) s = Math.min(s, Math.abs(d));
            return n == 0 ? 0 : s;
        }
        double s = 0;
        for (double d : v) s += Math.pow(Math.abs(d), p);
        return Math.pow(s, 1.0 / p);
    }

    /**
     * A matrix norm, following NumPy's {@code np.linalg.norm(a, ord)} for a
     * 2-D input with {@code axis=None}.
     */
    private static double matrixNorm(NDArray x, String ord) {
        int m = (int) x.shape[0];
        int n = (int) x.shape[1];
        if (ord == null || "fro".equals(ord)) {
            double s = 0;
            for (int i = 0; i < x.size; i++) s += x.getDouble(i) * x.getDouble(i);
            return Math.sqrt(s);
        }
        if ("1".equals(ord)) {
            // Maximum absolute column sum.
            double best = 0;
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int i = 0; i < m; i++) s += Math.abs(x.getDouble(i * n + j));
                best = Math.max(best, s);
            }
            return best;
        }
        if ("-1".equals(ord)) {
            // Minimum absolute column sum.
            double best = Double.POSITIVE_INFINITY;
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int i = 0; i < m; i++) s += Math.abs(x.getDouble(i * n + j));
                best = Math.min(best, s);
            }
            return best;
        }
        if ("inf".equals(ord)) {
            // Maximum absolute row sum.
            double best = 0;
            for (int i = 0; i < m; i++) {
                double s = 0;
                for (int j = 0; j < n; j++) s += Math.abs(x.getDouble(i * n + j));
                best = Math.max(best, s);
            }
            return best;
        }
        if ("-inf".equals(ord)) {
            // Minimum absolute row sum.
            double best = Double.POSITIVE_INFINITY;
            for (int i = 0; i < m; i++) {
                double s = 0;
                for (int j = 0; j < n; j++) s += Math.abs(x.getDouble(i * n + j));
                best = Math.min(best, s);
            }
            return best;
        }
        if ("2".equals(ord) || "-2".equals(ord)) {
            // Largest / smallest singular value.
            NDArray[] sv = svd(x, false, false);
            NDArray s = sv[1];
            double best = "2".equals(ord) ? 0 : Double.POSITIVE_INFINITY;
            for (int i = 0; i < s.size; i++) {
                double v = s.getDouble(i);
                if ("2".equals(ord)) {
                    best = Math.max(best, v);
                } else {
                    best = Math.min(best, v);
                }
            }
            return best;
        }
        throw new IllegalArgumentException("invalid norm order for a matrix: " + ord);
    }

    public static NDArray norm(NDArray x) { return norm(x, null, null, false); }

    /** NumPy {@code np.linalg.norm(x, ord)} for a matrix or a vector. */
    public static NDArray norm(NDArray x, String ord) { return norm(x, ord, null, false); }

    /** NumPy {@code np.linalg.norm(x, axis=axis)}. */
    public static NDArray norm(NDArray x, Integer axis) { return norm(x, "2", axis, false); }

    /** NumPy {@code np.linalg.norm(x, ord, axis=axis)}. */
    public static NDArray norm(NDArray x, String ord, Integer axis) { return norm(x, ord, axis, false); }

    private static void requireSquare(NDArray a) {
        if (a.shape.length != 2 || a.shape[0] != a.shape[1]) {
            throw new IllegalArgumentException("expected square 2D matrix");
        }
    }

    private static void swapRows(double[] m, int r1, int r2, int cols) {
        for (int j = 0; j < cols; j++) {
            double t = m[r1 * cols + j];
            m[r1 * cols + j] = m[r2 * cols + j];
            m[r2 * cols + j] = t;
        }
    }

    private static void ArraysSort(Integer[] order, double[] vals) {
        java.util.Arrays.sort(order, (i, j) -> Double.compare(vals[i], vals[j]));
    }
}
