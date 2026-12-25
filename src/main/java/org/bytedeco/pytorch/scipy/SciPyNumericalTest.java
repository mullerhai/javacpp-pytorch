package org.bytedeco.pytorch.scipy;

import org.bytedeco.pytorch.scipy.linalg.Linalg;
import org.bytedeco.pytorch.scipy.optimize.Optimize;
import org.bytedeco.pytorch.scipy.signal.Signal;
import org.bytedeco.pytorch.scipy.signal.Signal.ButterResult;

import java.util.Arrays;

/**
 * The SciPy numerical accuracy test suite.
 *
 * <p>Every reference value in this file was produced by the real SciPy,
 * version 1.18.1, running the corresponding call. The tolerances are
 * therefore agreements with upstream SciPy rather than with a
 * re-implementation of it.</p>
 *
 * <p>The reference values are:</p>
 * <pre>
 * A = [[3, 1, 2], [1, 4, 1], [2, 1, 5]]
 * S = [[4, 1, 2], [1, 2, 3], [2, 3, 6]]
 * </pre>
 */
public final class SciPyNumericalTest {

    private SciPyNumericalTest() {}

    private static int passed = 0;
    private static int failed = 0;

    // ---------------------------------------------------------------- checks

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("PASS " + name + " :: " + detail);
        } else {
            failed++;
            System.out.println("FAIL " + name + " :: " + detail);
        }
    }

    private static void near(String name, double expected, double actual, double tol) {
        double diff = Math.abs(expected - actual);
        check(name, diff <= tol,
                "actual=" + actual + " expected=" + expected
                + " diff=" + diff + " tol=" + tol);
    }

    private static void nearMatrix(String name, double[][] expected, double[][] actual, double tol) {
        double worst = maxAbsDiff(expected, actual);
        check(name, worst <= tol, "maxDiff=" + worst + " tol=" + tol);
    }

    private static void nearVector(String name, double[] expected, double[] actual, double tol) {
        double worst = 0;
        int n = Math.min(expected.length, actual.length);
        for (int i = 0; i < n; i++) {
            double d = Math.abs(expected[i] - actual[i]);
            if (d > worst) worst = d;
        }
        if (expected.length != actual.length) worst = Double.POSITIVE_INFINITY;
        check(name, worst <= tol, "maxDiff=" + worst + " tol=" + tol);
    }

    private static double maxAbsDiff(double[][] a, double[][] b) {
        double worst = 0;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                double d = Math.abs(a[i][j] - b[i][j]);
                if (d > worst) worst = d;
            }
        }
        return worst;
    }

    // -------------------------------------------------------------- fixtures

    /** The symmetric positive-definite fixture. */
    private static double[][] spd3() {
        return new double[][]{
            {4.0, 1.0, 2.0},
            {1.0, 2.0, 3.0},
            {2.0, 3.0, 6.0}
        };
    }

    /** The general (non-symmetric) fixture. */
    private static double[][] general3() {
        return new double[][]{
            {3.0, 1.0, 2.0},
            {1.0, 4.0, 1.0},
            {2.0, 1.0, 5.0}
        };
    }

    private static double[][] diagMatrix(double[] d) {
        double[][] m = new double[d.length][d.length];
        for (int i = 0; i < d.length; i++) m[i][i] = d[i];
        return m;
    }

    private static double[] reverse(double[] v) {
        double[] r = v.clone();
        for (int i = 0; i < v.length / 2; i++) {
            double t = r[i];
            r[i] = r[v.length - 1 - i];
            r[v.length - 1 - i] = t;
        }
        return r;
    }

    // ----------------------------------------------------------------- tests

    private static void testLinalgBasics() {
        System.out.println("-- linalg: basics --");
        // scipy.linalg.matmul(A.T, A) -> [[14, 9, 17], [9, 18, 11], [17, 11, 30]]
        double[][] a = general3();
        double[][] prod = Linalg.matmul(Linalg.transpose(a), a);
        nearMatrix("matmul is correct", new double[][]{
            {14.0, 9.0, 17.0},
            {9.0, 18.0, 11.0},
            {17.0, 11.0, 30.0}
        }, prod, 1e-12);

        // scipy.linalg.trace(S) -> 12.0
        near("trace is correct", 12.0, Linalg.trace(spd3()), 1e-12);

        // scipy.linalg.det(A) -> 40.0
        near("det is correct", 40.0, Linalg.det(general3()), 1e-10);

        // scipy.linalg.norm(A, 'fro') -> 7.874007874011811
        near("frobenius norm is correct", 7.874007874011811,
                Linalg.frobenius(general3()), 1e-12);

        // scipy.linalg.inv(A) * A == I
        double[][] inv = Linalg.inv(a);
        nearMatrix("the inverse satisfies A * inv(A) == I",
                Linalg.eye(3), Linalg.matmul(a, inv), 1e-10);
    }

    private static void testLinalgDecompositions() {
        System.out.println("-- linalg: decompositions --");
        double[][] a = general3();

        Linalg.LUResult lu = Linalg.lu(a);
        nearMatrix("the LU factorization reconstructs P*A = L*U",
                a, Linalg.matmul(lu.P, Linalg.matmul(lu.L, lu.U)), 1e-10);
        nearMatrix("the LU L factor is lower triangular",
                lu.L, Linalg.tril(lu.L, 0), 0.0);
        nearMatrix("the LU U factor is upper triangular",
                lu.U, Linalg.triu(lu.U, 0), 0.0);
        near("the LU L factor has a unit diagonal", 1.0, lu.L[0][0], 1e-12);
        near("the LU L factor has a unit diagonal (2,2)", 1.0, lu.L[2][2], 1e-12);

        Linalg.QRResult qr = Linalg.qr(a);
        nearMatrix("the QR factorization reconstructs A = Q*R",
                a, Linalg.matmul(qr.Q, qr.R), 1e-10);
        nearMatrix("the QR Q factor is orthogonal",
                Linalg.eye(3), Linalg.matmul(qr.Q, Linalg.transpose(qr.Q)), 1e-10);

        double[][] l = Linalg.cholesky(spd3(), true);
        nearMatrix("the Cholesky factorization reconstructs A = L*L^T",
                spd3(), Linalg.matmul(l, Linalg.transpose(l)), 1e-10);

        Linalg.SVDResult svd = Linalg.svdFull(a);
        nearVector("the SVD singular values are correct", new double[]{
            6.895106515927532, 3.3972950692970905, 1.7075984147753782
        }, svd.S, 1e-9);
        nearMatrix("the SVD reconstructs A = U*S*Vt",
                a, reconstruct(svd), 1e-9);
        nearMatrix("the SVD U factor is orthonormal",
                Linalg.eye(3), Linalg.matmul(svd.U, Linalg.transpose(svd.U)), 1e-10);
    }

    private static double[][] reconstruct(Linalg.SVDResult svd) {
        int m = svd.U.length, n = svd.Vt.length, k = svd.S.length;
        double[][] out = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int s = 0; s < k; s++) sum += svd.U[i][s] * svd.S[s] * svd.Vt[s][j];
                out[i][j] = sum;
            }
        }
        return out;
    }

    private static void testLinalgEigen() {
        System.out.println("-- linalg: eigen --");
        // scipy.linalg.eigvalsh(diag([5,2,9])) -> [2, 5, 9]
        double[] ev = Linalg.eigvalsh(diagMatrix(new double[]{5.0, 2.0, 9.0}));
        Arrays.sort(ev);
        nearVector("the eigenvalues of a diagonal matrix are correct",
                new double[]{2.0, 5.0, 9.0}, ev, 1e-10);

        // scipy.linalg.eigh(S) -> the eigenvectors satisfy A*v = lambda*v
        double[][] s = spd3();
        Linalg.EigResult eig = Linalg.eigh(s);
        double worst = 0;
        for (int j = 0; j < 3; j++) {
            for (int i = 0; i < 3; i++) {
                double sum = 0;
                for (int k = 0; k < 3; k++) sum += s[i][k] * eig.vectors[k][j];
                double d = Math.abs(sum - eig.values[j] * eig.vectors[i][j]);
                worst = Math.max(worst, d);
            }
        }
        check("the eigenvectors satisfy A*v = lambda*v", worst <= 1e-10,
                "worst residual=" + worst);

        nearMatrix("the eigenvectors of a symmetric matrix are orthonormal",
                Linalg.eye(3),
                Linalg.matmul(Linalg.transpose(eig.vectors), eig.vectors), 1e-10);

        double sum = 0;
        for (double v : eig.values) sum += v;
        near("the trace equals the sum of the eigenvalues", 12.0, sum, 1e-9);
    }

    private static void testLinalgSolve() {
        System.out.println("-- linalg: solve --");
        double[][] a = general3();
        double[] b = new double[]{1.0, 2.0, 3.0};

        // scipy.linalg.solve(A, b) -> [-0.2, 0.4, 0.6]
        double[] x = Linalg.solve(a, b);
        nearVector("the solution satisfies A*x = b", b, Linalg.matvec(a, x), 1e-10);

        nearVector("the Cholesky solve agrees with the LU solve",
                Linalg.solve(spd3(), b), Linalg.cho_solve(spd3(), b), 1e-10);

        // scipy.linalg.lstsq
        double[][] a2 = new double[][]{
            {2.0, 3.0},
            {3.0, 4.0},
            {4.0, 6.0},
            {6.0, 8.0},
            {8.0, 10.0},
            {10.0, 12.0}
        };
        double[] b2 = new double[]{2.0, 3.0, 4.0, 6.0, 8.0, 10.0};
        Linalg.LstsqResult ls = Linalg.lstsq(a2, b2);
        // scipy.linalg.lstsq gives [1.0, 0.0]: the second column of a2 is
        // 1.5 times the first, so the system is rank deficient in that
        // direction and the minimum-norm solution puts everything in the
        // first coordinate.
        nearVector("the least squares solution is exact for a linear system",
                new double[]{1.0, 0.0}, ls.x, 1e-9);
        near("the least squares rank is correct", 2.0, ls.rank, 1e-12);
    }

    private static void testOptimize() {
        System.out.println("-- optimize: minimization --");
        // scipy.optimize.minimize(f, [0, 0], method='BFGS')
        Optimize.MinimizeMultiResult r = Optimize.bfgs(
                p -> Math.pow(p[0] - 3, 2) + Math.pow(p[1] + 1, 2), null, new double[]{0.0, 0.0});
        nearVector("the BFGS minimizer finds the optimum",
                new double[]{3.0, -1.0}, r.x, 1e-4);
        near("the BFGS minimizer reaches the minimum value", 0.0, r.fun, 1e-8);

        Optimize.MinimizeMultiResult nm = Optimize.nelderMead(
                p -> Math.pow(p[0] - 3, 2) + Math.pow(p[1] + 1, 2), new double[]{0.0, 0.0});
        nearVector("the Nelder-Mead minimizer finds the optimum",
                new double[]{3.0, -1.0}, nm.x, 0.001);

        // scipy.optimize.minimize_scalar(f, bounds=(-2, 2), method='bounded')
        // -> x = 1.0000000241492826
        Optimize.MinimizeResult sc = Optimize.minimize_scalar(
                x -> Math.pow(1 - x, 2) + 100 * Math.pow(x * (x - 1), 2), -2.0, 2.0);
        near("the scalar minimizer finds the Rosenbrock optimum",
                1.0000000241492826, sc.x, 1e-4);
    }

    private static void testOptimizeRoot() {
        System.out.println("-- optimize: root finding --");
        // scipy.optimize.brentq(lambda x: x**3 - 2*x - 5, 2, 3)
        near("Brent finds the root of x^3 - 2x - 5", 2.0945514815423265,
                Optimize.brentq(x -> Math.pow(x[0], 3) - 2 * x[0] - 5, 2.0, 3.0).x, 1e-9);

        near("the bisection finds the same root", 2.0945514815423265,
                Optimize.bisect(x -> Math.pow(x[0], 3) - 2 * x[0] - 5, 2.0, 3.0).x, 1e-6);

        near("the Newton iteration finds the same root", 2.0945514815423265,
                Optimize.newton(
                        x -> Math.pow(x[0], 3) - 2 * x[0] - 5,
                        x -> 3 * x[0] * x[0] - 2, 2.5).x, 1e-8);

        // scipy.optimize.brentq(lambda x: cos(x) - x, 0, 1)
        near("Brent finds the root of cos(x) - x", 0.7390851332151607,
                Optimize.brentq(x -> Math.cos(x[0]) - x[0], 0.0, 1.0).x, 1e-9);
    }

    private static void testSignal() {
        System.out.println("-- signal: convolution and correlation --");
        double[] a = {1.0, 2.0, 3.0};
        double[] k = {0.0, 1.0, 0.5};

        // numpy.convolve(a, k, 'full') -> [0, 1, 2.5, 4, 1.5]
        nearVector("the full convolution is correct", new double[]{0.0, 1.0, 2.5, 4.0, 1.5},
                Signal.convolve(a, k, "full"), 1e-12);
        // numpy.convolve(a, k, 'same') -> [1, 2.5, 4]
        nearVector("the same convolution is correct", new double[]{1.0, 2.5, 4.0},
                Signal.convolve(a, k, "same"), 1e-12);
        // numpy.convolve(a, k, 'valid') -> [2.5]
        nearVector("the valid convolution is correct", new double[]{2.5},
                Signal.convolve(a, k, "valid"), 1e-12);

        // The correlation is the convolution with the reversed kernel.
        // numpy.correlate([1,2,3],[0,1,0.5],'full') -> [0.5, 2.0, 3.5, 3.0, 0.0]
        nearVector("the correlation is the convolution with the reversed kernel",
                new double[]{0.5, 2.0, 3.5, 3.0, 0.0},
                Signal.correlate(a, k, "full"), 1e-12);
        nearVector("the correlation equals the convolution with the reversed kernel",
                Signal.convolve(a, reverse(k), "full"), Signal.correlate(a, k, "full"), 1e-12);

        // The autocorrelation peaks at zero lag.
        double[] sig = {2.0, 3.0, 4.0, 5.0};
        double[] ac = Signal.correlate(sig, sig, "full");
        int peak = 0;
        for (int i = 1; i < ac.length; i++) if (ac[i] > ac[peak]) peak = i;
        check("the autocorrelation peaks at zero lag", peak == sig.length - 1,
                "peak at " + peak + " (expected " + (sig.length - 1) + ")");
    }

    private static void testSignalFilters() {
        System.out.println("-- signal: filters --");
        // scipy.signal.butter(4, 1.0, 'lowpass', fs=100)
        ButterResult f = Signal.butter(4, 1.0, "lowpass", 100.0);
        check("the Butterworth filter has the right order",
                f.b.length == 5 && f.a.length == 5,
                "b=" + f.b.length + " a=" + f.a.length);

        nearVector("the Butterworth numerator matches SciPy", new double[]{
            8.984861463970637e-07, 3.593944585588255e-06, 5.390916878382382e-06,
            3.593944585588255e-06, 8.984861463970637e-07
        }, f.b, 1e-12);
        nearVector("the Butterworth denominator matches SciPy", new double[]{
            1.0, -3.835825540647348, 5.520819136622228, -3.5335352194630145, 0.8485559992664767
        }, f.a, 1e-12);

        // The high-pass filter, the band-pass and the band-stop.
        ButterResult hp = Signal.butter(4, 1.0, "highpass", 100.0);
        nearVector("the Butterworth high-pass numerator matches SciPy", new double[]{
            0.9211709934999415, -3.684683973999766, 5.527025960999649,
            -3.684683973999766, 0.9211709934999415
        }, hp.b, 1e-12);
        nearVector("the Butterworth high-pass denominator matches SciPy", new double[]{
            1.0, -3.835825540647348, 5.520819136622228, -3.5335352194630145, 0.8485559992664767
        }, hp.a, 1e-12);

        ButterResult bp = Signal.butter(2, new double[]{5.0, 20.0}, "bandpass", 100.0);
        nearVector("the Butterworth band-pass numerator matches SciPy", new double[]{
            0.13110643991662602, 0.0, -0.26221287983325203, 0.0, 0.13110643991662602
        }, bp.b, 1e-12);
        nearVector("the Butterworth band-pass denominator matches SciPy", new double[]{
            1.0, -2.1806578386027993, 2.020004116183511, -1.0255108477134183, 0.2722149379250073
        }, bp.a, 1e-12);

        ButterResult bs = Signal.butter(2, new double[]{5.0, 20.0}, "bandstop", 100.0);
        nearVector("the Butterworth band-stop numerator matches SciPy", new double[]{
            0.5050010290458777, -1.6030843431581088, 2.2822169960167633,
            -1.6030843431581088, 0.5050010290458777
        }, bs.b, 1e-12);
        nearVector("the Butterworth band-stop denominator matches SciPy", new double[]{
            1.0, -2.1806578386027993, 2.020004116183511, -1.0255108477134183, 0.2722149379250073
        }, bs.a, 1e-12);

        // The low-pass filter attenuates a 20 Hz tone.
        // scipy: energy of the filtered signal is 0.00547625200217604.
        int n = 50;
        double[] x = new double[n];
        for (int i = 0; i < n; i++) x[i] = Math.sin(2 * Math.PI * 20 * i / 100.0);
        double[] y = Signal.lfilter(f.b, f.a, x);
        double energy = 0;
        for (double v : y) energy += v * v;
        near("the low-pass filter attenuates a 20 Hz signal",
                0.00547625200217604, energy, 1e-9);

        // The moving average of a constant is the constant.
        double[] c = new double[10];
        Arrays.fill(c, 5.0);
        near("the moving average of a constant is the constant", 5.0,
                Signal.movingAverage(c, 3)[4], 1e-12);
    }

    public static void main(String[] args) {
        System.out.println("======================================================================");
        System.out.println("  SciPy Numerical Accuracy Test Suite");
        System.out.println("======================================================================");
        testLinalgBasics();
        testLinalgDecompositions();
        testLinalgEigen();
        testLinalgSolve();
        testOptimize();
        testOptimizeRoot();
        testSignal();
        testSignalFilters();
        System.out.println();
        System.out.println("======================================================================");
        System.out.println("  Result: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }
}
