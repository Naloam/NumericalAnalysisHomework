#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#endif

struct Params {
    int Nx = 50;
    int Ny = 50;

    double k = 1.0;       // thermal conductivity
    double rhoCp = 1.0;   // volumetric heat capacity
    double Q = 0.0;       // volumetric heat source

    double dt = 1e-4;
    double tEnd = 2e-2;

    // Boundary conditions (example from prompt)
    double T_left = 100.0;
    double T_right = 0.0;

    // Output
    std::string outDir = "output";
    int outputEvery = 100;

    // Linear solver
    int maxIters = 2000;
    double relTol = 1e-10;
};

static int idx(int i, int j, int Nx) { return j * Nx + i; }

using Vec = std::vector<double>;

static double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static double norm2(const Vec& a) { return std::sqrt(dot(a, a)); }

static void ensureDirExists(const std::string& dir) {
    if (dir.empty()) return;
#ifdef _WIN32
    _mkdir(dir.c_str()); // returns 0 on success; -1 if exists or error (ignored here)
#else
    // Minimal fallback: attempt single-level mkdir
    ::mkdir(dir.c_str(), 0755);
#endif
}

struct LinearSystem {
    // 5-point stencil coefficients for each cell
    Vec aP, aE, aW, aN, aS;
    Vec bConst; // constant part of RHS: Q*V + Dirichlet/Neumann contributions
    Vec diag;   // diagonal for Jacobi preconditioner (== aP)
    double mass = 0.0; // rhoCp*V/dt
    int Nx = 0;
    int Ny = 0;
};

static LinearSystem buildSystem(const Params& p) {
    if (p.Nx <= 1 || p.Ny <= 1) {
        throw std::runtime_error("Nx and Ny must be > 1");
    }
    if (!(p.dt > 0.0) || !(p.tEnd > 0.0)) {
        throw std::runtime_error("dt and tEnd must be > 0");
    }

    const double dx = 1.0 / static_cast<double>(p.Nx);
    const double dy = 1.0 / static_cast<double>(p.Ny);
    const double V = dx * dy;

    LinearSystem sys;
    sys.mass = p.rhoCp * V / p.dt;

    sys.Nx = p.Nx;
    sys.Ny = p.Ny;
    const int N = p.Nx * p.Ny;
    sys.aP.assign(N, 0.0);
    sys.aE.assign(N, 0.0);
    sys.aW.assign(N, 0.0);
    sys.aN.assign(N, 0.0);
    sys.aS.assign(N, 0.0);
    sys.bConst.assign(N, 0.0);
    sys.diag.assign(N, 0.0);

    // Face geometric factors
    const double Aew = dy; // area of east/west face
    const double Ans = dx; // area of north/south face

    // Diffusion conductances (uniform orthogonal grid)
    // Internal faces: distance between cell centers is dx (or dy).
    const double De = p.k * Aew / dx;
    const double Dw = p.k * Aew / dx;
    const double Dn = p.k * Ans / dy;
    const double Ds = p.k * Ans / dy;

    // Dirichlet boundary faces: distance from cell center to boundary is dx/2.
    // Equivalent conductance doubles relative to internal faces.
    const double DwB = 2.0 * Dw;
    const double DeB = 2.0 * De;

    // Assemble A and constant RHS contributions
    for (int j = 0; j < p.Ny; ++j) {
        for (int i = 0; i < p.Nx; ++i) {
            const int P = idx(i, j, p.Nx);

            double aP = sys.mass;
            double bP = p.Q * V;

            // West face
            if (i == 0) {
                // Dirichlet: T = T_left
                aP += DwB;
                bP += DwB * p.T_left;
            } else {
                aP += Dw;
                sys.aW[P] = -Dw;
            }

            // East face
            if (i == p.Nx - 1) {
                // Dirichlet: T = T_right
                aP += DeB;
                bP += DeB * p.T_right;
            } else {
                aP += De;
                sys.aE[P] = -De;
            }

            // South face (adiabatic): -k dT/dn = 0 => no contribution
            if (j > 0) {
                aP += Ds;
                sys.aS[P] = -Ds;
            }

            // North face (adiabatic)
            if (j < p.Ny - 1) {
                aP += Dn;
                sys.aN[P] = -Dn;
            }

            sys.aP[P] = aP;
            sys.diag[P] = aP;
            sys.bConst[P] = bP;
        }
    }

    // Basic sanity: diagonal should be positive
    for (int i = 0; i < static_cast<int>(sys.diag.size()); ++i) {
        if (!(sys.diag[i] > 0.0)) {
            throw std::runtime_error("Non-positive diagonal encountered; system may be ill-posed");
        }
    }

    return sys;
}

struct CGResult {
    int iterations = 0;
    double relResidual = std::numeric_limits<double>::infinity();
    bool converged = false;
};

static void applyA(const LinearSystem& sys, const Vec& x, Vec& y) {
    const int Nx = sys.Nx;
    const int Ny = sys.Ny;
    y.assign(x.size(), 0.0);
    for (int j = 0; j < Ny; ++j) {
        for (int i = 0; i < Nx; ++i) {
            const int P = idx(i, j, Nx);
            double v = sys.aP[P] * x[P];
            if (i > 0) v += sys.aW[P] * x[idx(i - 1, j, Nx)];
            if (i < Nx - 1) v += sys.aE[P] * x[idx(i + 1, j, Nx)];
            if (j > 0) v += sys.aS[P] * x[idx(i, j - 1, Nx)];
            if (j < Ny - 1) v += sys.aN[P] * x[idx(i, j + 1, Nx)];
            y[P] = v;
        }
    }
}

// Preconditioned Conjugate Gradient (Jacobi preconditioner)
static CGResult pcgSolve(const LinearSystem& sys,
                         const Vec& b,
                         Vec& x,
                         int maxIters,
                         double relTol) {
    CGResult res;

    const double bNorm = norm2(b);
    const double denom = (bNorm > 0.0) ? bNorm : 1.0;

    Vec Ax;
    applyA(sys, x, Ax);

    Vec r(b.size());
    for (size_t i = 0; i < b.size(); ++i) r[i] = b[i] - Ax[i];

    double rNorm0 = norm2(r);
    if (rNorm0 / denom <= relTol) {
        res.converged = true;
        res.iterations = 0;
        res.relResidual = rNorm0 / denom;
        return res;
    }

    Vec z(r.size()), pvec(r.size());
    for (size_t i = 0; i < r.size(); ++i) z[i] = r[i] / sys.diag[i];
    pvec = z;

    double rz_old = dot(r, z);

    for (int it = 1; it <= maxIters; ++it) {
        Vec Ap;
        applyA(sys, pvec, Ap);
        const double pAp = dot(pvec, Ap);
        if (std::abs(pAp) <= 1e-30) {
            res.iterations = it;
            applyA(sys, x, Ax);
            Vec rr(b.size());
            for (size_t i = 0; i < b.size(); ++i) rr[i] = b[i] - Ax[i];
            res.relResidual = norm2(rr) / denom;
            res.converged = false;
            return res;
        }

        const double alpha = rz_old / pAp;

        for (size_t i = 0; i < x.size(); ++i) x[i] += alpha * pvec[i];
        for (size_t i = 0; i < r.size(); ++i) r[i] -= alpha * Ap[i];

        const double rNorm = norm2(r);
        const double rel = rNorm / denom;
        if (rel <= relTol) {
            res.converged = true;
            res.iterations = it;
            res.relResidual = rel;
            return res;
        }

        for (size_t i = 0; i < r.size(); ++i) z[i] = r[i] / sys.diag[i];
        const double rz_new = dot(r, z);
        const double beta = rz_new / rz_old;
        for (size_t i = 0; i < pvec.size(); ++i) pvec[i] = z[i] + beta * pvec[i];
        rz_old = rz_new;
    }

    res.converged = false;
    res.iterations = maxIters;

    applyA(sys, x, Ax);
    Vec rr(b.size());
    for (size_t i = 0; i < b.size(); ++i) rr[i] = b[i] - Ax[i];
    res.relResidual = norm2(rr) / denom;
    return res;
}

static void writeVTK_CellData_StructuredGrid(const std::string& filePath,
                                            int Nx,
                                            int Ny,
                                            const Vec& Tcell) {
    const int nCells = Nx * Ny;
    if (Tcell.size() != nCells) {
        throw std::runtime_error("Tcell size mismatch");
    }

    std::ofstream out(filePath);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + filePath);
    }

    out << "# vtk DataFile Version 3.0\n";
    out << "Transient heat conduction (FVM)\n";
    out << "ASCII\n";
    out << "DATASET STRUCTURED_GRID\n";
    out << "DIMENSIONS " << (Nx + 1) << " " << (Ny + 1) << " 1\n";

    const int nPoints = (Nx + 1) * (Ny + 1);
    out << "POINTS " << nPoints << " float\n";

    const double dx = 1.0 / static_cast<double>(Nx);
    const double dy = 1.0 / static_cast<double>(Ny);

    for (int j = 0; j <= Ny; ++j) {
        for (int i = 0; i <= Nx; ++i) {
            const double x = i * dx;
            const double y = j * dy;
            out << x << " " << y << " 0\n";
        }
    }

    out << "\nCELL_DATA " << nCells << "\n";
    out << "SCALARS Temperature float 1\n";
    out << "LOOKUP_TABLE default\n";
    for (int c = 0; c < nCells; ++c) {
        out << static_cast<float>(Tcell[c]) << "\n";
    }
}

static Params parseArgs(int argc, char** argv) {
    Params p;

    auto readInt = [&](int& i, int& out) {
        if (i + 1 >= argc) throw std::runtime_error("Missing value after " + std::string(argv[i]));
        out = std::stoi(argv[++i]);
    };
    auto readDouble = [&](int& i, double& out) {
        if (i + 1 >= argc) throw std::runtime_error("Missing value after " + std::string(argv[i]));
        out = std::stod(argv[++i]);
    };
    auto readStr = [&](int& i, std::string& out) {
        if (i + 1 >= argc) throw std::runtime_error("Missing value after " + std::string(argv[i]));
        out = argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--Nx") readInt(i, p.Nx);
        else if (a == "--Ny") readInt(i, p.Ny);
        else if (a == "--k") readDouble(i, p.k);
        else if (a == "--rhoCp") readDouble(i, p.rhoCp);
        else if (a == "--Q") readDouble(i, p.Q);
        else if (a == "--dt") readDouble(i, p.dt);
        else if (a == "--tEnd") readDouble(i, p.tEnd);
        else if (a == "--T_left") readDouble(i, p.T_left);
        else if (a == "--T_right") readDouble(i, p.T_right);
        else if (a == "--outDir") readStr(i, p.outDir);
        else if (a == "--outputEvery") readInt(i, p.outputEvery);
        else if (a == "--maxIters") readInt(i, p.maxIters);
        else if (a == "--relTol") readDouble(i, p.relTol);
        else if (a == "--help" || a == "-h") {
            std::cout
                << "Usage: heat_transient_fvm [options]\n"
                << "  --Nx 50 --Ny 50\n"
                << "  --k 1 --rhoCp 1 --Q 0\n"
                << "  --dt 1e-4 --tEnd 2e-2\n"
                << "  --T_left 100 --T_right 0\n"
                << "  --outDir output --outputEvery 100\n"
                << "  --maxIters 2000 --relTol 1e-10\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }

    return p;
}

int main(int argc, char** argv) {
    try {
        Params p = parseArgs(argc, argv);

        std::cout << "Transient heat conduction (FVM, implicit Euler)\n";
        std::cout << "Grid: " << p.Nx << " x " << p.Ny << "\n";
        std::cout << "BC: left T=" << p.T_left << ", right T=" << p.T_right
                  << ", top/bottom adiabatic\n";
        std::cout << "k=" << p.k << ", rhoCp=" << p.rhoCp << ", Q=" << p.Q << "\n";
        std::cout << "dt=" << p.dt << ", tEnd=" << p.tEnd << "\n";

        const auto sys = buildSystem(p);
        const int N = p.Nx * p.Ny;

        ensureDirExists(p.outDir);

        Vec T(static_cast<size_t>(N), 0.0); // initial condition: 0 everywhere
        Vec Tnew = T;
        Vec b(static_cast<size_t>(N), 0.0);

        const int nSteps = static_cast<int>(std::ceil(p.tEnd / p.dt));
        std::cout << "Steps: " << nSteps << "\n";

        auto dump = [&](int step, double t, const Vec& Tcell) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s/step_%06d_t_%0.6f.vtk", p.outDir.c_str(), step, t);
            writeVTK_CellData_StructuredGrid(buf, p.Nx, p.Ny, Tcell);
        };

        // Output initial state
        dump(0, 0.0, T);

        for (int step = 1; step <= nSteps; ++step) {
            const double t = step * p.dt;

            // b = mass * T^n + bConst
            for (int i = 0; i < N; ++i) {
                b[static_cast<size_t>(i)] = sys.mass * T[static_cast<size_t>(i)] + sys.bConst[static_cast<size_t>(i)];
            }

            // initial guess
            Tnew = T;

            const auto cg = pcgSolve(sys, b, Tnew, p.maxIters, p.relTol);
            if (!cg.converged) {
                std::cerr << "[WARN] PCG not converged at step " << step
                          << ": iters=" << cg.iterations
                          << ", relRes=" << cg.relResidual << "\n";
            }

            T.swap(Tnew);

            if (p.outputEvery > 0 && (step % p.outputEvery == 0 || step == nSteps)) {
                dump(step, t, T);
                std::cout << "Output step " << step << ", t=" << t
                          << ", iters=" << cg.iterations
                          << ", relRes=" << cg.relResidual << "\n";
            }
        }

        std::cout << "Done. VTK files written to: " << p.outDir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
