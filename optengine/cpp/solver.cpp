// Mean-variance portfolio QP with box + simplex constraints.
// Mirrors optengine/optimizer.py: FISTA with adaptive restart and an exact
// Euclidean projection onto {w : sum(w)=1, lower <= w <= upper}.
//
// Build (macOS): clang++ -O3 -std=c++17 -shared -fPIC solver.cpp -o liboptengine.dylib
// Build (Linux): g++      -O3 -std=c++17 -shared -fPIC solver.cpp -o liboptengine.so

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

constexpr double kEps = 1e-12;
constexpr int kProjectionIterations = 100;

double objective(const std::vector<double>& w, const double* mu,
                 const double* cov, int n, double risk_aversion) {
    double quadratic = 0.0;
    double linear = 0.0;
    for (int i = 0; i < n; ++i) {
        double row = 0.0;
        for (int j = 0; j < n; ++j) {
            row += cov[static_cast<std::size_t>(i) * n + j] * w[j];
        }
        quadratic += w[i] * row;
        linear += mu[i] * w[i];
    }
    return 0.5 * quadratic - risk_aversion * linear;
}

// Euclidean projection of v onto {w : sum(w) = 1, lower_i <= w_i <= upper_i}.
void project_box_simplex(const double* v, const double* lower, const double* upper,
                         int n, std::vector<double>& out) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        lo = std::min(lo, v[i] - upper[i]);
        hi = std::max(hi, v[i] - lower[i]);
    }
    lo -= 1.0;
    hi += 1.0;
    for (int iteration = 0; iteration < kProjectionIterations; ++iteration) {
        const double mid = 0.5 * (lo + hi);
        double total = 0.0;
        for (int i = 0; i < n; ++i) {
            total += std::min(upper[i], std::max(lower[i], v[i] - mid));
        }
        if (total > 1.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    out.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        out[i] = std::min(upper[i], std::max(lower[i], v[i] - hi));
    }
}

// Largest eigenvalue of a symmetric PSD matrix via power iteration.
double largest_eigenvalue(const std::vector<double>& cov, int n) {
    if (n <= 0) return 0.0;
    std::vector<double> v(static_cast<std::size_t>(n), 1.0 / std::sqrt(static_cast<double>(n)));
    std::vector<double> product(static_cast<std::size_t>(n), 0.0);
    double eigenvalue = 0.0;
    for (int iteration = 0; iteration < 200; ++iteration) {
        double norm_squared = 0.0;
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                sum += cov[static_cast<std::size_t>(i) * n + j] * v[j];
            }
            product[i] = sum;
            norm_squared += sum * sum;
        }
        if (norm_squared <= 1e-30) return 0.0;
        const double norm = std::sqrt(norm_squared);
        for (int i = 0; i < n; ++i) {
            v[i] = product[i] / norm;
        }
        double new_eigenvalue = 0.0;
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                sum += cov[static_cast<std::size_t>(i) * n + j] * v[j];
            }
            new_eigenvalue += v[i] * sum;
        }
        if (std::fabs(new_eigenvalue - eigenvalue) <= 1e-10 * std::max(1.0, new_eigenvalue)) {
            eigenvalue = new_eigenvalue;
            break;
        }
        eigenvalue = new_eigenvalue;
    }
    return std::max(eigenvalue, 0.0);
}

}  // namespace

extern "C" int solve_mean_variance(const double* mu, const double* cov, int n,
                                   double risk_aversion, const double* lower,
                                   const double* upper, double tol, int max_iter,
                                   double* weights_out, int* iterations_out,
                                   int* converged_out) {
    if (mu == nullptr || cov == nullptr || lower == nullptr || upper == nullptr ||
        weights_out == nullptr || iterations_out == nullptr || converged_out == nullptr) {
        return 1;
    }
    if (n <= 0 || max_iter <= 0 || tol <= 0.0 || !std::isfinite(risk_aversion) ||
        risk_aversion < 0.0) {
        return 1;
    }
    double lower_sum = 0.0;
    double upper_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(mu[i]) || !std::isfinite(lower[i]) || !std::isfinite(upper[i]) ||
            lower[i] > upper[i]) {
            return 1;
        }
        lower_sum += lower[i];
        upper_sum += upper[i];
    }
    if (lower_sum > 1.0 + 1e-9 || upper_sum < 1.0 - 1e-9) {
        return 1;
    }
    const std::size_t size = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    std::vector<double> covariance(cov, cov + size);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double average = 0.5 * (covariance[static_cast<std::size_t>(i) * n + j] +
                                          covariance[static_cast<std::size_t>(j) * n + i]);
            covariance[static_cast<std::size_t>(i) * n + j] = average;
            covariance[static_cast<std::size_t>(j) * n + i] = average;
        }
        if (!std::isfinite(covariance[static_cast<std::size_t>(i) * n + i])) return 1;
    }

    const double lipschitz = largest_eigenvalue(covariance, n);
    const double step = lipschitz > 1e-15 ? 1.0 / lipschitz : 1.0;

    std::vector<double> equal(static_cast<std::size_t>(n), 1.0 / static_cast<double>(n));
    std::vector<double> w;
    project_box_simplex(equal.data(), lower, upper, n, w);
    std::vector<double> y = w;
    std::vector<double> gradient(static_cast<std::size_t>(n), 0.0);
    std::vector<double> candidate;
    std::vector<double> direction(static_cast<std::size_t>(n), 0.0);
    std::vector<double> restart_point;

    double momentum = 1.0;
    double previous_objective = objective(w, mu, covariance.data(), n, risk_aversion);
    int iterations = 0;
    bool converged = false;

    for (int iteration = 1; iteration <= max_iter; ++iteration) {
        iterations = iteration;
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                sum += covariance[static_cast<std::size_t>(i) * n + j] * y[j];
            }
            gradient[i] = sum - risk_aversion * mu[i];
            direction[i] = y[i] - step * gradient[i];
        }
        project_box_simplex(direction.data(), lower, upper, n, candidate);
        double candidate_objective = objective(candidate, mu, covariance.data(), n, risk_aversion);

        if (candidate_objective > previous_objective + kEps) {
            // Function-value restart: fall back to a plain projected gradient step.
            y = w;
            momentum = 1.0;
            for (int i = 0; i < n; ++i) {
                double sum = 0.0;
                for (int j = 0; j < n; ++j) {
                    sum += covariance[static_cast<std::size_t>(i) * n + j] * y[j];
                }
                gradient[i] = sum - risk_aversion * mu[i];
                direction[i] = y[i] - step * gradient[i];
            }
            project_box_simplex(direction.data(), lower, upper, n, candidate);
            candidate_objective = objective(candidate, mu, covariance.data(), n, risk_aversion);
        }

        double max_diff = 0.0;
        double dot = 0.0;
        for (int i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::fabs(candidate[i] - w[i]));
            dot += (y[i] - candidate[i]) * (candidate[i] - w[i]);
        }

        if (dot > 0.0) {
            momentum = 1.0;
            y = candidate;
        } else {
            const double next_momentum =
                0.5 * (1.0 + std::sqrt(1.0 + 4.0 * momentum * momentum));
            const double coefficient = (momentum - 1.0) / next_momentum;
            for (int i = 0; i < n; ++i) {
                y[i] = candidate[i] + coefficient * (candidate[i] - w[i]);
            }
            momentum = next_momentum;
        }
        w = candidate;
        previous_objective = candidate_objective;
        if (max_diff < tol) {
            converged = true;
            break;
        }
    }

    for (int i = 0; i < n; ++i) weights_out[i] = w[i];
    *iterations_out = iterations;
    *converged_out = converged ? 1 : 0;
    return converged ? 0 : 0;  // convergence is reported separately
}
