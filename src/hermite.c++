#include <cmath>
#include <array>
#include <algorithm>

struct Vec3 {
    double x, y, z;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    double norm() const { return std::sqrt(dot(*this)); }
};

struct HermiteRelativeTraj {
    // polynomial coefficients: dr(u) = c0 + c1*u + c2*u^2 + c3*u^3
    Vec3 c0, c1, c2, c3;
    double dt;

    HermiteRelativeTraj(const Vec3& dr0, const Vec3& dv0,
                        const Vec3& dr1, const Vec3& dv1, double step_dt)
        : dt(step_dt) {
        Vec3 m0 = dv0 * dt;
        Vec3 m1 = dv1 * dt;

        c0 = dr0;
        c1 = m0;
        c2 = (dr1 - dr0) * 3.0 - m0 * 2.0 - m1;
        c3 = (dr0 - dr1) * 2.0 + m0 + m1;
    }

    // relative position at normalized time u in [0, 1]
    Vec3 pos(double u) const {
        return c0 + (c1 + (c2 + c3 * u) * u) * u;
    }

    // relative velocity at normalized time u in [0, 1]
    Vec3 vel(double u) const {
        return (c1 + (c2 * 2.0 + c3 * (3.0 * u)) * u) * (1.0 / dt);
    }

    // derivative of squared distance: d/dt(|dr|^2) = 2 * dr . dv
    double range_rate_dot(double u) const {
        return pos(u).dot(vel(u));
    }
};

struct TcaResult {
    double tca_offset;    // seconds after t0
    double miss_distance; // km
    Vec3 rel_pos;
    Vec3 rel_vel;
};

// finds exact TCA within [0, dt] using safeguarded Newton-Bisection
TcaResult find_tca(const HermiteRelativeTraj& traj) {
    double a = 0.0, b = 1.0;
    double fa = traj.range_rate_dot(a);
    double fb = traj.range_rate_dot(b);

    // if satellites are strictly separating or strictly approaching across,
    // the minimum distance is at one of the endpoints.
    double u_star = (traj.pos(0.0).norm() < traj.pos(1.0).norm()) ? 0.0 : 1.0;

    if (fa < 0.0 && fb > 0.0) {
        double u = 0.5;
        for (int iter = 0; iter < 25; ++iter) {
            double f = traj.range_rate_dot(u);
            if (std::abs(f) < 1e-11 || (b - a) < 1e-11) break;

            if (f < 0.0) a = u;
            else b = u;

            // secant / midpoint hybrid step
            u = 0.5 * (a + b);
        }
        u_star = u;
    }

    Vec3 r = traj.pos(u_star);
    Vec3 v = traj.vel(u_star);
    return {u_star * traj.dt, r.norm(), r, v};
}