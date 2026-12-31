#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
#include <tuple>
#include <cstdint>
#include <unordered_set>
#include <limits>
#include <map>

#include <libsgp4/CsvTleLoader.h>
#include <libsgp4/DateTime.h>
#include <libsgp4/Eci.h>
#include <libsgp4/SGP4.h>
#include <libsgp4/SatelliteException.h>
#include <libsgp4/TleException.h>

#include "hermite.c++"

using namespace libsgp4;
using namespace std;

typedef std::pair<double, double> interval;

struct Conjunction {
    size_t a, b;
    double tca;           // minutes after the propagation start epoch
    double miss_distance; // km
};




interval get_altitude_intervals(const Tle& tle);
std::vector<std::pair<Tle, Tle>> altitude_filter(const std::vector<Tle>& tles);
uint32_t hash_coords(int x, int y, int z, uint32_t size);
std::vector<Conjunction> spatial_hashing(const std::vector<Tle>& tles, int spacing=500, double timestep=0.5, double duration=60 * 24, double max_miss=1.0);
std::vector<Conjunction> altitude_shelling(const std::vector<Tle>& tles);




interval get_altitude_intervals(const Tle& tle) {
    SGP4 model(tle);
    DateTime epoch = tle.Epoch();

    double timestep = 1.0; // minutes
    double duration = 60 * 24; // 1 day in mins
    int steps = duration / timestep;
    
    double r_min = std::numeric_limits<double>::max();
    double r_max = 0;

    for (int i = 0; i <= steps; ++i) {
        try {
            Eci eci = model.FindPosition(epoch.AddMinutes(i * timestep));
            Vector p = eci.Position();

            double r = sqrt(pow(p.x, 2) + pow(p.y, 2) + pow(p.z, 2)); // altitude x^2 + y^2 + z^2 = r^2 with origin = center of earth

            r_min = std::min(r_min, r);
            r_max = std::max(r_max, r);
        }
        catch (const SatelliteException& e) {
            std::cerr << "  +" << (i * timestep) << " min  propagation failed: " << e.what() << std::endl;
        }
    }

    double earth_rad = 6378.135;
    double buffer = 50.0; // km
    return {r_min - earth_rad - buffer, r_max - earth_rad + buffer};
}


// no need with spatial hashing - claude tricked me  :(

std::vector<std::pair<Tle, Tle>> altitude_filter(const std::vector<Tle>& tles) {
    vector<pair<interval, size_t>> intervals;
    vector<pair<Tle, Tle>> candidate_pairs;

    intervals.reserve(tles.size());
    for (size_t i = 0; i < tles.size(); ++i) {
        intervals.emplace_back(get_altitude_intervals(tles[i]), i);
    }

    std::sort(intervals.begin(), intervals.end()); // sorts by r_min by default then r_max tiebreaker

    for (size_t i = 0; i < intervals.size(); i++) {
        for (size_t j = i + 1; j < intervals.size(); j++) {
            if (intervals[j].first.first > intervals[i].first.second) break;

            candidate_pairs.emplace_back(tles[intervals[i].second], tles[intervals[j].second]);
        }
    }


    return candidate_pairs;
}


// the six state arrays for one timestep, as spatial_hashing already stores them
struct StepState {
    const vector<double> &x, &y, &z, &vx, &vy, &vz;
    const vector<char>& alive;
};

// cubic hermite interpolation of each pair's relative motion across one timestep,
// then the exact time of closest approach inside it (see hermite.c++)
vector<Conjunction> hermite_tca(const vector<pair<int, int>>& pairs,
                                const StepState& s0, const StepState& s1,
                                double t0, double step_minutes, double max_miss) {
    vector<Conjunction> out;
    double dt = step_minutes * 60.0; // hermite works in seconds; velocities are km/s

    for (const auto& pr : pairs) {
        int i = pr.first, j = pr.second;
        if (!s0.alive[i] || !s0.alive[j] || !s1.alive[i] || !s1.alive[j]) continue;

        Vec3 dr0{s0.x[i] - s0.x[j],   s0.y[i] - s0.y[j],   s0.z[i] - s0.z[j]};
        Vec3 dv0{s0.vx[i] - s0.vx[j], s0.vy[i] - s0.vy[j], s0.vz[i] - s0.vz[j]};
        Vec3 dr1{s1.x[i] - s1.x[j],   s1.y[i] - s1.y[j],   s1.z[i] - s1.z[j]};
        Vec3 dv1{s1.vx[i] - s1.vx[j], s1.vy[i] - s1.vy[j], s1.vz[i] - s1.vz[j]};

        TcaResult r = find_tca(HermiteRelativeTraj(dr0, dv0, dr1, dv1, dt));
        if (r.miss_distance > max_miss) continue;

        out.push_back({(size_t)i, (size_t)j, t0 + r.tca_offset / 60.0, r.miss_distance});
    }
    return out;
}


// hash slinging slasher

std::vector<Conjunction> spatial_hashing(const std::vector<Tle>& tles, int spacing, double timestep, double duration, double max_miss) {
    int steps = duration / timestep;

    int n = tles.size();
    uint32_t m = 2 * n + 1;
    double R2 = (double)spacing * spacing;

    std::vector<SGP4> models;  models.reserve(n);
    DateTime start(2026, 12, 29, 0, 0, 0);
    for (const Tle& tle : tles) { models.emplace_back(tle); }

    vector<double> px(n), py(n), pz(n);
    vector<double> vx(n), vy(n), vz(n);
    vector<double> qx(n), qy(n), qz(n), qvx(n), qvy(n), qvz(n); // previous step
    vector<char> prev_alive(n, 0);
    vector<pair<int, int>> step_pairs;
    vector<int> cx(n), cy(n), cz(n);
    vector<char> alive(n);
    vector<int> entries(n);
    vector<int> cell_start(m + 1);
    unordered_map<uint64_t, Conjunction> best; // closest approach seen per pair

    for (int t = 0; t < steps; t++) {

        std::fill(cell_start.begin(), cell_start.end(), 0);
        step_pairs.clear();

        for (int i = 0; i < n; i++) {
            try {
                Eci eci = models[i].FindPosition(start.AddMinutes(t * timestep));
                Vector p = eci.Position();
                Vector v = eci.Velocity();

                px[i] = p.x;
                py[i] = p.y;
                pz[i] = p.z;

                vx[i] = v.x;
                vy[i] = v.y;
                vz[i] = v.z;

                cx[i] = (int)floor(p.x / spacing); // spacing in km
                cy[i] = (int)floor(p.y / spacing);
                cz[i] = (int)floor(p.z / spacing);

                alive[i] = 1;
                cell_start[hash_coords(cx[i], cy[i], cz[i], m)]++;
            }
            catch (const SatelliteException& e) {
                alive[i] = 0;
                //std::cerr << "  +" << (t * timestep) << " min  propagation failed: " << e.what() << std::endl;
            }
        }

        // inclusive prefix sum
        for (uint32_t b = 1; b <= m; ++b) {
            cell_start[b] += cell_start[b - 1];
        }

        for (int j = n - 1; j >= 0; --j) {
            if (!alive[j]) continue;
            entries[--cell_start[hash_coords(cx[j], cy[j], cz[j], m)]] = j;
        }


        // check neighbors
        for (int i = 0; i < n; i++) {
            if (!alive[i]) continue;

            uint32_t seen[27];
            int ns = 0;

            for (int dx = -1; dx <= 1; dx++) {
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dz = -1; dz <= 1; dz++) {
                        uint32_t b = hash_coords(cx[i] + dx, cy[i] + dy, cz[i] + dz, m);

                        bool dup = false;
                        for (int k = 0; k < ns; k++) if (seen[k] == b) { dup = true; break; }
                        if (dup) continue;
                        seen[ns++] = b;

                        int start = cell_start[b];
                        int end   = cell_start[b + 1];

                        for (int idx = start; idx < end; idx++) {
                            int neighbor_id = entries[idx];

                            if (i >= neighbor_id) continue;

                            // check distance ||pos[p] - pos[neighbor_id]||^2 <= R^2
                            double ddx = px[i] - px[neighbor_id];
                            double ddy = py[i] - py[neighbor_id];
                            double ddz = pz[i] - pz[neighbor_id];
                            if (ddx * ddx + ddy * ddy + ddz * ddz > R2) continue;

                            step_pairs.emplace_back(i, neighbor_id);
                        }
                    }
                }
            }
        }

        // hermite function
        if (t > 0 && !step_pairs.empty()) {
            StepState s0{qx, qy, qz, qvx, qvy, qvz, prev_alive};
            StepState s1{px, py, pz, vx, vy, vz, alive};

            for (const Conjunction& c : hermite_tca(step_pairs, s0, s1, (t - 1) * timestep, timestep, max_miss)) {
                uint64_t key = ((uint64_t)c.a << 32) | (uint32_t)c.b;
                auto it = best.find(key);
                if (it == best.end() || c.miss_distance < it->second.miss_distance) best[key] = c;
            }
        }

        px.swap(qx); py.swap(qy); pz.swap(qz);
        vx.swap(qvx); vy.swap(qvy); vz.swap(qvz);
        alive.swap(prev_alive);
    }

    vector<Conjunction> conjunctions;
    conjunctions.reserve(best.size());
    for (const auto& kv : best) conjunctions.push_back(kv.second);

    std::sort(conjunctions.begin(), conjunctions.end(),
            [](const Conjunction& x, const Conjunction& y) { return x.miss_distance < y.miss_distance; });

    return conjunctions;
}




uint32_t hash_coords(int x, int y, int z, uint32_t size) {
    uint64_t h = (uint64_t)(uint32_t)x * 92837111ull
               ^ (uint64_t)(uint32_t)y * 689287499ull
               ^ (uint64_t)(uint32_t)z * 283923481ull;
    return (uint32_t)(h % size);
}




std::vector<Conjunction> altitude_shelling(const std::vector<Tle>& tles) {
    vector<pair<interval, size_t>> intervals;

    intervals.reserve(tles.size());
    for (size_t i = 0; i < tles.size(); ++i) {
        intervals.emplace_back(get_altitude_intervals(tles[i]), i);
    }

    vector<tuple<double, double, double, double>> ranges = {{0, 2000, .5, 250}, {2000, 35000, 2, 500}, {35000, 100000, 5, 1000}};
    std::map<tuple<double, double, double, double>, vector<size_t>> buckets;

    // leo  0 - 2000 km
    // meo  2000 - 35000 km
    // geo  35000 - 100000 km

    for (size_t i = 0; i < intervals.size(); i++) {
        for (auto range : ranges) {
            auto [r_start, r_end, timestep, spacing] = range;
            auto [start, end] = intervals[i].first;
            
            if (max(start, r_start) <= min(end, r_end)) {
                buckets[range].push_back(intervals[i].second);
            }
        }
    }

    vector<Conjunction> found;

    for (auto range : ranges) {
        const vector<size_t>& ids = buckets[range];
        if (ids.empty()) continue;

        auto [r_start, r_end, timestep, spacing] = range;

        vector<Tle> subset;
        subset.reserve(ids.size());
        for (size_t id : ids) subset.push_back(tles[id]);

        // indices come back relative to subset, so map them back onto tles
        for (Conjunction& c : spatial_hashing(subset, (int)spacing, timestep)) {
            c.a = ids[c.a];
            c.b = ids[c.b];
            found.push_back(c);
        }
    }

    std::sort(found.begin(), found.end(),
            [](const Conjunction& x, const Conjunction& y) { return x.miss_distance < y.miss_distance; });

    return found;
}




int main(int argc, char** argv) {

    std::filesystem::path csvPath = argc > 1
        ? std::filesystem::path(argv[1])
        : std::filesystem::path("data") / "active_sats.csv";

    std::vector<Tle> tles;
    try {
        tles = LoadCsvTleFile(csvPath.string());
    }
    catch (const TleException& e) {
        std::cerr << "Failed to parse " << csvPath << ": " << e.what() << std::endl;
        return 1;
    }

    if (tles.empty()) {
        std::cerr << "No TLEs loaded from " << csvPath << std::endl;
        return 1;
    }

    std::cout << "Loaded " << tles.size() << " TLEs from " << csvPath << std::endl;


    cout << altitude_shelling(tles).size();

    return 0;

}

/* take various interval timesteps for each satellite and use the altitude ranges to filter out combination pairs
can do within 2 hour range to sync with celestrak or a day or smth

*/


