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

using namespace libsgp4;
using namespace std;

typedef std::pair<double, double> interval;




interval get_altitude_intervals(const Tle& tle);
std::vector<std::pair<Tle, Tle>> altitude_filter(const std::vector<Tle>& tles);
uint32_t hash_coords(int x, int y, int z, uint32_t size);
std::vector<std::pair<size_t, size_t>> spatial_hashing(const std::vector<Tle>& tles, int spacing=500, double timestep=0.5, double duration=60 * 24);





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

    double buffer = 50.0; // km
    return {r_min - buffer, r_max + buffer};
}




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


// hash slinging slasher

std::vector<std::pair<size_t, size_t>> spatial_hashing(const std::vector<Tle>& tles, int spacing, double timestep, double duration) {
    int steps = duration / timestep;

    int n = tles.size();
    uint32_t m = 2 * n + 1;
    double R2 = (double)spacing * spacing;

    std::vector<SGP4> models;  models.reserve(n);
    DateTime start(2026, 12, 29, 0, 0, 0);
    for (const Tle& tle : tles) { models.emplace_back(tle); }

    vector<double> px(n), py(n), pz(n);
    vector<int> cx(n), cy(n), cz(n);
    vector<char> alive(n);
    vector<int> entries(n);
    vector<int> cell_start(m + 1);
    unordered_set<uint64_t> seen_pairs;

    for (int t = 0; t < steps; t++) {

        std::fill(cell_start.begin(), cell_start.end(), 0);

        for (int i = 0; i < n; i++) {
            try {
                Eci eci = models[i].FindPosition(start.AddMinutes(t * timestep));
                Vector p = eci.Position();

                px[i] = p.x;
                py[i] = p.y;
                pz[i] = p.z;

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

                            seen_pairs.insert(((uint64_t)i << 32) | (uint32_t)neighbor_id);
                        }
                    }
                }
            }
        }
    }

    vector<pair<size_t, size_t>> candidate_pairs;
    candidate_pairs.reserve(seen_pairs.size());
    for (uint64_t k : seen_pairs) {
        candidate_pairs.emplace_back((size_t)(k >> 32), (size_t)(uint32_t)k);
    }

    return candidate_pairs;
}



uint32_t hash_coords(int x, int y, int z, uint32_t size) {
    uint64_t h = (uint64_t)(uint32_t)x * 92837111ull
               ^ (uint64_t)(uint32_t)y * 689287499ull
               ^ (uint64_t)(uint32_t)z * 283923481ull;
    return (uint32_t)(h % size);
}




std::vector<std::pair<size_t, size_t>> altitude_shelling(const std::vector<Tle>& tles) {
    vector<pair<interval, size_t>> intervals;

    intervals.reserve(tles.size());
    for (size_t i = 0; i < tles.size(); ++i) {
        intervals.emplace_back(get_altitude_intervals(tles[i]), i);
    }

    vector<tuple<double, double, double, double>> ranges = {{0, 2000, .5, 250}, {2000, 35000, 2, 500}, {35000, 100000, 5, 1000}};
    std::map<tuple<double, double, double, double>, vector<Tle>> buckets;

    // leo  0 - 2000 km
    // meo 2000 - 35000 km
    // geo  35000 - 100000 km

    for (size_t i = 0; i < intervals.size(); i++) {
        for (auto range : ranges) {
            auto [r_start, r_end, timestep, spacing] = range;
            auto [start, end] = intervals[i].first;
            
            if (max(start, r_start) <= min(end, r_end)) {
                buckets[range].push_back(tles[intervals[i].second]);
            }
        }
    }

    vector<pair<size_t, size_t>> pairs;

    for (auto range : ranges) {
        auto r_pairs = spatial_hashing(buckets[range], 10);
        pairs.insert(pairs.end(), r_pairs.begin(), r_pairs.end());
    }

    return pairs;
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


