#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
#include <tuple>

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
int hash_coords(int x, int y, int z, int size);
std::vector<std::pair<Tle, Tle>> spatial_hashing(const std::vector<Tle>& tles, int spacing=500);
vector<tuple<int, int, int>> check_neighbors_3d(const Tle& tle, int t, double timestep, int spacing=500);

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

std::vector<std::pair<Tle, Tle>> spatial_hashing(const std::vector<Tle>& tles, int spacing) {
    double timestep = 1.0; // minutes
    double duration = 60 * 24; // 1 day in mins
    int steps = duration / timestep;

    int n = tles.size();
    int m = 2 * n + 1;

    vector<pair<Tle, Tle>> candidate_pairs;

    for (int t = 0; t < steps; t++) {
        
        vector<int> entries(n);
        vector<int> cell_start(m);

        for (int i = 0; i < tles.size(); i++) {
            const Tle& tle = tles[i];

            SGP4 model(tle);
            DateTime epoch = tle.Epoch();

            try {
                Eci eci = model.FindPosition(epoch.AddMinutes(t * timestep));
                Vector p = eci.Position();

                int x = floor(p.x / spacing); // spacing in km
                int y = floor(p.y / spacing);
                int z = floor(p.z / spacing);

                cell_start[hash_coords(x, y, z, m)]++;
            }
            catch (const SatelliteException& e) {
                std::cerr << "  +" << (i * timestep) << " min  propagation failed: " << e.what() << std::endl;
            }
        }

        // inclusive prefix sum
        for (int b = 1; b <= m; ++b) {
            cell_start[b] += cell_start[b - 1];
        }

        for (int j = n - 1; j >= 0; --j) {
            const Tle& tle = tles[j];
            SGP4 model(tle);
            DateTime epoch = tle.Epoch();
            Eci eci = model.FindPosition(epoch.AddMinutes(t * timestep));
            Vector p = eci.Position();

            int xj = floor(p.x / spacing); // spacing in km
            int yj = floor(p.y / spacing);
            int zj = floor(p.z / spacing);
            entries[--cell_start[hash_coords(xj, yj, zj, m)]] = j;
        }

        
        for (int i = 0; i < n; i++) {
            for (tuple pos : check_neighbors_3d(tles[i], t, timestep)) {
                auto [cx, cy, cz] = pos;
                int b = hash_coords(cx, cy, cz, m);

                int start = cell_start[b];
                int end   = cell_start[b + 1];

                for (int idx = start; idx < end; idx++) {
                    int neighbor_id = entries[idx];
                    
                    if (i < neighbor_id) {
                        candidate_pairs.emplace_back(make_pair(tles[i], tles[neighbor_id]));
                    }
                    // Check distance ||pos[p] - pos[neighbor_id]||^2 <= R^2
                }
            }
        }
    }

    return candidate_pairs;
}

int hash_coords(int x, int y, int z, int size) {
    int h = (x * 92837111) ^ (y * 689287499) ^ (z * 283923481);
    return abs(h) % size;
}

vector<tuple<int, int, int>> check_neighbors_3d(const Tle& tle, int t, double timestep, int spacing) {
    SGP4 model(tle);
    DateTime epoch = tle.Epoch();
    Eci eci = model.FindPosition(epoch.AddMinutes(t * timestep));
    Vector p = eci.Position();

    int xj = floor(p.x / spacing); // spacing in km
    int yj = floor(p.y / spacing);
    int zj = floor(p.z / spacing);

    vector<tuple<int, int, int>> neighbors;

    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            for (int z = -1; z <= 1; z++) {
                neighbors.emplace_back(make_tuple(xj + x, yj + y, zj + z));
            }
        }
    }

    return neighbors;
}

void altitude_shelling(const std::vector<Tle>& tles) {
    vector<pair<interval, size_t>> intervals;

    intervals.reserve(tles.size());
    for (size_t i = 0; i < tles.size(); ++i) {
        intervals.emplace_back(get_altitude_intervals(tles[i]), i);
    }

    for (size_t i = 0; i < intervals.size(); i++) {
        // bucketing satellites by altitude
    }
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

    /*
    const Tle& tle = tles.front();
    SGP4 model(tle);
    DateTime epoch = tle.Epoch();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << tle.Name() << " (NORAD " << tle.NoradNumber() << "), epoch " << epoch << std::endl;

    for (int i = 0; i <= 4; ++i) {
        try {
            Eci eci = model.FindPosition(epoch.AddMinutes(i * 15.0));
            Vector p = eci.Position();
            Vector v = eci.Velocity();

            double r = sqrt(pow(p.x, 2) + pow(p.y, 2) + pow(p.z, 2)); // altitude x^2 + y^2 + z^2 = r^2 with origin = center of earth

            std::cout << "  +" << (i * 15) << " min  pos=[" << p.x << ", " << p.y << ", " << p.z
                    << "]  vel=[" << v.x << ", " << v.y << ", " << v.z << "]" << "  altitude=" << r << " km" << std::endl;
        }
        catch (const SatelliteException& e) {
            std::cerr << "  +" << (i * 15) << " min  propagation failed: " << e.what() << std::endl;
        }
    }
    */

    //vector<pair<Tle, Tle>> collisions = altitude_filter(tles);
    //cout << collisions.size();

    cout << spatial_hashing(tles).size();

    return 0;

}

/* take various interval timesteps for each satellite and use the altitude ranges to filter out combination pairs
can do within 2 hour range to sync with celestrak or a day or smth

*/


