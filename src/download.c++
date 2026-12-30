#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>

#include <libsgp4/CsvTleLoader.h>
#include <libsgp4/DateTime.h>
#include <libsgp4/Eci.h>
#include <libsgp4/SGP4.h>
#include <libsgp4/SatelliteException.h>
#include <libsgp4/TleException.h>

using namespace libsgp4;
using namespace std;

std::pair<double, double> get_altitude_intervals(Tle tle) {
    SGP4 model(tle);
    DateTime epoch = tle.Epoch();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << tle.Name() << " (NORAD " << tle.NoradNumber() << "), epoch " << epoch << std::endl;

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
            std::cerr << "  +" << (i * 15) << " min  propagation failed: " << e.what() << std::endl;
        }
    }

    double buffer = 50.0; // km
    return {r_min - buffer, r_max + buffer};
}

void altitude_filter(std::vector<Tle> tles) {
    std::pair<double, double> p1 = get_altitude_intervals(tles.front());
    cout << p1.first << ", " << p1.second;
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

    altitude_filter(tles);

    return 0;
}

/* take various interval timesteps for each satellite and use the altitude ranges to filter out combination pairs
can do within 2 hour range to sync with celestrak or a day or smth

*/


