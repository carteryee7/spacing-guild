cmake_minimum_required(VERSION 3.14)
project(orbit_propagator CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Vendored copy of dnwrnr/sgp4 v3.0 (commit 4a100d5), unmodified, in libsgp4/.
# Listed explicitly rather than globbed so that adding a file on update is a
# deliberate edit and CMake never silently misses one.
set(SGP4_SOURCES
    CoordGeodetic.cpp
    CoordTopocentric.cpp
    CsvTleLoader.cpp
    DateTime.cpp
    DecayedException.cpp
    Eci.cpp
    Globals.cpp
    Observer.cpp
    OrbitalElements.cpp
    SGP4.cpp
    SatelliteException.cpp
    SolarPosition.cpp
    TimeSpan.cpp
    Tle.cpp
    TleException.cpp
    Util.cpp
    Vector.cpp)
list(TRANSFORM SGP4_SOURCES PREPEND libsgp4/)

add_library(sgp4 STATIC ${SGP4_SOURCES})
target_include_directories(sgp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(sgp4 PUBLIC cxx_std_17)

add_executable(propagate src/download.c++)
target_link_libraries(propagate PRIVATE sgp4)

# So the program can find data/gp.csv no matter where it is run from.
target_compile_definitions(propagate PRIVATE
    PROJECT_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
