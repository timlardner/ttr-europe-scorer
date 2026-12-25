cmake_minimum_required(VERSION 3.24)
project(ttr_europe_cpp23 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Zero-dependency C++23 core + iOS C/Swift bridge library (drops directly into Xcode / SwiftPM)
add_library(ttr_core STATIC
    src/engine.cpp
    src/ios_bridge.cpp
)
target_include_directories(ttr_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(ttr_core PRIVATE
    -Wall -Wextra -Wpedantic -O3 -ffast-math
)

if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
    target_compile_options(ttr_core PRIVATE -march=native)
endif()

# Standalone C++23 PoC CLI benchmark & readiness verifier
add_executable(ttr_poc
    src/poc_main.cpp
)
target_link_libraries(ttr_poc PRIVATE ttr_core)
target_compile_options(ttr_poc PRIVATE -Wall -Wextra -Wpedantic -O3)
