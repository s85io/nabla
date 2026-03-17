cmake_minimum_required(VERSION 3.25)
project(nabla VERSION 0.1.0 LANGUAGES CXX)

# Header-only library
add_library(nabla INTERFACE)
add_library(nabla::nabla ALIAS nabla)

target_include_directories(nabla INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(nabla INTERFACE cxx_std_23)

# Options
option(NABLA_BUILD_TESTS    "Build tests"    ON)
option(NABLA_BUILD_EXAMPLES "Build examples" ON)

# Common flags for targets that build code
set(NABLA_COMPILE_FLAGS -Wall -Wextra -Wpedantic)

# SIMD support via -march=native
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
if(HAS_MARCH_NATIVE)
    list(APPEND NABLA_COMPILE_FLAGS -march=native)
endif()

if(NABLA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(NABLA_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Install
include(GNUInstallDirs)
install(TARGETS nabla EXPORT nablaTargets)
install(DIRECTORY include/nabla DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT nablaTargets
    FILE nablaTargets.cmake
    NAMESPACE nabla::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nabla
)
