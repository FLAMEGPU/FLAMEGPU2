# Minimum CMake version 3.25.2 for CUDA --std=c++20
cmake_minimum_required(VERSION 3.25.2...4.3.0 FATAL_ERROR)

# Minimal test project that uses find_package
project(test_find_package LANGUAGES CXX)

find_package(flamegpu REQUIRED)

add_executable(test_find_package main.cu)
target_link_libraries(test_find_package PRIVATE flamegpu::flamegpu)
