cmake_minimum_required(VERSION 3.15)
project(heat_transient_fvm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(heat_transient_fvm heat_transient_fvm.cpp)
