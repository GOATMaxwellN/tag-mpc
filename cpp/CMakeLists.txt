cmake_minimum_required(VERSION 3.16)
project(tag_mpc CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(tag_mpc src/tag_mpc.cpp)
target_include_directories(tag_mpc PUBLIC include)

add_executable(tag_demo src/main.cpp)
target_link_libraries(tag_demo PRIVATE tag_mpc)
