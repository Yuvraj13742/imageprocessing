cmake_minimum_required(VERSION 3.18)
project(cuda_image_enhancement CUDA CXX)

set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD 14)

find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS} src/)

add_executable(cuda_image_enhancement
    src/main.cu
    src/cpu_enhance.cpp
    src/gpu_enhance.cu
    src/utils.cu
)

set_target_properties(cuda_image_enhancement PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(cuda_image_enhancement ${OpenCV_LIBS})
